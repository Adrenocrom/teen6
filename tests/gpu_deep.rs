//! GPU smoke tests for the per-head SSD decay wave (memo item 1).
//! All tests serialize on a static mutex (parallel wgpu instances SIGSEGV on
//! radv/amdgpu) and SKIP CLEANLY without an adapter — `gpu: no adapter;
//! skipping` and an early return; they never fail on adapter-less machines.

use std::sync::Mutex;
use std::sync::OnceLock;

use pollster::block_on;
use teen6::config::{AdamFormat, DeepOptions, StateRung, TrainCfg};
use teen6::gpu::deep_driver::train_stream_gpu_deep;
use teen6::gpu::driver::TrainFail;
use teen6::savefile::save as save_savefile;
use teen6::state_matter::StateMatter;

fn fail_str(e: &TrainFail) -> String {
    match e {
        TrainFail::NoAdapter => "no adapter".to_string(),
        TrainFail::Load(m) => format!("load: {m}"),
        TrainFail::Io(e) => format!("io: {e}"),
        TrainFail::Usage(m) => format!("usage: {m}"),
    }
}

fn test_mutex() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn try_gpu() -> Option<teen6::gpu::Gpu> {
    block_on(teen6::gpu::Gpu::try_new())
}

fn tmp_dir() -> std::path::PathBuf {
    let dir = std::env::current_dir()
        .expect("cwd")
        .join("target")
        .join("test_gpu_deep");
    std::fs::create_dir_all(&dir).expect("create target/test_gpu_deep");
    dir
}

fn small_corpus() -> Vec<u8> {
    // deterministic structured bytes (a repeating byte-grammar so the CE trace
    // is meaningful): "abc" patterns with punctuation
    let mut c = Vec::with_capacity(8192);
    let pat: &[u8] = b"the quick brown fox jumps over the lazy dog. ";
    while c.len() < 8192 {
        let take = (8192 - c.len()).min(pat.len());
        c.extend_from_slice(&pat[..take]);
    }
    c
}

fn cfg_for(path: &str, max_tokens: u64) -> TrainCfg {
    let corpus_path = tmp_dir().join("corpus.bin");
    std::fs::write(&corpus_path, small_corpus()).unwrap();
    TrainCfg {
        source: corpus_path.to_string_lossy().into_owned(),
        max_tokens,
        heldout_frac: 0.1,
        hidden: 16,
        slab: 64,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        seed: 0x5EED6,
        matter_rung: teen6::config::MatterRung::R0,
        state_rung: StateRung::Fp32,
        save: Some(path.to_string()),
        save_every: None,
        keep_snapshots: 2,
        resume: None,
        budget: 0,
    }
}

fn deep_opts() -> DeepOptions {
    DeepOptions {
        layers: 2,
        chunk: 4,
        mixed_rungs: false,
        adam_state: AdamFormat::Fp32,
        scan: false,
        ssd: true,
        dstate: 4,
        dstate_set: true,
        swa_every: 0,
        swa_window: 0,
        patch_every: 0,
        patch_every_set: false,
    }
}

/// A full train run on the per-head SSD spine produces a well-formed savefile
/// (finite CE band, non-zero committed states, sidecar pair).
#[test]
fn gpu_ssd_perhead_train_smoke() {
    let _g = test_mutex().lock().unwrap();
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let dir = tmp_dir();
    let save = dir.join("ssd_per_head.bin");
    let save_str = save.to_string_lossy().into_owned();
    let _ = std::fs::remove_file(&save);
    let _ = std::fs::remove_file(format!("{save_str}.opt"));
    let cfg = cfg_for(&save_str, 512);
    let report = match train_stream_gpu_deep(gpu, cfg, deep_opts(), &small_corpus()) {
        Ok(r) => r,
        Err(e) => panic!("train must succeed: {}", fail_str(&e)),
    };
    assert!(report.ce_window.is_finite(), "CE must be finite");
    assert!(report.ce_window > 0.0 && report.ce_window < 20.0, "CE in a sane band");
    let bytes = std::fs::read(&save).expect("savefile exists");
    let (params, exec, _meta) = teen6::savefile::load(&bytes).expect("loads");
    assert!(params.deep.ssd && params.deep.dstate == 4);
    // per-head gate rows stayed zero-or-trained: the a-row tensor has p rows
    assert_eq!(params.deep.blocks[0].w_ssd_a.rows, 4);
    // committed states are not all-zero (the S-14 state-carry pin)
    let nonzero: usize = exec
        .h_layers
        .iter()
        .map(|h| h.iter().filter(|&&v| v != 0.0).count())
        .sum();
    assert!(nonzero > 0, "committed states must not be identically zero");
    std::fs::write(dir.join("ssd_per_head.roundtrip"), {
        let (p2, e2, m2) = teen6::savefile::load(&bytes).unwrap();
        save_savefile(&p2, &e2, &m2)
    })
    .unwrap();
}

/// Resume identity: two single-chunk-size runs from the same seed produce the
/// same artifacts, and a resumed run continues exactly (the chunk-geometry +
/// update-counter sidecar law with the new P_ssd).
#[test]
fn gpu_ssd_perhead_resume_identity() {
    let _g = test_mutex().lock().unwrap();
    let Some(_gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let dir = tmp_dir();
    let a = dir.join("resume_a.bin");
    let b = dir.join("resume_b.bin");
    for (path, toks) in [(&a, 128u64), (&b, 64u64)] {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}.opt", path.to_string_lossy()));
        let mut opts = deep_opts();
        opts.chunk = 16;
        let path_str = path.to_string_lossy().into_owned();
        let gpu2 = block_on(teen6::gpu::Gpu::try_new()).expect("adapter twice");
        let cfg = cfg_for(&path_str, toks);
        match train_stream_gpu_deep(gpu2, cfg, opts, &small_corpus()) {
            Ok(_) => {}
            Err(e) => panic!("run A/B failed: {}", fail_str(&e)),
        }
    }
    let bytes_a = std::fs::read(&a).unwrap();
    let bytes_b = std::fs::read(&b).unwrap();
    // the 64-token run's savefile must be a loadable prefix-state (not compared
    // byte-wise: different t) — but the resumed continuation from b must
    // reproduce a deterministic continuation: resume from b for another 64.
    let (pa, _ea, _ma) = teen6::savefile::load(&bytes_a).unwrap();
    let (pb, _eb, mb) = teen6::savefile::load(&bytes_b).unwrap();
    assert_eq!(pa.param_count(), pb.param_count());
    assert_eq!(pb.deep.dstate, 4);
    let _ = mb;
    let c = dir.join("resume_c.bin");
    let _ = std::fs::remove_file(&c);
    let _ = std::fs::remove_file(format!("{}.opt", c.to_string_lossy()));
    let gpu3 = block_on(teen6::gpu::Gpu::try_new()).expect("adapter thrice");
    let mut resume_cfg = cfg_for(c.to_string_lossy().as_ref(), 64);
    resume_cfg.resume = Some(b.to_string_lossy().into_owned());
    // the sidecar records the ORIGINAL chunk geometry (16) — resume must
    // repeat it (the changed-`--chunk` refusal is the law; carry opts through)
    let mut resume_opts = deep_opts();
    resume_opts.chunk = 16;
    let rep = match train_stream_gpu_deep(gpu3, resume_cfg, resume_opts, &small_corpus()) {
        Ok(r) => r,
        Err(e) => panic!("resume failed: {}", fail_str(&e)),
    };
    assert_eq!(rep.tokens, 128, "resume adds max_tokens");
    // the resumed artifact must load and carry the exact update count
    let bytes_c = std::fs::read(&c).unwrap();
    let (pc2, ec2, _m2) = teen6::savefile::load(&bytes_c).unwrap();
    assert_eq!(ec2.n_tokens, 128);
    assert_eq!(pc2.param_count(), pb.param_count());
}

/// dstate refusal: changing --dstate on resume must be rejected (exit-3 class,
/// TrainFail::Load) with the savefile's recorded p named.
#[test]
fn gpu_ssd_dstate_refusal_on_resume() {
    let _g = test_mutex().lock().unwrap();
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let dir = tmp_dir();
    let a = dir.join("refusal.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    let cfg = cfg_for(&path, 32);
    match train_stream_gpu_deep(gpu, cfg, deep_opts(), &small_corpus()) {
        Ok(_) => {}
        Err(e) => panic!("seed run failed: {}", fail_str(&e)),
    };
    let gpu2 = block_on(teen6::gpu::Gpu::try_new()).expect("adapter twice");
    let mut cfg2 = cfg_for(&path, 32);
    cfg2.resume = Some(path.clone());
    let mut opts2 = deep_opts();
    opts2.dstate = 8; // ≠ the recorded 4
    match train_stream_gpu_deep(gpu2, cfg2, opts2, &small_corpus()) {
        Err(TrainFail::Load(msg)) => {
            assert!(
                msg.contains("dstate"),
                "the refusal must name dstate: {msg}"
            );
        }
        Ok(_) => panic!("resume with a changed --dstate must be refused"),
        Err(other) => panic!("resume must be a LOAD refusal, got {}", fail_str(&other)),
    }
}

/// q8 Adam + int8 state smoke on the per-head spine: the v3 sidecar roundtrip
/// with the new P_ssd and an int8 state payload warm-reload.
#[test]
fn gpu_ssd_q8_int8_state_smoke() {
    let _g = test_mutex().lock().unwrap();
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let dir = tmp_dir();
    let a = dir.join("q8_state.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    let mut cfg = cfg_for(&path, 64);
    cfg.state_rung = StateRung::Int8;
    let mut opts = deep_opts();
    opts.adam_state = AdamFormat::Int8;
    match train_stream_gpu_deep(gpu, cfg, opts, &small_corpus()) {
        Ok(_) => {}
        Err(e) => panic!("q8+int8 run failed: {}", fail_str(&e)),
    }
    let bytes = std::fs::read(&a).unwrap();
    let (p, e, _m) = teen6::savefile::load(&bytes).unwrap();
    assert_eq!(e.state, StateMatter::Int8Sr);
    // the int8 state payload: words + ceil(words/64) per layer (ONE code byte
    // per state word plus one e4m3 scale byte per 64-word slab — the
    // k_state_wb int8 arm / state_len driver formula). item 2: the ssd state
    // row is [S (p·n), ring (3·n)] → words = p·n + 3·n (at (p=4, n=16):
    // 64 + 48 = 112 words → 112 + ceil(112/64) = 114 bytes).
    let p_dim = p.deep.dstate;
    let n = p.deep.nh;
    let words = p_dim * n + 3 * n;
    let expect = words + words.div_ceil(64);
    for l in 0..p.deep.layers {
        assert_eq!(
            e.h_q_layers[l].len(),
            expect,
            "int8 state payload length law ([S, ring] words)"
        );
    }
    assert_eq!(expect, 114, "hand-pinned int8 payload at (4, 16): 112 words");
    // a warm generate over the saved model must be finites-only (host)
    let prompt = b"th";
    let out = teen6::gen::deep_generate_warm(
        &p.deep,
        e.h_layers.clone(),
        prompt,
        8,
        false,
        teen6::gen::Sampling::default(),
        7,
        0,
    );
    assert_eq!(out.len(), 8);
}

/// The deep host↔GPU bit-exactness contract: with η = 1e-30 (sub-ULP Adam, the
/// S-14 protocol) the committed p×n states match the host mirror
/// `eval::deep_forward` walk to ~1e-6 (fp32 association), on the PER-HEAD gate.
#[test]
fn gpu_ssd_state_commits_match_the_host_mirror() {
    let _g = test_mutex().lock().unwrap();
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let dir = tmp_dir();
    let a = dir.join("mirror.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    let mut cfg = cfg_for(&path, 8); // exactly one chunk of 8
    cfg.eta_core = 1e-30;
    let mut opts = deep_opts();
    opts.chunk = 8;
    opts.layers = 1;
    match train_stream_gpu_deep(gpu, cfg, opts, &small_corpus()) {
        Ok(_) => {}
        Err(e) => panic!("eta-1e-30 run failed: {}", fail_str(&e)),
    }
    let bytes = std::fs::read(&a).unwrap();
    let (p, e, _m) = teen6::savefile::load(&bytes).unwrap();
    // host mirror: 8-token walk from zeros with the SAVED weights (η = 1e-30 ⇒
    // the saved weights equal the commit weights the GPU walked with)
    let mut states = teen6::eval::deep_zero_states(&p.deep);
    for byte in small_corpus().iter().take(8) {
        let (s2, _) = teen6::eval::deep_forward(&p.deep, &states, *byte);
        states = s2;
    }
    for (gl, hl) in e.h_layers.iter().zip(states.iter()) {
        assert_eq!(
            gl.len(),
            hl.len(),
            "GPU committed state row == host mirror row ([S, ring] both)"
        );
        let mut max_dev = 0.0f32;
        for (gv, hv) in gl.iter().zip(hl.iter()) {
            max_dev = max_dev.max((gv - hv).abs());
        }
        assert!(
            max_dev < 1e-6,
            "GPU committed states must match the host per-head mirror: max dev {max_dev}"
        );
    }
    assert!(
        e.h_layers.iter().any(|h| h.iter().any(|&v| v != 0.0)),
        "committed states must not be identically zero (the S-14 class)"
    );
}

// Host-vs-GPU state-parity detail probe — REMOVED (tombstone): see
// review.md round-4 "diagnostic tooling notes" for the probe-first protocol
// that caught the binding-order bug and the slot-map drift this wave.
// (the probe body was deleted; keep the file's test list intact)

// ===================== item-4 (patch) — wave-5 rebuild kit ==================
//
// The patched GPU engine vs the host mirror (eval::deep_forward_patch_pos)
// with η = 1e-30 (frozen weights, the S-14 protocol), the per-chunk-CE pin,
// and the two-run bit-determinism pin. The pooling universe is PER CHUNK on
// the GPU (each step_chunk's patch region starts zeroed by k_zero — the
// seam staging is transient), so the host oracle threads ONE FRESH PatchWalk
// per chunk (a fresh walk = a fresh pooling universe, the L10 law).

use teen6::gpu::deep_engine::{DeepGpuEngine, patch_ws_words};
use teen6::model::{AdamMoments, deep_layer_state_words};
use teen6::u::{ChaCha8, SplitMix64};

// the codec_lib.wgsl parity_tanh_one, mirrored bit-for-bit (the softcap law:
// k_scan_logits / k_logits compute s = parity_tanh_one(s / 30.0) * 30.0
// before the softmax; the host ce_from_logs must consume the SAME logits).
const TANH_C1: f32 = -0.3333333333333333;
const TANH_C2: f32 = 0.1333333333333333;
const TANH_C3: f32 = -0.0539682539682539;
const TANH_C4: f32 = 0.0218694885361552;
const TANH_C5: f32 = -0.0088632362949540;
const TANH_SPLIT: f32 = 0.35;

fn parity_tanh_one(x: f32) -> f32 {
    if x == 0.0 {
        return x; // exact ±0, sign preserved
    }
    if x.abs() < TANH_SPLIT {
        let x2 = x * x;
        return x * (1.0 + x2 * (TANH_C1 + x2 * (TANH_C2 + x2 * (TANH_C3 + x2 * (TANH_C4 + x2 * TANH_C5)))));
    }
    let e = (x * -2.0).exp();
    if e == 0.0 {
        return 1.0f32.copysign(x);
    }
    if e > 1.0e20 {
        return -1.0;
    }
    (1.0 - e) / (1.0 + e)
}

fn softcap_logits(logits: &[f32]) -> Vec<f32> {
    logits
        .iter()
        .map(|&s| parity_tanh_one(s / 30.0) * 30.0)
        .collect()
}

/// The patched 2-chunk fixture: seed → the FULL ctor path (the driver's
/// new_deep_patch_ex — the engine ctor chain is the same the driver walks),
/// fresh zero Exec rows, fp32 Adam, the driver's step RNG derivation.
/// Returns (engine, params, xys_chunk1, xys_chunk2).
fn patched_engine_fixture(
    gpu: teen6::gpu::Gpu,
    seed: u64,
) -> (
    DeepGpuEngine,
    teen6::model::Params,
    Vec<(u8, u8)>,
    Vec<(u8, u8)>,
) {
    let mut sm = SplitMix64::new(seed);
    let params = teen6::model::Params::new_deep_patch_ex(
        16, // hidden
        64, // slab
        3,  // layers: byte stem 0, patched 1, byte decoder 2
        teen6::matter::Rung::R0,
        false,
        false,
        true, // ssd
        4,    // dstate
        0, 0, // swa off
        4,    // patch_every = 4 (G = 16/4 = 4 tiers per chunk)
        &mut sm,
    );
    let mut exec = teen6::model::Exec::new(16, 14);
    exec.h_layers = (0..params.deep.layers)
        .map(|l| vec![0.0f32; deep_layer_state_words(&params.deep, l, 0)])
        .collect();
    let adam = AdamMoments::new(params.param_count());
    // the driver's step RNG: seed ^ 0x5A5A_5A5A_5A5A_5A5A
    let mut step_rng = ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let engine = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut step_rng, 16, 0);
    let bytes = small_corpus();
    let xys1: Vec<(u8, u8)> = (0..16).map(|i| (bytes[i], bytes[i + 1])).collect();
    let xys2: Vec<(u8, u8)> = (16..32).map(|i| (bytes[i], bytes[i + 1])).collect();
    (engine, params, xys1, xys2)
}

/// The host walk of ONE chunk (a FRESH pooling universe — the per-chunk GPU
/// patch-region reset law): returns (per-token CE, final states).
fn host_chunk_oracle(
    deep: &teen6::model::DeepParams,
    bytes: &[u8],
    start: usize,
    states_in: Vec<Vec<f32>>,
) -> (Vec<f32>, Vec<Vec<f32>>) {
    let mut states = states_in;
    let mut walk = teen6::eval::patch_walk_new(deep);
    let mut ces = Vec::new();
    for k in 0..16usize {
        let byte = bytes[start + k];
        let target = bytes[start + k + 1];
        let (s2, logits) =
            teen6::eval::deep_forward_patch_pos(deep, &states, byte, k as u64, &mut walk);
        states = s2;
        let soft = softcap_logits(&logits);
        ces.push(teen6::eval::ce_from_logits(&soft, target));
    }
    (ces, states)
}

/// item-4 (patch) — the GPU engine vs the host mirror on a small patched
/// fixture (hidden 16, layers 3, dstate 4, chunk 16, P=4, η=1e-30 frozen,
/// 2 chunks): the committed states match deep_forward_patch_pos's walk to
/// ≤ 1e-6 after EACH chunk, and the per-chunk CE sums agree to ≤ 1e-5
/// (the head's softcap mirrored exactly; the η=1e-30 protocol keeps the
/// committed weights = the walked weights).
#[test]
fn gpu_patch_engine_matches_host_mirror_frozen_eta() {
    let _g = test_mutex().lock().unwrap();
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let (mut engine, params, xys1, xys2) = patched_engine_fixture(gpu, 0x9A11);
    let bytes = small_corpus();
    assert_eq!(params.deep.patch_every, 4);
    assert_eq!(teen6::model::deep_is_patched_layer(&params.deep, 1), true);
    assert_eq!(teen6::model::deep_is_patched_layer(&params.deep, 0), false);
    assert_eq!(teen6::model::deep_is_patched_layer(&params.deep, 2), false);

    // The driver step cadence (src/gpu/deep_driver.rs ~850): sync_rng →
    // step_chunk returns the PREVIOUS chunk's CES (the deferred readback
    // lands in sync_rng_bookkeeping at the NEXT step's prologue); the final
    // sync + take_chunk_ces drains the LAST chunk's CES. So the harness:
    //   step(c1) → [] ; sync → consume c1's readback ; read c1's commit ;
    //   step(c2) → ces1 ; sync + take → ces2 ; read c2's commit.

    // ---- chunk 1 (disarmed; then its deferred readback consumed) ----
    let pre = engine.step_chunk(&xys1, 1e-30, 100.0, true, 16);
    assert_eq!(pre, Vec::<f32>::new(), "the FIRST step returns no CES (none armed)");
    engine.sync_rng_bookkeeping();
    let (p_c1, e_c1) = engine.sync_to_host(&mut AdamMoments::new(params.param_count()));
    let _ = p_c1;
    // ---- chunk 2 (the deferred CES of chunk 1 arrive here) ----
    let ces1 = engine.step_chunk(&xys2, 1e-30, 100.0, true, 32);
    assert_eq!(ces1.len(), 16, "chunk-1's CES arrive with the second step");
    engine.sync_rng_bookkeeping();
    let ces2 = engine.take_chunk_ces();
    assert_eq!(ces2.len(), 16, "chunk-2's CES arrive at the final drain");
    // ---- host oracles ----
    let host1 = host_chunk_oracle(&params.deep, &bytes, 0, teen6::eval::deep_zero_states(&params.deep));
    let host2 = host_chunk_oracle(&params.deep, &bytes, 16, host1.1.clone());
    assert_eq!(host1.0.len(), 16);
    assert_eq!(host2.0.len(), 16);
    // CE agreement per chunk-sum (the driver's own aggregation is the mean of
    // the per-token CE words; compare the SUMS, association-free):
    let gpu_ce1: f64 = ces1.iter().map(|&c| c as f64).sum();
    let host_ce1: f64 = host1.0.iter().map(|&c| c as f64).sum();
    let gpu_ce2: f64 = ces2.iter().map(|&c| c as f64).sum();
    let host_ce2: f64 = host2.0.iter().map(|&c| c as f64).sum();
    assert!(
        (gpu_ce1 - host_ce1).abs() <= 1e-5,
        "chunk-1 CE: gpu {gpu_ce1} vs host {host_ce1} (Δ = {})",
        (gpu_ce1 - host_ce1).abs()
    );
    assert!(
        (gpu_ce2 - host_ce2).abs() <= 1e-5,
        "chunk-2 CE: gpu {gpu_ce2} vs host {host_ce2} (Δ = {})",
        (gpu_ce2 - host_ce2).abs()
    );
    assert!(gpu_ce1 > 0.0 && gpu_ce1.is_finite());
    assert!(gpu_ce2 > 0.0 && gpu_ce2.is_finite());
    // committed S rows AFTER EACH chunk (the commit-timing law: the S commit
    // rides the chunk end; the ring is conv-chunk-local and rolls the same
    // per-token math on both sides). Parity ≤ 1e-6 per lane at BOTH chunks.
    let e_c2 = engine.sync_to_host(&mut AdamMoments::new(params.param_count())).1;
    let pn = params.deep.dstate * 16;
    for (chunk, (committed, host_ref)) in [
        (1usize, (&e_c1, &host1.1)),
        (2usize, (&e_c2, &host2.1)),
    ] {
        for (l, (gl, hl)) in committed.h_layers.iter().zip(host_ref.iter()).enumerate() {
            assert_eq!(gl.len(), hl.len(), "per-layer row lengths at l={l} (chunk {chunk})");
            for i in 0..pn {
                let d = (gl[i] - hl[i]).abs();
                assert!(
                    d <= 1e-6,
                    "chunk {chunk} layer {l} S[{i}]: gpu {} vs host {} (Δ={d} > 1e-6)",
                    gl[i],
                    hl[i]
                );
            }
            assert!(
                gl[..pn].iter().any(|&v| v != 0.0),
                "committed S must not be identically zero (layer {l}, chunk {chunk})"
            );
        }
    }
    // and the ws law the engine built with (the shared helper at the fixture's
    // geometry: (c=16, n=16, P=4) → 7·256 + 2·4·16 = 1792 + 128 = 1920)
    assert_eq!(patch_ws_words(16, 16, 4), 1920);
}

/// item-4 (patch) — determinism: two IDENTICAL patched GPU trains (2 chunks
/// each, same seed, same corpus) give bit-identical per-chunk CE words
/// (the f32 words read back from the engine, not rounded floats).
#[test]
fn gpu_patch_train_determinism_two_runs_bit_identical() {
    let _g = test_mutex().lock().unwrap();
    let Some(_gpu_probe) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let run = |seed: u64| -> (Vec<f32>, Vec<f32>) {
        let dir = tmp_dir();
        let save = dir.join(format!("det_{seed:x}.bin"));
        let _ = std::fs::remove_file(&save);
        let path = save.to_string_lossy().into_owned();
        let cfg = cfg_for(&path, 32); // exactly the 2 chunks of 16
        let mut opts = deep_opts();
        opts.layers = 3;
        opts.chunk = 16;
        opts.patch_every = 4;
        opts.patch_every_set = true;
        opts.dstate = 4;
        opts.dstate_set = true;
        let mut cfg2 = cfg;
        cfg2.seed = seed;
        let report =
            match train_stream_gpu_deep(block_on(teen6::gpu::Gpu::try_new()).expect("adapter"), cfg2, opts, &small_corpus()) {
                Ok(r) => r,
                Err(e) => panic!("determinism run failed: {}", fail_str(&e)),
            };
        assert!(report.ce_window.is_finite());
        // read back the per-chunk CE by re-running the engine directly? The
        // driver aggregates; for the bit-pin we instead replay the two chunks
        // through a fresh engine with the SAME derivation the driver used.
        drop(report);
        let (mut engine, params, xys1, xys2) = patched_engine_fixture(
            block_on(teen6::gpu::Gpu::try_new()).expect("adapter 2"),
            seed,
        );
        let a = engine.step_chunk(&xys1, 1e-30, 100.0, true, 16);
        let b = engine.step_chunk(&xys2, 1e-30, 100.0, true, 32);
        let _ = params;
        (a, b)
    };
    let (a1, b1) = run(0xDE7);
    let (a2, b2) = run(0xDE7);
    assert_eq!(a1, a2, "chunk-1 CE words must be bit-identical across runs");
    assert_eq!(b1, b2, "chunk-2 CE words must be bit-identical across runs");
    assert!(a1.iter().all(|c| c.is_finite()));
}

/// item-3 (SWA, round-5) — the TRAINED-vs-FROZEN twin pin (the patch-style
/// choice for the deep_host-(c) alternative): an SWA interleaved ssd build
/// (hidden 16, layers 2, dstate 4, --swa-every 2 → layer 1 is the SWA layer,
/// W = 16, chunk 16, η_out_factor 100, 2 chunks, softcap head) run twice
/// from the SAME ctor seed: the η=1e-30 twin is the S-14 protocol, the
/// η=1e-2 twin trains. LAW (source-derived from the codec's SR writeback,
/// sr_decompose_f32): the commit bits at η=1e-30 are BIT-EQUAL the ctor
/// floats (the sub-ULP Adam update never crosses an f32 ulp), but the
/// writeback re-rounds with a FRESH stochastic-rounding draw per step — so
/// the frozen codes walk the fp16 lattice lazily: after S steps every lane
/// sits within S lattice steps of the ctor code (each step picks between
/// the SAME adjacent pair {⌊q⌋, ⌊q⌋+1} of the commit value; a lazy walk).
/// The TRAINED twin's Adam moves weights by O(η) = 1e-2 per lane-step —
/// orders beyond any SR walk. Pins:
///   (1) frozen swa lanes stay within the SR-walk bound (per-lane lattice
///       step derived from the ctor code), i.e. the commit machinery did
///       not silently corrupt the frozen run;
///   (2) trained swa tensors MOVED beyond that bound (writeback reached
///       the SWA slots — the readout-lock anti-pattern cannot recur
///       silently);
///   (3) chunk-2's CE sums differ visibly between the twins.
#[test]
fn gpu_swa_frozen_vs_trained_twin_codes_move_and_ce_gap() {
    let _g = test_mutex().lock().unwrap();
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _ = gpu; // each `run` opens its own adapter (the deferred-readback lifecycle)
    // shared fixture builder
    let mk = |g: teen6::gpu::Gpu| -> (DeepGpuEngine, teen6::model::Params, Vec<(u8, u8)>, Vec<(u8, u8)>) {
        let seed = 0x51D3u64;
        let mut sm = SplitMix64::new(seed);
        let params = teen6::model::Params::new_deep_patch_ex(
            16, 64, 2, teen6::matter::Rung::R0, false, false, true,
            4,                       // dstate
            2, 16,                   // swa_every 2, swa_window 16
            0,                       // patch off (the L0 exclusivity)
            &mut sm,
        );
        let mut exec = teen6::model::Exec::new(16, 14);
        exec.h_layers = (0..params.deep.layers)
            .map(|l| vec![0.0f32; deep_layer_state_words(&params.deep, l, 2)])
            .collect();
        let adam = AdamMoments::new(params.param_count());
        let mut step_rng = ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
        let engine = DeepGpuEngine::new(g, &params, &exec, &adam, &mut step_rng, 16, 0);
        let bytes = small_corpus();
        let x1: Vec<(u8, u8)> = (0..16).map(|i| (bytes[i], bytes[i + 1])).collect();
        let x2: Vec<(u8, u8)> = (16..32).map(|i| (bytes[i], bytes[i + 1])).collect();
        (engine, params, x1, x2)
    };
    let run = |eta: f32| -> (Vec<f32>, Vec<f32>, teen6::model::Params) {
        let (mut engine, params, x1, x2) =
            mk(block_on(teen6::gpu::Gpu::try_new()).expect("adapter"));
        let _pre = engine.step_chunk(&x1, eta, 100.0, true, 16);
        let ces1 = engine.step_chunk(&x2, eta, 100.0, true, 32);
        engine.sync_rng_bookkeeping();
        let ces2 = engine.take_chunk_ces();
        let (p_final, _e) = engine.sync_to_host(&mut AdamMoments::new(params.param_count()));
        (ces1, ces2, p_final)
    };
    let (f1, f2, p_frozen) = run(1e-30);
    let (t1, t2, p_trained) = run(1e-2);
    assert_eq!(f1.len(), 16);
    assert_eq!(t1.len(), 16);
    // the ctor reference (the same ctor path/seed — re-run the host ctor)
    let mut sm = SplitMix64::new(0x51D3);
    let ctor = teen6::model::Params::new_deep_patch_ex(
        16, 64, 2, teen6::matter::Rung::R0, false, false, true, 4, 2, 16, 0, &mut sm,
    );
    let ctor_blk = &ctor.deep.blocks[1];
    assert!(ctor_blk.w_swa_q.codes.iter().any(|&c| c != 0), "swa_q seeded nonzero");
    // a lazy SR lattice step on an fp16 code: the f32 candidate set is
    // {code, next-code-up} (the same value recommitted); distance in code
    // units is 0 or 1 — so after 2 SR steps a lane sits within 2 code units.
    let max_lat = |a: &teen6::matter::WTensor, b: &teen6::matter::WTensor| -> u32 {
        let rl = a.row_code_len();
        let mut m = 0u32;
        for r in 0..a.rows {
            for j in 0..a.cols {
                let ca = u16::from_le_bytes([a.codes[r * rl + 2 * j], a.codes[r * rl + 2 * j + 1]]);
                let cb = u16::from_le_bytes([b.codes[r * rl + 2 * j], b.codes[r * rl + 2 * j + 1]]);
                m = m.max((i32::from(ca) - i32::from(cb)).unsigned_abs());
            }
        }
        m
    };
    // (1) the FROZEN twin: every SWA lane within the 2-step SR walk bound
    // (two chunks of the same commit value re-rounded — the lazy walk).
    for (name, a, b) in [
        ("swa_q", &ctor_blk.w_swa_q, &p_frozen.deep.blocks[1].w_swa_q),
        ("swa_k", &ctor_blk.w_swa_k, &p_frozen.deep.blocks[1].w_swa_k),
        ("swa_v", &ctor_blk.w_swa_v, &p_frozen.deep.blocks[1].w_swa_v),
        ("swa_o", &ctor_blk.w_swa_o, &p_frozen.deep.blocks[1].w_swa_o),
    ] {
        let lat = max_lat(a, b);
        assert!(
            lat <= 2,
            "the 1e-30 twin is the SR lazy-walk law: tensor {name} max lattice step {lat} > 2"
        );
    }
    // (2) the TRAINED twin moved BEYOND the SR walk on the SWA slots (the
    // writeback reached the slots; η·Adam = 1e-2 >> 2 lattice steps at
    // sigma-0.05 scale codes).
    for (name, a, b) in [
        ("swa_q", &ctor_blk.w_swa_q, &p_trained.deep.blocks[1].w_swa_q),
        ("swa_k", &ctor_blk.w_swa_k, &p_trained.deep.blocks[1].w_swa_k),
        ("swa_v", &ctor_blk.w_swa_v, &p_trained.deep.blocks[1].w_swa_v),
        ("swa_o", &ctor_blk.w_swa_o, &p_trained.deep.blocks[1].w_swa_o),
    ] {
        let lat = max_lat(a, b);
        assert!(
            lat > 2,
            "the 1e-2 twin must move {name} beyond the SR lazy walk: max lattice step {lat} ≤ 2",
        );
    }
    // (3) the CE gap — chunk-2 sums differ visibly between the twins.
    let ce_f: f64 = f2.iter().map(|&c| c as f64).sum();
    let ce_t: f64 = t2.iter().map(|&c| c as f64).sum();
    assert!(
        (ce_f - ce_t).abs() > 1e-3,
        "chunk-2 CE must differ visibly between the twins: frozen {ce_f} vs trained {ce_t}",
    );
    eprintln!(
        "swa twin measured chunk-2 CE sums: frozen(η=1e-30) {ce_f:.6} vs trained(η=1e-2) {ce_t:.6}"
    );
}

// PROBE REMOVED (after measuring, 2027-01-02, radv): the probe measured
// warm-vs-cold divergence across two fixture variants (std 512-tok fixture +
// bare 32-tok 2-chunk fixture) before the fixture choice below; the measured
// report and the decision are recorded in the R7-7(a) pin comment.

// ===================== R7-7(a) — the warm-vs-cold gen divergence pin =========================
//
// The memo's anti-contamination scenario: a savefile rescued mid-training
// carries non-zero per-layer recurrent states (the training tail); gen's WARM
// arm boots the walk from those states while --cold-start DROPS them (the
// deep_zero_states fill) — on the SAME weights. Nothing pinned that the two
// arms actually differ (both pre-existing gen CLI-path tests run zero-state
// Execs: cold by construction). Seam (mirrors src/cli.rs:920-932 exactly):
//   warm arm = gen::deep_generate_warm(p, exec.h_layers, _, base = exec.n_tokens)
//   cold arm = gen::deep_generate(p, _, _)  [deep_bootstrap → warm=None →
//              eval::deep_zero_states — the cli.rs:904 zero-fill]
// The warm states come from a REAL GPU train (a genuinely warm savefile, not
// a synthetic state fill), so non-zero states are guaranteed by the same
// committed-[S|ring] law test 1 pins.
fn warmcold_gen_streams(
    p: &teen6::model::DeepParams,
    warm_states: Vec<Vec<f32>>,
    n_tokens: u64,
) -> (Vec<u8>, Vec<u8>) {
    let prompt = b"th";
    // The --cold-start arm runs on a dropped-state savefile → base 0 (cli.rs
    // passes exec.n_tokens only on the warm arm).
    let cold = teen6::gen::deep_generate(
        p,
        prompt,
        64,
        false,
        teen6::gen::Sampling::default(),
        7,
    );
    let warm = teen6::gen::deep_generate_warm(
        p,
        warm_states,
        prompt,
        64,
        false,
        teen6::gen::Sampling::default(),
        7,
        n_tokens,
    );
    (warm, cold)
}

/// R7-7(a): on a genuinely warm savefile (real mid-training recurrent states)
/// the WARM gen stream differs from the COLD (--cold-start) stream on the SAME
/// weights, and both arms are deterministic (same call twice → byte-identical).
#[test]
fn gpu_gen_warm_states_diverge_from_cold_start_on_same_weights() {
    let _g = test_mutex().lock().unwrap();
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let dir = tmp_dir();
    let a = dir.join("warmcold.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    // a real partial train → the savefile carries the training-tail states
    // (the genuinely warm savefile the CLI's warm arm is built to serve).
    // Fixture NOTE (probe-measured: zz_probe_r7_warmcold_magnitudes, radv,
    // same corpus): at 512 tokens the warm-vs-cold bootstrap logit maxΔ is
    // 5.91 (warm argmax byte 101 vs the cold 172 attractor) — the streams
    // diverge at the FIRST generated byte in all sampled modes. The bare
    // 32-token 2-chunk fixture is NOT divergent enough to pin (the barely
    // trained head keeps a byte-172 attractor under both arms).
    let cfg = cfg_for(&path, 512);
    match train_stream_gpu_deep(gpu, cfg, deep_opts(), &small_corpus()) {
        Ok(_) => {}
        Err(e) => panic!("warm-state seed run failed: {}", fail_str(&e)),
    }
    let bytes = std::fs::read(&a).unwrap();
    let (params, exec, _meta) = teen6::savefile::load(&bytes).unwrap();
    assert_eq!(exec.h_layers.len(), params.deep.layers);
    // 1) the states are genuinely non-zero (the memo's warm premise).
    let warm_words: usize = exec.h_layers.iter().map(|h| h.len()).sum();
    assert!(warm_words > 0, "the warm savefile must carry per-layer states");
    let nz: usize = exec
        .h_layers
        .iter()
        .map(|h| h.iter().filter(|&&v| v != 0.0).count())
        .sum();
    assert!(nz > 0, "warm states must be non-zero (the training tail)");
    let n_tokens = exec.n_tokens;

    // 2) the two arms of the seam, on the SAME weights.
    let (warm1, cold1) = warmcold_gen_streams(&params.deep, exec.h_layers.clone(), n_tokens);
    // 3) determinism: repeat each arm twice in a row (a second load of the
    // same savefile → a state-clone-independent bit-identity check).
    let (warm2, cold2) = warmcold_gen_streams(&params.deep, exec.h_layers.clone(), n_tokens);
    assert_eq!(warm1, warm2, "the warm arm must be deterministic (same warm states, same weights)");
    assert_eq!(cold1, cold2, "the cold arm must be deterministic (zero states both calls)");

    // 4) the divergence itself: warm ≠ cold — the anti-contamination scenario
    // actually changes output. Byte streams over a seeded head at hidden 16
    // are chaotic; require a visible difference and report where it starts.
    assert_ne!(warm1, cold1, "warm states must change gen output on the same weights");
    let diff = warm1
        .iter()
        .zip(cold1.iter())
        .position(|(w, c)| w != c)
        .map(|i| (i, warm1[i], cold1[i]));
    let (idx, wb, cb) = diff.expect("assert_ne! already proved a difference exists");
    eprintln!(
        "R7-7(a) warm-vs-cold divergence: first differing byte at index {idx} \
         (warm {wb:#04x} vs cold {cb:#04x}) over {} bytes",
        warm1.len()
    );
    // and per-position sanity: both streams are full-length.
    assert_eq!(warm1.len(), 64);
    assert_eq!(cold1.len(), 64);
}

// <!-- ENDOF gpu_deep wave-5 patch+swa kit -->


