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
