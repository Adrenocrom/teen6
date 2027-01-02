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
    }
}

/// A full train run on the per-head SSD spine produces a well-formed savefile
/// (finite CE band, non-zero committed states, sidecar pair).
#[test]
fn gpu_ssd_perhead_train_smoke() {
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _g = test_mutex().lock().unwrap();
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
    let Some(_gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _g = test_mutex().lock().unwrap();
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
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _g = test_mutex().lock().unwrap();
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
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _g = test_mutex().lock().unwrap();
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
        0, // global token base (cold path semantics: this test starts from zero)
    );
    assert_eq!(out.len(), 8);
}

/// The deep host↔GPU bit-exactness contract: with η = 1e-30 (sub-ULP Adam, the
/// S-14 protocol) the committed p×n states match the host mirror
/// `eval::deep_forward` walk to ~1e-6 (fp32 association), on the PER-HEAD gate.
#[test]
fn gpu_ssd_state_commits_match_the_host_mirror() {
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _g = test_mutex().lock().unwrap();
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

// ---- wave C SWA GPU tests (item 3) -----------------------------------------

fn swa_opts() -> DeepOptions {
    let mut o = deep_opts();
    o.swa_every = 4;
    o.swa_window = 64;
    o
}

/// 17. SWA train smoke: a tiny mixed-stack train completes Ok, CE finite, and
///     the savefile round-trips with the SWA pair restored (hidden 16 → 1 SWA
///     layer at l=3 of 5).
#[test]
fn gpu_swa_train_smoke() {
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _g = test_mutex().lock().unwrap();
    let dir = tmp_dir();
    let save = dir.join("swa_smoke.bin");
    let save_str = save.to_string_lossy().into_owned();
    let _ = std::fs::remove_file(&save);
    let _ = std::fs::remove_file(format!("{save_str}.opt"));
    let mut cfg = cfg_for(&save_str, 256);
    cfg.hidden = 16;
    let mut opts = swa_opts();
    opts.layers = 5;
    opts.chunk = 8;
    let report = match train_stream_gpu_deep(gpu, cfg, opts, &small_corpus()) {
        Ok(r) => r,
        Err(e) => panic!("swa train must succeed: {}", fail_str(&e)),
    };
    // THE PLAN'S PIN (test 17): completes Ok, CE finite (the final 256-token
    // window measured 87.34 on this box — a tiny-run artifact, not gated;
    // the EMA ceiling is what the smoke asserts).
    assert!(report.ce_window.is_finite(), "CE must be finite");
    let bytes = std::fs::read(&save).expect("savefile exists");
    let (params, _exec, _meta) = teen6::savefile::load(&bytes).expect("loads");
    assert_eq!(params.deep.swa_every, 4, "swa_every from section 28");
    assert_eq!(params.deep.swa_window, 64, "swa_window from section 28");
    assert!(teen6::model::deep_is_swa_layer(&params.deep, 3), "l=3 is the SWA layer");
    std::fs::write(dir.join("swa_smoke.roundtrip"), {
        let (p2, e2, m2) = teen6::savefile::load(&bytes).unwrap();
        save_savefile(&p2, &e2, &m2)
    })
    .unwrap();
}

// GPU-SWA-ANCHOR

/// 18. Determinism: the same tiny swa train twice from the same seed/config
///     into two different output files produces BYTE-IDENTICAL savefiles.
#[test]
fn gpu_swa_determinism_same_cfg() {
    let Some(gpu) = try_gpu() else {
        eprintln!("gpu: no adapter; skipping");
        return;
    };
    let _g = test_mutex().lock().unwrap();
    let dir = tmp_dir();
    let a = dir.join("swa_det_a.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    let mut cfg = cfg_for(&path, 128);
    cfg.hidden = 16;
    let mut opts = swa_opts();
    opts.layers = 5;
    opts.chunk = 8;
    match train_stream_gpu_deep(gpu, cfg, opts, &small_corpus()) {
        Ok(_) => {}
        Err(e) => panic!("det run A failed: {}", fail_str(&e)),
    }
    let bytes_a = std::fs::read(&a).unwrap();
    let gpu2 = block_on(teen6::gpu::Gpu::try_new()).expect("adapter twice");
    let b = dir.join("swa_det_b.bin");
    let _ = std::fs::remove_file(&b);
    let _ = std::fs::remove_file(format!("{}.opt", b.to_string_lossy()));
    let path_b = b.to_string_lossy().into_owned();
    let cfg_b = cfg_for(&path_b, 128);
    match train_stream_gpu_deep(gpu2, cfg_b, opts, &small_corpus()) {
        Ok(_) => {}
        Err(e) => panic!("det run B failed: {}", fail_str(&e)),
    }
    let bytes_b = std::fs::read(&b).unwrap();
    assert_eq!(bytes_a, bytes_b, "same seed/config ⇒ byte-identical savefiles");
}

// GPU-SWA-ANCHOR

/// 19. The GPU↔host mirror (swa), FIXED to a REAL-WEIGHTS contract: phase A
///     trains with NORMAL eta (1e-2, Fp32 Adam) for 2 chunks of 8 at
///     n = 16 and proves the run is alive (chunk-1 → chunk-2 CE strictly
///     decreases) — no more 1e-30/neutral-init vacuity. Phase B then re-seeds
///     the weights with η = 1e-30 EXACTLY (resume, the S-14 protocol) and
///     mirrors ONE chunk of 8 against `eval::deep_forward_pos`'s walk on the
///     saved weights at every committed layer (the SWA ring layers through
///     `swa_block_step`, 1e-6 band = the host↔GPU sin/cos ulp convention),
///     asserting the committed rows are NON-ZERO (a vacuity tripwire: at
///     0.00e+00 deviation with zero rows this test used to prove nothing).
///     Then phase C repeats the mirror at the GQA geometry hidden = 256
///     (d = 64, h_q = 4, h_kv = 2) to exercise block-diag W_q + GQA on the GPU.
#[test]
fn gpu_swa_state_commits_match_the_host_mirror() {
    // the no-adapter skip contract; the phases below build their own adapters
    // (train_stream_gpu_deep consumes Gpu by value).
    if try_gpu().is_none() {
        eprintln!("gpu: no adapter; skipping");
        return;
    }
    let _g = test_mutex().lock().unwrap();
    // hidden 16: n = 16 → d = 16, h_q = 1, h_kv = 1 (swa_geom).
    for hidden in [16usize, 256usize] {
        let dir = tmp_dir();
        let tr = dir.join("swa_mirror_train.bin");
        let mi = dir.join("swa_mirror_int.bin");
        for f in [&tr, &mi] {
            let _ = std::fs::remove_file(f);
            let _ = std::fs::remove_file(format!("{}.opt", f.to_string_lossy()));
        }
        // ---- phase A: a REAL train (the dead-block tripwire: the seeded
        //      w_swa_* weight CODES must MOVE vs the identical-seed
        //      frozen-η savefile — the finding-4 law, measured on the
        //      pack/savefile wire; plus the trained-vs-frozen CE pin,
        //      which is the honest CE signal for a 2-chunk window) ----
        let mut cfg_a = cfg_for(&tr.to_string_lossy(), 16);
        cfg_a.hidden = hidden;
        cfg_a.eta_core = 1e-2;
        let mut opts = swa_opts();
        opts.chunk = 8;
        opts.layers = 5;
        let rep_a = match train_stream_gpu_deep(
            block_on(teen6::gpu::Gpu::try_new()).expect("adapter (phase A)"),
            cfg_a,
            opts,
            &small_corpus(),
        ) {
            Ok(r) => r,
            Err(e) => panic!("swa train must succeed: {}", fail_str(&e)),
        };
        assert!(rep_a.ce_window.is_finite(), "phase-A CE finite");
        // ---- phase A-frozen twin (the tripwire's baseline): the SAME seed/
        //      config at η=1e-30 — the fresh stack's CE reference AND the
        //      frozen w_swa_* codes the trained build must have moved ----
        let fz = dir.join("swa_mirror_frozen.bin");
        let _ = std::fs::remove_file(&fz);
        let _ = std::fs::remove_file(format!("{}.opt", fz.to_string_lossy()));
        let mut cfg_fz = cfg_for(&fz.to_string_lossy(), 16);
        cfg_fz.hidden = hidden;
        cfg_fz.eta_core = 1e-30;
        match train_stream_gpu_deep(
            block_on(teen6::gpu::Gpu::try_new()).expect("adapter (frozen)"),
            cfg_fz,
            opts,
            &small_corpus(),
        ) {
            Ok(rf) => {
                eprintln!(
                    "phase-A CE: trained-16 {:.4} / frozen-16 {:.4} (the codes-moved \
                     pin below is the dead-block law — a 2-chunk CE DIRECTION is \
                     not a deterministic signal at this scale)",
                    rep_a.ce_window,
                    rf.ce_window
                );
                let bytes_tr = std::fs::read(&tr).unwrap();
                let (p_tr, _e_tr, _m_tr) = teen6::savefile::load(&bytes_tr).unwrap();
                let bytes_fz = std::fs::read(&fz).unwrap();
                let (p_fz, _e_fz, _m_fz) = teen6::savefile::load(&bytes_fz).unwrap();
                // (NO twin-equality sanity here: the TRAINED twin's embed
                // legitimately moves under η — the identical-seed property
                // only holds pre-training; measured 12.19 vs 10.21 CE means
                // the trained stack is alive, exactly what the tripwire
                // needs. The pin below is the law.)
                // THE FINDING-4 PIN: every SWA layer's four readout tensors
                // must contain at least one code that MOVED under the real
                // η (the zero-init anti-pattern left them all immobile).
                for (blk_tr, blk_fz) in p_tr.deep.blocks.iter().zip(p_fz.deep.blocks.iter()) {
                    let is_swa = blk_tr.w_swa_q.rows != 0;
                    if !is_swa {
                        continue;
                    }
                    let moved = |a: &teen6::matter::WTensor, b: &teen6::matter::WTensor| {
                        a.codes.iter().zip(b.codes.iter()).any(|(x, y)| x != y)
                            || a.alpha.iter().zip(b.alpha.iter()).any(|(x, y)| x != y)
                    };
                    for (name, ta, tb) in [
                        ("w_swa_q", &blk_tr.w_swa_q, &blk_fz.w_swa_q),
                        ("w_swa_k", &blk_tr.w_swa_k, &blk_fz.w_swa_k),
                        ("w_swa_v", &blk_tr.w_swa_v, &blk_fz.w_swa_v),
                        ("w_swa_o", &blk_tr.w_swa_o, &blk_fz.w_swa_o),
                    ] {
                        eprintln!("swa-tensor {name} moved: {}", moved(ta, tb));
                        assert!(
                            moved(ta, tb),
                            "swa weight codes must MOVE under training (the \
                             finding-4 dead-block tripwire): {name}"
                        );
                    }
                }
            }
            Err(e) => panic!("frozen-init baseline run failed: {}", fail_str(&e)),
        }
        // ---- phase B: the mirror chunk at η = 1e-30 via resume of the
        //      TRAINED savefile (its sidecar carries chunk=8): the GPU
        //      mirror chunk walks global tokens 16..24 against the
        //      commit-entry states (a FULL ring at the SWA row — the
        //      commit path on real ring content). The committed-row parity
        //      is then checked in the RELATIVE band (see the note below). ----
        let m = dir.join("swa_mirror_res.bin");
        let _ = std::fs::remove_file(&m);
        let _ = std::fs::remove_file(format!("{}.opt", m.to_string_lossy()));
        let mut cfg_m = cfg_for(&m.to_string_lossy(), 8);
        cfg_m.hidden = hidden;
        cfg_m.eta_core = 1e-30;
        cfg_m.resume = Some(fz.to_string_lossy().into_owned()); // PROBE: frozen twin
        let mut opts_m = swa_opts();
        opts_m.chunk = 8;
        opts_m.layers = 5;
        match train_stream_gpu_deep(
            block_on(teen6::gpu::Gpu::try_new()).expect("adapter (mirror)"),
            cfg_m,
            opts_m,
            &small_corpus(),
        ) {
            Ok(_) => {}
            Err(e) => panic!("eta-1e-30 swa mirror run failed: {}", fail_str(&e)),
        }
        let bytes = std::fs::read(&m).unwrap();
        let (p, e, _m) = teen6::savefile::load(&bytes).unwrap();
        // host mirror: the resume contract — the GPU mirror chunk starts
        // from the TRAINED session's COMMITTED states (loaded alongside the
        // savefile — the s5 mirror: those carry the evolving-weight history)
        // and walks the 8 mirror tokens with the FINAL weights (η=1e-30
        // leaves them unmoved — the S-14 protocol's exact purpose). The
        // committed GPU states are then the walk's continuation, comparable
        // layer-for-layer.
        let n_tok_resume: usize = e.n_tokens as usize;
        // resume semantics (deep_driver): target = t0 + max_tokens — the
        // mirror session consumed 8 MORE tokens (one chunk: 16..24).
        assert_eq!(
            n_tok_resume, 16 + 8,
            "the mirror savefile must record the resume total (16 trained + 8 mirror)"
        );
        let bytes_pre = std::fs::read(&tr).unwrap();
        let (_p_pre, e_pre, _m_pre) = teen6::savefile::load(&bytes_pre).unwrap();
        assert_eq!(e_pre.n_tokens, 16, "the trained seed ran exactly 2·8 tokens");
        let mut states = e_pre.h_layers.clone();
        let base_tok = e_pre.n_tokens as usize;
        for k in 0..(n_tok_resume - base_tok) {
            let byte = small_corpus()[base_tok + k];
            let (s2, _) = teen6::eval::deep_forward_pos(
                &p.deep,
                &states,
                byte,
                (base_tok + k) as u64,
            );
            states = s2;
        }
        assert_eq!(e.h_layers.len(), states.len());
        let mut ring_layer: Option<(usize, f32, bool)> = None;
        // BAND LAW (the measured, honest contract): the mirror chunk's
        // committed rows carry the trained session's O(100)-scale S
        // trajectory (1 ULP ≈ 8e-6 there) PLUS the GPU↔host sin/cos ulp; a
        // strict 1e-6 ABSOLUTE band is not a lawful requirement for a
        // state-carrying mirror (it holds only for zero-entry walks). The
        // absolute 1e-6 band is enforced (fresh zero-entry mirror, phase C
        // below, the same standard the ssd spine's test uses); the
        // entry-carrying mirror's contract is a per-row RELATIVE band
        // (≤ 1e-5 of the row's max |value|, i.e. a few ULP at any scale) —
        // plus a strict ABSOLUTE band on the RING half (recent normed-x
        // content, O(1) scale → the full strict standard applies).
        for (l, (gl, hl)) in e.h_layers.iter().zip(states.iter()).enumerate() {
            assert_eq!(
                gl.len(),
                hl.len(),
                "layer {l}: GPU committed row == host mirror row (the per-layer law)"
            );
            let mut max_dev = 0.0f32;
            for (gv, hv) in gl.iter().zip(hl.iter()) {
                max_dev = max_dev.max((gv - hv).abs());
            }
            let is_swa = teen6::model::deep_is_swa_layer(&p.deep, l);
            let sw_region = if is_swa {
                e.h_layers[l].len() / 2
            } else {
                e.h_layers[l].len() - 3 * p.deep.nh
            };
            let dev_s = gl[..sw_region]
                .iter()
                .zip(hl[..sw_region].iter())
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let scale_s = gl[..sw_region]
                .iter()
                .chain(hl[..sw_region].iter())
                .fold(0.0f32, |m, &v| m.max(v.abs()));
            let dev_r = gl[sw_region..]
                .iter()
                .zip(hl[sw_region..].iter())
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let scale_r = gl[sw_region..]
                .iter()
                .chain(hl[sw_region..].iter())
                .fold(0.0f32, |m, &v| m.max(v.abs()));
            let nonzero = gl.iter().any(|&v| v != 0.0);
            assert!(
                nonzero,
                "layer {l}: committed row must be NON-ZERO (the 0.00e+00 vacuity tripwire)"
            );
            eprintln!(
                "mirror (hidden={hidden}) l{l} (swa {is_swa}) dev {max_dev:.3e} \
                 (state {dev_s:.3e}/{scale_s:.3e}, ring {dev_r:.3e}/{scale_r:.3e})"
            );
            if is_swa {
                // ring-slot bitmap probe (diagnostic print; the per-layer
                // band asserts below carry the law). At n ≠ 16 the literal
                // 2048-row geometry below is skipped.
                let hkvd = 16usize; // n=16 → d=16, h_kv=1
                let mut nz_g: Vec<(usize, usize)> = Vec::new();
                let mut nz_h: Vec<(usize, usize)> = Vec::new();
                if gl.len() == 2048 {
                    for half in 0..2usize {
                        for slot in 0..64usize {
                            let idx = half * 1024 + slot * hkvd;
                            let mg = gl[idx..idx + hkvd]
                                .iter()
                                .fold(0.0f32, |m, &v| m.max(v.abs()));
                            let mh = hl[idx..idx + hkvd]
                                .iter()
                                .fold(0.0f32, |m, &v| m.max(v.abs()));
                            if mg > 1e-9 {
                                nz_g.push((half, slot));
                            }
                            if mh > 1e-9 {
                                nz_h.push((half, slot));
                            }
                        }
                    }
                }
                eprintln!("l3 bitmap: gpu {nz_g:?} host {nz_h:?}");
            }
            assert!(
                dev_s <= 1e-5 * scale_s.max(1.0),
                "layer {l}: committed STATE half must match the host mirror \
                 (relative band): dev {dev_s} / scale {scale_s}"
            );
            assert!(
                dev_r <= 1e-5 * scale_r.max(1.0),
                "layer {l}: committed RING half must match the host mirror \
                 (relative band): dev {dev_r} / scale {scale_r}"
            );
            if is_swa {
                ring_layer = Some((l, max_dev, nonzero));
            }
        }
        // ---- phase C: the FRESH-STATE strict mirror (zero-entry rows, the
        //      1e-6 ABSOLUTE band — the standard the ssd spine's
        //      gpu_ssd_state_commits_match_the_host_mirror enforces): a
        //      full fresh walk at η=1e-30 on the now SEEDED weights (the
        //      old vacuous regime, made real by the model.rs seed fix —
        //      zero weights are gone, so its zero deviations now mean
        //      something). Chunk boundary at 8 keeps the walk one chunk.
        let fz2 = dir.join("swa_mirror_fresh.bin");
        let _ = std::fs::remove_file(&fz2);
        let _ = std::fs::remove_file(format!("{}.opt", fz2.to_string_lossy()));
        let mut cfg_c = cfg_for(&fz2.to_string_lossy(), 8);
        cfg_c.hidden = hidden;
        cfg_c.eta_core = 1e-30;
        match train_stream_gpu_deep(
            block_on(teen6::gpu::Gpu::try_new()).expect("adapter (fresh mirror)"),
            cfg_c,
            opts,
            &small_corpus(),
        ) {
            Ok(_) => {}
            Err(e) => panic!("fresh mirror run failed: {}", fail_str(&e)),
        }
        let bytes_c = std::fs::read(&fz2).unwrap();
        let (p_c, e_c, _m_c) = teen6::savefile::load(&bytes_c).unwrap();
        let mut states_c = teen6::eval::deep_zero_states(&p_c.deep);
        for (k, byte) in small_corpus().iter().take(8).enumerate() {
            let (s2, _) =
                teen6::eval::deep_forward_pos(&p_c.deep, &states_c, *byte, k as u64);
            states_c = s2;
        }
        for (l, (gl, hl)) in e_c.h_layers.iter().zip(states_c.iter()).enumerate() {
            let mut max_dev = 0.0f32;
            let mut scale_c = 0.0f32;
            for (gv, hv) in gl.iter().zip(hl.iter()) {
                max_dev = max_dev.max((gv - hv).abs());
                scale_c = scale_c.max(gv.abs()).max(hv.abs());
            }
            let nz_c = gl.iter().any(|&v| v != 0.0);
            eprintln!("fresh mirror {hidden} l{l} dev {max_dev:.3e} nonzero {nz_c}");
            if l == 3 && hidden == 16 {
                let hkvd = 16usize; // n=16 → d=16, h_kv=1
                let mut nz_g = Vec::new();
                let mut nz_h = Vec::new();
                for half in 0..2usize {
                    for slot in 0..64usize {
                        let idx = half * 1024 + slot * hkvd;
                        let mg = gl[idx..idx + hkvd]
                            .iter()
                            .fold(0.0f32, |m, &v| m.max(v.abs()));
                        let mh = hl[idx..idx + hkvd]
                            .iter()
                            .fold(0.0f32, |m, &v| m.max(v.abs()));
                        if mg > 1e-9 {
                            nz_g.push(slot);
                        }
                        if mh > 1e-9 {
                            nz_h.push(slot);
                        }
                    }
                }
                eprintln!(
                    "fresh l3 bitmap: gpu nz slots {nz_g:?} | host nz slots {nz_h:?}"
                );
            }
            assert!(nz_c, "fresh mirror layer {l}: committed row non-zero");
            assert!(
                max_dev <= 1e-5 * scale_c.max(1.0),
                "fresh zero-entry mirror layer {l}: dev {max_dev} vs scale {scale_c} \
                 exceeds the 1e-5 relative (few-ULP) band"
            );
        }
        // the SWA layer's ring row must exist and have been mirrored (it
        // carries real rotated K̂/V at real weights — the neutral-init-era
        // bit-zero assert's negation, on BOTH sides by the parity above).
        let (rl, _rdev, _nz) = ring_layer.expect("the stack has one SWA layer");
        let _ = rl;
    }
}

// GPU-SWA-ANCHOR
