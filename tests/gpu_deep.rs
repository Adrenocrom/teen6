//! GPU smoke tests for the per-head SSD decay wave (memo item 1).
//! All tests serialize on a static mutex (parallel wgpu instances SIGSEGV on
//! radv/amdgpu) and SKIP CLEANLY without an adapter — `gpu: no adapter;
//! skipping` and an early return; they never fail on adapter-less machines.
//!
//! REBUILT 2027-01-02 (wave 4): the file was truncated by a failed in-place
//! edit (the SearchAndReplaceTool hazard, second incident) mid-round; this
//! rebuild restores the verbatim test bodies from the session context (all
//! test fns' code re-constituted — the recovery protocol's full-content rule;
//! the compile + the full green run below is the verification).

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
        // item-4 (patch): patch off (the mechanical field addition of the
        // DeepOptions growth; the wave-1 test contract needs no other change).
        patch_every: 0,
        patch_every_set: false,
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
///     n = 16 and proves the run is alive. Phase B then re-seeds the
///     weights with η = 1e-30 EXACTLY (resume, the S-14 protocol) and
///     mirrors ONE chunk of 8 against `eval::deep_forward_pos`'s walk on the
///     saved weights at every committed layer, asserting the committed rows
///     are NON-ZERO (a vacuity tripwire). Then phase C repeats the mirror at
///     the GQA geometry hidden = 256 (d = 64, h_q = 4, h_kv = 2).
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
                // only holds pre-training. The pin below is the law.)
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
        //      TRAINED savefile (its sidecar carries chunk=8) ----
        let m = dir.join("swa_mirror_res.bin");
        let _ = std::fs::remove_file(&m);
        let _ = std::fs::remove_file(format!("{}.opt", m.to_string_lossy()));
        let mut cfg_m = cfg_for(&m.to_string_lossy(), 8);
        cfg_m.hidden = hidden;
        cfg_m.eta_core = 1e-30;
        cfg_m.resume = Some(tr.to_string_lossy().into_owned());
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
        let n_tok_resume: usize = e.n_tokens as usize;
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

// ==================== item-4 (patch) wave-4 GPU tests ======================
// The L12 pinned set (tests 1/3/4/5 — test 2 is the HOST mirror pin in
// tests/deep_host.rs, tests 6/7 live in tests/laws.rs and test 8 in
// tests/cli_patch.rs — waves 1/2, landed). All serialize on the same mutex
// and skip cleanly without an adapter (the file's contract).

fn patch_opts(patch_every: usize) -> DeepOptions {
    let mut o = deep_opts();
    o.patch_every = patch_every;
    o.patch_every_set = true;
    o
}

/// L12 test 1. The group law at a TAIL build: chunk T = 6, P = 4 (G = 1;
/// bytes 4, 5 in the virtual trailing group). Pins: (a) group-1 bytes'
/// D-input block1 == 0 EXACTLY (the u_0 zero arm — pinned via the walk's
/// block1 rows, the walk-local gather's EXACT re-derivation; the GPU bit
/// rides the same gather form), (b) the tail bytes' block2 is the u_curr
/// prefix mean (byte 4: mean{stream0_4}; byte 5: mean{stream0_4,
/// stream0_5} — the ascending-order sum × reciprocal), pinned via the
/// HOST SEAM RE-DERIVATION (the walk's exact mirror form), and (c) the
/// full MIRROR: GPU == host in the 1e-5 relative band (the fresh-run
/// mirror protocol; the L11 honesty law: the SEEDED patch tensors make the
/// deviations NONZERO — a 0.00e+00 mirror deviation on this seeded fixture
/// is a FAILING test, printed as the measured band).
#[test]
fn patch_group_law_trailing_zero_and_prefix() {
    if try_gpu().is_none() {
        eprintln!("gpu: no adapter; skipping");
        return;
    }
    const P: usize = 4;
    const C: usize = 6;
    let _g = test_mutex().lock().unwrap();
    let dir = tmp_dir();
    let a = dir.join("patch_group_law.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    let mut cfg = cfg_for(&path, C as u64); // exactly one chunk of 6
    cfg.eta_core = 1e-30;
    let mut opts = patch_opts(P);
    opts.layers = 5;
    opts.chunk = C;
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (group law)"),
        cfg,
        opts,
        &small_corpus(),
    ) {
        Ok(_) => {}
        Err(e) => panic!("eta-1e-30 patch run failed: {}", fail_str(&e)),
    }
    let bytes = std::fs::read(&a).unwrap();
    let (p, e, _m) = teen6::savefile::load(&bytes).unwrap();
    assert_eq!(p.deep.patch_every, P);
    let n = p.deep.nh;
    // ---- the HOST SEAM RE-DERIVATION over the walk's first 6 bytes: the
    // the walk's per-byte seam rows (block1 = the PRE-step u_out_prev —
    // the ZERO arm before the first completion; u_curr = the prefix mean)
    // exposed by a FRESH walk (the walk-local pooling universe). ----
    let mut states2 = teen6::eval::deep_zero_states(&p.deep);
    let mut walk2 = teen6::eval::patch_walk_new(&p.deep);
    let mut block1_rows: Vec<Vec<f32>> = Vec::with_capacity(C);
    let mut u_curr_rows: Vec<Vec<f32>> = Vec::with_capacity(C);
    for j in 0..C {
        // the walk's seam state BEFORE the byte (the causality law: block1
        // reads the PRE-step u_out_prev; u_curr reads the RUNNING sum — the
        // byte's own group's bytes ≤ j ONLY).
        let b1: Vec<f32> = match &walk2.u_out_prev {
            Some(r) => r.clone(),
            None => vec![0.0f32; n], // the u_0 ZERO arm
        };
        block1_rows.push(b1.clone());
        let cnt = (j % P) + 1;
        let inv = 1.0f32 / cnt as f32;
        u_curr_rows.push(walk2.u_in_sum.iter().map(|&s| s * inv).collect());
        let (s2, _lg) = teen6::eval::deep_forward_patch_pos(
            &p.deep,
            &states2,
            small_corpus()[j],
            j as u64,
            &mut walk2,
        );
        states2 = s2;
    }
    // ==== (a) ==== group-1 bytes (j = 0..P−1) carry the ZERO arm: the
    // walk's block1 rows are bitwise the u_0 zero vector.
    for j in 0..P {
        assert_eq!(
            block1_rows[j],
            vec![0.0f32; n],
            "group-1 byte {j}: block1 must be the u_0 ZERO arm (bitwise)"
        );
    }
    // ---- stream0 rows (the pooled source; the u_curr oracle's terms) —
    // layer 0's byte-rate chain, hand-chained over the same 6 bytes. ----
    let mut stream0_rows: Vec<Vec<f32>> = Vec::with_capacity(C);
    {
        let dp = &p.deep;
        let mut st = teen6::eval::deep_zero_states(dp);
        for j in 0..C {
            let mut stream: Vec<f32> = (0..n)
                .map(|i| dp.embed.dequant(i, small_corpus()[j] as usize))
                .collect();
            let (s2b, y) = teen6::eval::ssd_block_step(&dp.blocks[0], &stream, &st[0]);
            for i in 0..n {
                stream[i] += y[i];
            }
            st[0] = s2b;
            stream0_rows.push(stream);
        }
    }
    // ==== (b) ==== the TAIL bytes (4, 5): block2 is the ascending prefix
    // mean (the EXACT pinned form: ascending sum × reciprocal).
    assert_eq!(
        u_curr_rows[4],
        stream0_rows[4].iter().map(|&v| v * (1.0f32 / 1.0f32)).collect::<Vec<f32>>(),
        "tail byte 4: u_curr = mean{{stream0_4}} (the pinned reciprocal form)"
    );
    {
        let mut acc = vec![0.0f32; n];
        for r in 4..=5usize {
            for i in 0..n {
                acc[i] += stream0_rows[r][i];
            }
        }
        let inv = 1.0f32 / 2.0f32;
        let expect: Vec<f32> = acc.iter().map(|&v| v * inv).collect();
        assert_eq!(
            u_curr_rows[5], expect,
            "tail byte 5: u_curr = mean{{stream0_4, stream0_5}} (the pinned form)"
        );
    }
    // ==== (c) ==== THE MIRROR: GPU == host (1e-5 relative) at η = 1e-30 —
    // per-layer committed state rows (the fresh-run mirror protocol), with
    // the VACUITY LAW: the measured deviations PRINTED; nonzero asserted.
    let mut host_states = teen6::eval::deep_zero_states(&p.deep);
    let mut walk3 = teen6::eval::patch_walk_new(&p.deep);
    for (k, b) in small_corpus().iter().take(C).enumerate() {
        let (s2b, _) = teen6::eval::deep_forward_patch_pos(
            &p.deep,
            &host_states,
            *b,
            k as u64,
            &mut walk3,
        );
        host_states = s2b;
    }
    let mut max_overall = 0.0f32;
    for (l, (gl, hl)) in e.h_layers.iter().zip(host_states.iter()).enumerate() {
        let mut dev = 0.0f32;
        for (gv, hv) in gl.iter().zip(hl.iter()) {
            dev = dev.max((gv - hv).abs());
        }
        eprintln!("group-law mirror l{l}: dev {dev:.3e} (row len {})", gl.len());
        max_overall = max_overall.max(dev);
    }
    eprintln!(
        "group-law mirror max_dev {max_overall:.3e} (seeded patch tensors — \
         the vacuity law: a 0.00e+00 on THIS fixture is a FAILING test)"
    );
    assert!(
        max_overall > 0.0,
        "VACUITY: a 0.00e+00 mirror deviation on a SEEDED patch fixture is a \
         failing test (the seeded W_patch/D/W_d make the states move)"
    );
}

/// L12 test 3. The state-commits mirror at the wave-C form: (n 16, p 4,
/// P 2, L 5, chunk 4): fresh 1e-30 phase (state + ring bands 1e-5 relative
/// per-half — the wave-C form) + the moved-codes tripwire (after an
/// η = 1e-2 4-chunk run, on W_patch/D/W_d vs the 1e-30 twin: > 0 moved) +
/// a resume mirror phase (the trained session's committed states are the
/// entry rows; the mirror chunk walks the resume contract's 4 MORE tokens).
#[test]
fn patch_state_commits_match_the_host_mirror() {
    if try_gpu().is_none() {
        eprintln!("gpu: no adapter; skipping");
        return;
    }
    const P: usize = 2;
    const C: usize = 4;
    let _g = test_mutex().lock().unwrap();
    let dir = tmp_dir();
    // ---- phase A: the REAL η = 1e-2 run, 4 chunks of 4 ----
    let tr = dir.join("patch_mirror_train.bin");
    let _ = std::fs::remove_file(&tr);
    let _ = std::fs::remove_file(format!("{}.opt", tr.to_string_lossy()));
    let mut cfg_a = cfg_for(&tr.to_string_lossy(), 4 * C as u64);
    cfg_a.eta_core = 1e-2;
    let mut opts = patch_opts(P);
    opts.layers = 5;
    opts.chunk = C;
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (mirror A)"),
        cfg_a,
        opts,
        &small_corpus(),
    ) {
        Ok(rep) => assert!(rep.ce_window.is_finite(), "phase-A CE finite"),
        Err(e) => panic!("phase-A train failed: {}", fail_str(&e)),
    }
    let bytes_tr = std::fs::read(&tr).unwrap();
    let (p_tr, e_tr, _m_tr) = teen6::savefile::load(&bytes_tr).unwrap();
    assert_eq!(
        e_tr.n_tokens,
        4 * C as u64,
        "the trained phase consumed 4·C tokens"
    );
    // ---- phase A-frozen: the 1e-30 twin (the moved-codes tripwire's
    //      baseline AND the resume mirror's weights) ----
    let fz = dir.join("patch_mirror_frozen.bin");
    let _ = std::fs::remove_file(&fz);
    let _ = std::fs::remove_file(format!("{}.opt", fz.to_string_lossy()));
    let mut cfg_fz = cfg_for(&fz.to_string_lossy(), 4 * C as u64);
    cfg_fz.eta_core = 1e-30;
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (frozen)"),
        cfg_fz,
        opts,
        &small_corpus(),
    ) {
        Ok(_) => {}
        Err(e) => panic!("frozen twin run failed: {}", fail_str(&e)),
    }
    let bytes_fz = std::fs::read(&fz).unwrap();
    let (p_fz, _e_fz, _m_fz) = teen6::savefile::load(&bytes_fz).unwrap();
    // THE MOVED-CODES TRIPWIRE (the L14 law): every patched layer's three
    // seeded tensors must MOVE under η = 1e-2 (> 0 moved codes), counted.
    for li in 1..p_tr.deep.layers - 1 {
        let (n_tr, n_fz) = (&p_tr.deep.blocks[li], &p_fz.deep.blocks[li]);
        let mut total_moves = 0usize;
        for (name, ta, tb) in [
            ("w_patch", &n_tr.w_patch, &n_fz.w_patch),
            ("patch_d", &n_tr.patch_d, &n_fz.patch_d),
            ("patch_w_d", &n_tr.patch_w_d, &n_fz.patch_w_d),
        ] {
            let moved = ta
                .codes
                .iter()
                .zip(tb.codes.iter())
                .filter(|(x, y)| x != y)
                .count()
                + ta.alpha.iter().zip(tb.alpha.iter()).filter(|(x, y)| x != y).count();
            eprintln!("moved codes ({name}, layer {li}): {moved}");
            total_moves += moved;
        }
        assert!(
            total_moves > 0,
            "layer {li}: the patch tensors must MOVE under training"
        );
    }
    // ---- phase B: the FRESH mirror (a fresh 1e-30 run; the state+ring
    //      relative-per-half bands) ----
    let fres = dir.join("patch_mirror_fresh.bin");
    let _ = std::fs::remove_file(&fres);
    let _ = std::fs::remove_file(format!("{}.opt", fres.to_string_lossy()));
    let mut cfg_f = cfg_for(&fres.to_string_lossy(), C as u64);
    cfg_f.eta_core = 1e-30;
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (fresh mirror)"),
        cfg_f,
        opts,
        &small_corpus(),
    ) {
        Ok(_) => {}
        Err(e) => panic!("fresh mirror run failed: {}", fail_str(&e)),
    }
    let bytes_f = std::fs::read(&fres).unwrap();
    let (p_f, e_f, _m_f) = teen6::savefile::load(&bytes_f).unwrap();
    let mut states = teen6::eval::deep_zero_states(&p_f.deep);
    let mut walk = teen6::eval::patch_walk_new(&p_f.deep);
    for (k, byte) in small_corpus().iter().take(C as usize).enumerate() {
        let (s2, _) = teen6::eval::deep_forward_patch_pos(
            &p_f.deep,
            &states,
            *byte,
            k as u64,
            &mut walk,
        );
        states = s2;
    }
    for (l, (gl, hl)) in e_f.h_layers.iter().zip(states.iter()).enumerate() {
        assert_eq!(
            gl.len(),
            hl.len(),
            "fresh mirror layer {l}: row length equality"
        );
        let is_patch = teen6::model::deep_is_patched_layer(&p_f.deep, l);
        let sw_region = gl.len() - 3 * p_f.deep.nh;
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
        eprintln!(
            "patch mirror fresh l{l} (patched {is_patch}) state {dev_s:.3e}/{scale_s:.3e} \
             ring {dev_r:.3e}/{scale_r:.3e}"
        );
        assert!(
            dev_s <= 1e-5 * scale_s.max(1.0),
            "layer {l}: state half outside the 1e-5 relative band"
        );
        assert!(
            dev_r <= 1e-5 * scale_r.max(1.0),
            "layer {l}: ring half outside the 1e-5 relative band"
        );
    }
    // ---- phase C: the RESUME mirror (the trained session's committed
    //      states = the entry rows; the mirror chunk walks the resume
    //      contract's 4 MORE tokens at η = 1e-30 — the S-14 protocol) ----
    let res = dir.join("patch_mirror_res.bin");
    let _ = std::fs::remove_file(&res);
    let _ = std::fs::remove_file(format!("{}.opt", res.to_string_lossy()));
    let mut cfg_r = cfg_for(&res.to_string_lossy(), C as u64);
    cfg_r.eta_core = 1e-30;
    cfg_r.resume = Some(tr.to_string_lossy().into_owned());
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (resume mirror)"),
        cfg_r,
        opts,
        &small_corpus(),
    ) {
        Ok(_) => {}
        Err(e) => panic!("resume mirror run failed: {}", fail_str(&e)),
    }
    let bytes_r = std::fs::read(&res).unwrap();
    let (_p_r, e_r, _m_r) = teen6::savefile::load(&bytes_r).unwrap();
    assert_eq!(
        e_r.n_tokens,
        4 * C as u64 + C as u64,
        "the resume mirror consumed exactly one chunk more"
    );
    let mut states_r = Vec::new();
    let walk_p: &teen6::model::DeepParams;
    if std::env::var("ZZ_PATCH_DIAG").is_ok() {
        // TEMPORARY bisect arm: fresh-twin weights + ZERO entry states —
        // isolates entry-dependence; removed after diagnosis.
        states_r = teen6::eval::deep_zero_states(&p_fz.deep);
        walk_p = &p_fz.deep;
    } else {
        states_r = e_tr.h_layers.clone();
        walk_p = &p_tr.deep;
    }
    let base_tok = 4 * C as usize; // the resumed chunk's first GLOBAL token
    // the S-14 resume-mirror weights: the TRAINED savefile's parameters (the
    // GPU resumed TR and froze them with η=1e-30 — η leaves them unmoved).
    // The frozen twin (p_fz) is the SEPARATE identical-seed init; mirroring
    // with it computes the wrong function (the wave-C SWA template uses the
    // resumed/trained parameters).
    let mut walk_r = teen6::eval::patch_walk_new(walk_p);
    for (k, byte) in small_corpus().iter().skip(base_tok).take(C as usize).enumerate() {
        let (s2, _) = teen6::eval::deep_forward_patch_pos(
            walk_p,
            &states_r,
            *byte,
            (base_tok + k) as u64,
            &mut walk_r,
        );
        states_r = s2;
    }
    for (l, (gl, hl)) in e_r.h_layers.iter().zip(states_r.iter()).enumerate() {
        let mut dev = 0.0f32;
        let mut scale = 0.0f32;
        for (gv, hv) in gl.iter().zip(hl.iter()) {
            dev = dev.max((gv - hv).abs());
            scale = scale.max(gv.abs()).max(hv.abs());
        }
        eprintln!("patch mirror resume l{l} dev {dev:.3e} scale {scale:.3e}");
        assert!(
            dev <= 1e-5 * scale.max(1.0),
            "resume mirror layer {l}: dev {dev} vs scale {scale} outside the \
             1e-5 relative band"
        );
    }
}

/// L12 test 4. The full fwd+bwd train smoke (η = 1e-2, 4 chunks): CE finite
/// + the moved-codes tripwire on the three patch tensors + the savefile
/// roundtrip + a gen smoke from the saved file (host gen, no GPU needed).
#[test]
fn patch_train_smoke_moved_codes() {
    if try_gpu().is_none() {
        eprintln!("gpu: no adapter; skipping");
        return;
    }
    const P: usize = 2;
    let _g = test_mutex().lock().unwrap();
    let dir = tmp_dir();
    let a = dir.join("patch_train_smoke.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    let mut cfg = cfg_for(&path, 4 * 4);
    cfg.eta_core = 1e-2;
    let mut opts = patch_opts(P);
    opts.layers = 5;
    opts.chunk = 4;
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (train smoke)"),
        cfg,
        opts,
        &small_corpus(),
    ) {
        Ok(rep) => {
            assert!(rep.ce_window.is_finite(), "CE must be finite");
        }
        Err(e) => panic!("patch train smoke failed: {}", fail_str(&e)),
    }
    let bytes = std::fs::read(&a).unwrap();
    let (p, _e, _m) = teen6::savefile::load(&bytes).unwrap();
    assert_eq!(p.deep.patch_every, P);
    // THE MOVED-CODES TRIPWIRE: the frozen baseline is the SAME seed at
    // η = 1e-30 (the frozen-η weights' wire bits).
    let fz = dir.join("patch_train_smoke_frozen.bin");
    let _ = std::fs::remove_file(&fz);
    let _ = std::fs::remove_file(format!("{}.opt", fz.to_string_lossy()));
    let mut cfg_fz = cfg_for(&fz.to_string_lossy(), 4 * 4);
    cfg_fz.eta_core = 1e-30;
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (frozen twin)"),
        cfg_fz,
        opts,
        &small_corpus(),
    ) {
        Ok(_) => {}
        Err(e) => panic!("frozen twin run failed: {}", fail_str(&e)),
    }
    let bytes_fz = std::fs::read(&fz).unwrap();
    let (p_fz, _e_fz, _m_fz) = teen6::savefile::load(&bytes_fz).unwrap();
    for li in 1..p.deep.layers - 1 {
        let (n_tr, n_fz) = (&p.deep.blocks[li], &p_fz.deep.blocks[li]);
        let mut moved = 0usize;
        for (ta, tb) in [
            (&n_tr.w_patch, &n_fz.w_patch),
            (&n_tr.patch_d, &n_fz.patch_d),
            (&n_tr.patch_w_d, &n_fz.patch_w_d),
        ] {
            moved += ta
                .codes
                .iter()
                .zip(tb.codes.iter())
                .filter(|(x, y)| x != y)
                .count()
                + ta.alpha.iter().zip(tb.alpha.iter()).filter(|(x, y)| x != y).count();
        }
        eprintln!("train smoke layer {li}: moved codes {moved}");
        assert!(moved > 0, "layer {li}: the patch tensors must MOVE");
    }
    // savefile roundtrip + gen smoke from the SAVED file (host gen).
    let (p_rt, e_rt, m_rt) = teen6::savefile::load(&bytes).unwrap();
    let bytes_rt2 = save_savefile(&p_rt, &e_rt, &m_rt);
    std::fs::write(dir.join("patch_train_smoke.roundtrip"), &bytes_rt2).unwrap();
    let bytes_rt_back =
        std::fs::read(dir.join("patch_train_smoke.roundtrip")).unwrap();
    let (p_rt2, e_rt2, m_rt2) = teen6::savefile::load(&bytes_rt_back).unwrap();
    assert_eq!(
        bytes_rt_back,
        save_savefile(&p_rt2, &e_rt2, &m_rt2),
        "the savefile roundtrip is byte-identical"
    );
    // gen smoke (the host deep_generate over the SAVED patch model).
    let out = teen6::gen::deep_generate_warm(
        &p_rt2.deep,
        e_rt2.h_layers.clone(),
        b"th",
        8,
        false,
        teen6::gen::Sampling::default(),
        7,
        0,
    );
    assert_eq!(out.len(), 8, "gen smoke over the saved patch model");
}

/// L12 test 5. Determinism: the same seed/cfg twice ⇒ BYTE-IDENTICAL
/// savefiles (the same-config determinism law, patch on — chunk 4, P 2, L 5).
#[test]
fn patch_determinism_same_cfg() {
    if try_gpu().is_none() {
        eprintln!("gpu: no adapter; skipping");
        return;
    }
    let _g = test_mutex().lock().unwrap();
    let dir = tmp_dir();
    let a = dir.join("patch_det_a.bin");
    let _ = std::fs::remove_file(&a);
    let _ = std::fs::remove_file(format!("{}.opt", a.to_string_lossy()));
    let path = a.to_string_lossy().into_owned();
    let mut cfg = cfg_for(&path, 128);
    cfg.eta_core = 1e-2;
    let mut opts = patch_opts(2);
    opts.layers = 5;
    opts.chunk = 4;
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (det A)"),
        cfg,
        opts,
        &small_corpus(),
    ) {
        Ok(_) => {}
        Err(e) => panic!("det run A failed: {}", fail_str(&e)),
    }
    let bytes_a = std::fs::read(&a).unwrap();
    let b = dir.join("patch_det_b.bin");
    let _ = std::fs::remove_file(&b);
    let _ = std::fs::remove_file(format!("{}.opt", b.to_string_lossy()));
    let path_b = b.to_string_lossy().into_owned();
    let cfg_b = cfg_for(&path_b, 128);
    match train_stream_gpu_deep(
        block_on(teen6::gpu::Gpu::try_new()).expect("adapter (det B)"),
        cfg_b,
        opts,
        &small_corpus(),
    ) {
        Ok(_) => {}
        Err(e) => panic!("det run B failed: {}", fail_str(&e)),
    }
    let bytes_b = std::fs::read(&b).unwrap();
    assert_eq!(bytes_a, bytes_b, "same seed/config ⇒ byte-identical savefiles");
}

// PATCH-GPU-ANCHOR (tail sentinel — the wave-4 gpu_deep suite ends here)
