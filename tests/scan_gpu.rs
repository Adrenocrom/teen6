use teen6::config::{AdamFormat, DeepOptions, MatterRung, StateRung, TrainCfg};
use teen6::gpu::deep_engine::DeepGpuEngine;
use teen6::gpu::deep_pack::{self, DeepLayout};
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WTensor};
use teen6::model::{AdamMoments, Exec, Params};
use teen6::savefile::{self, EvalMeta, SCAN_SECTION_ID};
use teen6::state_matter::StateMatter;
use teen6::u::{ChaCha8, SplitMix64};

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn make_scan(nh: usize, layers: usize) -> Params {
    let mut sm = SplitMix64::new(1234);
    Params::new_deep_ex(nh, 8, layers, Rung::R0, false, true, &mut sm)
}

fn make_exec(nh: usize, layers: usize, states: &[Vec<f32>]) -> Exec {
    let mut exec = Exec::new(nh, 14);
    exec.state = StateMatter::Fp32;
    exec.h_layers = states.to_vec();
    exec.h_q_layers = vec![Vec::new(); layers];
    exec
}

fn read_words(eng: &DeepGpuEngine, buf: &wgpu::Buffer, off: usize, len: usize) -> Vec<f32> {
    let mut w = Vec::new();
    eng.gpu.read_ranges(&mut [(buf, off as u64, len, &mut w)]);
    w.iter().map(|&x| f32::from_bits(x)).collect()
}

fn read_tensor_grad(eng: &DeepGpuEngine, layout: &DeepLayout, tid: usize) -> Vec<f32> {
    let t = &layout.tensors[tid];
    read_words(eng, &eng.b_g, t.scratch_off, t.rows * t.cols)
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut max_d: f32 = 0.0;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let d = (g - w).abs();
        max_d = max_d.max(d);
        assert!(d <= tol, "{what}[{i}]: {g} != {w} (diff {d} > {tol})");
    }
    eprintln!("{what}: max diff {max_d}");
}

#[test]
fn scan_gpu_forward_matches_host_chunk() {
    let _guard = gpu_guard();
    for &c in &[1usize, 7] {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            eprintln!("no adapter; skipping scan forward parity");
            return;
        };
        let nh = 16;
        let layers = 2;
        let params = make_scan(nh, layers);
        let deep = params.deep.as_ref().unwrap();
        let init: Vec<Vec<f32>> = (0..layers)
            .map(|l| {
                (0..nh)
                    .map(|i| 0.01 * i as f32 - 0.03 + 0.001 * l as f32)
                    .collect()
            })
            .collect();
        let xys: Vec<(u8, u8)> = (0..c)
            .map(|t| (b'a' + (t % 3) as u8, b'b' + (t % 5) as u8))
            .collect();
        let mut states = init.clone();
        let mut host_ces = Vec::new();
        for &(x, y) in &xys {
            let (ns, logits) = teen6::eval::deep_forward(deep, &states, x);
            host_ces.push(teen6::eval::ce_from_logits(&logits, y));
            states = ns;
        }
        let exec = make_exec(nh, layers, &init);
        let adam = AdamMoments::new(params.param_count());
        let mut rng = ChaCha8::from_u64_seed(7);
        let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, c);
        let ces = eng.step_chunk(&xys, 0.0, 0.0, false, c as u64);
        assert_eq!(ces.len(), c);
        for t in 0..c {
            assert!(
                (ces[t] - host_ces[t]).abs() < 2e-3,
                "C={c} ce[{t}] gpu {} host {}",
                ces[t],
                host_ces[t]
            );
        }
        let h = read_words(&eng, &eng.b_h_state, 0, layers * nh);
        for l in 0..layers {
            for i in 0..nh {
                let gv = h[l * nh + i];
                assert!(
                    (gv - states[l][i]).abs() < 1e-4,
                    "C={c} state[{l}][{i}] gpu {gv} host {}",
                    states[l][i]
                );
            }
        }
    }
}

/// Build a scan=false twin with identical shared weights and zero recurrent
/// matrices. The scan layout omits recurrent tensors, so the twin's extra
/// parameters are exactly the zero matrices.
fn zero_recurrent_twin(scan: &Params) -> Params {
    let mut twin = scan.clone();
    let mut d = scan.deep.clone().unwrap();
    d.scan = false;
    for blk in &mut d.blocks {
        blk.w_rec_c = WTensor::new(d.nh, d.nh, d.slab, blk.w_rec_c.rung);
        blk.w_rec_g = WTensor::new(d.nh, d.nh, d.slab, blk.w_rec_g.rung);
    }
    twin.deep = Some(d);
    twin
}

#[test]
fn scan_matches_bptt_zero_recurrent_twin() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping scan/BPTT twin parity");
        return;
    };
    let nh = 16;
    let layers = 2;
    let c = 7usize;
    let scan = make_scan(nh, layers);
    let twin = zero_recurrent_twin(&scan);
    assert!(!twin.deep.as_ref().unwrap().scan);
    let init: Vec<Vec<f32>> = (0..layers)
        .map(|l| {
            (0..nh)
                .map(|i| 0.02 * i as f32 - 0.05 + 0.002 * l as f32)
                .collect()
        })
        .collect();
    let xys: Vec<(u8, u8)> = (0..c)
        .map(|t| (b'a' + (t % 3) as u8, b'b' + (t % 5) as u8))
        .collect();

    let exec = make_exec(nh, layers, &init);
    let adam_s = AdamMoments::new(scan.param_count());
    let mut rng_s = ChaCha8::from_u64_seed(11);
    let mut eng_s = DeepGpuEngine::new(gpu, &scan, &exec, &adam_s, &mut rng_s, c);
    let ces_s = eng_s.step_chunk(&xys, 0.0, 0.0, false, c as u64);

    let Some(gpu2) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping scan/BPTT twin parity");
        return;
    };
    let adam_t = AdamMoments::new(twin.param_count());
    let mut rng_t = ChaCha8::from_u64_seed(11);
    let mut eng_t = DeepGpuEngine::new(gpu2, &twin, &exec, &adam_t, &mut rng_t, c);
    let ces_t = eng_t.step_chunk(&xys, 0.0, 0.0, false, c as u64);

    assert_close(&ces_s, &ces_t, 2e-4, "twin CE");
    let hs = read_words(&eng_s, &eng_s.b_h_state, 0, layers * nh);
    let ht = read_words(&eng_t, &eng_t.b_h_state, 0, layers * nh);
    assert_close(&hs, &ht, 2e-4, "twin h_state");
    let dhs = read_words(&eng_s, &eng_s.b_d_hstate, 0, layers * nh);
    let dht = read_words(&eng_t, &eng_t.b_d_hstate, 0, layers * nh);
    assert_close(&dhs, &dht, 2e-4, "twin d_hstate");

    let ls = deep_pack::build_layout(scan.deep.as_ref().unwrap());
    let lt = deep_pack::build_layout(twin.deep.as_ref().unwrap());
    assert_close(
        &read_tensor_grad(&eng_s, &ls, ls.embed_tid),
        &read_tensor_grad(&eng_t, &lt, lt.embed_tid),
        2e-4,
        "twin g.embed",
    );
    for l in 0..layers {
        let ids = ls.layer_tensors[l];
        let idt = lt.layer_tensors[l];
        for (slot, name) in [(0usize, "w_in_c"), (1, "w_in_g"), (4, "b"), (5, "norm_g")] {
            assert_close(
                &read_tensor_grad(&eng_s, &ls, ids[slot]),
                &read_tensor_grad(&eng_t, &lt, idt[slot]),
                2e-4,
                &format!("twin g.layer{l}.{name}"),
            );
        }
    }
    assert_close(
        &read_tensor_grad(&eng_s, &ls, ls.out_norm_tid),
        &read_tensor_grad(&eng_t, &lt, lt.out_norm_tid),
        2e-4,
        "twin g.out_norm",
    );
    assert_close(
        &read_tensor_grad(&eng_s, &ls, ls.w_out_tid),
        &read_tensor_grad(&eng_t, &lt, lt.w_out_tid),
        2e-4,
        "twin g.w_out",
    );
    assert_close(
        &read_tensor_grad(&eng_s, &ls, ls.b_out_tid),
        &read_tensor_grad(&eng_t, &lt, lt.b_out_tid),
        2e-4,
        "twin g.b_out",
    );
}

#[test]
fn scan_chunked_learning_reduces_ce() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping scan learning check");
        return;
    };
    let nh = 16;
    let layers = 2;
    let chunk = 4usize;
    let params = make_scan(nh, layers);
    let exec = make_exec(nh, layers, &vec![vec![0.0; nh]; layers]);
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(6);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
    let mut ces = Vec::new();
    for c in 0..60u64 {
        let mut xys = Vec::new();
        for k in 0..chunk as u64 {
            let step = c * chunk as u64 + k;
            xys.push(if step.is_multiple_of(2) {
                (b'a', b'b')
            } else {
                (b'b', b'a')
            });
        }
        ces.extend(eng.step_chunk(&xys, 1e-2, 10.0, true, c * chunk as u64 + chunk as u64));
    }
    let first: f32 = ces[..20].iter().sum::<f32>() / 20.0;
    let last: f32 = ces[ces.len() - 20..].iter().sum::<f32>() / 20.0;
    eprintln!("scan chunked CE first {first} last {last}");
    assert!(
        last < first * 0.9,
        "scan chunked CE did not fall: {first} -> {last}"
    );
}

fn tmp_path(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "teen6-scan-{tag}-{}-{:?}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    p
}

fn train_cfg(
    source: &std::path::Path,
    save: &std::path::Path,
    layers: usize,
    chunk: usize,
    adam_state: AdamFormat,
    max_tokens: u64,
) -> (TrainCfg, DeepOptions) {
    (
        TrainCfg {
            source: source.to_string_lossy().into_owned(),
            max_tokens,
            heldout_frac: 0.1,
            hidden: 16,
            slab: 8,
            eta_core: 1e-3,
            eta_out_factor: 100.0,
            seed: 42,
            matter_rung: MatterRung::R0,
            state_rung: StateRung::Fp32,
            save: Some(save.to_string_lossy().into_owned()),
            save_every: None,
            keep_snapshots: 2,
            resume: None,
            budget: 0,
            prompt_b: None,
            prompt_text: None,
            gen_temp: None,
            gen_seed: None,
        },
        DeepOptions {
            layers,
            chunk,
            mixed_rungs: false,
            adam_state,
            scan: true,
        },
    )
}

fn section_ids(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(&bytes[..8], savefile::MAGIC);
    let end = bytes.len() - 4;
    let mut cur = 8usize;
    let mut ids = Vec::new();
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        ids.push(id);
        cur += 20 + len;
    }
    assert_eq!(cur, end);
    ids
}

#[test]
fn scan_save_load_resume_byte_identical() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping scan resume identity");
        return;
    }
    let src = tmp_path("resume-corpus");
    let mut corpus = Vec::new();
    for _ in 0..32 {
        corpus.extend_from_slice(b"abracadabra\n");
    }
    std::fs::write(&src, &corpus).unwrap();
    let save_a = tmp_path("resume-a");
    let save_b = tmp_path("resume-b");
    let (cfg_a, deep_a) = train_cfg(&src, &save_a, 2, 4, AdamFormat::Fp32, 32);
    let rep_a = match teen6::gpu::driver::train_stream_gpu_ex(cfg_a, deep_a) {
        Ok(r) => r,
        Err(_) => panic!("scan run A failed"),
    };
    assert_eq!(rep_a.tokens, 32);
    let (mut cfg_b, deep_b) = train_cfg(&src, &save_b, 2, 4, AdamFormat::Fp32, 16);
    let _ = teen6::gpu::driver::train_stream_gpu_ex(cfg_b.clone(), deep_b);
    cfg_b.resume = Some(save_b.to_string_lossy().into_owned());
    cfg_b.max_tokens = 16;
    let rep_b = match teen6::gpu::driver::train_stream_gpu_ex(cfg_b, deep_b) {
        Ok(r) => r,
        Err(_) => panic!("scan resume B failed"),
    };
    assert_eq!(rep_b.tokens, 32);
    let a = std::fs::read(&save_a).unwrap();
    let b = std::fs::read(&save_b).unwrap();
    assert_eq!(a, b, "scan resume savefile differs");
    let a_opt = std::fs::read(format!("{}.opt", save_a.display())).unwrap();
    let b_opt = std::fs::read(format!("{}.opt", save_b.display())).unwrap();
    assert_eq!(a_opt, b_opt, "scan resume sidecar differs");
    let ids = section_ids(&a);
    assert!(
        ids.contains(&SCAN_SECTION_ID),
        "section 27 missing: {ids:?}"
    );
    let (p, _e, _m) = savefile::load(&a).unwrap();
    assert!(p.deep.as_ref().unwrap().scan);
    let _ = std::fs::remove_file(&src);
    for p in [&save_a, &save_b] {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(format!("{}.opt", p.display()));
    }
}

#[test]
fn scan_large_chunk_ping_pong_finite() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping scan large chunk");
        return;
    };
    let nh = 32;
    let layers = 2;
    let chunk = 1024usize;
    let params = make_scan(nh, layers);
    let exec = make_exec(nh, layers, &vec![vec![0.0; nh]; layers]);
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(99);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
    let xys: Vec<(u8, u8)> = (0..chunk)
        .map(|t| (b'a' + (t % 7) as u8, b'b' + (t % 11) as u8))
        .collect();
    let ces = eng.step_chunk(&xys, 1e-3, 100.0, true, chunk as u64);
    assert_eq!(ces.len(), chunk);
    assert!(
        ces.iter().all(|c| c.is_finite() && *c > 0.0),
        "ces = {ces:?}"
    );
    let h = read_words(&eng, &eng.b_h_state, 0, layers * nh);
    assert!(h.iter().all(|v| v.is_finite()));
}

#[test]
fn scan_q8_adam_resume_byte_identical() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping scan q8 resume identity");
        return;
    }
    let src = tmp_path("q8-corpus");
    let mut corpus = Vec::new();
    for _ in 0..8 {
        corpus.extend_from_slice(b"abracadabra\n");
    }
    std::fs::write(&src, &corpus).unwrap();
    let save_a = tmp_path("q8-a");
    let save_b = tmp_path("q8-b");
    let (cfg_a, deep_a) = train_cfg(&src, &save_a, 2, 4, AdamFormat::Int8, 32);
    let rep_a = match teen6::gpu::driver::train_stream_gpu_ex(cfg_a, deep_a) {
        Ok(r) => r,
        Err(_) => panic!("scan q8 run A failed"),
    };
    assert_eq!(rep_a.tokens, 32);
    let (mut cfg_b, deep_b) = train_cfg(&src, &save_b, 2, 4, AdamFormat::Int8, 16);
    let _ = teen6::gpu::driver::train_stream_gpu_ex(cfg_b.clone(), deep_b);
    cfg_b.resume = Some(save_b.to_string_lossy().into_owned());
    cfg_b.max_tokens = 16;
    let rep_b = match teen6::gpu::driver::train_stream_gpu_ex(cfg_b, deep_b) {
        Ok(r) => r,
        Err(_) => panic!("scan q8 resume B failed"),
    };
    assert_eq!(rep_b.tokens, 32);
    let a = std::fs::read(&save_a).unwrap();
    let b = std::fs::read(&save_b).unwrap();
    assert_eq!(a, b, "scan q8 resume savefile differs");
    let a_opt = std::fs::read(format!("{}.opt", save_a.display())).unwrap();
    let b_opt = std::fs::read(format!("{}.opt", save_b.display())).unwrap();
    assert_eq!(a_opt, b_opt, "scan q8 resume sidecar differs");
    assert!(teen6::opt_ckpt::load(&a_opt).unwrap().q8.is_some());
    let _ = std::fs::remove_file(&src);
    for p in [&save_a, &save_b] {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(format!("{}.opt", p.display()));
    }
}

fn meta() -> EvalMeta {
    EvalMeta {
        heldout_start: 10,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    }
}

fn make_scan_ex(nh: usize, slab: usize, layers: usize, rung: Rung, mixed: bool) -> Params {
    let mut sm = SplitMix64::new(1234);
    Params::new_deep_ex(nh, slab, layers, rung, mixed, true, &mut sm)
}

fn state_wire_len(nh: usize, state: StateMatter) -> usize {
    match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * nh,
        StateMatter::Int8Sr => nh + nh.div_ceil(64),
    }
}

/// Assert the scan architecture and the mixed-rung law survived a
/// construction/sync/save-load boundary.
fn assert_scan_rungs(p: &Params, rung: Rung, mixed: bool) {
    let d = p.deep.as_ref().unwrap();
    assert!(d.scan);
    assert_eq!(d.mixed_rungs, mixed);
    assert_eq!(p.mixed_rungs, mixed);
    let embed_rung = if mixed { Rung::R0 } else { rung };
    let mid_rung = if mixed { Rung::R1 } else { rung };
    assert_eq!(d.embed.rung, embed_rung);
    assert_eq!(d.w_out.rung, Rung::R0);
    for blk in &d.blocks {
        assert_eq!(blk.w_in_c.rung, mid_rung);
        assert_eq!(blk.w_in_g.rung, mid_rung);
        assert_eq!(blk.w_rec_c.rung, mid_rung);
        assert_eq!(blk.w_rec_g.rung, mid_rung);
    }
}

/// Regression: a scan chunk shorter than the engine's max chunk must use the
/// actual `c` everywhere (state commit, CE readback, backward), and the next
/// partial chunk must continue from the state the first one committed.
#[test]
fn scan_partial_final_chunk_matches_host() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping scan partial chunk parity");
        return;
    };
    let nh = 16;
    let layers = 2;
    let chunk = 8usize;
    let params = make_scan(nh, layers);
    let deep = params.deep.as_ref().unwrap();
    let init: Vec<Vec<f32>> = (0..layers)
        .map(|l| {
            (0..nh)
                .map(|i| 0.01 * i as f32 - 0.03 + 0.001 * l as f32)
                .collect()
        })
        .collect();
    let xys1: Vec<(u8, u8)> = (0..3)
        .map(|t| (b'a' + (t % 3) as u8, b'b' + (t % 5) as u8))
        .collect();
    let xys2: Vec<(u8, u8)> = vec![(b'z', b'y')];

    // Host sequential scan forward over both partial chunks.
    let mut host_states = init.clone();
    let mut host_ces = Vec::new();
    for &(x, y) in &xys1 {
        let (ns, logits) = teen6::eval::deep_forward(deep, &host_states, x);
        host_ces.push(teen6::eval::ce_from_logits(&logits, y));
        host_states = ns;
    }
    let host_after_1 = host_states.clone();
    for &(x, y) in &xys2 {
        let (ns, logits) = teen6::eval::deep_forward(deep, &host_states, x);
        host_ces.push(teen6::eval::ce_from_logits(&logits, y));
        host_states = ns;
    }

    let exec = make_exec(nh, layers, &init);
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(7);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);

    let ces1 = eng.step_chunk(&xys1, 0.0, 0.0, false, 3);
    assert_eq!(ces1.len(), 3);
    assert_close(&ces1, &host_ces[..3], 2e-3, "partial c=3 CE");
    let h1 = read_words(&eng, &eng.b_h_state, 0, layers * nh);
    assert_close(&h1, &host_after_1.concat(), 1e-4, "partial c=3 h_state");

    // One-byte continuation: catches a commit/readback that used the max
    // chunk (8) instead of the actual c (1).
    let ces2 = eng.step_chunk(&xys2, 0.0, 0.0, false, 4);
    assert_eq!(ces2.len(), 1);
    assert_close(&ces2, &host_ces[3..], 2e-3, "partial c=1 CE");
    let h2 = read_words(&eng, &eng.b_h_state, 0, layers * nh);
    assert_close(&h2, &host_states.concat(), 1e-4, "partial c=1 h_state");
}

/// Regression: scan with R1/R2 matter rungs must run finite, sync back to the
/// host, and survive a save/load roundtrip with scan and rungs intact.
#[test]
fn scan_matter_rungs_r1_r2_finite_and_roundtrip() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping scan matter rungs");
        return;
    }
    let nh = 16;
    let layers = 2;
    let chunk = 4usize;
    for (idx, &rung) in [Rung::R1, Rung::R2].iter().enumerate() {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            eprintln!("no adapter; skipping scan matter rungs");
            return;
        };
        let params = make_scan_ex(nh, 8, layers, rung, false);
        assert_scan_rungs(&params, rung, false);
        let exec = make_exec(nh, layers, &vec![vec![0.0; nh]; layers]);
        let mut adam = AdamMoments::new(params.param_count());
        let mut rng = ChaCha8::from_u64_seed(7 + idx as u64);
        let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
        for c in 0..3u64 {
            let xys: Vec<(u8, u8)> = (0..chunk)
                .map(|t| {
                    (
                        b'a' + ((t + c as usize) % 5) as u8,
                        b'b' + ((t + 2 * c as usize) % 7) as u8,
                    )
                })
                .collect();
            let ces = eng.step_chunk(&xys, 1e-3, 10.0, true, c * chunk as u64 + chunk as u64);
            assert_eq!(ces.len(), chunk);
            assert!(
                ces.iter().all(|v| v.is_finite()),
                "rung {rung:?} ces = {ces:?}"
            );
            let h = read_words(&eng, &eng.b_h_state, 0, layers * nh);
            assert!(
                h.iter().all(|v| v.is_finite()),
                "rung {rung:?} h_state not finite"
            );
        }
        let (p2, e2) = eng.sync_to_host(&mut adam);
        assert_scan_rungs(&p2, rung, false);
        assert!(e2.h_layers.iter().flatten().all(|v| v.is_finite()));

        let bytes = savefile::save(&p2, &e2, &meta());
        let (p3, e3, _) = savefile::load(&bytes).unwrap();
        assert_scan_rungs(&p3, rung, false);
        assert!(e3.h_layers.iter().flatten().all(|v| v.is_finite()));
        let d2 = p2.deep.as_ref().unwrap();
        let d3 = p3.deep.as_ref().unwrap();
        assert_eq!(d2.embed.codes, d3.embed.codes);
        assert_eq!(d2.w_out.codes, d3.w_out.codes);
        assert_eq!(d2.b_out, d3.b_out);
        for (a, b) in d2.blocks.iter().zip(d3.blocks.iter()) {
            assert_eq!(a.w_in_c.codes, b.w_in_c.codes);
            assert_eq!(a.w_in_g.codes, b.w_in_g.codes);
            assert_eq!(a.b, b.b);
            assert_eq!(a.norm_g, b.norm_g);
        }
    }
}

/// Regression: fp16/int8 state rungs must produce correctly sized quantized
/// state payloads, finite fp32 states, and a lossless save/load roundtrip.
#[test]
fn scan_state_rungs_fp16_int8_roundtrip() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping scan state rungs");
        return;
    }
    let nh = 16;
    let layers = 2;
    let chunk = 4usize;
    for (idx, &state) in [StateMatter::Fp16Sr, StateMatter::Int8Sr]
        .iter()
        .enumerate()
    {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            eprintln!("no adapter; skipping scan state rungs");
            return;
        };
        let params = make_scan(nh, layers);
        let mut exec = make_exec(nh, layers, &vec![vec![0.0; nh]; layers]);
        exec.state = state;
        let slen = state_wire_len(nh, state);
        exec.h_q_layers = vec![vec![0u8; slen]; layers];
        let mut adam = AdamMoments::new(params.param_count());
        let mut rng = ChaCha8::from_u64_seed(11 + idx as u64);
        let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
        let xys: Vec<(u8, u8)> = (0..chunk)
            .map(|t| (b'a' + (t % 3) as u8, b'b' + (t % 5) as u8))
            .collect();
        let ces = eng.step_chunk(&xys, 1e-3, 10.0, true, chunk as u64);
        assert!(
            ces.iter().all(|v| v.is_finite()),
            "state {state:?} ces = {ces:?}"
        );

        let (p2, e2) = eng.sync_to_host(&mut adam);
        assert!(p2.deep.as_ref().unwrap().scan);
        assert_eq!(e2.state, state);
        assert_eq!(e2.h_q_layers.len(), layers);
        for hq in &e2.h_q_layers {
            assert_eq!(hq.len(), slen, "state {state:?} hq len");
        }
        assert_eq!(e2.h_layers.len(), layers);
        assert!(e2.h_layers.iter().flatten().all(|v| v.is_finite()));

        let bytes = savefile::save(&p2, &e2, &meta());
        let (p3, e3, _) = savefile::load(&bytes).unwrap();
        assert!(p3.deep.as_ref().unwrap().scan);
        assert_eq!(e3.state, state);
        assert_eq!(e3.h_q_layers.len(), layers);
        for (a, b) in e2.h_q_layers.iter().zip(e3.h_q_layers.iter()) {
            assert_eq!(a, b, "state {state:?} hq roundtrip");
        }
        assert_eq!(e3.h_layers.len(), layers);
        for (a, b) in e2.h_layers.iter().zip(e3.h_layers.iter()) {
            assert_eq!(a, b, "state {state:?} h_layers roundtrip");
        }
    }
}

/// Regression: mixed_rungs=true keeps embed/head/norms at R0 and the input
/// matrices at R1, runs finite, and preserves the law through save/load.
#[test]
fn scan_mixed_rungs_layout_and_roundtrip() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping scan mixed rungs");
        return;
    };
    let nh = 16;
    let layers = 2;
    let chunk = 4usize;
    let params = make_scan_ex(nh, 8, layers, Rung::R0, true);
    assert_scan_rungs(&params, Rung::R0, true);
    let d = params.deep.as_ref().unwrap();
    let layout = deep_pack::build_layout(d);
    assert_eq!(layout.tensors[layout.embed_tid].rung, Rung::R0);
    assert_eq!(layout.tensors[layout.out_norm_tid].rung, Rung::R0);
    assert_eq!(layout.tensors[layout.w_out_tid].rung, Rung::R0);
    assert_eq!(layout.tensors[layout.b_out_tid].rung, Rung::R0);
    for ids in &layout.layer_tensors {
        assert_eq!(layout.tensors[ids[0]].rung, Rung::R1);
        assert_eq!(layout.tensors[ids[1]].rung, Rung::R1);
        assert_eq!(layout.tensors[ids[4]].rung, Rung::R0);
        assert_eq!(layout.tensors[ids[5]].rung, Rung::R0);
    }

    let exec = make_exec(nh, layers, &vec![vec![0.0; nh]; layers]);
    let mut adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(13);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
    for c in 0..3u64 {
        let xys: Vec<(u8, u8)> = (0..chunk)
            .map(|t| {
                (
                    b'a' + ((t + c as usize) % 5) as u8,
                    b'b' + ((t + 2 * c as usize) % 7) as u8,
                )
            })
            .collect();
        let ces = eng.step_chunk(&xys, 1e-3, 10.0, true, c * chunk as u64 + chunk as u64);
        assert!(ces.iter().all(|v| v.is_finite()), "mixed ces = {ces:?}");
        let h = read_words(&eng, &eng.b_h_state, 0, layers * nh);
        assert!(h.iter().all(|v| v.is_finite()));
    }

    let (p2, e2) = eng.sync_to_host(&mut adam);
    assert_scan_rungs(&p2, Rung::R0, true);
    let bytes = savefile::save(&p2, &e2, &meta());
    let (p3, e3, _) = savefile::load(&bytes).unwrap();
    assert_scan_rungs(&p3, Rung::R0, true);
    assert!(e3.h_layers.iter().flatten().all(|v| v.is_finite()));
    let d3 = p3.deep.as_ref().unwrap();
    let layout3 = deep_pack::build_layout(d3);
    assert_eq!(layout3.tensors[layout3.embed_tid].rung, Rung::R0);
    assert_eq!(layout3.tensors[layout3.out_norm_tid].rung, Rung::R0);
    assert_eq!(layout3.tensors[layout3.w_out_tid].rung, Rung::R0);
    assert_eq!(layout3.tensors[layout3.b_out_tid].rung, Rung::R0);
    for ids in &layout3.layer_tensors {
        assert_eq!(layout3.tensors[ids[0]].rung, Rung::R1);
        assert_eq!(layout3.tensors[ids[1]].rung, Rung::R1);
        assert_eq!(layout3.tensors[ids[4]].rung, Rung::R0);
        assert_eq!(layout3.tensors[ids[5]].rung, Rung::R0);
    }
}
