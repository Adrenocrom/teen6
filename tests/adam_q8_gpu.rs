use teen6::config::{AdamFormat, DeepOptions, MatterRung, StateRung, TrainCfg};
use teen6::gpu::deep_driver::adam_state_buffer_bytes;
use teen6::gpu::deep_engine::DeepGpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::Rung;
use teen6::model::{AdamMoments, Exec, Params, Q8AdamMoments, ADAM_Q8_BLOCK};
use teen6::savefile::{self, EvalMeta};
use teen6::u::{ChaCha8, SplitMix64};

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn make_params(nh: usize, layers: usize, mixed: bool) -> Params {
    let mut sm = SplitMix64::new(1234);
    Params::new_deep(nh, 8, layers, Rung::R0, mixed, &mut sm)
}

fn make_exec(nh: usize, layers: usize) -> Exec {
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    exec
}

fn tmp_path(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "teen6-q8-{tag}-{}-{:?}",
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
            scan: false,
        },
    )
}

#[test]
fn q8_buffer_byte_law() {
    assert_eq!(adam_state_buffer_bytes(AdamFormat::Fp32, 100), 400);
    assert_eq!(adam_state_buffer_bytes(AdamFormat::Int8, 100), 68 * 2);
    assert_eq!(adam_state_buffer_bytes(AdamFormat::Int8, 64), 68);
    assert_eq!(adam_state_buffer_bytes(AdamFormat::Int8, 65), 68 * 2);
}

#[test]
fn q8_gpu_state_sidecar_roundtrip() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping q8 GPU roundtrip");
        return;
    };
    let nh = 16;
    let layers = 2;
    let chunk = 2;
    let params = make_params(nh, layers, false);
    let exec = make_exec(nh, layers);
    let pc = params.param_count() as usize;
    let mut adam = AdamMoments::new_q8(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(7);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
    assert_eq!(eng.adam_format, AdamFormat::Int8);
    assert_eq!(eng.q8_nblocks, pc.div_ceil(ADAM_Q8_BLOCK));
    for step in 0..4u64 {
        let xys = if step % 2 == 0 {
            vec![(b'a', b'b'), (b'b', b'a')]
        } else {
            vec![(b'b', b'c'), (b'c', b'b')]
        };
        let ces = eng.step_chunk(&xys, 1e-2, 10.0, true, step + 1);
        assert!(ces.iter().all(|c| c.is_finite()));
    }
    let (p2, e2) = eng.sync_to_host(&mut adam);
    assert!(adam.m.is_empty() && adam.v.is_empty());
    let q8 = adam.q8.clone().expect("q8 moments after sync");
    assert_eq!(q8.param_count, pc);
    assert_eq!(q8.block, ADAM_Q8_BLOCK);
    let (m, v) = q8.dequantize();
    assert_eq!(m.len(), pc);
    assert_eq!(v.len(), pc);
    assert!(v.iter().all(|x| x.is_finite() && *x >= 0.0));

    // Sidecar v2 roundtrip preserves the exact GPU-produced q8 state.
    let key = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let bytes = teen6::opt_ckpt::save_q8(4, 0, p2.nh, p2.slab, &q8, key, eng.stream_pos);
    let ck = teen6::opt_ckpt::load(&bytes).unwrap();
    let q8_loaded = ck.q8.expect("v2 sidecar q8 payload");
    assert_eq!(q8_loaded, q8);

    // A fresh engine uploads the sidecar state and reads it back exactly.
    let Some(gpu2) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping q8 GPU re-upload");
        return;
    };
    let adam2 = AdamMoments {
        m: Vec::new(),
        v: Vec::new(),
        q8: Some(q8_loaded.clone()),
    };
    let mut rng2 = ChaCha8::from_u64_seed(7);
    let eng2 = DeepGpuEngine::new(gpu2, &p2, &e2, &adam2, &mut rng2, chunk);
    assert_eq!(eng2.read_adam_q8(), q8_loaded);
    let (m2, v2) = eng2.read_adam();
    assert_eq!(m2, q8_loaded.dequantize().0);
    assert_eq!(v2, q8_loaded.dequantize().1);
}

#[test]
fn q8_resume_is_byte_identical() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping q8 resume identity");
        return;
    }
    let src = tmp_path("resume-corpus");
    let mut corpus = Vec::new();
    for _ in 0..8 {
        corpus.extend_from_slice(b"abracadabra\n");
    }
    std::fs::write(&src, &corpus).unwrap();
    let save_a = tmp_path("resume-a");
    let save_b = tmp_path("resume-b");

    let (cfg_a, deep_a) = train_cfg(&src, &save_a, 2, 4, AdamFormat::Int8, 32);
    let rep_a = match teen6::gpu::driver::train_stream_gpu_ex(cfg_a, deep_a) {
        Ok(r) => r,
        Err(_) => panic!("q8 run A failed"),
    };
    assert_eq!(rep_a.tokens, 32);

    let (mut cfg_b, deep_b) = train_cfg(&src, &save_b, 2, 4, AdamFormat::Int8, 16);
    let rep_b1 = match teen6::gpu::driver::train_stream_gpu_ex(cfg_b.clone(), deep_b) {
        Ok(r) => r,
        Err(_) => panic!("q8 run B1 failed"),
    };
    assert_eq!(rep_b1.tokens, 16);
    cfg_b.resume = Some(save_b.to_string_lossy().into_owned());
    cfg_b.max_tokens = 16;
    let rep_b2 = match teen6::gpu::driver::train_stream_gpu_ex(cfg_b, deep_b) {
        Ok(r) => r,
        Err(_) => panic!("q8 run B2 failed"),
    };
    assert_eq!(rep_b2.tokens, 32);

    let a = std::fs::read(&save_a).unwrap();
    let b = std::fs::read(&save_b).unwrap();
    assert_eq!(a, b, "q8 resume savefile differs");
    let a_opt = std::fs::read(format!("{}.opt", save_a.display())).unwrap();
    let b_opt = std::fs::read(format!("{}.opt", save_b.display())).unwrap();
    assert_eq!(a_opt, b_opt, "q8 resume sidecar differs");
    // v2 sidecar really was exercised.
    assert!(teen6::opt_ckpt::load(&a_opt).unwrap().q8.is_some());

    let _ = std::fs::remove_file(&src);
    for p in [&save_a, &save_b] {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(format!("{}.opt", p.display()));
    }
}

#[test]
fn q8_learning_reduces_ce() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping q8 learning check");
        return;
    };
    let nh = 16;
    let layers = 2;
    let params = make_params(nh, layers, false);
    let exec = make_exec(nh, layers);
    let adam = AdamMoments::new_q8(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(5);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 1);
    let mut ces = Vec::new();
    for step in 0..200u64 {
        let (x, y) = if step % 2 == 0 {
            (b'a', b'b')
        } else {
            (b'b', b'a')
        };
        ces.push(eng.step_chunk(&[(x, y)], 1e-2, 10.0, true, step + 1)[0]);
    }
    let first: f32 = ces[..20].iter().sum::<f32>() / 20.0;
    let last: f32 = ces[180..].iter().sum::<f32>() / 20.0;
    eprintln!("q8 online CE first {first} last {last}");
    assert!(
        last < first * 0.95,
        "q8 online CE did not fall: {first} -> {last}"
    );
}

#[test]
fn q8_large_dispatch_roundtrip() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping large q8 dispatch");
        return;
    };
    let nh = 512;
    let layers = 4;
    let chunk = 4;
    let mut sm = SplitMix64::new(99);
    let params = Params::new_deep(nh, 64, layers, Rung::R0, true, &mut sm);
    let pc = params.param_count() as usize;
    let nb = pc.div_ceil(ADAM_Q8_BLOCK);
    assert!(nb > 65535, "test needs a 2-D q8 dispatch, nb = {nb}");
    let exec = make_exec(nh, layers);
    let mut adam = AdamMoments::new_q8(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(5);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
    assert_eq!(eng.q8_nblocks, nb);
    let xys: Vec<(u8, u8)> = (0..chunk)
        .map(|k| (b'a' + (k % 2) as u8, b'b' - (k % 2) as u8))
        .collect();
    let ces = eng.step_chunk(&xys, 1e-3, 100.0, true, chunk as u64);
    assert!(
        ces.iter().all(|c| c.is_finite() && *c > 0.0),
        "ces = {ces:?}"
    );
    let (_p2, _e2) = eng.sync_to_host(&mut adam);
    let q8 = adam.q8.as_ref().expect("q8 after large sync");
    assert_eq!(q8.param_count, pc);
    assert_eq!(q8.m_scales.len(), nb);
    assert_eq!(q8.m_codes.len(), nb * ADAM_Q8_BLOCK);
    assert_eq!(&eng.read_adam_q8(), q8);
    let (_m, v) = q8.dequantize();
    assert!(v.iter().all(|x| x.is_finite() && *x >= 0.0));
}

#[test]
fn q8_format_rejections() {
    // layers == 1 + int8 is a usage error before any GPU work.
    let src = tmp_path("reject-corpus");
    std::fs::write(&src, b"abracadabra\n").unwrap();
    let save = tmp_path("reject-save");
    let (cfg, mut deep) = train_cfg(&src, &save, 1, 1, AdamFormat::Int8, 4);
    deep.layers = 1;
    match teen6::gpu::driver::train_stream_gpu_ex(cfg, deep) {
        Err(teen6::gpu::driver::TrainFail::Usage(msg)) => {
            assert_eq!(
                msg,
                "--adam-state int8 requires --layers ≥ 2 (deep stack only)"
            );
        }
        Err(_) => panic!("wrong error class for layers=1 int8"),
        Ok(_) => panic!("layers=1 int8 was accepted"),
    }

    // A v2 q8 sidecar resumed with the fp32 option is a Load-class mismatch.
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping q8 resume format rejection");
        let _ = std::fs::remove_file(&src);
        return;
    }
    let nh = 16;
    let layers = 2;
    let slab = 8;
    let mut sm = SplitMix64::new(3);
    let params = Params::new_deep(nh, slab, layers, Rung::R0, false, &mut sm);
    let mut exec = make_exec(nh, layers);
    exec.n_tokens = 4;
    let meta = EvalMeta {
        heldout_start: 8,
        eval_shift: 14,
        seed_chain: 1,
        gen_seed: 0,
        runlog_digest: 0,
    };
    let save_path = tmp_path("reject-q8-resume");
    std::fs::write(&save_path, savefile::save(&params, &exec, &meta)).unwrap();
    let q8 = Q8AdamMoments::zeros(params.param_count() as usize);
    let opt = teen6::opt_ckpt::save_q8(4, 0, nh, slab, &q8, [0u32; 8], 0);
    std::fs::write(format!("{}.opt", save_path.display()), opt).unwrap();

    let mut cfg = TrainCfg {
        source: src.to_string_lossy().into_owned(),
        max_tokens: 4,
        heldout_frac: 0.1,
        hidden: nh,
        slab: slab as u32,
        eta_core: 1e-3,
        eta_out_factor: 100.0,
        seed: 42,
        matter_rung: MatterRung::R0,
        state_rung: StateRung::Fp32,
        save: None,
        save_every: None,
        keep_snapshots: 2,
        resume: Some(save_path.to_string_lossy().into_owned()),
        budget: 0,
        prompt_b: None,
        prompt_text: None,
        gen_temp: None,
        gen_seed: None,
    };
    cfg.max_tokens = 4;
    let deep = DeepOptions {
        layers,
        chunk: 1,
        mixed_rungs: false,
        adam_state: AdamFormat::Fp32,
        scan: false,
    };
    match teen6::gpu::driver::train_stream_gpu_ex(cfg, deep) {
        Err(teen6::gpu::driver::TrainFail::Load(msg)) => {
            assert!(msg.contains("adam-state"), "unexpected load error: {msg}");
        }
        Err(_) => panic!("wrong error class for q8 sidecar with fp32 option"),
        Ok(_) => panic!("q8 sidecar resumed as fp32"),
    }

    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&save);
    let _ = std::fs::remove_file(&save_path);
    let _ = std::fs::remove_file(format!("{}.opt", save_path.display()));
}
