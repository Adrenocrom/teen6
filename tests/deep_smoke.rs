use teen6::gpu::deep_engine::DeepGpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::Rung;
use teen6::model::{AdamMoments, Exec, Params};
use teen6::savefile::{self, EvalMeta};
use teen6::u::{ChaCha8, SplitMix64};

fn make_params(nh: usize, layers: usize, mixed: bool) -> Params {
    let mut sm = SplitMix64::new(1234);
    Params::new_deep(nh, 8, layers, Rung::R0, mixed, &mut sm)
}

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn deep_host_forward_and_save_roundtrip() {
    let nh = 16;
    let layers = 3;
    let params = make_params(nh, layers, true);
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let states = vec![vec![0.0f32; nh]; layers];
    let (new_states, logits) =
        teen6::eval::deep_forward(params.deep.as_ref().unwrap(), &states, b'a');
    assert_eq!(new_states.len(), layers);
    assert_eq!(logits.len(), 256);
    assert!(logits.iter().all(|v| v.is_finite()));
    let meta = EvalMeta {
        heldout_start: 10,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    };
    let bytes = savefile::save(&params, &exec, &meta);
    assert_eq!(savefile::peek_layers(&bytes).unwrap(), Some(layers));
    let (p2, e2, m2) = savefile::load(&bytes).unwrap();
    assert_eq!(p2.layers, layers);
    assert!(p2.deep.is_some());
    assert_eq!(e2.h_layers.len(), layers);
    assert_eq!(m2.heldout_start, 10);
    let d1 = params.deep.as_ref().unwrap();
    let d2 = p2.deep.as_ref().unwrap();
    assert_eq!(d1.embed.codes, d2.embed.codes);
    assert_eq!(d1.blocks[1].w_rec_g.codes, d2.blocks[1].w_rec_g.codes);
    assert_eq!(d1.w_out.codes, d2.w_out.codes);
    assert_eq!(d1.blocks[2].norm_g, d2.blocks[2].norm_g);
}

#[test]
fn deep_gpu_forward_matches_host() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping deep GPU parity");
        return;
    };
    let nh = 16;
    let layers = 2;
    let params = make_params(nh, layers, false);
    let deep = params.deep.as_ref().unwrap();
    let states = vec![vec![0.0f32; nh]; layers];
    let host_ce = teen6::eval::deep_forward_ce(deep, &states, b'a', b'b');
    let (host_states, _) = teen6::eval::deep_forward(deep, &states, b'a');
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = states.clone();
    exec.h_q_layers = vec![Vec::new(); layers];
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(7);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 1);
    let ces = eng.step_chunk(&[(b'a', b'b')], 0.0, 0.0, false, 1);
    assert!(
        (ces[0] - host_ce).abs() < 2e-3,
        "gpu {} vs host {host_ce}",
        ces[0]
    );
    let mut h_w = Vec::new();
    eng.gpu
        .read_ranges(&mut [(&eng.b_h_state, 0, layers * nh, &mut h_w)]);
    let mut max_dh: f32 = 0.0;
    for l in 0..layers {
        for i in 0..nh {
            let gv = f32::from_bits(h_w[l * nh + i]);
            max_dh = max_dh.max((gv - host_states[l][i]).abs());
        }
    }
    assert!(max_dh < 1e-4, "state diff {max_dh}");
}

fn tmp_path(tag: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!(
        "teen6-deep-{tag}-{}-{:?}",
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
    mixed: bool,
    max_tokens: u64,
) -> (teen6::config::TrainCfg, teen6::config::DeepOptions) {
    (
        teen6::config::TrainCfg {
            source: source.to_string_lossy().into_owned(),
            max_tokens,
            heldout_frac: 0.1,
            hidden: 16,
            slab: 8,
            eta_core: 1e-3,
            eta_out_factor: 100.0,
            seed: 42,
            matter_rung: teen6::config::MatterRung::R0,
            state_rung: teen6::config::StateRung::Fp32,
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
        teen6::config::DeepOptions {
            layers,
            chunk,
            mixed_rungs: mixed,
            adam_state: teen6::config::AdamFormat::Fp32,
            scan: false,
        },
    )
}

#[test]
fn deep_train_save_eval_gen_resume() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping deep train");
        return;
    }
    let src = tmp_path("corpus");
    let mut corpus = Vec::new();
    for _ in 0..64 {
        corpus.extend_from_slice(b"abracadabra\n");
    }
    std::fs::write(&src, &corpus).unwrap();
    let save = tmp_path("run");
    let (cfg, deep) = train_cfg(&src, &save, 2, 4, true, 48);
    let rep = match teen6::gpu::driver::train_stream_gpu_ex(cfg, deep) {
        Ok(r) => r,
        Err(_) => panic!("deep train failed"),
    };
    assert_eq!(rep.tokens, 48);
    assert!(rep.ce_window.is_finite());
    let bytes = std::fs::read(&save).unwrap();
    let (params, exec, _meta) = savefile::load(&bytes).unwrap();
    assert_eq!(params.layers, 2);
    let d = params.deep.as_ref().unwrap();
    assert!(d.mixed_rungs);
    assert_eq!(d.embed.rung, Rung::R0);
    assert_eq!(d.blocks[0].w_in_c.rung, Rung::R1);
    assert_eq!(d.w_out.rung, Rung::R0);
    assert_eq!(exec.h_layers.len(), 2);
    // Host eval/gen walk the deep stack.
    let held = &corpus[corpus.len() / 2..];
    let h1 = teen6::vbytes::h1_unigram(held);
    let ticks = teen6::eval::deep_heldout_protocol(d, held, 4, h1);
    assert!(!ticks.is_empty());
    let out = teen6::gen::deep_generate(d, b"ab", 8, false, None, 1);
    assert_eq!(out.len(), 8);
    // Resume for 16 more tokens.
    let (mut cfg2, deep2) = train_cfg(&src, &save, 2, 4, true, 16);
    cfg2.resume = Some(save.to_string_lossy().into_owned());
    let rep2 = match teen6::gpu::driver::train_stream_gpu_ex(cfg2, deep2) {
        Ok(r) => r,
        Err(_) => panic!("deep resume failed"),
    };
    assert_eq!(rep2.tokens, 64);
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&save);
    let _ = std::fs::remove_file(format!("{}.opt", save.display()));
}

#[test]
fn deep_gpu_learning_reduces_ce() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping deep learning check");
        return;
    };
    let nh = 16;
    let layers = 2;
    let params = make_params(nh, layers, false);
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let adam = AdamMoments::new(params.param_count());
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
    eprintln!("online CE first {first} last {last}");
    assert!(
        last < first * 0.9,
        "online CE did not fall: {first} -> {last}"
    );
}

#[test]
fn deep_gpu_chunked_learning_reduces_ce() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping deep chunked learning check");
        return;
    };
    let nh = 16;
    let layers = 2;
    let params = make_params(nh, layers, false);
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(6);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 4);
    let mut ces = Vec::new();
    for c in 0..60u64 {
        let mut xys = Vec::new();
        for k in 0..4u64 {
            let step = c * 4 + k;
            xys.push(if step % 2 == 0 {
                (b'a', b'b')
            } else {
                (b'b', b'a')
            });
        }
        ces.extend(eng.step_chunk(&xys, 1e-2, 10.0, true, c * 4 + 4));
    }
    let first: f32 = ces[..20].iter().sum::<f32>() / 20.0;
    let last: f32 = ces[ces.len() - 20..].iter().sum::<f32>() / 20.0;
    eprintln!("chunked CE first {first} last {last}");
    assert!(
        last < first * 0.9,
        "chunked CE did not fall: {first} -> {last}"
    );
}

fn state_len_of(state: teen6::state_matter::StateMatter, nh: usize) -> usize {
    match state {
        teen6::state_matter::StateMatter::Fp32 => 0,
        teen6::state_matter::StateMatter::Fp16Sr => 2 * nh,
        teen6::state_matter::StateMatter::Int8Sr => nh + (nh + 63) / 64,
    }
}

#[test]
fn deep_state_rungs_roundtrip() {
    let _guard = gpu_guard();
    for state in [
        teen6::state_matter::StateMatter::Fp16Sr,
        teen6::state_matter::StateMatter::Int8Sr,
    ] {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            eprintln!("no adapter; skipping deep state rungs");
            return;
        };
        let nh = 15;
        let layers = 2;
        let params = make_params(nh, layers, false);
        let mut exec = Exec::new(nh, 14);
        exec.state = state;
        exec.h_layers = vec![vec![0.0; nh]; layers];
        exec.h_q_layers = vec![vec![0u8; state_len_of(state, nh)]; layers];
        let adam = AdamMoments::new(params.param_count());
        let mut rng = ChaCha8::from_u64_seed(11);
        let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 2);
        let ces = eng.step_chunk(&[(b'a', b'b'), (b'b', b'c')], 1e-3, 10.0, true, 2);
        assert!(ces.iter().all(|c| c.is_finite()));
        let mut adam2 = AdamMoments::new(params.param_count());
        let (p2, e2) = eng.sync_to_host(&mut adam2);
        assert_eq!(e2.h_q_layers.len(), layers);
        for hq in &e2.h_q_layers {
            assert_eq!(hq.len(), state_len_of(state, nh));
        }
        let meta = EvalMeta {
            heldout_start: 10,
            eval_shift: 14,
            seed_chain: 7,
            gen_seed: 0,
            runlog_digest: 0,
        };
        let bytes = savefile::save(&p2, &e2, &meta);
        assert_eq!(bytes.len() as u64, savefile::model_len(&p2, &e2, &meta));
        let (p3, e3, _) = savefile::load(&bytes).unwrap();
        assert_eq!(p3.layers, layers);
        assert_eq!(e3.h_q_layers.len(), layers);
        for hq in &e3.h_q_layers {
            assert_eq!(hq.len(), state_len_of(state, nh));
        }
        assert!(e3.h_layers.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn deep_r1_r2_rungs_run() {
    let _guard = gpu_guard();
    for rung in [Rung::R1, Rung::R2] {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            eprintln!("no adapter; skipping deep R1/R2");
            return;
        };
        let nh = 16;
        let layers = 2;
        let mut sm = SplitMix64::new(21);
        let params = Params::new_deep(nh, 8, layers, rung, false, &mut sm);
        let mut exec = Exec::new(nh, 14);
        exec.state = teen6::state_matter::StateMatter::Fp32;
        exec.h_layers = vec![vec![0.0; nh]; layers];
        exec.h_q_layers = vec![Vec::new(); layers];
        let adam = AdamMoments::new(params.param_count());
        let mut rng = ChaCha8::from_u64_seed(22);
        let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 1);
        for step in 0..4u64 {
            let ces = eng.step_chunk(&[(b'a', b'b')], 1e-3, 10.0, true, step + 1);
            assert!(ces[0].is_finite(), "rung {rung:?} step {step}");
        }
        let mut adam2 = AdamMoments::new(params.param_count());
        let (p2, e2) = eng.sync_to_host(&mut adam2);
        let d = p2.deep.as_ref().unwrap();
        assert_eq!(d.blocks[0].w_in_c.rung, rung);
        assert_eq!(d.embed.rung, rung);
        let meta = EvalMeta {
            heldout_start: 10,
            eval_shift: 14,
            seed_chain: 7,
            gen_seed: 0,
            runlog_digest: 0,
        };
        let bytes = savefile::save(&p2, &e2, &meta);
        let (p3, _, _) = savefile::load(&bytes).unwrap();
        assert_eq!(p3.deep.as_ref().unwrap().blocks[1].w_rec_g.rung, rung);
    }
}

#[test]
fn deep_resume_is_byte_identical() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping deep resume identity");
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
    let (cfg_a, deep_a) = train_cfg(&src, &save_a, 2, 4, false, 32);
    let _ = teen6::gpu::driver::train_stream_gpu_ex(cfg_a, deep_a);
    let (mut cfg_b, deep_b) = train_cfg(&src, &save_b, 2, 4, false, 16);
    let _ = teen6::gpu::driver::train_stream_gpu_ex(cfg_b.clone(), deep_b);
    cfg_b.resume = Some(save_b.to_string_lossy().into_owned());
    cfg_b.max_tokens = 16;
    let _ = teen6::gpu::driver::train_stream_gpu_ex(cfg_b, deep_b);
    let a = std::fs::read(&save_a).unwrap();
    let b = std::fs::read(&save_b).unwrap();
    assert_eq!(a, b, "deep resume savefile differs");
    let a_opt = std::fs::read(format!("{}.opt", save_a.display())).unwrap();
    let b_opt = std::fs::read(format!("{}.opt", save_b.display())).unwrap();
    assert_eq!(a_opt, b_opt, "deep resume sidecar differs");
    let _ = std::fs::remove_file(&src);
    for p in [&save_a, &save_b] {
        let _ = std::fs::remove_file(p);
        let _ = std::fs::remove_file(format!("{}.opt", p.display()));
    }
}

#[test]
fn legacy_still_roundtrips() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping legacy smoke");
        return;
    }
    let src = tmp_path("legacy-corpus");
    let mut corpus = Vec::new();
    for _ in 0..16 {
        corpus.extend_from_slice(b"abracadabra\n");
    }
    std::fs::write(&src, &corpus).unwrap();
    let save = tmp_path("legacy-run");
    let (cfg, _deep) = train_cfg(&src, &save, 1, 1, false, 16);
    let _ = teen6::gpu::driver::train_stream_gpu(cfg);
    let bytes = std::fs::read(&save).unwrap();
    let (params, exec, meta) = savefile::load(&bytes).unwrap();
    assert_eq!(params.layers, 1);
    assert!(params.deep.is_none());
    assert_eq!(
        bytes.len() as u64,
        savefile::model_len(&params, &exec, &meta)
    );
    let bytes2 = savefile::save(&params, &exec, &meta);
    assert_eq!(bytes, bytes2, "legacy save/load/save is not byte-identical");
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&save);
    let _ = std::fs::remove_file(format!("{}.opt", save.display()));
}

#[test]
fn deep_gpu_smoke() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping deep GPU smoke");
        return;
    };
    let nh = 16;
    let layers = 2;
    let params = make_params(nh, layers, false);
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(99);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 2);
    let ces = eng.step_chunk(&[(b'a', b'b'), (b'b', b'c')], 1e-3, 100.0, true, 1);
    assert_eq!(ces.len(), 2);
    assert!(
        ces.iter().all(|c| c.is_finite() && *c > 0.0),
        "ces = {ces:?}"
    );
    let mut adam2 = AdamMoments::new(params.param_count());
    let (p2, e2) = eng.sync_to_host(&mut adam2);
    assert_eq!(p2.layers, layers);
    assert_eq!(e2.h_layers.len(), layers);
    assert!(e2.h_layers.iter().flatten().all(|v| v.is_finite()));
    let meta = EvalMeta {
        heldout_start: 10,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    };
    let bytes = savefile::save(&p2, &e2, &meta);
    let (p3, e3, _) = savefile::load(&bytes).unwrap();
    assert_eq!(p3.layers, layers);
    assert_eq!(e3.h_layers.len(), layers);
}
