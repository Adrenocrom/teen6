use teen6::gpu::deep_engine::DeepGpuEngine;
use teen6::gpu::deep_pack;
use teen6::gpu::Gpu;
use teen6::matter::Rung;
use teen6::model::{AdamMoments, Exec, Params};
use teen6::u::{f16_to_f32, fp8_e4m3_encode, ChaCha8, SplitMix64};

static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_guard() -> std::sync::MutexGuard<'static, ()> {
    GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn check_forward(nh: usize, layers: usize, steps: usize) {
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping");
        return;
    };
    let mut sm = SplitMix64::new(1234);
    let params = Params::new_deep(nh, 8, layers, Rung::R0, false, &mut sm);
    let deep = params.deep.as_ref().unwrap();
    let mut host_states = vec![vec![0.0f32; nh]; layers];
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = host_states.clone();
    exec.h_q_layers = vec![Vec::new(); layers];
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(7);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 1);
    for step in 0..steps {
        let (s, _) = teen6::eval::deep_forward(deep, &host_states, b'a');
        host_states = s;
        let _ = eng.step_chunk(&[(b'a', b'b')], 0.0, 0.0, false, step as u64 + 1);
    }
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
    eprintln!("n{nh} l{layers} steps{steps} max state diff {max_dh}");
    assert!(max_dh < 1e-4, "state diff {max_dh}");
}

#[test]
fn deep_forward_parity_n128() {
    let _guard = gpu_guard();
    check_forward(128, 2, 1);
}

#[test]
fn deep_forward_parity_n1024() {
    let _guard = gpu_guard();
    check_forward(1024, 2, 3);
}

#[test]
fn deep_r1_alpha_matches_post_adam_rows() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping");
        return;
    };
    let nh = 16;
    let layers = 2;
    let slab = 8;
    let mut sm = SplitMix64::new(21);
    let params = Params::new_deep(nh, slab, layers, Rung::R1, false, &mut sm);
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(22);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 1);
    let _ = eng.step_chunk(&[(b'a', b'b')], 1e-3, 10.0, true, 1);
    let layout = deep_pack::build_layout(params.deep.as_ref().unwrap());
    let mut w_w = Vec::new();
    let mut a_w = Vec::new();
    eng.gpu.read_ranges(&mut [
        (&eng.b_w, 0, layout.param_count, &mut w_w),
        (&eng.b_alpha, 0, layout.alpha_bytes.div_ceil(4), &mut a_w),
    ]);
    let w: Vec<f32> = w_w.iter().map(|&x| f32::from_bits(x)).collect();
    let mut alpha = Vec::with_capacity(a_w.len() * 4);
    for word in &a_w {
        alpha.extend_from_slice(&word.to_le_bytes());
    }
    let mut bad = 0usize;
    for t in &layout.tensors {
        if t.rung != Rung::R1 {
            continue;
        }
        for r in 0..t.rows {
            for s in 0..t.nslab {
                let lo = s * t.slab;
                let hi = (lo + t.slab).min(t.cols);
                let mut mx: f32 = 0.0;
                for j in lo..hi {
                    mx = mx.max(w[t.scratch_off + r * t.cols + j].abs());
                }
                let want = fp8_e4m3_encode(mx / 127.0);
                let got = alpha[t.alpha_byte_off + r * t.nslab + s];
                if want != got {
                    bad += 1;
                    if bad < 10 {
                        eprintln!(
                            "alpha mismatch tid {} row {r} slab {s}: want {want} got {got} mx {mx}",
                            t.scratch_off
                        );
                    }
                }
            }
        }
    }
    eprintln!("alpha mismatches: {bad}");
    assert_eq!(bad, 0, "alpha writeback lost updates");
}

#[test]
fn deep_four_layer_512_runs() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping");
        return;
    };
    let nh = 512;
    let layers = 4;
    let chunk = 16;
    let mut sm = SplitMix64::new(99);
    let params = Params::new_deep(nh, 64, layers, Rung::R0, true, &mut sm);
    assert_eq!(
        params.param_count(),
        teen6::model::deep_param_count(nh, layers)
    );
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(5);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, chunk);
    let mut xys = Vec::new();
    for k in 0..chunk {
        xys.push((b'a' + (k % 2) as u8, b'b' - (k % 2) as u8));
    }
    for step in 0..2u64 {
        let ces = eng.step_chunk(&xys, 1e-3, 100.0, true, step * chunk as u64 + chunk as u64);
        assert_eq!(ces.len(), chunk);
        assert!(
            ces.iter().all(|c| c.is_finite() && *c > 0.0),
            "ces = {ces:?}"
        );
    }
    let mut adam2 = AdamMoments::new(params.param_count());
    let (p2, e2) = eng.sync_to_host(&mut adam2);
    assert_eq!(p2.layers, layers);
    assert!(e2.h_layers.iter().flatten().all(|v| v.is_finite()));
    let d = p2.deep.as_ref().unwrap();
    assert_eq!(d.embed.rung, Rung::R0);
    assert_eq!(d.blocks[0].w_in_c.rung, Rung::R1);
    assert_eq!(d.w_out.rung, Rung::R0);
}

#[test]
fn deep_four_layer_512_driver_runs() {
    let _guard = gpu_guard();
    if pollster::block_on(Gpu::try_new()).is_none() {
        eprintln!("no adapter; skipping");
        return;
    }
    let mut src = std::env::temp_dir();
    src.push(format!("teen6-deep4-src-{}", std::process::id()));
    let mut save = std::env::temp_dir();
    save.push(format!("teen6-deep4-save-{}", std::process::id()));
    let mut corpus = Vec::new();
    for _ in 0..16 {
        corpus.extend_from_slice(b"abracadabra\n");
    }
    std::fs::write(&src, &corpus).unwrap();
    let cfg = teen6::config::TrainCfg {
        source: src.to_string_lossy().into_owned(),
        max_tokens: 32,
        heldout_frac: 0.1,
        hidden: 512,
        slab: 64,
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
    };
    let deep = teen6::config::DeepOptions {
        layers: 4,
        chunk: 16,
        mixed_rungs: true,
        adam_state: teen6::config::AdamFormat::Fp32,
        scan: false,
    };
    let rep = match teen6::gpu::driver::train_stream_gpu_ex(cfg, deep) {
        Ok(r) => r,
        Err(_) => panic!("deep 4x512 train failed"),
    };
    assert_eq!(rep.tokens, 32);
    assert!(rep.ce_window.is_finite());
    let bytes = std::fs::read(&save).unwrap();
    let (params, exec, _) = teen6::savefile::load(&bytes).unwrap();
    assert_eq!(params.layers, 4);
    assert_eq!(exec.h_layers.len(), 4);
    let d = params.deep.as_ref().unwrap();
    assert_eq!(d.embed.rung, Rung::R0);
    assert_eq!(d.blocks[0].w_in_c.rung, Rung::R1);
    let _ = std::fs::remove_file(&src);
    let _ = std::fs::remove_file(&save);
    let _ = std::fs::remove_file(format!("{}.opt", save.display()));
}

#[test]
fn deep_state_hq_matches_h_state() {
    let _guard = gpu_guard();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        eprintln!("no adapter; skipping");
        return;
    };
    let nh = 15;
    let layers = 2;
    let mut sm = SplitMix64::new(11);
    let params = Params::new_deep(nh, 8, layers, Rung::R0, false, &mut sm);
    let mut exec = Exec::new(nh, 14);
    exec.state = teen6::state_matter::StateMatter::Fp16Sr;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![vec![0u8; 2 * nh]; layers];
    let adam = AdamMoments::new(params.param_count());
    let mut rng = ChaCha8::from_u64_seed(11);
    let mut eng = DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 1);
    let _ = eng.step_chunk(&[(b'a', b'b')], 1e-3, 10.0, true, 1);
    let mut h_w = Vec::new();
    let mut hq_w = Vec::new();
    let state_words = (2 * nh).div_ceil(4);
    eng.gpu.read_ranges(&mut [
        (&eng.b_h_state, 0, layers * nh, &mut h_w),
        (&eng.b_hq, 0, layers * state_words, &mut hq_w),
    ]);
    let mut hq = Vec::with_capacity(hq_w.len() * 4);
    for word in &hq_w {
        hq.extend_from_slice(&word.to_le_bytes());
    }
    let stride = 2 * nh;
    let mut worst: f32 = 0.0;
    for l in 0..layers {
        for i in 0..nh {
            let h = f32::from_bits(h_w[l * nh + i]);
            let off = l * stride + 2 * i;
            let code = u16::from_le_bytes([hq[off], hq[off + 1]]);
            let deq = f16_to_f32(code);
            let err = (deq - h).abs();
            worst = worst.max(err);
            assert!(
                err <= 1e-2 * h.abs().max(1.0),
                "layer {l} i {i}: h {h} hq {deq} (code {code:#06x})"
            );
        }
    }
    eprintln!("state hq worst abs err {worst}");
}
