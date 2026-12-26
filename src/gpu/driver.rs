use crate::gpu::engine::GpuEngine;
use crate::gpu::Gpu;
use crate::matter::Rung;
use crate::model::{AdamMoments, Exec, Params, param_count};
use crate::state_matter::StateMatter;
use crate::u::{ChaCha8, SplitMix64};

pub enum TrainFail {
    NoAdapter,
    Load(String),
    Io(std::io::Error),
}

pub fn train_stream_gpu(cfg: crate::config::TrainCfg) -> Result<crate::config::TrainReport, TrainFail> {
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        return Err(TrainFail::NoAdapter);
    };
    let source = match std::fs::read(&cfg.source) {
        Ok(bytes) => bytes,
        Err(e) => return Err(TrainFail::Io(e)),
    };
    Ok(train_run(gpu, cfg, &source))
}

fn train_run(gpu: Gpu, cfg: crate::config::TrainCfg, corpus: &[u8]) -> crate::config::TrainReport {
    let wall_start = std::time::Instant::now();

    let nh: usize = if cfg.hidden > 0 { cfg.hidden } else { 512 };
    let slab: usize = if cfg.slab > 0 { cfg.slab as usize } else { 64 };
    let max_tokens: u64 = cfg.max_tokens.max(1);
    let heldout_frac: f64 = cfg.heldout_frac;
    let eta_core: f32 = if cfg.eta_core.is_finite() && cfg.eta_core > 0.0 {
        cfg.eta_core as f32
    } else {
        1e-4
    };
    let eta_out_factor: f32 = if cfg.eta_out_factor.is_finite() && cfg.eta_out_factor > 0.0 {
        cfg.eta_out_factor as f32
    } else {
        100.0
    };
    let seed: u64 = cfg.seed;
    let softcap: bool = true;
    let save_path: Option<std::string::String> = cfg.save.clone();
    let save_every: u64 = cfg.save_every.unwrap_or(0);
    let matter_rung: Rung = match cfg.matter_rung {
        crate::config::MatterRung::R1 => Rung::R1,
        crate::config::MatterRung::R2 => Rung::R2,
        crate::config::MatterRung::R0 => Rung::R0,
    };
    let state_rung: StateMatter = match cfg.state_rung {
        crate::config::StateRung::Fp16 => StateMatter::Fp16Sr,
        crate::config::StateRung::Int8 => StateMatter::Int8Sr,
        crate::config::StateRung::Fp32 => StateMatter::Fp32,
    };

    let cut: usize = ((corpus.len().max(2) as f64) * (1.0 - heldout_frac.clamp(0.0, 0.999999))) as usize;
    let cut = cut.min(corpus.len().saturating_sub(1)).max(1);
    let held_slice = &corpus[cut..];
    let h1 = crate::vbytes::h1_unigram(held_slice);
    let h2 = crate::vbytes::h2_bigram(held_slice);

    let mut sm = SplitMix64::new(seed);
    let mut params = Params::new(nh, slab, matter_rung, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = Exec::new(nh, 14);
    exec.state = state_rung;
    exec.weight_rung = matter_rung;
    let np = param_count(nh);
    let mut adam = AdamMoments::new(np);
    let step_rng = &mut ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge = GpuEngine::new(gpu, &params, &exec, &adam, step_rng);

    let train_len = corpus.len().saturating_sub(1);
    let target: u64 = (train_len as u64).min(max_tokens);

    let mut online_sum = 0.0f64;
    let mut online_n: u64 = 0;
    let mut ce_ema = f32::NAN;
    let mut online_last: Vec<f32> = Vec::with_capacity(1024);
    let mut t: u64 = 0;
    let mut h_state: Vec<f32> = vec![0.0; nh];
    let mut held_cursor: usize = 0;
    let mut last_checked_tick: u64 = 0;
    let mut sum_h1 = 0.0f64;
    let mut n_h1 = 0usize;

    while t < target {
        let flush = 32usize;
        let want = flush.min((target - t) as usize);
        let rows: u32 = want as u32;
        let xys: Vec<(u8, u8)> = (0..want)
            .map(|i| (corpus[(t + i as u64) as usize], corpus[(t + i as u64 + 1) as usize]))
            .collect();

        let cap = ge.params_count + ge.n as u64;
        let nblocks = cap.div_ceil(16);
        let rng_w = (u32::try_from(nblocks * 16).unwrap_or(1 << 20)).min(cap.min(1 << 28) as u32).max(1);

        for (i, (x_t, x_t1)) in xys.iter().enumerate() {
            ge.engine_step_deferred(
                crate::matter::WritebackRule::SR,
                softcap,
                eta_core,
                eta_out_factor,
                *x_t,
                *x_t1,
                (t + 1 + i as u64) as u64,
                i as u32,
                rng_w,
            );
        }

        let y_tokens: Vec<u8> = xys.iter().map(|r| r.1).collect();
        {
            let mut cb = |i: usize, ce: f32| {
                online_sum += ce as f64;
                online_n += 1;
                ce_ema = if ce_ema.is_nan() {
                    ce
                } else {
                    0.995 * ce_ema + 0.005 * ce
                };
                if online_last.len() == 1024 {
                    online_last.remove(0);
                }
                online_last.push(ce);
                let _ = i;
            };
            ge.replay_deferred_rows(0, rows as usize, t + 1, &y_tokens, &mut cb);
        }
        t += want as u64;

        let ce_window_now = if online_last.is_empty() {
            online_sum / (online_n.max(1) as f64)
        } else {
            (online_last.iter().sum::<f32>() / online_last.len() as f32) as f64
        };

        if (t % 128) == 0 && held_cursor < held_slice.len() {
            let end = (held_cursor + flush.max(held_slice.len() / 8)).min(held_slice.len());
            let mut h = h_state.clone();
            for &b in &held_slice[held_cursor..end] {
                let ce = crate::eval::forward_ce(&params, &h, b, b);
                sum_h1 += ce as f64;
                n_h1 += 1;
                h = crate::eval::next_state(&params, &h, b);
            }
            h_state = h;
            held_cursor = end;
        }

        let tokens_now = t;

        if tokens_now >= last_checked_tick + 128 {
            last_checked_tick = tokens_now;
            if let Some(base) = save_path.as_ref() {
                if save_every > 0 && tokens_now % save_every.max(1) == 0 {
                    let (p_f, e_f) = ge.sync_to_host(&mut adam);
                    let bytes = crate::savefile::save(&p_f, &e_f, &crate::savefile::EvalMeta {
                        heldout_start: cut,
                        eval_shift: 14,
                        seed_chain: seed,
                        gen_seed: 0,
                        runlog_digest: 0,
                    }, &adam);
                    let _ = std::fs::write(format!("{base}.snap{tokens_now}"), &bytes);
                }
            }
        }
        let _ = ce_window_now;
    }

    let (params_f, exec_f) = ge.sync_to_host(&mut adam);

    if let Some(path) = save_path.as_ref() {
        let meta = crate::savefile::EvalMeta {
            heldout_start: cut,
            eval_shift: 14,
            seed_chain: seed,
            gen_seed: 0,
            runlog_digest: 0,
        };
        let bytes = crate::savefile::save(&params_f, &exec_f, &meta, &adam);
        let _ = std::fs::write(path, &bytes);
    }

    let l1_now: f32 = params_f.w_out.dequant_all().iter().map(|x: &f32| x.abs()).sum::<f32>() / 1.0;

    let mean = (online_sum / online_n.max(1) as f64) as f32;
    let last_window = if online_last.is_empty() {
        mean
    } else {
        online_last.iter().sum::<f32>() / online_last.len() as f32
    };
    let _ = (l1_now, last_window, sum_h1, n_h1, ce_ema);
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let tok_per_sec = if wall_secs > 0.0 { target as f64 / wall_secs } else { 0.0 };

    crate::config::TrainReport {
        tokens: target,
        ce_window: mean as f64,
        wall_secs,
        tok_per_sec,
        h1: Some(h1),
        h2: Some(h2),
    }
}
