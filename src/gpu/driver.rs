use crate::config::CE_DECAY;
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

/// The in-place training progress line (A): one \r-rewritten stderr row — percentage,
/// window CE, CE EMA, the measured tok/s rate and a floored-seconds ETA. Pure: takes the
/// observed tick state, returns the exact rendered line (pinned by tests/laws.rs
/// host_progress_line_format, so the wire format is a law, not an accident). The ETA is
/// NAN when the measured rate is ≤ 0 or non-finite (the driver passes NAN then; the line
/// renders `--:--:--`) — never a fake countdown.
pub fn progress_line(t: u64, target: u64, ce: f32, ce_ema: f32, rate: f64, eta_secs: f64) -> String {
    // percentage = trained/total · 100 — the driver's t/target law; f64 (f32 would lose
    // precision past 2^24 tokens).
    let pct = t as f64 * 100.0 / target as f64;
    // A1 rate law: eta is defined ONLY for a usable (> 0, finite) measured rate.
    let eta_str = if eta_secs.is_finite() && eta_secs >= 0.0 {
        let secs = eta_secs.floor() as u64; // round DOWN to whole seconds (never overpromise)
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        let s = secs % 60;
        format!("{h:02}:{m:02}:{s:02}") // h is unbounded (may exceed 99; {:02} is a MINIMUM width)
    } else {
        "--:--:--".to_string()
    };
    format!(
        "[train] {t}/{target} tok {pct:6.2}% ce {ce:.4} ema {ce_ema:.4} {rate:.1} tok/s eta {eta_str}"
    )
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
    let mut last_checked_tick: u64 = 0;
    // PROGRESS-LINE law (A): the most recent replay CE (the closure's per-row instrument;
    // the EMA is smoother but the line reports the raw window value) + the rate
    // accumulator — the previous tick's wall instant and token count. First tick: the
    // rate covers the WHOLE run from token 0 (last_tick_tokens starts at 0, instant at
    // wall start) — no divide-by-zero (elapsed > 0 holds by construction from Instant).
    let mut last_ce = f32::NAN;
    let mut last_tick_instant = std::time::Instant::now();
    let mut last_tick_tokens: u64 = 0;
    let mut last_rate: f64 = 0.0;
    // A1 CYCLE-FLUSH law: ONE flush of `want` rows consumes at most `want · cap`
    // draws, because every row's consumption (rb[264] actuals + rb[265] state tail)
    // is bounded by cap = param_count + n — the window the per-step
    // ensure_stream_window gate covers (draw_start + want < 2^32 with want = cap).
    // A flush whose worst-case envelope fits below the u32 ceiling from cursor 0 is
    // therefore ALWAYS lawful after a reseat, at ANY n:
    //     flush ≤ (2^32 − 1) / cap   (clamped to the legacy 32 and ≥ 1)
    // At every reviewed scale (n = 512: 1487…, n = 1024: 1489) this yields 32 — the
    // legacy flush size, byte-identical behavior, zero reseats below ~2.9 G cumulative
    // draws. Beyond n ≈ 8.2k the flush shrinks (the ONLY way a flush stays inside one
    // u32 cycle) and cycles reseat more often; the per-row engine math is
    // flush-size-independent (the deferred log holds up to 128 rows ≥ any flush).
    let cycle_flush: usize =
        (((1u64 << 32) - 1) / (ge.params_count + ge.n as u64)).min(32).max(1) as usize;

    while t < target {
        let flush = cycle_flush;
        let want = flush.min((target - t) as usize);
        let rows: u32 = want as u32;
        let xys: Vec<(u8, u8)> = (0..want)
            .map(|i| (corpus[(t + i as u64) as usize], corpus[(t + i as u64 + 1) as usize]))
            .collect();

        // A1 STREAM-WINDOW LAW: the rngd buffer is `cap = param_count + n` words (the
        // engine's own law at engine_step time is exactly this bound), so the window is
        // min(nblocks·16, cap) = cap EXACTLY (nblocks·16 ≥ cap always — the old 1 << 28
        // clamp TRUNCATED the window below consumption at param_count + n ≥ 2^28 — the
        // generation desync the SLICE-SPAN removal closes; see the slice-span design).
        let cap = ge.params_count + ge.n as u64;
        let nblocks = cap.div_ceil(16);
        let rng_w: u32 = u32::try_from((nblocks * 16).min(cap)).unwrap_or(1).max(1);

        // A1 STREAM-CYCLE LAW (the documented §A1 remedy, mechanized PER FLUSH): the
        // DEVICE stream is u32-addressable (the cursor slot rb[271], the u32 block
        // counter in every ChaCha derivation), so a flush whose EXACT worst-case
        // envelope `want · cap` would reach draw 2^32 must not start — RESTART the
        // stream at 0 with the SAME ChaCha8 key (set_rng_mirror reseats cursor + host
        // mirror + window; the block derivation (key, block index) is
        // position-invariant, so this preserves the cursor-lockstep determinism
        // bitwise — the save/load checkpoint path restarts the stream at exactly 0).
        // `want · cap < 2^32` was enforced by the cycle_flush sizing law above, so
        // after a reseat the flush is ALWAYS lawful (no mid-flush ceiling crossing is
        // possible: per-row consumption ≤ cap is the per-step gate's own definition).
        // The ensure_stream_window fail-fast stays as the per-step backstop.
        if ge.rng.true_draws() + (want as u64) * cap >= (1u64 << 32) {
            ge.set_rng_mirror(ge.key, 0);
        }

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
                // CE-EMA seed law: the accumulator starts NaN (the engine's
                // ce_decay_ema convention, model.rs), and NaN coalesces through
                // EMA*decay forever — so the FIRST row seeds the EMA directly
                // (bootstrap bias ~1/(1−CE_DECAY) ≈ 200 rows, invisible at the
                // 128-token tick cadence, and the progress line reports a real
                // EMA instead of NaN for the whole run).
                ce_ema = if ce_ema.is_nan() { ce } else { CE_DECAY * ce_ema + (1.0 - CE_DECAY) * ce };
                last_ce = ce;
                if online_last.len() == 1024 {
                    online_last.remove(0);
                }
                online_last.push(ce);
                let _ = i;
            };
            ge.replay_deferred_rows(0, rows as usize, t + 1, &y_tokens, &mut cb);
        }
        t += want as u64;

        let tokens_now = t;

        if tokens_now >= last_checked_tick + 128 {
            last_checked_tick = tokens_now;
            // PROGRESS-LINE law (A): rate = (tokens − last_tick_tokens)/elapsed — the
            // delta form, so rate is the TRUE marginal tok/s of the just-finished span.
            // First tick: last_tick_tokens = 0 ⇒ the rate covers the run from token 0.
            // Divide-by-zero guard: if elapsed ≤ 0 (cannot happen with a real clock, but
            // guard lawfully — e.g. mocked sub-microsecond ticks) REUSE the previous
            // rate instead of emitting ±inf/NaN.
            let elapsed_secs = last_tick_instant.elapsed().as_secs_f64();
            if elapsed_secs > 0.0 {
                last_rate = (tokens_now - last_tick_tokens) as f64 / elapsed_secs;
            }
            let eta_secs = if last_rate.is_finite() && last_rate > 0.0 {
                (target - tokens_now) as f64 / last_rate
            } else {
                f64::NAN
            };
            eprint!("\r{}", progress_line(
                tokens_now,
                target,
                last_ce,
                ce_ema,
                last_rate,
                eta_secs,
            ));
            last_tick_instant = std::time::Instant::now();
            last_tick_tokens = tokens_now;
            if let Some(base) = save_path.as_ref() {
                if save_every > 0 && tokens_now % save_every.max(1) == 0 {
                    let (p_f, e_f) = ge.sync_to_host(&mut adam);
                    let bytes = crate::savefile::save(&p_f, &e_f, &crate::savefile::EvalMeta {
                        heldout_start: cut,
                        eval_shift: 14,
                        seed_chain: seed,
                        gen_seed: 0,
                        runlog_digest: 0,
                    });
                    let _ = std::fs::write(format!("{base}.snap{tokens_now}"), &bytes);
                }
            }
        }
    }

    // PROGRESS-LINE law: the \r-rewritten line must be TERMINATED with a newline so the
    // final report (and everything after) starts on a fresh line.
    eprintln!();

    let (params_f, exec_f) = ge.sync_to_host(&mut adam);

    if let Some(path) = save_path.as_ref() {
        let meta = crate::savefile::EvalMeta {
            heldout_start: cut,
            eval_shift: 14,
            seed_chain: seed,
            gen_seed: 0,
            runlog_digest: 0,
        };
        let bytes = crate::savefile::save(&params_f, &exec_f, &meta);
        let _ = std::fs::write(path, &bytes);
    }

    let mean = (online_sum / online_n.max(1) as f64) as f32;
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let tok_per_sec = if wall_secs > 0.0 { target as f64 / wall_secs } else { 0.0 };

    crate::config::TrainReport {
        tokens: target,
        ce_window: mean as f64,
        wall_secs,
        tok_per_sec,
        h1: Some(h1),
        h2: Some(h2),
        // PROGRESS-LINE law: the run is COMPLETE here — 100 %, eta 0.
        pct: 100.0,
        eta_secs: 0.0,
    }
}
