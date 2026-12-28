use crate::config::{AdamFormat, CE_DECAY};
use crate::gpu::engine::GpuEngine;
use crate::gpu::Gpu;
use crate::matter::Rung;
use crate::model::{param_count, AdamMoments, Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::{ChaCha8, SplitMix64};

use crate::savefile::MAX_LAWFUL_NH;


pub enum TrainFail {
    NoAdapter,
    Load(String),
    Io(std::io::Error),
    Usage(String),
}

pub fn progress_line(
    t: u64,
    target: u64,
    ce: f32,
    ce_ema: f32,
    rate: f64,
    eta_secs: f64,
) -> String {
    let pct = t as f64 * 100.0 / target as f64;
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

pub fn train_stream_gpu(
    cfg: crate::config::TrainCfg,
) -> Result<crate::config::TrainReport, TrainFail> {
    train_stream_gpu_ex(cfg, crate::config::DeepOptions::default())
}

pub fn train_stream_gpu_ex(
    cfg: crate::config::TrainCfg,
    deep: crate::config::DeepOptions,
) -> Result<crate::config::TrainReport, TrainFail> {
    if deep.layers == 0 || deep.layers > 64 {
        return Err(TrainFail::Usage(format!(
            "--layers: must be in 1..=64 (a stack of minGRU blocks); got {}",
            deep.layers
        )));
    }
    if deep.chunk == 0 || deep.chunk > 4096 {
        return Err(TrainFail::Usage(format!(
            "--chunk: must be in 1..=4096 (bytes per BPTT chunk/update); got {}",
            deep.chunk
        )));
    }
    if deep.adam_state == AdamFormat::Int8 && deep.layers == 1 {
        return Err(TrainFail::Usage(
            "--adam-state int8 requires --layers ≥ 2 (deep stack only)".to_string(),
        ));
    }
    if deep.layers == 1 && (deep.chunk > 1 || deep.mixed_rungs) {
        return Err(TrainFail::Usage(
            "--chunk > 1 and --mixed-rungs require --layers ≥ 2 (the deep pre-RMSNorm residual stack)"
                .to_string(),
        ));
    }
    if deep.scan && deep.layers == 1 {
        return Err(TrainFail::Usage(
            "--scan requires --layers ≥ 2 (the scan-compatible deep stack)".to_string(),
        ));
    }
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        return Err(TrainFail::NoAdapter);
    };
    let source = match std::fs::read(&cfg.source) {
        Ok(bytes) => bytes,
        Err(e) => return Err(TrainFail::Io(e)),
    };
    let mut is_deep = deep.layers > 1;
    if !is_deep {
        if let Some(path) = cfg.resume.as_ref() {
            if let Ok(bytes) = std::fs::read(path) {
                if matches!(crate::savefile::peek_layers(&bytes), Ok(Some(_))) {
                    is_deep = true;
                }
            }
        }
    }
    if is_deep {
        return crate::gpu::deep_driver::train_stream_gpu_deep(gpu, cfg, deep, &source);
    }
    train_run(gpu, cfg, &source)
}

pub(crate) fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = std::path::PathBuf::from(format!("{}.tmp", path.display()));
    let write = || -> std::io::Result<()> {
        std::fs::write(&tmp, bytes)?;
        let f = std::fs::File::open(&tmp)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    };
    match write() {
        Ok(()) => {
            if let Some(dir) = path.parent() {
                let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
            }
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

pub(crate) fn prune_snapshots(base: &str, keep: usize) {
    const SUFFIX: &str = ".snap";
    let base_path = std::path::Path::new(base);
    if base_path.extension().is_none() {
        return;
    }
    let Some(file_name) = base_path.file_name().and_then(|s| s.to_str()) else {
        return;
    };
    let dir: std::path::PathBuf = base_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return;
    };
    let mut snaps: Vec<(Option<u64>, String)> = Vec::new();
    let mut opts: Vec<(u64, String)> = Vec::new();
    for entry in rd.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        if !name.starts_with(file_name) {
            continue;
        }
        let tail = &name[file_name.len()..];
        let Some(rest) = tail.strip_prefix(SUFFIX) else {
            continue;
        };
        let (sidecar, rest) = match rest.strip_suffix(".opt") {
            Some(r) => (true, r),
            None => (false, rest),
        };
        if rest.is_empty() {
            if !sidecar {
                return;
            }
            continue;
        }
        let parse_rank = |rest: &str| -> Option<u64> {
            if let Some(stripped) = rest.strip_suffix(".tmp") {
                stripped.parse::<u64>().ok()
            } else {
                rest.parse::<u64>().ok()
            }
        };
        if sidecar {
            match parse_rank(rest) {
                Some(n) => opts.push((n, name)),
                None => continue,
            }
            continue;
        }
        if rest.ends_with(".tmp") {
            let Some(n) = rest.trim_end_matches(".tmp").parse::<u64>().ok() else {
                return;
            };
            snaps.push((Some(n), name));
            continue;
        }
        match rest.parse::<u64>() {
            Ok(n) => snaps.push((Some(n), name)),
            Err(_) => return, // malformed suffix: the final artifact could match — never prune
        }
    }
    if snaps.len() <= keep {
        return;
    }
    snaps.sort_by_key(|(n, _)| *n); // None (unparseable) sorts as the OLDEST tie
    let cut = snaps.len() - keep;
    let mut pruned_ranks: Vec<u64> = Vec::new();
    for (rank, name) in &snaps[..cut] {
        let mut p = dir.clone();
        p.push(name);
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(dir.join(format!("{name}.tmp")));
        if let Some(n) = rank {
            pruned_ranks.push(*n);
        }
    }
    if !pruned_ranks.is_empty() {
        for (rank, name) in &opts {
            if !pruned_ranks.contains(rank) {
                continue;
            }
            let mut p = dir.clone();
            p.push(name);
            let _ = std::fs::remove_file(&p);
        }
    }
}

fn nh_max_for_param_words(cap_words: u64) -> u64 {
    let mut best = 0u64;
    let mut lo = 1u64;
    let mut hi = MAX_LAWFUL_NH;
    while lo <= hi {
        let mid = (lo + hi) / 2;
        if param_count(mid as usize) <= cap_words {
            best = mid;
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best
}

fn device_pregate(nh: usize, slab: usize, max_buffer_size: u64) -> Result<(), TrainFail> {
    let pc = param_count(nh);
    let adam_bytes = match 4u64.checked_mul(pc) {
        Some(b) => b,
        None => {
            return Err(TrainFail::Usage(format!(
                "train: --hidden {nh} exceeds the device's lawful widths: Adam m/v 4·pc({pc}) overflows u64 (lower --hidden ≤ {})",
                MAX_LAWFUL_NH
            )))
        }
    };
    let window_bytes = match (pc + nh as u64).checked_mul(4) {
        Some(b) => b,
        None => {
            return Err(TrainFail::Usage(format!(
                "train: --hidden {nh} exceeds the device's lawful widths: rng window (pc + {nh})·4 overflows u64 (lower --hidden ≤ {})",
                MAX_LAWFUL_NH
            )))
        }
    };
    if adam_bytes > max_buffer_size {
        let nh_max = nh_max_for_param_words(max_buffer_size / 4);
        return Err(TrainFail::Usage(format!(
            "train: --hidden {nh} exceeds the device's lawful widths: Adam m/v 4·pc({pc}) = {adam_bytes} B > max_buffer_size {max_buffer_size} B (lower --hidden ≤ {nh_max})"
        )));
    }
    if window_bytes > max_buffer_size {
        let nh_max = nh_max_for_param_words(max_buffer_size / 4 - 1);
        return Err(TrainFail::Usage(format!(
            "train: --hidden {nh} exceeds the device's lawful widths: rng window (pc + {nh})·4 = {window_bytes} B > max_buffer_size {max_buffer_size} B (lower --hidden ≤ {nh_max})"
        )));
    }
    if nh as u64 > MAX_LAWFUL_NH {
        return Err(TrainFail::Usage(format!(
            "train: --hidden {nh} exceeds the device's lawful widths: the u32 draw-stream ceiling is --hidden ≤ {MAX_LAWFUL_NH} (pc + n must stay < 2^32)"
        )));
    }
    if slab > 256 {
        return Err(TrainFail::Usage(format!(
            "train: --slab {slab} exceeds the device's lawful widths: the R1/R2 writeback trit scratch is a fixed array<u32, 256> (lower --slab ≤ 256)"
        )));
    }
    Ok(())
}

#[doc(hidden)]
pub fn schedule_eta_for_pin(t_abs: u64, budget: u64, eta_peak: f64) -> f64 {
    schedule_eta(t_abs, budget, eta_peak)
}

#[doc(hidden)]
pub fn resume_stream_start(stream_pos: u64, cap: u64) -> u64 {
    if stream_pos + cap >= (1u64 << 32) {
        0
    } else {
        stream_pos
    }
}

pub(crate) fn schedule_eta(t_abs: u64, budget: u64, eta_peak: f64) -> f64 {
    debug_assert!(
        t_abs >= 1,
        "schedule_eta: the driver's step_index is 1-indexed (t0 + 1 + i)"
    );
    if budget == 0 {
        return eta_peak;
    }
    let b = budget as f64;
    let warm: u64 = (0.01f64 * b).ceil().max(1024.0) as u64;
    if t_abs < warm {
        return t_abs as f64 / warm as f64 * eta_peak;
    }
    if budget >= 8_000_000 {
        let decay: u64 = (0.20f64 * b).ceil() as u64;
        let decay_start = budget.saturating_sub(decay); // ≥ 1: budget ≥ 8M > decay/2
        if t_abs > decay_start {
            let frac = ((t_abs - decay_start) as f64 / decay as f64).min(1.0);
            return (1.0 - 0.9 * frac) * eta_peak;
        }
    }
    eta_peak
}

fn train_run(
    gpu: Gpu,
    cfg: crate::config::TrainCfg,
    corpus: &[u8],
) -> Result<crate::config::TrainReport, TrainFail> {
    let wall_start = std::time::Instant::now();

    let nh: usize = cfg.hidden;
    let slab: usize = cfg.slab as usize;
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
    let fresh_budget_cfg: u64 = cfg.budget;


    if corpus.is_empty() {
        return Err(TrainFail::Usage(
            "empty corpus: there is nothing to train on".to_string(),
        ));
    }
    let cut: usize =
        ((corpus.len().max(2) as f64) * (1.0 - heldout_frac.clamp(0.0, 0.999999))) as usize;
    let cut = cut.min(corpus.len().saturating_sub(1)).max(1);
    let held_slice = &corpus[cut..];
    let h1 = crate::vbytes::h1_unigram(held_slice);
    let h2 = crate::vbytes::h2_bigram(held_slice);
    let mut saved_meta: Option<crate::savefile::EvalMeta> = None;

    let (params, exec, mut adam, t0, budget_eff, resume_key): (
        Params,
        Exec,
        AdamMoments,
        u64,
        u64,
        std::option::Option<([u32; 8], u64)>,
    ) = if let Some(path) = cfg.resume.as_ref() {
        let opt_bytes = match std::fs::read(format!("{path}.opt")) {
            Ok(b) => b,
            Err(e) => return Err(TrainFail::Io(e)),
        };
        let ckpt = match crate::opt_ckpt::load(&opt_bytes) {
            Ok(c) => c,
            Err(e) => return Err(TrainFail::Load(format!("{e}"))),
        };
        let file_bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => return Err(TrainFail::Io(e)),
        };
        let (r_params, r_exec, r_meta) = match crate::savefile::load(&file_bytes) {
            Ok(t) => t,
            Err(e) => return Err(TrainFail::Load(format!("{e}"))),
        };
        saved_meta = Some(r_meta);
        if ckpt.nh != r_params.nh || ckpt.slab != r_params.slab {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: sidecar (nh {}, slab {}) vs savefile (nh {}, slab {})",
                ckpt.nh, ckpt.slab, r_params.nh, r_params.slab
            )));
        }
        if nh != r_params.nh {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --hidden {nh} vs savefile nh {}",
                r_params.nh
            )));
        }
        if slab != r_params.slab {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --slab {slab} vs savefile slab {}",
                r_params.slab
            )));
        }
        if r_params.w_hv.rung != matter_rung {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --matter-rung {matter_rung:?} vs savefile rung {:?}",
                r_params.w_hv.rung
            )));
        }
        if r_exec.state != state_rung {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --state-rung vs savefile state {:?}",
                r_exec.state
            )));
        }
        if ckpt.stream_pos >= 1u64 << 32 {
            return Err(TrainFail::Load(
                "resume: sidecar stream_pos ≥ 2^32: unlawful draw cursor (exit 3 defense-in-depth mirror of opt_ckpt::load's RangeViolation)".to_string(),
            ));
        }
        if ckpt.t != r_exec.n_tokens {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: sidecar t = {} vs savefile n_tokens = {}",
                ckpt.t, r_exec.n_tokens
            )));
        }
        let want_pc = param_count(r_params.nh) as usize;
        if ckpt.q8.is_some() {
            return Err(TrainFail::Load(
                "resume: q8 Adam sidecar requires the deep stack (--layers ≥ 2 --adam-state int8)"
                    .to_string(),
            ));
        }
        if ckpt.m.len() != want_pc || ckpt.v.len() != want_pc {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: moments {}·{} words != param_count({}) = {}",
                ckpt.m.len(),
                ckpt.v.len(),
                r_params.nh,
                want_pc
            )));
        }
        if (corpus.len().saturating_sub(1) as u64) <= ckpt.t {
            return Err(TrainFail::Load(
                "resume: corpus train span exhausted at the checkpoint's token position (train bytes ≤ t0): the saved stream cannot be replayed here"
                    .to_string(),
            ));
        }
        device_pregate(
            r_params.nh,
            r_params.slab,
            gpu.device.limits().max_buffer_size,
        )?;
        let budget_eff = if fresh_budget_cfg > 0 {
            fresh_budget_cfg
        } else {
            ckpt.budget
        };
        (
            r_params,
            r_exec,
            AdamMoments {
                m: ckpt.m,
                v: ckpt.v,
                q8: None,
            },
            ckpt.t,
            budget_eff,
            Some((ckpt.key, ckpt.stream_pos)),
        )
    } else {
        device_pregate(nh, slab, gpu.device.limits().max_buffer_size)?;
        let mut sm = SplitMix64::new(seed);
        let mut params_new = Params::new(nh, slab, matter_rung, &mut sm);
        params_new.seed_fresh(&mut sm);
        let mut exec_new = Exec::new(nh, 14);
        exec_new.state = state_rung;
        let np = param_count(nh);
        let adam = AdamMoments::new(np);
        (params_new, exec_new, adam, 0, fresh_budget_cfg, None)
    };
    let step_rng = &mut ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge = GpuEngine::new(gpu, &params, &exec, &adam, step_rng);
    if let Some((key, stream_pos)) = resume_key {
        let cap = ge.params_count + ge.n as u64;
        ge.set_rng_mirror(key, resume_stream_start(stream_pos, cap));
    }

    let train_len = corpus.len().saturating_sub(1);
    let target: u64 = t0
        .checked_add((train_len.saturating_sub(t0 as usize) as u64).min(max_tokens))
        .expect("teen6 train: resume target t0 + max_tokens overflows u64");

    let mut provenance = crate::savefile::EvalMeta {
        heldout_start: cut,
        eval_shift: 14,
        seed_chain: seed,
        gen_seed: 0,
        runlog_digest: 0,
    };
    if let Some(meta) = saved_meta {
        provenance = meta;
    }

    if target >= provenance.heldout_start as u64 {
        eprintln!(
            "train: note the held-out carve (heldout_start={}) overlaps the trained span (target={target}); walk CE is (partly) in-sample",
            provenance.heldout_start
        );
    }

    let mut online_sum = 0.0f64;
    let mut online_n: u64 = 0;
    let mut ce_ema = f32::NAN;
    let mut t: u64 = t0;
    let mut last_checked_tick: u64 = 0;
    let mut last_ce = f32::NAN;
    let mut last_tick_instant = std::time::Instant::now();
    let mut last_tick_tokens: u64 = t0;
    let mut last_rate: f64 = 0.0;
    let mut rate_seeded = false;
    let cycle_flush: usize = (((1u64 << 32) - 1) / (ge.params_count + ge.n as u64))
        .min(32)
        .max(1) as usize;

    while t < target {
        let flush = cycle_flush;
        let want = flush.min((target - t) as usize);
        let rows: u32 = want as u32;
        let xys: Vec<(u8, u8)> = (0..want)
            .map(|i| {
                (
                    corpus[(t + i as u64) as usize],
                    corpus[(t + i as u64 + 1) as usize],
                )
            })
            .collect();

        let cap = ge.params_count + ge.n as u64;
        let nblocks = cap.div_ceil(16);
        let rng_w: u32 = u32::try_from((nblocks * 16).min(cap)).unwrap_or(1).max(1);

        if ge.rng.true_draws() + (want as u64) * cap >= (1u64 << 32) {
            ge.set_rng_mirror(ge.key, 0);
        }

        for (i, (x_t, x_t1)) in xys.iter().enumerate() {
            let eta_step: f32 = if budget_eff == 0 {
                eta_core
            } else {
                schedule_eta(t + 1 + i as u64, budget_eff, eta_core as f64) as f32
            };
            ge.engine_step_deferred(
                crate::matter::WritebackRule::SR,
                softcap,
                eta_step,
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
                    CE_DECAY * ce_ema + (1.0 - CE_DECAY) * ce
                };
                last_ce = ce;
                let _ = i;
            };
            ge.replay_deferred_rows(0, rows as usize, t + 1, &y_tokens, &mut cb);
        }
        t += want as u64;

        let tokens_now = t;

        if tokens_now >= last_checked_tick + 128 {
            last_checked_tick = tokens_now;
            let elapsed_secs = last_tick_instant.elapsed().as_secs_f64();
            let new_rate = (tokens_now - last_tick_tokens) as f64 / elapsed_secs;
            if elapsed_secs > 0.0 {
                last_rate = if !rate_seeded {
                    rate_seeded = true;
                    new_rate
                } else {
                    0.25 * new_rate + 0.75 * last_rate
                };
            }
            let eta_secs = if last_rate.is_finite() && last_rate > 0.0 {
                (target - tokens_now) as f64 / last_rate
            } else {
                f64::NAN
            };
            eprint!(
                "\r{}",
                progress_line(tokens_now, target, last_ce, ce_ema, last_rate, eta_secs,)
            );
            last_tick_instant = std::time::Instant::now();
            last_tick_tokens = tokens_now;
        }

        if let Some(base) = save_path.as_ref() {
            if save_every > 0 && tokens_now % save_every == 0 {
                let (p_f, mut e_f) = ge.sync_to_host(&mut adam);
                e_f.n_tokens = tokens_now;
                let bytes = crate::savefile::save(&p_f, &e_f, &provenance);
                let snap_path = format!("{base}.snap{tokens_now}");
                match write_atomic(std::path::Path::new(&snap_path), &bytes) {
                    Ok(()) => {
                        let opt_path = format!("{snap_path}.opt");
                        let opt_bytes = crate::opt_ckpt::save(
                            tokens_now,
                            budget_eff,
                            p_f.nh,
                            p_f.slab,
                            &adam.m,
                            &adam.v,
                            ge.key,
                            ge.stream_pos,
                        );
                        match write_atomic(std::path::Path::new(&opt_path), &opt_bytes) {
                            Err(e) => {
                                eprintln!("snapshot sidecar write failed at {tokens_now}: {e}")
                            }
                            Ok(()) => {}
                        }
                        prune_snapshots(base, cfg.keep_snapshots);
                    }
                    Err(e) => eprintln!("snapshot write failed at {tokens_now}: {e}"),
                }
            }
        }
    }

    eprintln!();

    let (params_f, mut exec_f) = ge.sync_to_host(&mut adam);
    exec_f.n_tokens = target;

    if let Some(path) = save_path.as_ref() {
        let bytes = crate::savefile::save(&params_f, &exec_f, &provenance);
        write_atomic(std::path::Path::new(path), &bytes).map_err(TrainFail::Io)?;
        let opt_path = format!("{path}.opt");
        let opt_bytes = crate::opt_ckpt::save(
            target,
            budget_eff,
            params_f.nh,
            params_f.slab,
            &adam.m,
            &adam.v,
            ge.key,
            ge.stream_pos,
        );
        if let Err(e) = write_atomic(std::path::Path::new(&opt_path), &opt_bytes) {
            return Err(TrainFail::Load(format!(
                "final sidecar write failed after the savefile landed (on-disk pair broken): {e}"
            )));
        }
    }

    let mean = (online_sum / online_n.max(1) as f64) as f32;
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let tok_per_sec = if wall_secs > 0.0 {
        (target - t0) as f64 / wall_secs
    } else {
        0.0
    };

    Ok(crate::config::TrainReport {
        tokens: target,
        ce_window: mean as f64,
        wall_secs,
        tok_per_sec,
        h1: Some(h1),
        h2: Some(h2),
        pct: 100.0,
        eta_secs: 0.0,
    })
}
