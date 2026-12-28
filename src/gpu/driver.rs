use crate::gpu::Gpu;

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
            "--layers: must be in 1..=64 (a stack of pre-RMSNorm residual minGRU blocks); got {}",
            deep.layers
        )));
    }
    if deep.chunk == 0 || deep.chunk > 4096 {
        return Err(TrainFail::Usage(format!(
            "--chunk: must be in 1..=4096 (bytes per BPTT chunk/update); got {}",
            deep.chunk
        )));
    }
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
        return Err(TrainFail::NoAdapter);
    };
    let source = match std::fs::read(&cfg.source) {
        Ok(bytes) => bytes,
        Err(e) => return Err(TrainFail::Io(e)),
    };
    crate::gpu::deep_driver::train_stream_gpu_deep(gpu, cfg, deep, &source)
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
