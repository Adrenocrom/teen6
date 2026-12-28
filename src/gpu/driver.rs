use crate::config::{AdamFormat, CE_DECAY};
use crate::gpu::engine::GpuEngine;
use crate::gpu::Gpu;
use crate::matter::Rung;
use crate::model::{param_count, AdamMoments, Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::{ChaCha8, SplitMix64};

/// F-17/F-36 The u32 draw-stream ceiling on the hidden width (the crate-level law
/// lives in savefile; re-exported here for the pre-gate's message arithmetic:
/// param_count(n) + n < 2^32 holds exactly up to n = 46148 — pinned in
/// tests/big_scale.rs `host_big_sizing_laws`).
use crate::savefile::MAX_LAWFUL_NH;

/// W6 — the Adam-optimizer SIDECAR's wire contract lives in src/opt_ckpt.rs (TEENVOPT);
/// the driver writes it beside every save artifact and reads it under `--resume`
/// (see the RESUME block in train_run).

pub enum TrainFail {
    NoAdapter,
    Load(String),
    Io(std::io::Error),
    /// F-20 PRE-GATE refusal: the requested configuration cannot lawfully exist on
    /// this device (a `--hidden` width whose Adam m/v or rng-window buffers exceed
    /// the device's `max_buffer_size`, or a width past the u32 draw-stream ceiling —
    /// see savefile::MAX_LAWFUL_NH). Semantically a USAGE error (the impossible
    /// request predates any training), so cli.rs renders it with one stderr line and
    /// exit code 1.
    Usage(String),
}

/// The in-place training progress line (A): one \r-rewritten stderr row — percentage,
/// window CE, CE EMA, the measured tok/s rate and a floored-seconds ETA. Pure: takes the
/// observed tick state, returns the exact rendered line (pinned by tests/laws.rs
/// host_progress_line_format, so the wire format is a law, not an accident). The ETA is
/// NAN when the measured rate is ≤ 0 or non-finite (the driver passes NAN then; the line
/// renders `--:--:--`) — never a fake countdown.
pub fn progress_line(
    t: u64,
    target: u64,
    ce: f32,
    ce_ema: f32,
    rate: f64,
    eta_secs: f64,
) -> String {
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

pub fn train_stream_gpu(
    cfg: crate::config::TrainCfg,
) -> Result<crate::config::TrainReport, TrainFail> {
    train_stream_gpu_ex(cfg, crate::config::DeepOptions::default())
}

/// Extended entry point: the legacy `TrainCfg` plus the deep-stack options
/// (more_depth.md). `train_stream_gpu` is the legacy-compatible wrapper.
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
    // Deep-stack dispatch (more_depth.md): a fresh --layers > 1 run, or a resume
    // whose savefile carries section 26, goes to the deep driver. A --layers 1
    // resume of a deep file is routed there too so the shape mismatch is
    // reported as an integrity failure (exit 3), not silently re-shaped.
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

/// F-18 ATOMIC ARTIFACT WRITE law: a training artifact that survives a crash must be a
/// COMPLETE TEENV600 file — never a torn half-write (a crash/power-loss between the
/// write and the media update would otherwise leave a truncated or zero-filled
/// savefile, and the trained weights inside it were hours of compute). Sequence:
/// write `path + ".tmp"` → `sync_all` (the tmp pages are durable before the rename)
/// → atomic `rename` onto the real path → best-effort `sync_all` of the PARENT DIR
/// (I.1 dir-durability law: on ext4-class delalloc/journaling backends the rename
/// itself is not durable without a directory fsync — errors ignored, best-effort;
/// on CoW/sync filesystems the open/sync is a no-op or fails harmlessly).
/// On any error the tmp is best-effort removed and the destination is left holding
/// the PREVIOUS complete artifact.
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

/// F-15 KEEP-LAST-K PRUNE after each successful snapshot write: at most `keep` of the
/// `{base}.snap…` artifacts under the snapshot dir remain — with more present the
/// OLDEST are deleted (the numeric suffix is the deletion order; an unparseable
/// suffix sorts as the OLDEST). SAFETY: the prune must never delete the final
/// `--save` artifact — so any `{file_name}.snapT` tail that is empty, malformed, or a
/// `.tmp` with an unparseable N makes the walk STOP (return) without deleting
/// anything: that ambiguous file could BE the final artifact. Well-formed
/// candidates (COUNTED as snapshots):
///     `{file_name}.snap{N}`       (N parsed → its numeric rank)
///     `{file_name}.snap{N}.tmp`   (a snapshot's in-flight write temp — same rank;
///                                  a leftover from a crash is swept alongside)
/// W6 SIDECAR SIBLINGS (NOT keep-CANDIDATES — one "snapshot" is one artifact pair):
///     `{file_name}.snap{N}.opt`   (the TEENVOPT sidecar of the rank-N snapshot;
///                                  swept WITH its rank's deletes, never counted —
///                                  counting it would halve the effective K)
/// The walk strips a trailing ".opt" FIRST, then the remainder parses exactly like
/// before ({N} → the sidecar's rank; {N}.tmp → the existing tmp-rank behavior); any
/// OTHER unparsable tail still STOPS the walk (the same safety law: a malformed
/// sibling could be the final artifact's own name). A `.snap`-EXTENSION-LESS base
/// cannot be walked safely (e.g. base `run.snap` renders final artifact `run.snap`
/// — matching `{file_name}.snap` exactly), so the walk refuses (the final `--save`
/// artifact carries NO `.snap{N}` suffix and is never a prune candidate either way).
pub(crate) fn prune_snapshots(base: &str, keep: usize) {
    const SUFFIX: &str = ".snap";
    let base_path = std::path::Path::new(base);
    if base_path.extension().is_none() {
        // `run.snap` / `out` — the walk cannot prove which sibling is the final
        // artifact. Never prune.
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
    // snap entries: the COUNTED keep-candidates ({N} and {N}.tmp, today's vec);
    // opt entries: the rank-keyed sidecar siblings (swept, never counted).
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
        // W6: a `.opt` tail names the sidecar of a SAME-RANK snapshot — strip it
        // FIRST; the remainder parses exactly like the pre-W6 walk.
        let (sidecar, rest) = match rest.strip_suffix(".opt") {
            Some(r) => (true, r),
            None => (false, rest),
        };
        if rest.is_empty() {
            if !sidecar {
                // `{file_name}.snap` (no N): the base itself ends in ".snap" — the
                // final artifact would match this name exactly. Never prune on this
                // ambiguity.
                return;
            }
            // `{file_name}.snap.opt` has no rank: never prune (same safety class —
            // a parse-less sibling is skipped, not a walk stop: ".snap.opt" cannot
            // be the final artifact, which carries no ".snap" at all).
            continue;
        }
        let parse_rank = |rest: &str| -> Option<u64> {
            // a bare {N} tail (the common sidecar/a snapshot form) OR a {N}.tmp tail
            // (the in-flight-write form): the remainder is the rank.
            if let Some(stripped) = rest.strip_suffix(".tmp") {
                stripped.parse::<u64>().ok()
            } else {
                rest.parse::<u64>().ok()
            }
        };
        if sidecar {
            match parse_rank(rest) {
                Some(n) => opts.push((n, name)),
                // an unparseable `.opt` tail is junk the final artifact can never BE
                // (it carries no ".snap" suffix at all) — lawfully SKIP, not a stop.
                None => continue,
            }
            continue;
        }
        if rest.ends_with(".tmp") {
            let Some(n) = rest.trim_end_matches(".tmp").parse::<u64>().ok() else {
                // a malformed write-tmp could be the final artifact's tmp — stop.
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
        // the same-N in-flight write temp of a pruned snapshot, if any survived a
        // crash: write_atomic's in-flight name is the artifact path with ".tmp"
        // APPENDED AT THE END (`<name>.tmp`), so the sweep joins exactly that —
        // `with_extension("tmp")` would replace the .snap{N} tail and yield
        // `<…>.snap.tmp`, a name no component ever creates.
        let _ = std::fs::remove_file(dir.join(format!("{name}.tmp")));
        if let Some(n) = rank {
            pruned_ranks.push(*n);
        }
    }
    // W6: the pruned ranks' sidecar siblings are swept WITH them — snapshot and
    // sidecar are one artifact pair; no orphaned `.opt` may survive its snapshot.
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

/// The largest hidden width whose Adam m/v buffers fit `cap_words` words: solves
/// param_count(n) ≤ cap_words by binary search over the REAL param_count — the exact
/// arithmetic (pc(n) = 2n² + 769n + 256; the window adds n more words) the big-scale
/// ladder uses, capped at the u32 draw-stream ceiling (MAX_LAWFUL_NH = 46148).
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

/// F-20 THE DEVICE PRE-GATE — after try_new + corpus read, BEFORE the multi-GB
/// Params/Adam allocations, prove the width is lawful on this device:
///   * the Adam m/v buffers are ONE param_count-word wgpu buffer EACH = 4·pc bytes,
///     capped at `max_buffer_size` (GpuEngine::new would fail-fast on exactly this
///     with the uncaptured-wgpu CreateBuffer OOM panic),
///   * the rngd draw window holds (pc + nh) words = (pc + nh)·4 bytes,
///   * the width itself must sit at/below the u32 draw-stream ceiling
///     (savefile::MAX_LAWFUL_NH = 46148, the frontier tests/big_scale.rs pins).
/// Violation ⇒ Err(TrainFail::Usage(msg)): an IMPOSSIBLE CONFIGURATION is a usage
/// refusal (exit 1 through the cli.rs Usage arm), one computed stderr line naming
/// the offending numbers and the width to lower instead. (tests/big_scale.rs's CLI
/// arm demotes by the SAME host-side 4·pc rule pre-spawn, so the ladder never
/// spawns a too-big width; this gate is the direct user's fail-loud path.)
/// W6: called in BOTH construction arms — fresh: with the CLI nh, at the historical
/// position (before Params::new); resume: with the LOADED params.nh, right after the
/// sidecar/savefile pair parses and before the engine consumes the loaded shapes
/// (savefile::load already refuses nh > 46148; the pre-gate adds the device
/// max_buffer_size law).
/// E.1 THE SLAB CEILING: --slab is also refused here (a CLI-lawful geometry must meet
/// the same pre-allocation gate): the R1/R2 writeback kernel wb_row_r1r2 sizes its
/// per-slab R2 trit scratch as the fixed array<u32, 256> (engine.wgsl), indexed by
/// the slab-local count min(slab, cols − s·slab) — a slab > 256 would index it OUT
/// OF BOUNDS on the device (backend-defined behavior = silent corruption of the
/// stored trit codes and downstream dequant), so slab > 256 is a usage refusal EXACTLY
/// like the width laws above.
/// THE MESSAGE-APPROXIMATION law: the printed "(lower --hidden ≤ …)" ceilings are
/// derived from THIS adapter's max_buffer_size at gate time — per-adapter
/// approximations of the true lawful bound, not machine-wide constants (the machine
/// laws — u64 overflow, MAX_LAWFUL_NH, the 256-slab ceiling — refuse exactly).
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

/// F-A1 THE LR SCHEDULE (host-only; k7's Adam math is untouched — this is a pure
/// per-step multiplier on the eta_core uniform argument, F-A2-resume-safe):
///   B == 0 (schedule off): eta_peak constant — BIT-IDENTICAL to the pre-W6 constant
///     path (the driver never even calls this fn when budget == 0, so the default
///     bytes cannot move).
///   B > 0: W = max(1024, ⌈0.01·B⌉) tokens of linear warmup 0→η_peak; stable phase at
///     η_peak; if B ≥ 8M: linear η_peak→0.1·η_peak over the final ⌈0.20·B⌉ tokens, then
///     hold 0.1·η_peak to the end.
/// eta(t_abs=1-indexed, B) is a PURE function of the persisted (t, B) pair — a resumed
/// run recomputes the identical sequence from its sidecar (t0, B), which is exactly
/// what makes the schedule resume-safe by construction (F-A2). f64 host math
/// throughout; the caller casts the per-step value to f32 at the uniform boundary.
/// (1-indexed t_abs as the driver's step_index; steps at t_abs == 0 are impossible —
/// the first trained token is t_abs = 1, whose value is warmup's first 1/W fraction.)
#[doc(hidden)]
pub fn schedule_eta_for_pin(t_abs: u64, budget: u64, eta_peak: f64) -> f64 {
    schedule_eta(t_abs, budget, eta_peak)
}

/// M.1(a) THE RESUME ENVELOPE LAW (the cap-aware slice of the E.2 `>= 2^32`
/// refusal): a restored cursor is only lawful to seat directly when the WHOLE
/// per-step window `cap = param_count + n` still fits below the u32 device
/// ceiling — `set_rng_mirror` immediately dispatches that window through
/// `ensure_stream_window`, which refuses `draw_start + want >= 2^32`. A cursor in
/// the top `cap` draws of the cycle therefore RESEATS to 0 with the saved key,
/// exactly what the uninterrupted run does at its next flush head (the
/// `true_draws + want·cap >= 2^32` reseat below). Below the band the cursor is
/// returned unchanged, so every lawful resume is bit-identical.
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
        // schedule off: constant — the pure-function arm the bit-identity law points at.
        return eta_peak;
    }
    let b = budget as f64;
    let warm: u64 = (0.01f64 * b).ceil().max(1024.0) as u64;
    // the warmup ramp: eta = t/W · peak, exactly 0 at t = 0 (never a step) and ≥ peak
    // from t = W on (the stable phase takes over there).
    if t_abs < warm {
        return t_abs as f64 / warm as f64 * eta_peak;
    }
    // the decay phase (B ≥ 8 000 000 only): the final ⌈0.20·B⌉ tokens ramp
    // η_peak → 0.1·η_peak LINEARLY, then hold 0.1·η_peak to the end (the decay is
    // anchored at the SCHEDULE's absolute end, so a resumed run decays on the same
    // absolute token positions — this is the F-A2 resume-safety that a
    // remaining-tokens-anchored ramp would break).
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

    // n.7 THE CONSTRUCTION INVARIANT: the CLI refuses --hidden 0 / --slab 0 (and
    // over-range values) at parse, and every in-tree caller builds a lawful
    // TrainCfg, so the old `else { 512 }` / `else { 64 }` fallback arms were dead
    // law-branches that read as behavior. Bind directly; a 0 here is a caller bug.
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
    // W6 BUDGET (F-A2): the CLI may override the stored sidecar budget. On a fresh run
    // this is plain cfg.budget; on a resume the precedence is resolved below, after the
    // sidecar's stored B is known.
    let fresh_budget_cfg: u64 = cfg.budget;

    // F-20 PRE-GATE — the FRESH arm's placement is the historical one (before the first
    // GB-scale allocation: Params::new / AdamMoments::new below). The RESUME arm's gate
    // runs right after the loaded widths are known (same fn, same three laws — the
    // 4·pc Adam buffers, the (pc + n)·4 draw window, the u32 ceiling; see the comment
    // on device_pregate) so BOTH arms refuse an impossible width before their first
    // engine allocation.

    // E.3 THE EMPTY-CORPUS REFUSAL: a ZERO-byte corpus is a usage refusal (exit 1)
    // taken BEFORE the carve — there is nothing to train on, and the min/max clamps
    // below cannot make a lawful slice of an empty corpus (they force cut = 1, and
    // `&corpus[1..]` on len 0 panics). From len ≥ 1 on the carve is total and lawful:
    // len 1 → cut = 1 (the .max(1) floor) → held EMPTY, the byte itself the train side
    // (the pair target law trains 0 steps — a lawful degenerate run); every len ≥ 2 →
    // the one-byte-each-side carve above.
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
    // E.3 hook: the savefile's own s7 EvalMeta, surfaced when the resume arm decodes
    // the pair (None on a fresh run — the constructor provenance below stands).
    let mut saved_meta: Option<crate::savefile::EvalMeta> = None;

    // W6 RESUME: load the savefile + sidecar; the on-file (nh, slab, rung, state, exec,
    // adam) REPLACE the CLI construction flags (mismatches are integrity failures —
    // exit 3) and the fresh construction locals are REPLACED by the unified arm below.
    // The F-A1 schedule budget follows the F-A2 precedence: cfg.budget when > 0, else
    // the sidecar's stored B. On resume --max-tokens means ADDITIONAL tokens (the
    // target law, below).
    let (params, exec, mut adam, t0, budget_eff, resume_key): (
        Params,
        Exec,
        AdamMoments,
        u64,
        u64,
        std::option::Option<([u32; 8], u64)>,
    ) = if let Some(path) = cfg.resume.as_ref() {
        // ---- the resume arm reads the PAIR first, then validates the shapes ----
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
        // E.3: the savefile's own s7 provenance is carried out of the arm (see the
        // PROVENANCE CARRY-THROUGH law below the target computation).
        saved_meta = Some(r_meta);
        // THE PAIR-COHERENCE LAWS: sidecar ↔ savefile must describe ONE model (nh/slab
        // agree; t == exec.n_tokens — both counters record the same trained-token
        // count) and the moments must have the model's own parameter count (they are
        // the state the engine re-writes with that exact slot law). THE CALLER'S
        // construction flags must ALSO agree with the file: a --hidden/--slab/
        // --matter-rung/--state-rung that contradicts the saved shapes is an integrity
        // failure (exit 3), never a silent re-construction at the caller's width —
        // on-file (nh, slab, rung, state, exec, adam) REPLACE the flags and any
        // disagreement means the caller misunderstood what they are resuming into.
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
        // I.6 THE SHORTER-CORPUS RESUME REFUSAL: a checkpoint is bound to the stream it
        // was cut from — its t names a byte position inside the ORIGINAL corpus, and a
        // CURRENT corpus whose train span (the len−1 pair span the target law below
        // walks) is shorter than t0 cannot reproduce that byte stream. The old
        // behavior trained 0 tokens, reported the fake 0.0 CE and rewrote the artifact
        // unchanged; refuse instead with the Load-class integrity exit (3), right
        // beside the coherence refusals above — never warn+NaN.
        // m.3 THE BOUNDARY ARM: `train_len == t0` is the SAME exhausted-stream lie
        // (target == t0, zero rows, a fake 0.000000 CE and an inflated rate), so the
        // refusal is `<=`, not `<`; every continuation with remaining stream is
        // unchanged.
        if (corpus.len().saturating_sub(1) as u64) <= ckpt.t {
            return Err(TrainFail::Load(
                "resume: corpus train span exhausted at the checkpoint's token position (train bytes ≤ t0): the saved stream cannot be replayed here"
                    .to_string(),
            ));
        }
        // the F-20 pre-gate on the EFFECTIVE (loaded) width — after the parse, before
        // any engine allocation at this width.
        device_pregate(
            r_params.nh,
            r_params.slab,
            gpu.device.limits().max_buffer_size,
        )?;
        // F-A2 precedence: cfg.budget wins when set (> 0), else the stored B.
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
        // ---- the fresh arm: R0 is byte-identical to the pre-W6 construction;
        // R1/R2 use seed_fresh, which also ignites the recurrent core (their e4m3
        // slab scales underflow for zero/Adam-sized fresh weights). ----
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
    // The step-stream seed law (fresh arm): the SAME seed the run was born with, mixed
    // — byte-identical to today. On resume the engine is re-seated from the SAVED
    // cursor below instead (set_rng_mirror).
    let step_rng = &mut ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge = GpuEngine::new(gpu, &params, &exec, &adam, step_rng);
    if let Some((key, stream_pos)) = resume_key {
        // set_rng_mirror ge.key = saved, ge.rng = from start, skip_words(stream_pos),
        // sync_rng_mirror, write cursor → host mirror and DEVICE stream both land exactly on
        // stream_pos. Byte-exact continuity: rng window content derives ONLY from
        // (key, draw_start) — the ChaCha8 block derivation (key, block index) is
        // position-invariant, so skip_words landing at exactly stream_pos reproduces
        // the same bits (the law host_skip_words_land_exact_draw_position pins).
        //
        // M.1(a) THE CAP-AWARE ENVELOPE: set_rng_mirror's sync_rng_mirror dispatches
        // the FULL cap window at the restored cursor, so a cursor within one window
        // of 2^32 would trip ensure_stream_window's ceiling panic (exit 101) even
        // though both `>= 2^32` loader guards passed. Reseat to 0 with the saved key
        // in that band — exactly the uninterrupted run's next-flush-head reseat.
        let cap = ge.params_count + ge.n as u64;
        ge.set_rng_mirror(key, resume_stream_start(stream_pos, cap));
    }

    let train_len = corpus.len().saturating_sub(1);
    // THE TOKEN-TARGET LAW: fresh → cap = corpus; resume → t0 + ADDITIONAL tokens
    // (the --max-tokens flag RESTARTS the count on resume, documented in the README:
    // the schedule (t, B) pair is absolute and unaffected by the additive budget).
    let target: u64 = t0
        .checked_add((train_len.saturating_sub(t0 as usize) as u64).min(max_tokens))
        .expect("teen6 train: resume target t0 + max_tokens overflows u64");

    // PROVENANCE CARRY-THROUGH law (E.3): on a resumed run, the artifact's s7
    // provenance describes the ORIGINAL run — the resumed CLI --seed drew nothing
    // (the stream continues from the SAVED key/position) and a differing corpus frac
    // would otherwise stop the stored carve from describing the run that trained the
    // weights. Provenance = the savefile's own s7 meta on resume; fresh runs keep the
    // constructor values. Bytes of a same-seed resume are unchanged (stored ==
    // re-derived there), so the byte-identity pins are unaffected.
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

    // M.3(a) THE CARVE-OVERLAP HONESTY NOTE (bit-exact: stderr only, once per run):
    // the target law and the carve law are independent, so a run whose trained span
    // reaches the carve has consumed the very bytes eval will later report as
    // held-out. Say so exactly once — the artifact bytes, exit code and every pin
    // are unchanged (their cuts sit far past the trained spans). The EFFECTIVE
    // carve is the provenance value (the stored s7 on resume, the fresh cut
    // otherwise), because that is what the artifact will record and eval will walk.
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
    // PROGRESS-LINE law (A): the most recent replay CE (the closure's per-row instrument;
    // the EMA is smoother but the line reports the raw window value) + the rate
    // accumulator — the previous tick's wall instant and token count. The SEED law
    // (two arms): a fresh run seeds the baseline at 0 (instant at wall start), so the
    // first tick's rate covers the WHOLE run from token 0; a RESUMED run seeds it at
    // t0 (the position the run started from), so the first tick's rate is THIS
    // session's slope — a 0-seed would fold the prior session's tokens into one
    // elapsed window and print a hugely inflated first-line rate. No divide-by-zero
    // in either arm (elapsed > 0 holds by construction from Instant).
    let mut last_ce = f32::NAN;
    let mut last_tick_instant = std::time::Instant::now();
    let mut last_tick_tokens: u64 = t0;
    let mut last_rate: f64 = 0.0;
    // RATE-EMA law (F-31): the displayed rate is an exponential moving average of the
    // per-tick marginal rates — 0.25 · new + 0.75 · old after the first executed tick.
    // The FIRST tick seeds the EMA with the plain run-so-far slope over the SEED
    // baseline (fresh run: last_tick_tokens = 0 ⇒ rate over the whole run from token
    // 0; resumed run: last_tick_tokens = t0 ⇒ this session's slope from t0); every
    // later tick blends. The elapsed ≤ 0 reuse-guard below leaves both last_rate and
    // the seeded flag untouched.
    let mut rate_seeded = false;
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
            // F-A1 THE SCHEDULE CALL SITE (one call per row, where step_index is
            // formed): budget == 0 bypasses schedule_eta entirely (the argument is
            // the pre-W6 constant — the default path's bytes cannot move); budget > 0
            // multiplies the pure (t_abs, B) schedule into the eta_core slot. The
            // OUT-FACTOR argument is UNCHANGED — the η_out = factor · η(t) law rides
            // the factor uniform exactly as before (uni.eta_out = eta_core · factor
            // in the engine's uni_words).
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
                // CE-EMA seed law: the accumulator starts NaN (the engine's
                // ce_decay_ema convention, model.rs), and NaN coalesces through
                // EMA*decay forever — so the FIRST row seeds the EMA directly
                // (bootstrap bias ~1/(1−CE_DECAY) ≈ 200 rows, invisible at the
                // 128-token tick cadence, and the progress line reports a real
                // EMA instead of NaN for the whole run).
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
            // PROGRESS-LINE law (A): rate = (tokens − last_tick_tokens)/elapsed — the
            // delta form, so rate is the TRUE marginal tok/s of the just-finished span.
            // First tick: last_tick_tokens = 0 ⇒ the rate covers the run from token 0.
            // Divide-by-zero guard: if elapsed ≤ 0 (cannot happen with a real clock, but
            // guard lawfully — e.g. mocked sub-microsecond ticks) REUSE the previous
            // rate instead of emitting ±inf/NaN.
            let elapsed_secs = last_tick_instant.elapsed().as_secs_f64();
            // RATE-EMA law: first executed tick seeds the EMA with the plain slope
            // (preserving the "first tick covers the run from token 0" law); every
            // later tick blends 0.25 marginal + 0.75 smoothed. A non-positive elapsed
            // keeps the previous rate (and the seed state) untouched.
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

        // SNAPSHOTS (save-every) ride FLUSH boundaries, not the 128-token progress tick:
        // a snapshot is written at every loop iteration (flush) where tokens_now is an
        // exact multiple of save_every. The old in-tick placement conflated the two
        // cadences: it sampled only where a 128-token tick boundary ALSO divided N.
        // In the standard flush-32 regime (the cycle-flush law's every reviewed scale)
        // the new per-flush set therefore reproduces the old set EXACTLY IFF 128 | N —
        // old = multiples of lcm(128, N), new = multiples of lcm(32, N), and lcm
        // equality needs the 128 tick period to divide N (32 | N alone is NOT
        // identity: N = 64 samples the 64-multiple flush boundaries an every-128 tick
        // never hit, exactly the denser sampling the prune test relies on).
        // Otherwise the new set is DENSER, never sparser: every old tick boundary that
        // N-matches is a flush boundary too (128 = 4·32), while extra N-matching flush
        // boundaries exist (e.g. N = 130 samples the boundary at 2080 an every-128
        // tick misses). Contents, path and format are unchanged (the write is atomic
        // and the keep-last-K prune runs below — F-18/F-15).
        if let Some(base) = save_path.as_ref() {
            if save_every > 0 && tokens_now % save_every == 0 {
                let (p_f, mut e_f) = ge.sync_to_host(&mut adam);
                // THE TOKEN-COUNTER LAW (W6): s7's n_tokens records the run's ABSOLUTE
                // trained-token count at this flush — the resumed run's coherence check
                // (ckpt.t == exec.n_tokens, driver.rs) reads exactly this field, so the
                // stale "always 0" value the driver used to persist is re-homed here
                // (Exec::new's zero does not survive the sync shell).
                e_f.n_tokens = tokens_now;
                let bytes = crate::savefile::save(&p_f, &e_f, &provenance);
                let snap_path = format!("{base}.snap{tokens_now}");
                match write_atomic(std::path::Path::new(&snap_path), &bytes) {
                    Ok(()) => {
                        // W6 SIDECAR WRITE (after the savefile lands, before the prune —
                        // the pair is one artifact): t = tokens_now (the absolute token
                        // count), B = budget_eff, and the moments/cursor the exact
                        // post-sync state (read AFTER sync_to_host, which leaves
                        // ge.stream_pos at the post-flush law position). Degrades EXACTLY
                        // like the snapshot itself (F-19): a failed sidecar write is one
                        // stderr line, never a dead run.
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
                        // F-15: the prune runs only AFTER a successful write — a failed
                        // snapshot write never deletes an older good checkpoint.
                        prune_snapshots(base, cfg.keep_snapshots);
                    }
                    // F-19 SNAPSHOT DEGRADE law: a failed SNAPSHOT write is degraded,
                    // never fatal — the run continues (one stderr line names the
                    // token position and error; the next cadence tick retries).
                    Err(e) => eprintln!("snapshot write failed at {tokens_now}: {e}"),
                }
            }
        }
    }

    // PROGRESS-LINE law: the \r-rewritten line must be TERMINATED with a newline so the
    // final report (and everything after) starts on a fresh line.
    eprintln!();

    let (params_f, mut exec_f) = ge.sync_to_host(&mut adam);
    // THE TOKEN-COUNTER LAW (W6), final site: s7's n_tokens = the run's absolute token
    // count (see the snapshot-site comment: the resume coherence law reads this field).
    exec_f.n_tokens = target;

    if let Some(path) = save_path.as_ref() {
        // The final site writes the carried provenance (E.3 law above): the original
        // run's meta on resume, the constructor values on a fresh run.
        let bytes = crate::savefile::save(&params_f, &exec_f, &provenance);
        // F-18: the FINAL artifact write is atomic; its failure is FATAL to the run
        // (TrainFail::Io — the user asked for exactly this artifact; "0 ok with no
        // file" would be the lie). F-19 contrast: snapshots degrade, the final save
        // propagates.
        write_atomic(std::path::Path::new(path), &bytes).map_err(TrainFail::Io)?;
        // W6 SIDECAR — the FINAL site: the pair is one artifact, so the sidecar's
        // failure is FATAL (never a zero exit beside a dead-on-arrival artifact).
        // THE I.2 PAIR-INTEGRITY LAW: the savefile has
        // ALREADY landed here, so a sidecar failure (e.g. ENOSPC landing exactly
        // between the two writes) leaves a COMPLETE-but-moment-less .bin on disk —
        // every later resume of that orphaned pair is dead-on-arrival (the coherence
        // laws refuse it). Classified Load, NOT Io: the artifact got written but is
        // integrity-broken, and "io error" would tell the user a plain retry is
        // harmless when the on-disk pair is broken; exit 3 (cli.rs's Load arm) names
        // the artifact state. The snapshot site degrades exactly per F-19; the
        // error-path-only reclassification leaves every success-path byte untouched.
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
    // m.4 THE SESSION-RATE LAW: on a resume `target` is the ABSOLUTE token count,
    // so dividing it by this session's wall time reports the prior session's work
    // as this session's throughput (the progress line already solved this with its
    // t0-seed law). Fresh runs have t0 = 0 and keep their exact value.
    let tok_per_sec = if wall_secs > 0.0 {
        (target - t0) as f64 / wall_secs
    } else {
        0.0
    };

    Ok(crate::config::TrainReport {
        tokens: target,
        // BYTE-PINNED REPORT LAW (F-22): the f32 → f64 cast here (f32-mean online CE
        // promoted into the f64 report field) is INTENTIONAL and pinned by
        // bit-equality tests (tests/laws.rs and tests/big_scale.rs compare
        // rep.ce_window.to_bits()); the f32 rounding is part of the determinism
        // contract — do NOT "improve" it to a pure-f64 mean.
        ce_window: mean as f64,
        wall_secs,
        tok_per_sec,
        h1: Some(h1),
        h2: Some(h2),
        // PROGRESS-LINE law: the run is COMPLETE here — 100 %, eta 0.
        pct: 100.0,
        eta_secs: 0.0,
    })
}
