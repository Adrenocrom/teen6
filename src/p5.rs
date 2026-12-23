//! §6.4 P5 research harness (wave I): the mitosis-growth vs fixed-size comparison —
//! the age-differentiated arm's §6.4 posture as a FLAGGED P5 research run (spec §5.4 end
//! + §6.4 table; paper §7 phase 5). NOT A GATE: P5 runs are explicitly not gated
//! (§6.4's gate discipline sentence); the D-VY-12 registered residual is now BUILT —
//! this module is the harness, and the run-log carries the D-VY-12-superseding note.
//!
//! Spec quotes (spec_v_6_0.md):
//! - §5.4 end (line ~830): "the age-differentiated arm appears in §6.4 only as a flagged
//!   P5 research run (mitosis-growth vs fixed-size comparison, paper §7 phase 5)"
//! - §6.4 gate discipline (line ~936): "thresholds above are fixed now ... (the only
//!   recalibration channel is the §5.5 structural calibration, which is itself
//!   preregistered)" — and the P5-class rows in the §6.4 table are the flagged
//!   research-run class (never PASS/FAIL gate predicates).
//!
//! D-registry (the wave-I interpretation notes; the in-code registry style):
//!
//! - **D-P5-1 (the arm-F operationalization).** NEITHER the spec nor paper §7 phase 5
//!   defines the "fixed-size" arm's exact configuration. Implemented as the operational
//!   reading: arm F runs N_init = N_max (Exec::new's D-mask-init overridden per-arm —
//!   the mask-initialized free pool is empty) with the structural machinery FULLY
//!   DISABLED: no mitosis, no pruning, no synaptogenesis, and NO structural ticks
//!   SCHEDULED AT ALL (a plain §3.1–§3.3 online-trained model at fixed N). The
//!   disabling seam is the driver's cfg-driven structural cadence: with the new
//!   TrainCfg.structural_enabled = false the driver skips the §3.5-step-8 block
//!   ENTIRELY (no burn, no counters, no run-log tick rows) — the honest fixed-size
//!   baseline, not a "ticks-that-always-noop" fake. Arm M is the DEFAULT structural
//!   law exactly as shipped (N_init = N_max/2 per D-mask-init, ticks every
//!   T_evo = 128, mitosis/pruning/synaptogenesis enabled). Both arms share the SAME
//!   token stream, seed, token budget and eval laws; the harness emits the arm-F
//!   honesty row ("arm F: structural events disabled (fixed-size comparison, P5
//!   research)") everywhere an arm-F result is rendered.
//! - **D-P5-2 (the CLI contract; defaults PINNED for reproducibility).** `teen6
//!   p5-compare --source PATH [--tokens N] [--seed U64] [--config first|mid|max]`.
//!   Defaults are PINNED (the re-runs are reproducible): --tokens 65536, --seed 7,
//!   --config first. The preset applies to BOTH arms (topology + eval fields only, the
//!   D-G1 law); the LR pair is ALWAYS the §7 config's (η_core 1e-4, η_out ×100 — never
//!   a preset target); the θ pair is the INTERIM constant pair for both arms (0.05 /
//!   0.01) — §5.5's calibrated θ are a gated-run law, and the harness is explicitly
//!   NOT gated; the §6.2 eval cadence laws are the standard ones (W_eval = 2^k, the
//!   burn-in exclusion, the H1/H2 references) — the harness arms are the crate's
//!   train_stream runs verbatim, only the structural cadence differs. The CPU V-A
//!   route ONLY; every other route is a loud exit-1 refusal (below). The stdout is a
//!   pure function of the tokens/seed/preset (law 7: two identical invocations are
//!   byte-identical; the wall-time column is disclosed as machine-dependent and is
//!   EXCLUDED from the pin — it is rendered per-run and pinned only as parseable).
//! - **D-P5-3 (route + scope refusals — the loud-refusal law).** The harness refuses
//!   loudly (exit 1) any non-CPU-V-A route or out-of-scope flag: `--backend gpu`
//!   (GPU_PORT_CONTRACT §5 scope), `--variant vb` (the V-B R0-only posture cannot
//!   carry the mitosis arm), `--track-eprop`/`--track-force`/`--track-decoll`/
//!   `--track-decoll-adamax` (the Annex-C tracks are train-verb session scope —
//!   D-A14), `--young-matter` (the exact message: young matter is a separate P5
//!   research run, not part of this harness — the §5.4 arm the §6.4 P5 row names rides
//!   its own flagged run, not the M-vs-F harness), `--gates`/`--damage` combinations
//!   (the gate/damage verbs are separate surfaces — the harness composes NOTHING),
//!   and a savefile request (the harness is ephemeral: no --save, no --load, no
//!   --save-every — a research run leaves no artifacts; the §A.2 persistence law is
//!   a train-surface law). The refusals are the D-rgate/D-VY-11/D-A14 refusal-family
//!   pattern (never silent no-ops).
//! ─────────────────────────────────────────────────────────────────────────────────

use crate::model::param_count;

/// Arm F's honesty row (the D-P5-1 wording, exact; emitted on stdout and into the
/// comparison's arm-F run-log section).
pub const ARM_F_HONESTY_ROW: &str =
    "arm F: structural events disabled (fixed-size comparison, P5 research)";

/// The --young-matter refusal's EXACT wording (D-P5-3; the D-VY-11 refusal-family
/// format: "<flag>: REFUSED — <reason> (D-P5-3)").
pub fn young_matter_refusal_line() -> String {
    "--young-matter: REFUSED — young matter is a separate P5 research run, not part of this harness (D-P5-3)".to_string()
}

/// The per-arm harness result (the comparison table's row payload; everything but the
/// wall-time is a deterministic function of the invocation).
#[derive(Clone, Debug)]
pub struct P5Arm {
    pub label: char,                  // 'M' (mitosis-growth) / 'F' (fixed-size)
    pub tokens: u64,
    pub wall_seconds: f64,
    pub births: u64,
    pub prunes: u64,
    pub birth_limited_noops: u64,
    pub end_n: usize,                 // the ACTIVE mask count at end of run
    pub params_count: u64,            // crate::model::param_count(nh)
    pub online_ce_mean: f32,
    pub online_ce_last_window: f32,
    pub escape_tick: Option<u64>,     // the sustained-escape tick if any (None = none)
    pub eval_ticks: usize,
    pub struct_tick_rows: usize,      // the arm's run log's per-tick row count (D5)
    /// the arm's run log (the persisted D5/structural truth + the comparison section
    /// appended by run_arms — the §5.2 run-log law's harness surface; P5 runs leave no
    /// savefile (D-P5-3), so the in-memory log is the arm's only log artifact).
    pub run_log: Vec<String>,
    /// the arm's START growth headroom (N_max − N_init = nh/2 per D-mask-init;
    /// arm F carries 0 — its N_init = N_max), the delta row's denominator arm.
    pub headroom_start: usize,
}

impl P5Arm {
    /// The comparison-table row (the DETERMINISTIC fields; law 7 keeps the wall read on
    /// its own measured row — a wall inside the compared rows would make the stdout
    /// machine-dependent and unpinable).
    pub fn table_row(&self) -> String {
        let esc = match self.escape_tick {
            Some(t) => t.to_string(),
            None => "none".to_string(),
        };
        format!(
            "arm {}: tokens={} births={} prunes={} noops={} end-N={} params={} online-CE(mean)={:.6} CE(last-window)={:.6} escape-tick={} eval-ticks={} struct-tick-rows={}",
            self.label, self.tokens, self.births, self.prunes,
            self.birth_limited_noops, self.end_n, self.params_count,
            self.online_ce_mean, self.online_ce_last_window, esc, self.eval_ticks,
            self.struct_tick_rows,
        )
    }
}

/// The measured wall row (the D-G2b plausibility-pinned class: real Instant reads,
/// machine-dependent, NEVER part of the byte-compared stdout — the determinism pin
/// filters the `measured wall:` line).
pub fn wall_row(m: &P5Arm, f: &P5Arm) -> String {
    format!(
        "measured wall: arm M {:.3}s | arm F {:.3}s | Δ(M−F) {:+.3}s",
        m.wall_seconds, f.wall_seconds, m.wall_seconds - f.wall_seconds
    )
}

/// The M-vs-F delta row (the comparison table's closing line).
pub fn delta_row(m: &P5Arm, f: &P5Arm) -> String {
    // CE drift: arm M minus arm F (f32, from the runs' own instruments; a printed
    // comparison, never a gate).
    let d_ce_m = (m.online_ce_mean - f.online_ce_mean) as f64;
    let d_ce_w = (m.online_ce_last_window - f.online_ce_last_window) as f64;
    // "births headroom used": the START headroom (N_max − N_init = nh/2 per
    // D-mask-init; arm F runs the full-size init and NEVER grows — its end_n IS the
    // shared N_max) minus the headroom still free at arm M's end-of-run.
    let n_max = f.end_n; // arm F is the fixed geometry: its end_n == N_max (D-P5-1)
    let headroom_free_at_end = n_max.saturating_sub(m.end_n);
    let headroom_used = m.headroom_start.saturating_sub(headroom_free_at_end);
    format!(
        "delta (M−F): ΔCE(mean)={d_ce_m:+.6} ΔCE(last-window)={d_ce_w:+.6} births-headroom-used={headroom_used} (arm M births={} vs arm F births=0)",
        m.births
    )
}

/// Run BOTH arms over the same token stream + seed + token budget (D-P5-1/D-P5-2) and
/// return them (the CLI renders the comparison; the run logs keep the honest arm rows).
pub fn run_arms(
    cfg: &crate::train::TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
) -> (P5Arm, P5Arm) {
    let _ = param_count; // (the params_count fields are filled via crate::model::param_count below)
    // ---- arm M: the DEFAULT structural law exactly as shipped.
    let t0 = std::time::Instant::now();
    let (rep_m, _params_m, exec_m) = crate::train::train_stream(
        &{ let mut c = cfg.clone(); c.structural_enabled = true; c },
        corpus,
        held_out,
        true,
    );
    let wall_m = t0.elapsed().as_secs_f64();
    let arm_m = P5Arm {
        label: 'M',
        tokens: rep_m.cost_measured.as_ref().map_or(0, |m| m.tokens),
        wall_seconds: wall_m,
        births: rep_m.births,
        prunes: rep_m.prunes,
        birth_limited_noops: rep_m.birth_limited_noops,
        end_n: exec_m.mask_h.iter().filter(|&&m| m).count(),
        params_count: crate::model::param_count(cfg.nh),
        online_ce_mean: rep_m.online_ce_mean,
        online_ce_last_window: rep_m.online_ce_last_window,
        escape_tick: rep_m.escape_at,
        eval_ticks: rep_m.eval_ticks.len(),
        struct_tick_rows: rep_m.struct_run_log.iter().filter(|l| l.starts_with("tick=")).count(),
        run_log: rep_m.struct_run_log.clone(), // the arm-M D5 log (the comparison section appends below)
        headroom_start: cfg.nh / 2, // D-mask-init: N_max − N_init
    };
    // ---- arm F: fixed-size (N_init = N_max; NO structural events, NO structural ticks
    // scheduled — D-P5-1). The SAME stream/seed/budget; train_stream with the
    // structural cadence disabled (the D-P5-1 driver seam) + the FULL-size mask init
    // (fixed_n_init).
    let t1 = std::time::Instant::now();
    let (rep_f, _params_f, exec_f) = crate::train::train_stream(
        &{
            let mut c = cfg.clone();
            c.structural_enabled = false;
            c.fixed_n_init = true;
            c
        },
        corpus,
        held_out,
        true,
    );
    let wall_f = t1.elapsed().as_secs_f64();
    let mut arm_f = P5Arm {
        label: 'F',
        tokens: rep_f.cost_measured.as_ref().map_or(0, |m| m.tokens),
        wall_seconds: wall_f,
        births: rep_f.births,
        prunes: rep_f.prunes,
        birth_limited_noops: rep_f.birth_limited_noops,
        end_n: exec_f.mask_h.iter().filter(|&&m| m).count(),
        params_count: crate::model::param_count(cfg.nh),
        online_ce_mean: rep_f.online_ce_mean,
        online_ce_last_window: rep_f.online_ce_last_window,
        escape_tick: rep_f.escape_at,
        eval_ticks: rep_f.eval_ticks.len(),
        struct_tick_rows: rep_f.struct_run_log.iter().filter(|l| l.starts_with("tick=")).count(),
        run_log: {
            // the arm-F run log: the honesty row LEADS the section (the D-P5-1 wording,
            // declared on the disabled arm's own log; the arm F log has no D5 tick rows
            // — the structural cadence was never scheduled).
            let mut log = vec![ARM_F_HONESTY_ROW.to_string()];
            log.extend(rep_f.struct_run_log.iter().cloned());
            log
        },
        headroom_start: 0, // N_init = N_max: no headroom, no births
    };
    // ---- D-P5-2: the comparison section into EACH arm's run log (the emit law: both
    // the stdout AND each arm's run-log section carry the table + the delta row).
    let section = {
        let mut s = vec!["p5-compare section (the M-vs-F comparison; D-P5-1):".to_string()];
        s.push(arm_m.table_row());
        s.push(arm_f.table_row());
        s.push(delta_row(&arm_m, &arm_f));
        s.push(wall_row(&arm_m, &arm_f)); // the measured (machine-dependent) row, last
        s
    };
    let mut arm_m = arm_m;
    arm_m.run_log.extend(section.iter().cloned());
    arm_f.run_log.extend(section.iter().cloned());
    (arm_m, arm_f)
}

/// The stdout render (the comparison table + the arm honesty row + the measured wall
/// row; law 7: the `measured wall:` row is the ONLY machine-dependent line — the
/// determinism pin filters exactly that line).
pub fn render(m: &P5Arm, f: &P5Arm) -> String {
    let mut out = String::new();
    out.push_str("p5-compare (§6.4 P5 research run — mitosis-growth vs fixed-size; NOT a gate):");
    out.push('\n');
    out.push_str(ARM_F_HONESTY_ROW);
    out.push('\n');
    out.push_str(&m.table_row());
    out.push('\n');
    out.push_str(&f.table_row());
    out.push('\n');
    out.push_str(&delta_row(m, f));
    out.push('\n');
    out.push_str(&wall_row(m, f));
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::Rung;
    use crate::train::TrainCfg;

    /// The lib-side M-vs-F law (the harness's own pins; the CLI e2e pins live in
    /// tests/p5_compare.rs): (a) arm F carries ZERO births/prunes/noops and ZERO
    /// structural-tick rows while arm M carries the full cadence rows; (b) the two arms'
    /// shared stream/seed/budget makes every non-wall field deterministic; (c) the
    /// render carries the honesty row + the parseable delta row.
    #[test]
    fn p5_two_arms_same_stream_f_is_fixed_size_m_is_the_shipped_law() {
        // Tiny smoke geometry (nh 16, slab 4 — the suite's smoke-fixture cost class);
        // --warmup 1 --age-min 1 are NOT passed here: the DEFAULT growth constants keep
        // the mitosis conjuncts closed on this budget, so arm M's births are 0 AND arm
        // F's are 0 — the pin is on the SHAPE (arm F: NO tick rows at all; arm M: the
        // full tick-row cadence at T_evo = 128), which is D-P5-1's operationalization,
        // plus the CLI's --warmup/--age-min crossing pins prove the live mitosis laws.
        let cfg = TrainCfg {
            nh: 16,
            slab: 4,
            rung: Rung::R0,
            eval_shift: 12,
            max_tokens: 2048,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = crate::vbytes::periodic_fixture(4096, b"abcabx");
        let held = crate::vbytes::periodic_fixture(4096, b"abc");
        let (m, f) = run_arms(&cfg, &corpus, &held);
        // (a) the FIXED-SIZE shape:
        assert_eq!((f.births, f.prunes, f.birth_limited_noops), (0, 0, 0), "arm F: zero structural events (D-P5-1)");
        assert_eq!(f.struct_tick_rows, 0, "arm F: no structural ticks scheduled (D-P5-1)");
        assert_eq!(f.end_n, cfg.nh, "arm F: N_init = N_max (the full-size init)");
        assert!(f.online_ce_mean.is_finite(), "arm F trained online (a plain §3.1–3.3 model)");
        // ... and arm M carries the shipped cadence:
        assert_eq!(m.end_n, cfg.nh / 2, "arm M: the D-mask-init N_init = N_max/2 law (no growth on this budget)");
        assert!(m.struct_tick_rows > 0, "arm M: structural ticks scheduled every T_evo = 128 (the full cadence rows)");
        assert_eq!(m.struct_tick_rows, 2048 / 128, "arm M: exactly one D5 row per T_evo budget");
        // (b) determinism of the non-wall fields: a rerun is identical.
        let (m2, f2) = run_arms(&cfg, &corpus, &held);
        assert_eq!(m.online_ce_mean.to_bits(), m2.online_ce_mean.to_bits());
        assert_eq!(f.online_ce_mean.to_bits(), f2.online_ce_mean.to_bits());
        assert_eq!((m.births, m.prunes, m.struct_tick_rows), (m2.births, m2.prunes, m2.struct_tick_rows));
        // (c) the render: the arm rows + the honesty row + a parseable delta row
        let r = render(&m, &f);
        assert!(r.contains(ARM_F_HONESTY_ROW), "the arm-F honesty row: {r}");
        assert!(r.contains("arm M: tokens="), "the M row: {r}");
        assert!(r.contains("arm F: tokens="), "the F row: {r}");
        let d = r.lines().find(|l| l.starts_with("delta (M−F):")).expect("the delta row");
        assert!(d.contains("ΔCE(mean)="), "the ΔCE column: {d}");
        assert!(d.contains("births-headroom-used="), "the headroom column: {d}");
        // the measured wall row is present and parseable (machine-dependent, law 7 —
        // never part of the byte-compared stdout; the CLI determinism pin filters it):
        let w = r.lines().find(|l| l.starts_with("measured wall:")).expect("the wall row");
        assert!(w.contains("arm M") && w.contains("arm F"), "the wall row names both arms: {w}");
        // the comparison section landed in EACH arm's run log (the D-P5-2 emit law):
        for (label, arm) in [("M", &m), ("F", &f)] {
            assert!(
                arm.run_log.iter().any(|l| l.contains("p5-compare section")),
                "arm {label}: the comparison section is in the run log",
            );
            assert!(
                arm.run_log.iter().any(|l| l.starts_with("delta (M−F):")),
                "arm {label}: the delta row is in the run log section",
            );
        }
    }

    /// D-P5-1's mitosis-side law on the harness: with the growth conjuncts opened
    /// (--warmup 1 --age-min 1 in the p5-compare CLI), arm M BIRTHS (the shipped
    /// §5.2 law consumes the free pool) while arm F STILL carries exactly zero
    /// structural events and stays at N_init = N_max — the arms' only difference is
    /// the structural cadence (the comparison's controlled variable).
    #[test]
    fn p5_open_growth_m_births_f_stays_fixed() {
        let cfg = TrainCfg {
            nh: 16,
            slab: 4,
            rung: Rung::R0,
            eval_shift: 20, // no eval boundaries (the pure-structural proof)
            max_tokens: 1024,
            state_rung_auto: false,
            warmup: 1,
            age_min: 1,
            ..TrainCfg::default()
        };
        let corpus = crate::vbytes::periodic_fixture(4096, b"abcdefg");
        let held = crate::vbytes::periodic_fixture(1024, b"abc");
        let (m, f) = run_arms(&cfg, &corpus, &held);
        assert!(m.births >= 1, "arm M: the shipped §5.2 law consumed the free pool ({:?})", m);
        assert_eq!(f.births, 0, "arm F: the structural machinery is disabled");
        assert_eq!(f.end_n, cfg.nh, "arm F: fixed at N_init = N_max through the run");
        assert!(m.end_n > cfg.nh / 2, "arm M: the births landed (end-N > N_init)");
        assert_eq!(m.struct_tick_rows, 1024 / 128, "arm M's full tick cadence (rows per T_evo)");
        assert_eq!(f.struct_tick_rows, 0, "arm F: NO tick rows");
    }
}
