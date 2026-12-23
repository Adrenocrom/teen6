//! §4.7 weight-matter ladder driver (wave H1): the gated mid-run upgrades R0 → R1 → R2
//! on the CPU V-A route — the CONSOLIDATED TRANSITION TABLE of spec_v_6_0.md (§4.7, the
//! §4.1 ladder's weight rungs), with the §4.4 state-gate (R_gate) weight-stability
//! coupling. The module is the crate's in-code deviations registry for the wave
//! (annexc.rs D-A / damage.rs D-C / calib.rs D-D / cli.rs wave-G1 style); BUILD_NOTES §6
//! indexes the ids and tests/docs_consistency.rs pins the id list.
//!
//! ─────────────────────────────────────────────────────────────────────────────────────
//! WAVE-H1 D-REGISTRY (spec quotes verbatim; every interpretation of an underdetermined
//! point is a D-VH-nn entry. The spec text quoted below is from spec_v_6_0.md):
//!
//! - **D-VH-1 (the four uniform weight-matter families; W_out's rung).** §4.1 "Rung
//!   uniformity rule: all four weight-matter families (\mathcal{W}, \mathcal{C},
//!   \mathcal{I}, \mathcal{O}) sit on the same weight rung at any time t (single global
//!   knob)". §2.1 maps the weight families to W_hv, W_hh, W_inα, W_hhα, W_out — but W_out's
//!   row is the readout: "readout; zero-init (fix §1.2-2)", and §2.1 gives W_out NO
//!   R1/R2 dtype arrow ("FP16 (R0)" only, unlike the other four rows' "→ int8/ternary
//!   (R1–R2)"), and §4.1's order-rationale item 4 keeps "Readout logits: keep fp32".
//!   The implemented ladder therefore covers EXACTLY W_hv / W_hh / W_inα / W_hhα (the
//!   §2.1 rows that carry the R1/R2 arrows; the crate's W/C/I/O convention), holds
//!   W_out FIXED at R0 for the ladder's lifetime, and leaves both bias families at their
//!   §2.1 FP16 carriers (the per-(row, slab) α machinery §4.2 defines for matrix
//!   families has no 1-D bias law anywhere in §4 — a ladder target would be an invented
//!   law). The ladder transition moves the four tensor families together (single
//!   global knob).
//! - **D-VH-2 (consult order at a scheduled tick).** The task asks the driver to decide
//!   whether the weight ladder precedes or follows the state gate. Both orders delay a
//!   same-tick state promotion identically (the state gate reads w_gate_tick == 15
//!   before the ladder consult, or a just-promoted-and-reset 0 after it — §4.4's
//!   "weight matter has been at its target rung for the full window" cannot be
//!   satisfied AT the weight transition's own tick either way). Implemented: the state
//!   gate consult runs FIRST (unchanged pre-wave call sequence, byte-identical for
//!   runs that never reach a ladder gate — the minimal-diff law), then the ladder
//!   consult. The state gate at tick T+n reads the ladder's window state as it stood
//!   after tick T+n−1's update.
//! - **D-VH-3 (the weight-stability coupling read; §4.4 verbatim).** §4.4: "state rung
//!   may only leave the pre-gate posture (fp32 storage) after ALL of: (G-weight) Weight
//!   matter has sat at the *same* rung for 16 consecutive scheduled eval ticks …" — and
//!   the task: state promotion additionally requires the weight ladder's G-weight window
//!   satisfied at the current weight rung. Implemented as r_gate_tick's promotion
//!   precondition `weight_stable`:
//!     `weight_stable = (exec.w_gate_tick >= 16) || (exec.weight_rung == R2)`, because
//!   §4.7's ladder reaches its TOP weight rung at R2 — from there the G-weight
//!   condition's content ("weights stable") is satisfied by the rung's own position and
//!   the ladder's per-tick hygiene zeroing of w_gate_tick (the r_gate top-rung arm's
//!   mirror) must not deadlock the state gate; the ladder's REVERTS (a rung change)
//!   leave w_gate_tick == 0 → the state gate correctly waits for the new rung's fresh
//!   window. A FAILED promotion extra (stuck-frac / parity / refusal) does NOT reset
//!   w_gate_tick — the window keeps counting (the extra is re-evaluated at every
//!   completed-window boundary) — so w_gate_tick ≥ 16 persists and the state gate reads
//!   the weights STABLE (they are: the rung has not changed; §4.4's conjunct is
//!   same-rung time, not promotion success). A ladder G-CE restart DOES reset the
//!   window (the weights regressed — genuinely unstable).
//!   The blocked-promotion arm is a SILENT no-op in r_gate (the same class as its
//!   top-rung hygiene arm; the ladder's own log carries the observable decision lines)
//!   and the window is NOT reset — a gate-only blocking, chosen because §4.4's window
//!   conjunct is about weight-rung stability, not about the state window's own earned
//!   progress (the alternative — resetting the state window on every blocked boundary —
//!   would make a stable-weights-late-couple run unable ever to promote).
//!   Forced-run reading: a `--force-rung R1|R2` start (the §A.1 CLI-priority override,
//!   "logged as a §4.7 G-weight interrupt and resets all gate timers") counts as
//!   STABLE FROM TICK 0 in the R2 case (top rung, above); in the R1 case the rung is
//!   fixed by the CLI's own logged decision — the G-weight window still counts its
//!   16 in-run ticks (they are real same-rung ticks) and saturation reaches the state
//!   gate at tick 16 as in the unforced case. GPU route: `weight_stable = true`
//!   unconditionally — GPU_PORT_CONTRACT §5 fixes the GPU stream's matter "at its
//!   construction rung" (the rung is constant for the whole run ⇒ the G-weight conjunct
//!   is trivially satisfied there; the CLI refuses non-R0 GPU runs and the wave-H1
//!   ladder is scope-refused on the route). V-B route: no R_gate consult at all
//!   (documented V-B scoping — S lives at its fixed posture).
//! - **D-VH-4 (the stuck-synapse fraction's "last eval window").** §4.7 row R0→R1:
//!   "G-weight + G-CE + stuck-synapse fraction at R0 measured < 1% over last eval
//!   window (SR verified)"; §4.3: "measure stuck-synapse fraction (share of matter
//!   scalars whose code did not change over an eval window)". The pre-wave instrumentation
//!   (exec.wb_writes/wb_changes) is per-RUN cumulative (the report's stuck_frac =
//!   changed/writes over the whole run). Extended to a per-window STREAMING
//!   measurement: at every scheduled eval tick boundary the driver takes the DELTA of
//!   the counters since the previous boundary (the writeback sweep of exactly the last
//!   scheduled interval — eval-pause bytes consume no writebacks, so the interval is
//!   purely online) and `stuck_frac_window = delta_changes / delta_writes` (0 when no
//!   writes). The value feeds the R0→R1 extra and the report field
//!   `TrainReport.stuck_frac_last_window` (additive; the pre-wave report rows are
//!   untouched). Interpretations: "last eval window" = the SINGLE most recent
//!   scheduled interval (the literal §4.3 "over an eval window" reading; not a
//!   16-window mean); the report field carries the LAST measured value (0.0 when the
//!   run completed no tick).
//! - **D-VH-5 (the R0-ablation reference; forced-R1 climbs refused).** §4.7 row R1→R2:
//!   "G-weight + G-CE + int8 online-CE parity within +2% of the R0 reference (an
//!   explicit ablation run must exist)". Task: "the reference is the CE recorded at the
//!   last R0 eval tick before the R0→R1 promotion (in-run ablation reference). If the
//!   run STARTED at R1 (--force-rung R1), there is no R0 reference in-run → R1→R2 climb
//!   is REFUSED with a loud logged message ('requires the R0 ablation reference; not
//!   decidable in-run')". Implemented exactly: exec.w_r0_ref is armed at EVERY
//!   scheduled tick while the rung is R0 (so at the R0→R1 promotion it holds the
//!   promotion tick's CE — the last R0 eval tick), and an R1→R2 consult without it is
//!   refused loudly (once per continuous refusal stretch — the driver's dedup law,
//!   the same one-run-record the §5.2 no-op counter uses). The same refusal fires for
//!   a LOADED R1 savefile without a persisted reference (D-VH-9: the references
//!   persist only with the realized tail).
//! - **D-VH-6 (the R1→R2 parity read).** §4.7's R1→R2 phrase "int8 online-CE parity
//!   within +2% of the R0 reference": the parity read is THIS boundary's held-out CE
//!   (the most recent R1 evaluation, the rung whose matter is being promoted) against
//!   w_r0_ref × (1 + 2%), reusing r_gate's exact `ce_within_budget` predicate (the
//!   crate's one G-CE budget law — never duplicated). The G-CE WINDOW arm (vs the
//!   carried candidacy reference) has independently guarded every in-window tick;
//!   the parity arm is the transition-specific extra.
//! - **D-VH-7 (the G-CE arm's realized/candidacy split; the mandatory revert).** §4.7:
//!   "G-CE fires when: most recent held-out CE at candidate rung > pre-transition
//!   reference × 1.02 (§4.4)"; the table's revert row: "any → any (revert): mandatory
//!   when G-CE … fires"; and "In all fire cases the gate timers reset and the R_gate
//!   candidate window restarts". Reconciled (the revert ASYMMETRY §4.4 names): a
//!   violation against the CANDIDACY reference (no promotion consumed the window) is
//!   a REFUSE-AND-RESTART — mirror r_gate's GCERestart: window reset, the reference
//!   carried forward (r_gate verbatim). A violation against a REALIZED reference —
//!   the rung the ladder already climbed — is the MANDATORY one-rung REVERT (any→any,
//!   down one rung), the demoted rung's pre-transition reference re-arming at the
//!   revert tick (r_gate's "the new posture's reference arms at THIS tick's CE"
//!   pattern, read downward; the window is 0 there). R0 is the ladder's bottom rung:
//!   a violation at R0 (nothing to demote to) is the restart class. NaN/None-safe
//!   exactly like r_gate's arm (a NaN CE carries no evidence; the arm cannot fire).
//!   The ladder's pre-transition CANDIDACY reference arms at the window's first tick —
//!   r_gate's documented D-rgate-gce-ref rule ("the G-CE pre-transition reference is
//!   the held-out CE at the first tick of the candidate window") implemented LIVE for
//!   the ladder (r_gate's own driver-side reference arming is untouched — pre-wave
//!   state-gate behavior byte-identical).
//! - **D-VH-8 (CLI-priority × savefile rung on train --load).** §A.1: "an explicit CLI
//!   flag beats the savefile, which beats the built-in default — --reset-rates-style
//!   overrides re-derive the affected timers from the CLI values and log the event";
//!   §A.1's --load: "Loads weights, scales, trackers and eval state from a savefile".
//!   An explicit `--force-rung` that CONFLICTS with the loaded savefile's weight rung
//!   is REFUSED (exit 1): the flag beats the savefile for TIMERS (which the resets
//!   re-derive), but a matter RUNG is not a timer — honouring it would need a load-time
//!   re-quantization (a lossy §4.2 rewrite OUTSIDE the §4.4/§4.7 gated transition
//!   mechanic), and doing nothing would silently run the CLI's flag as a fake-noop.
//!   Resume at the savefile's rung without the mismatched flag is the sanctioned path.
//! - **D-VH-9 (savefile compat law: the optional WLAD block).** Protocol found: the
//!   crate's additive-section precedent is the §5.5 calibrated-θ "THZ0" trailing block
//!   of section [1] (absent on uncalibrated engines → bit-identical pre-wave-D bytes;
//!   D-D6) and the V-B section [10] (absent on V-A files). The ladder's state rides an
//!   optional 32-byte trailing block of section [6] ([magic "WLAD"][u64 w_gate_tick]
//!   [u32 flags: bit0 realized, bit1 gce_ref, bit2 r0_ref][u64 ref_bits][u64 r0_bits]),
//!   written EXACTLY when the ladder state is not derivable from section [1]'s rung —
//!   i.e. when a ladder PROMOTION has been realized in-run (exec.w_ref_realized). Every
//!   default-path save (a run that never promoted) stays BYTE-IDENTICAL to the
//!   pre-wave-D-era writer (the D-D6 law; pinned by the wave-H1 STEP-0 savefile hash).
//!   A no-event run saves NO tail ⇒ a warm resume of it restarts the ladder window
//!   (the rung and its realized posture are [1]-derivable; the window re-counts — a
//!   CONSERVATIVE reading the gate can only benefit from; the carried references re-arm
//!   at the resumed window's first tick per D-VH-7). A realized run persists the
//!   window, the realized bit, and BOTH carried references as exact f64 bit-words
//!   (u64::to_bits — the established u64 codec; no f64 field exists in the format yet,
//!   the bit-transport keeps the §A.2 little-endian law). The loader accepts
//!   pre-wave files (tail absent ⇒ defaults) and a tail on an R0-rung file is ignored
//!   down to its realized bit (realized is impossible at the bottom rung).
//! - **D-VH-10 (a scheduled gate promotion is NOT an interrupt).** §4.7's interrupt-set
//!   discipline enumerates the UNSCHEDULED set exactly: "{mitosis fire, pruning fire,
//!   unscheduled pause on the live stream, user interrupt, event anomaly, matter-ladder
//!   manual override via CLI, --force-rung}"; "scheduled eval pauses (§3.5 step 9) are
//!   explicitly NOT interrupts". A scheduled GATE promotion (whether the ladder's or the
//!   state gate's) is consulted AT a scheduled eval tick and is NOT in the
//!   unscheduled set — therefore a weight promotion does NOT reset the STATE gate's
//!   timer, and the ladder resets ONLY its own counter at the transition ("reset only
//!   the WEIGHT counter; the state gate's own window continues per its own law").
//!   Both counters reset at exactly the same INTERRUPT sites (the shared set, §4.7):
//!   the driver's every interrupt arm (structural fire/no-op, warmup override,
//!   --state-rung manual override, resume-point --reset-trackers/--reset-rates) zeroes
//!   r_gate_tick AND w_gate_tick together.
//! - **D-VH-11 (the SR-verified conjunct).** §4.7 R0→R1's "(SR verified)"; §4.3's
//!   prerequisite: "SR ≥ RN in online CE; stuck-synapse fraction ~0 under SR". The
//!   --writeback rn arm (the P2 A/B, §7 "exists only for the P2 A/B") cannot verify the
//!   §4.3 SR law — the gate is implemented as the run's writeback-rule check: an RN-arm
//!   run never passes the extra (loud blocked line; the window keeps counting — a
//!   P2 ablation run therefore stays at its start rung, exactly the P2 practice).
//! - **D-VH-12 (the transition mechanics; no scale inheritance).** §4.2: re-derive the
//!   per-(row, slab) scales from the dequantized values at the TARGET rung
//!   (α = max|w|/127 per slab for R1; Δ = 0.75·mean-abs then α = mean|w| over nonzeros
//!   for R2); §5.2 rule 6 states the general principle ("parent scales are never
//!   inherited"). Implemented with matter.rs's OWN laws — no new quantize code: the
//!   four families are dequantized (exact per §4.2: R0 reads are identity; R1/R2 reads
//!   are one fp32 multiply) and re-quantized at the target rung by WTensor::quantize_row
//!   (which is the §4.2 law at whatever rung the tensor carries), into a FRESH WTensor
//!   constructed at the target rung (the re-allocation route the task sanctions:
//!   "through Params construction with copy-over via dequantize→quantize, all
//!   deterministic and tested"; storage layouts differ per rung — row_code_len — so an
//!   in-place rung change would need re-allocation anyway). Adam moments (fp32, §4.1
//!   rationale item 3) and the state matter are untouched by weight transitions.
//! - **D-VH-13 (the revert's lossy re-quantization — the registered cost).** The
//!   task: "the R1→R0 re-quantization of dequantized int8 values is lossy — that is
//!   the registered cost". The downward transition dequantizes the int8 lattice
//!   values (α·c, exact per §4.2) and stores their RTNE f16: the α·c product is
//!   generally not an exact f16 lattice point, so the reverted matter sits within
//!   one local f16 ulp of the pre-revert lattice — the revert is the §4.7 mandatory
//!   path and its loss is bounded, disclosed here, and pinned by the RTNE-dequant
//!   golden (module tests).
//! - **D-VH-14 (the ladder consults at every scheduled eval tick; hygiene).** The
//!   ladder driver runs on the CPU V-A route at EVERY scheduled eval tick boundary,
//!   independent of the state gate's auto/manual posture (the gates are separate §4.7
//!   drivers; a --state-rung manual override is a §4.7 interrupt for BOTH windows —
//!   both counters reset). At the top weight rung (R2) the consult is pure
//!   window hygiene (mirror r_gate's top-rung arm: the counter zeroes every tick;
//!   the ladder never produces R3 — R3 is the STATE rung, gated last by the §4.4
//!   state machinery).
//! ─────────────────────────────────────────────────────────────────────────────────────

use crate::matter::{Rung, WTensor};
use crate::model::{Exec, Params};
use crate::r_gate::{ce_within_budget, RGATE_WINDOW};

/// The §4.7 R0→R1 extra's stuck-synapse-fraction budget (< 1% over the last window).
pub const LADDER_STUCK_BUDGET: f64 = 0.01;
/// The §A.2 optional ladder-state tail magic ("WLAD") — see D-VH-9.
pub const LADDER_MAGIC: &[u8; 4] = b"WLAD";
/// The optional ladder-state tail length (16 B; see D-VH-9).
pub const LADDER_TAIL_BYTES: usize = 4 + 8 + 4 + 8 + 8;

/// Outcome of one scheduled-tick ladder consultation (§4.7 table rows).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WeightGateEvent {
    /// promotion: one rung UP, all gate conditions met (§4.7 R0→R1 / R1→R2 rows)
    WPromote { from: Rung, to: Rung },
    /// mandatory revert: one rung DOWN (§4.7 "any → any (revert)" row, §4.4 asymmetry)
    WRevert { to: Rung },
    /// candidacy G-CE violation: the window restarts; the reference carries (D-VH-7)
    WGCERestart,
    /// window counting / a blocked extra (the log lines carry the block reasons)
    WNone,
}

/// The wave-H1 route-scope refusal texts (§ deliverable 3; quoted by the CLI and pinned).
pub const LADDER_SCOPE_VB_MSG: &str =
    "--variant vb: the §4.7 weight-matter ladder is scope-refused on the V-B route (§3.4/§2.3-row-4: V-B is the \"R0 only\" posture — config #3; the gated mid-run upgrades are the CPU V-A driver)";
pub const LADDER_SCOPE_GPU_MSG: &str =
    "--backend gpu: the §4.7 weight-matter ladder is scope-refused on the GPU route (GPU_PORT_CONTRACT §5: the GPU stream fixes matter at its construction rung; the gated upgrades are the CPU V-A driver)";

/// The wave-H2 young-matter route-scope refusal texts (D-VY-11; same law family).
pub const YOUNG_SCOPE_VB_MSG: &str =
    "--variant vb: --young-matter is scope-refused on the V-B route (§3.4/§2.3-row-4: V-B is the \"R0 only\" posture — the §5.4 exception consumes global rung ≥ R1, which V-B cannot carry)";
pub const YOUNG_SCOPE_GPU_MSG: &str =
    "--backend gpu: --young-matter is scope-refused on the GPU route (GPU_PORT_CONTRACT §5: the GPU stream fixes matter at its construction rung — a per-unit rung is a CPU mechanism)";

/// The §4.4 G-weight coupling read the state gate consumes at each promotion moment
/// (D-VH-3): the weight rung has sat at the same rung for the full window, or the
/// ladder is at its top rung (its own hygiene zeroing is a mirror of r_gate's).
pub fn ladder_weight_stable(exec: &Exec) -> bool {
    exec.w_gate_tick >= RGATE_WINDOW || exec.weight_rung == Rung::R2
}

/// Re-quantize the four ladder weight families at `target` exactly per §4.2 / D-VH-12:
/// dequantize the current codes (exact), then quantize each row at the target rung
/// re-deriving the per-(row, slab) scales from the dequantized values. Scales are
/// NEVER inherited (§5.2 rule 6's law applied at the transition). W_out stays R0
/// (D-VH-1); biases/adam/state untouched.
///
/// Wave H2 (D-VY-9, §5.4×§4.7): with a YOUNG population riding the params (the
/// `--young-matter` machinery), the SAME law moves BOTH populations — the matured
/// (main) tensors at `target` above, and the young tensors at the (target − 1) rung
/// ("one rung finer", §5.4) via the young.rs `retune_ladder` (the young population's
/// fp16 content dequantizes → the §4.2 re-derivation at the fine rung). The flag-off
/// path (no young state) is the pre-wave H1 body, byte-identical.
pub fn promote_weights(params: &mut Params, target: Rung) {
    for slot in 0..4 {
        let t: &mut WTensor = match slot {
            0 => &mut params.w_hv,
            1 => &mut params.w_hh,
            2 => &mut params.w_ina,
            _ => &mut params.w_hha,
        };
        let deq = t.dequant_all();
        let (rows, cols, slab) = (t.rows, t.cols, t.slab);
        let mut nw = WTensor::new(rows, cols, slab, target);
        for r in 0..rows {
            nw.quantize_row(r, &deq[r * cols..(r + 1) * cols]);
        }
        *t = nw;
    }
    // ---- wave H2 (D-VY-9): the young population follows the ladder transitions.
    // (A REVERT's demotion of the young rows is lossy like D-VH-13 — the registered
    // cost of the downward direction; the registered young.rs header carries the law.)
    if let Some(young) = params.young.as_mut() {
        young.retune_ladder(target);
    }
}

/// Wave H2 (§5.4/D-VY-9, test-side helper): the MAIN-half of a ladder transition for
/// ONE family given the pre-transition dequantized values — exactly the §4.2/D-VH-12
/// law `promote_weights` applies to the main tensors (the module pins drive this to
/// separate the main-population's law from the young-population's law).
pub fn promote_weights_family_only(main: &mut WTensor, deq_before: &[f32], target: Rung) {
    let (rows, cols, slab) = (main.rows, main.cols, main.slab);
    let mut nw = WTensor::new(rows, cols, slab, target);
    for r in 0..rows {
        nw.quantize_row(r, &deq_before[r * cols..(r + 1) * cols]);
    }
    *main = nw;
}

/// One scheduled-tick consultation of the weight-matter ladder (§4.7 table).
///
/// Call order per the task/D-VH-2: the state gate consults FIRST at the boundary; the
/// ladder consult follows. `held_ce_now` = this tick's held-out slice CE,
/// `held_ce_prev` = the previous scheduled tick's CE (the G-CE budget arm reads the
/// pair), `rule_is_sr` = the run's writeback rule is SR (D-VH-11),
/// `stuck_frac_window` = the D-VH-4 last-window measurement, `quiet` gates stderr.
/// Returns the event + the decision log lines (the caller persists to the run log and
/// prints when not quiet; block/refusal lines are emitted once per continuous stretch
/// by the driver's dedup).
///
/// Refs live on Exec (`w_gce_ref`, `w_r0_ref`): the caller arms them per D-VH-7/5
/// before this call (candidacy at the window's first tick; the R0-ablation reference
/// at every R0 tick).
#[allow(clippy::too_many_lines)]
pub fn ladder_tick(
    exec: &mut Exec,
    params: &mut Params,
    held_ce_now: f64,
    held_ce_prev: Option<f64>,
    rule_is_sr: bool,
    stuck_frac_window: f64,
    quiet: bool,
) -> (WeightGateEvent, Vec<String>) {
    let log: Vec<String> = Vec::new();

    // ---- (a) the G-CE arm (§4.7 verbatim, D-VH-7): the carried reference decides
    // whether the violation is the realized rung's (mandatory revert) or the
    // candidacy's (refuse-and-restart).
    if let (Some(prev), Some(rf)) = (held_ce_prev, exec.w_gce_ref) {
        if prev.is_finite() && rf.is_finite() && rf > 0.0 && !ce_within_budget(prev, rf) {
            exec.w_gate_tick = 0; // "in all fire cases the gate timers reset"
            if exec.w_ref_realized {
                // realized reference: the MANDATORY one-rung revert (§4.7 revert row)
                let from = exec.weight_rung;
                let to = match from {
                    Rung::R2 => Rung::R1,
                    Rung::R1 => Rung::R0,
                    Rung::R0 => Rung::R0, // the bottom rung: handled below (restart class)
                };
                if to != from {
                    promote_weights(params, to);
                    exec.weight_rung = to;
                    exec.w_gate_tick = 0;
                    exec.w_ref_realized = to != Rung::R0; // the bottom rung clears the posture
                    // the demoted rung's pre-transition reference arms HERE (D-VH-7)
                    exec.w_gce_ref = Some(held_ce_now);
                    let line = format!(
                        "§4.7 weight ladder REVERT: {from:?} → {to:?} at token (G-CE regression {prev:.6} > {rf:.6} × (1+2%) — the §4.4/§4.7 mandatory one-rung revert; the demoted rung's reference re-arms at this tick{})",
                        if matches!(from, Rung::R1) {
                            " (the R1→R0 re-quantization of the dequantized int8 lattice is lossy — the §4.2 RTNE read, registered cost D-VH-13)"
                        } else {
                            ""
                        }
                    );
                    if !quiet {
                        eprintln!("{line}");
                    }
                    return (WeightGateEvent::WRevert { to }, vec![line]);
                }
                // R0 bottom rung: the violation is the restart class (fall through)
                exec.w_ref_realized = false;
            }
            // candidacy violation: mirror r_gate's GCERestart — window reset (done),
            // reference CARRIED (r_gate returns Some(rf); the caller keeps it).
            let line = format!(
                "§4.7 weight ladder G-CE: held-out CE {prev:.6} > reference {rf:.6} × (1+2%) — the weight-ladder candidate window restarts (the reference carries)"
            );
            if !quiet {
                eprintln!("{line}");
            }
            return (WeightGateEvent::WGCERestart, vec![line]);
        }
    }

    // ---- (b) the top weight rung: window hygiene only (D-VH-3/14; R3 is the state rung)
    if exec.weight_rung == Rung::R2 {
        exec.w_gate_tick = 0;
        return (WeightGateEvent::WNone, log);
    }

    // ---- (c) the G-weight window arm: 16 consecutive scheduled eval ticks at the same
    // rung (the counter resets at the shared interrupt sites — D-VH-10).
    exec.w_gate_tick += 1;
    if exec.w_gate_tick < RGATE_WINDOW {
        return (WeightGateEvent::WNone, log);
    }

    // ---- (d) the transition-specific extras (§4.7 rows R0→R1 / R1→R2) + the promotion.
    match exec.weight_rung {
        Rung::R0 => {
            // extra 1: the stuck-synapse fraction < 1% over the last eval window (§4.7)
            if !rule_is_sr {
                let line = format!(
                    "§4.7 weight ladder: R0→R1 promotion BLOCKED (the stuck-frac gate requires the SR writeback — §4.7 \"(SR verified)\"; an RN arm cannot verify the §4.3 SR law; window keeps counting)"
                );
                if !quiet {
                    eprintln!("{line}");
                }
                return (WeightGateEvent::WNone, vec![line]);
            }
            if !(stuck_frac_window < LADDER_STUCK_BUDGET) {
                let line = format!(
                    "§4.7 weight ladder: R0→R1 promotion BLOCKED (stuck-frac last window {stuck_frac_window:.6} ≥ {LADDER_STUCK_BUDGET} — the §4.7 <1% gate on the last eval window; window keeps counting)"
                );
                if !quiet {
                    eprintln!("{line}");
                }
                return (WeightGateEvent::WNone, vec![line]);
            }
            let from = exec.weight_rung;
            promote_weights(params, Rung::R1);
            exec.weight_rung = Rung::R1;
            exec.w_gate_tick = 0; // reset ONLY the weight counter (D-VH-10)
            exec.w_ref_realized = true;
            exec.w_gce_ref = Some(held_ce_now); // the realized rung's reference arms here
            let line = format!(
                "§4.7 weight ladder: R0 → R1 (G-weight 16 ticks, G-CE ok, stuck-frac last-window={stuck_frac_window:.6} < 1%)"
            );
            if !quiet {
                eprintln!("{line}");
            }
            (WeightGateEvent::WPromote { from, to: Rung::R1 }, vec![line])
        }
        Rung::R1 => {
            // extra 2: the R0-ablation parity, within +2% of the R0 reference (§4.7)
            let Some(r0rf) = exec.w_r0_ref else {
                // D-VH-5: a run that started at R1 (forced or loaded without the in-run
                // reference) has no R0 ablation — the climb is not decidable in-run.
                let line =
                    "§4.7 weight ladder: R1→R2 REFUSED — requires the R0 ablation reference; not decidable in-run (the reference is the CE recorded at the last R0 eval tick before the R0→R1 promotion; a run that started at R1 has none)".to_string();
                if !quiet {
                    eprintln!("{line}");
                }
                return (WeightGateEvent::WNone, vec![line]);
            };
            if ce_within_budget(held_ce_now as f64, r0rf) {
                let from = exec.weight_rung;
                promote_weights(params, Rung::R2);
                exec.weight_rung = Rung::R2;
                exec.w_gate_tick = 0; // reset ONLY the weight counter (D-VH-10)
                exec.w_ref_realized = true;
                exec.w_gce_ref = Some(held_ce_now); // the realized rung's reference arms here
                let line = format!(
                    "§4.7 weight ladder: R1 → R2 (G-weight 16 ticks, G-CE ok, R0-ablation parity {held_ce_now:.6} ≤ {r0rf:.6} × 1.02)"
                );
                if !quiet {
                    eprintln!("{line}");
                }
                (WeightGateEvent::WPromote { from, to: Rung::R2 }, vec![line])
            } else {
                let line = format!(
                    "§4.7 weight ladder: R1→R2 promotion BLOCKED (R0-ablation parity {held_ce_now:.6} > {r0rf:.6} × 1.02 — the §4.7 within-+2%-of-R0 gate; window keeps counting)"
                );
                if !quiet {
                    eprintln!("{line}");
                }
                (WeightGateEvent::WNone, vec![line])
            }
        }
        Rung::R2 => unreachable!("(b) returned at the top rung"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::WritebackRule;
    use crate::r_gate::RGATE_DCE_BUDGET;
    use crate::u::{ChaCha8, SplitMix64};

    /// Seeded params the R0→R1 promotion-math fixture drives (§ law exact).
    fn seeded_params(n: usize, slab: usize, rung: Rung, seed: u64) -> Params {
        let mut sm = SplitMix64::new(seed);
        let mut p = Params::new(n, slab, rung, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        p
    }

    // ------------------------------------------------------------------ pin 2
    /// The R0→R1 promotion law EXACT (§4.2): for every family/row/slab the promoted
    /// alpha re-derives from the DEQUANTIZED R0 values (α = max|w|/127 on the e4m3
    /// lattice) and every code is the clipped ties-even(w/α) — never the inherited
    /// scale; and the dequant read round-trips the law.
    #[test]
    fn promote_r0_to_r1_rederives_scales_and_codes_law_exact() {
        let n = 8usize;
        let slab = 4usize;
        let mut params = seeded_params(n, slab, Rung::R0, 0x51EED);
        // hand-set deterministic rows over every family (a live-ish mixture incl.
        // zeros; the f16 codes are exact RTNE).
        for slot in 0..4 {
            let t: &mut WTensor = match slot {
                0 => &mut params.w_hv,
                1 => &mut params.w_hh,
                2 => &mut params.w_ina,
                _ => &mut params.w_hha,
            };
            for r in 0..t.rows {
                let mut row = vec![0.0f32; t.cols];
                for (j, w) in row.iter_mut().enumerate() {
                    let _ = j;
                    *w = (((r * 31 + j * 17 + slot * 7) % 41) as f32 - 20.0) / 40.0 * 2.0;
                }
                t.writeback_row(r, &row, &mut ChaCha8::from_u64_seed(r as u64 + 1), WritebackRule::RN);
            }
        }
        // the law's INPUT: the exact dequantized R0 values per family
        let deq_before = |t: &WTensor| t.dequant_all();
        let hv0 = deq_before(&params.w_hv);
        let hh0 = deq_before(&params.w_hh);
        let ina0 = deq_before(&params.w_ina);
        let hha0 = deq_before(&params.w_hha);

        promote_weights(&mut params, Rung::R1);

        let check_family = |t: &WTensor, before: &[f32], name: &str| {
            assert_eq!(t.rung, Rung::R1, "{name}: the rung moved");
            // per-slab alpha re-derivation from the dequantized values, EXACT:
            for r in 0..t.rows {
                for s in 0..t.nslab {
                    let lo = s * t.slab;
                    let hi = ((s + 1) * t.slab).min(t.cols);
                    let mut mx = 0.0f32;
                    for k in lo..hi {
                        mx = mx.max(before[r * t.cols + k].abs());
                    }
                    // the §4.2 law on the e4m3 lattice (D-alpha): α = max|w|/127
                    let want_byte = crate::u::fp8_e4m3_encode(mx / 127.0);
                    assert_eq!(t.alpha[r * t.nslab + s], want_byte, "{name} α @ (row {r}, slab {s}): the §4.2 re-derivation (never inherited)");
                }
            }
            // per element: code == clip(ties_even(w/α)) and dequant == α·code
            for r in 0..t.rows {
                for j in 0..t.cols {
                    let a = t.alpha_of(r, j / t.slab);
                    let w = before[r * t.cols + j];
                    let want_c = if a == 0.0 {
                        0i32
                    } else {
                        (crate::u::round_ties_even(w / a) as i32).clamp(-127, 127)
                    };
                    let got_c = t.dequant(r, j);
                    assert_eq!(got_c, a * (want_c as f32), "{name} element law @ ({r},{j})");
                }
            }
        };
        check_family(&params.w_hv, &hv0, "w_hv");
        check_family(&params.w_hh, &hh0, "w_hh");
        check_family(&params.w_ina, &ina0, "w_ina");
        check_family(&params.w_hha, &hha0, "w_hha");
        // the readout family untouched (D-VH-1): W_out's codes are the R0 f16 bits
        assert_eq!(params.w_out.rung, Rung::R0, "W_out stays at R0 (the §2.1 readout row)");
    }

    // ------------------------------------------------------------------ pin 2 (R2)
    /// The R1→R2 law on the DEQUANTIZED INT8 values: Δ = 0.75·mean|w| per slab, trits,
    /// α = mean|w| over nonzeros — the R1 α is NEVER inherited (the §5.2 rule-6 law).
    #[test]
    fn promote_r1_to_r2_twn_law_on_dequantized_int8_no_scale_inheritance() {
        let n = 8usize;
        let slab = 4usize;
        let mut params = seeded_params(n, slab, Rung::R0, 0x51EEE);
        for slot in 0..4 {
            let t: &mut WTensor = match slot {
                0 => &mut params.w_hv,
                1 => &mut params.w_hh,
                2 => &mut params.w_ina,
                _ => &mut params.w_hha,
            };
            for r in 0..t.rows {
                let row: Vec<f32> = (0..t.cols)
                    .map(|j| (((r * 13 + j * 7) % 19) as f32 - 9.0) / 9.0)
                    .collect();
                t.writeback_row(r, &row, &mut ChaCha8::from_u64_seed(r as u64 + 2), WritebackRule::RN);
            }
        }
        promote_weights(&mut params, Rung::R1);
        // the law's input at the R2 transition: the R1 lattice's dequantized values
        let r1_deq = params.w_hv.dequant_all();
        let r1_alpha = params.w_hv.alpha.clone();
        promote_weights(&mut params, Rung::R2);
        let t = &params.w_hv;
        assert_eq!(t.rung, Rung::R2);
        for r in 0..t.rows {
            for s in 0..t.nslab {
                let lo = s * t.slab;
                let hi = ((s + 1) * t.slab).min(t.cols);
                let n_ = hi - lo;
                let mut sum = 0.0f64;
                for k in lo..hi {
                    sum += (r1_deq[r * t.cols + k].abs()) as f64;
                }
                let delta = 0.75 * ((sum / n_ as f64) as f32);
                let mut a_sum = 0.0f64;
                let mut a_cnt = 0usize;
                for k in lo..hi {
                    let w = r1_deq[r * t.cols + k];
                    if w.abs() > delta {
                        a_sum += w.abs() as f64;
                        a_cnt += 1;
                    }
                }
                let want_alpha = if a_cnt == 0 {
                    0u8
                } else {
                    crate::u::fp8_e4m3_encode((a_sum / a_cnt as f64) as f32)
                };
                assert_eq!(t.alpha[r * t.nslab + s], want_alpha, "R2 α @ (row {r}, slab {s}): the §4.2 TWN law on the DEQUANTIZED R1 values");
                // the trit codes: sgn(w)·1[|w| > Δ] — and the α·t dequant read is the law
                for k in lo..hi {
                    let w = r1_deq[r * t.cols + k];
                    let want_trit = if w.abs() > delta {
                        if w < 0.0 { -1i32 } else { 1i32 }
                    } else {
                        0
                    };
                    let got = t.dequant(r, k);
                    if want_trit == 0 {
                        assert_eq!(got, 0.0, "R2 zero trit @ ({r},{k})");
                    } else {
                        assert_eq!(
                            got,
                            t.alpha_of(r, s) * (want_trit as f32),
                            "R2 magnitude law @ ({r},{k}): dequant == α·t"
                        );
                    }
                }
            }
        }
        // NON-INHERITANCE: at least one slab's R2 α differs from its R1 α (structurally
        // the TWN mean-of-nonzeros law differs from the int8 max/127 law where the math
        // differs; assert the SPECIFIC law values are what landed, above, AND here that
        // the buffers are distinct bytes where the two laws disagree).
        let differs = t
            .alpha
            .iter()
            .zip(r1_alpha.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert!(differs > 0, "the R2 α must differ from the R1 α somewhere (no scale inheritance; the TWN α ≠ the int8 α by construction on this fixture)");
        let _ = r1_alpha;
    }

    // ------------------------------------------------------------------ pin 7 mech
    /// The R1→R0 revert re-quantization golden per row: the int8 lattice values
    /// dequantize (exact §4.2) and land as RTNE f16 — the registered loss (D-VH-13)
    /// pinned bit-exactly as RTNE(dequant).
    #[test]
    fn revert_r1_to_r0_rtne_dequant_golden_per_row() {
        let n = 8usize;
        let slab = 4usize;
        let mut params = seeded_params(n, slab, Rung::R0, 0x51EED1);
        for slot in 0..4 {
            let t: &mut WTensor = match slot {
                0 => &mut params.w_hv,
                1 => &mut params.w_hh,
                2 => &mut params.w_ina,
                _ => &mut params.w_hha,
            };
            for r in 0..t.rows {
                let row: Vec<f32> = (0..t.cols)
                    .map(|j| (((r * 13 + j * 29 + slot * 3) % 23) as f32 - 11.0) / 11.0)
                    .collect();
                t.writeback_row(r, &row, &mut ChaCha8::from_u64_seed(r as u64 + 3), WritebackRule::RN);
            }
        }
        promote_weights(&mut params, Rung::R1);
        let r1_deq_hv = params.w_hv.dequant_all();
        promote_weights(&mut params, Rung::R0); // the revert mechanic (downward, same law)
        let t = &params.w_hv;
        assert_eq!(t.rung, Rung::R0);
        // golden per row: the R0 code == the RTNE f16 of the R1 lattice value (bit-exact)
        for r in 0..t.rows {
            for j in 0..t.cols {
                let want = crate::matter::f16_code(r1_deq_hv[r * t.cols + j]);
                let got = {
                    let o = r * t.row_code_len() + 2 * j;
                    u16::from_le_bytes([t.codes[o], t.codes[o + 1]])
                };
                assert_eq!(got, want, "revert golden @ ({r},{j}): R0 code == RTNE(dequantized R1 lattice value)");
            }
        }
    }

    // ------------------------------------------------------------------ pin 4
    /// The G-CE budget boundary EXACTLY mirrors r_gate's `ce_within_budget` (the crate's
    /// ONE predicate): prev == ref × 1.02 stays within (no restart); one ulp above fires
    /// the restart + the reference carries + the window resets.
    #[test]
    fn gce_budget_boundary_mirrors_ce_within_budget() {
        let rf = 1.0f64;
        let (at, over) = (rf * (1.0 + RGATE_DCE_BUDGET), rf * (1.0 + RGATE_DCE_BUDGET) * 1.0000001);
        // the boundary arm: within-budget prevs never restart the window
        let mut exec = crate::model::Exec::new(8, 10);
        exec.w_gce_ref = Some(rf);
        for i in 0..6 {
            let (ev, _) = ladder_tick(
                &mut exec, &mut seeded_params(8, 4, Rung::R0, 0x51EED2), held_ce_now_dummy(i),
                Some(at), true, 0.0, true,
            );
            assert!(matches!(ev, WeightGateEvent::WNone), "at-budget prevs stay inside (tick {i})");
        }
        assert_eq!(exec.w_gate_tick, 6, "the window kept counting");
        // the violation arm carries the reference and resets the window (r_gate mirror)
        let (ev, _) = ladder_tick(
            &mut exec, &mut seeded_params(8, 4, Rung::R0, 0x51EED2), 0.0,
            Some(over), true, 0.0, true,
        );
        assert_eq!(ev, WeightGateEvent::WGCERestart);
        assert_eq!(exec.w_gate_tick, 0, "violations reset the window");
        assert_eq!(exec.w_gce_ref, Some(rf), "the reference carries (r_gate GCERestart mirror)");
    }

    fn held_ce_now_dummy(i: usize) -> f64 {
        (0.8 + i as f32 * 0.001) as f64 // (held_ce_now is only read at realized transitions here)
    }

    // ------------------------------------------------------------------ pin 3
    /// The stuck-frac extra at R0 completion: a ≥1% window BLOCKS the promotion (the
    /// window keeps counting, re-evaluated next tick); a <1% window promotes exactly
    /// once, and an RN arm never passes the extra (D-VH-11).
    #[test]
    fn stuck_frac_gate_blocks_over_1pct_and_promotes_under() {
        // 16 clean ticks then the extra's decision
        let mk_exec = || {
            let mut e = crate::model::Exec::new(8, 10);
            e.w_gce_ref = Some(1.0);
            e
        };
        let drive = |stuck: f64, rule_is_sr: bool| -> (WeightGateEvent, Rung, u64) {
            let mut exec = mk_exec();
            let mut params = seeded_params(8, 4, Rung::R0, 0x51EED3);
            let mut event = WeightGateEvent::WNone;
            for i in 0..20 {
                // prev = the previous tick's CE (the promotion re-arms the reference at
                // the promotion tick's own CE — the walk stays inside its budget)
                let prev = if i == 0 { 1.0 } else { held_ce_now_dummy(i - 1) };
                let (ev, _) =
                    ladder_tick(&mut exec, &mut params, held_ce_now_dummy(i), Some(prev), rule_is_sr, stuck, true);
                if !matches!(ev, WeightGateEvent::WNone) {
                    event = ev;
                }
            }
            (event, exec.weight_rung, exec.w_gate_tick)
        };
        // 5% stuck: blocked every window; the window keeps counting (≤ 20 ticks' shape)
        let (ev_block, rung, ticks) = drive(0.05, true);
        assert!(matches!(ev_block, WeightGateEvent::WNone), "a 5% window never promotes");
        assert_eq!((rung, ticks), (Rung::R0, 20), "the window kept counting (re-evaluated each tick)");
        // <1% stuck (SR verified): promotes at tick 16 EXACTLY, one rung up, the weight
        // counter reset (the state gate's timer is NOT the weight counter's — D-VH-10).
        let (ev_ok, rung, ticks) = drive(0.001, true);
        assert_eq!(ev_ok, WeightGateEvent::WPromote { from: Rung::R0, to: Rung::R1 });
        assert_eq!((rung, ticks), (Rung::R1, 4), "promoted at tick 16; four further ticks re-count");
        // an RN arm (the P2 --writeback rn law): never passes
        let (ev_rn, rung, _) = drive(0.001, false);
        assert!(matches!(ev_rn, WeightGateEvent::WNone));
        assert_eq!(rung, Rung::R0, "an RN arm never climbs (D-VH-11)");
    }

    /// The realized-posture law AT the promotion (the exact state the promotion leaves).
    #[test]
    fn promotion_leaves_realized_posture_and_resets_only_the_weight_counter() {
        let mut exec = crate::model::Exec::new(8, 10);
        exec.w_gce_ref = Some(1.0);
        exec.r_gate_tick = 9; // the STATE gate's own window (untouched by weight transitions)
        let mut params = seeded_params(8, 4, Rung::R0, 0x51EED4);
        for i in 0..16 {
            let (ev, _) = ladder_tick(&mut exec, &mut params, held_ce_now_dummy(i), Some(1.0), true, 0.001, true);
            if i == 15 {
                assert_eq!(ev, WeightGateEvent::WPromote { from: Rung::R0, to: Rung::R1 });
            }
        }
        assert_eq!(exec.weight_rung, Rung::R1);
        assert!(exec.w_ref_realized, "the promoted rung's realized posture");
        assert_eq!(exec.w_gate_tick, 0, "the weight counter reset ONLY itself at the transition");
        assert_eq!(exec.r_gate_tick, 9, "the STATE gate's window is untouched (D-VH-10: a scheduled promotion is not an interrupt)");
        assert_eq!(params.w_hv.rung, Rung::R1, "the matter moved with the gate");
        assert_eq!(params.w_out.rung, Rung::R0, "W_out untouched (D-VH-1)");
    }

    // ------------------------------------------------------------------ pin 6
    /// The R1→R2 parity extra: a crafted in-run R0 reference promotes within +2% of it
    /// (the reference == the last R0 eval tick's CE); above +2% blocks; a missing
    /// reference (a run that STARTED at R1) REFUSES loudly (once per stretch).
    #[test]
    fn r1_to_r2_parity_and_missing_r0_reference_refusal() {
        let mk = |r0_ref: Option<f64>| {
            let mut e = crate::model::Exec::new(8, 10);
            e.weight_rung = Rung::R1;
            e.w_ref_realized = true;
            e.w_gce_ref = Some(1.0);
            e.w_r0_ref = r0_ref;
            (e, seeded_params(8, 4, Rung::R1, 0x51EED5))
        };
        // crafted reference 1.0; the R1 CE 1.015 ≤ 1.02: parity holds → promote
        let (mut exec, mut params) = mk(Some(1.0));
        let run = |exec: &mut crate::model::Exec, params: &mut crate::model::Params, now: f64| {
            let mut ev = WeightGateEvent::WNone;
            let mut log = Vec::new();
            for i in 0..16u64 {
                let (e2, lg) = ladder_tick(exec, params, now, Some(1.0), true, 0.0, true);
                if i == 15 {
                    // the 16th consult completes the window: the extras + the decision
                    (ev, log) = (e2, lg);
                }
            }
            (ev, log)
        };
        let (ev, _log) = run(&mut exec, &mut params, 1.015);
        assert_eq!(ev, WeightGateEvent::WPromote { from: Rung::R1, to: Rung::R2 });
        assert_eq!(params.w_hv.rung, Rung::R2, "the TWN transition ran");
        // above +2%: the parity gate blocks (this tick's CE vs the R0 reference)
        let (mut exec, mut params) = mk(Some(1.0));
        let (ev, log) = run(&mut exec, &mut params, 1.025);
        assert_eq!(ev, WeightGateEvent::WNone);
        assert!(log.iter().any(|l| l.contains("R0-ablation parity") && l.contains("BLOCKED")), "the parity block line: {log:?}");
        assert_eq!(params.w_hv.rung, Rung::R1, "blocked: no transition");
        // missing reference: the D-VH-5 loud refusal
        let (mut exec, mut params) = mk(None);
        let (ev, log) = run(&mut exec, &mut params, 1.0);
        assert_eq!(ev, WeightGateEvent::WNone);
        assert!(
            log.iter().any(|l| l.contains("REFUSED") && l.contains("R0 ablation reference; not decidable in-run")),
            "the D-VH-5 refusal line: {log:?}"
        );
        assert_eq!(params.w_hv.rung, Rung::R1, "the climb was refused (no R0 reference)");
    }

    // ------------------------------------------------------------------ pin 7 (arm)
    /// A REALIZED G-CE fire at R1 → the MANDATORY revert to R0 (down ONE rung, the lossy
    /// re-quantization, the reference re-arms at the revert tick, realized clears).
    #[test]
    fn realized_gce_fire_reverts_down_one_rung() {
        let n = 8usize;
        let slab = 4usize;
        let mut params = seeded_params(n, slab, Rung::R0, 0x51EED6);
        // (drive to R1 through the module: 16 ticks + <1% stuck)
        let mut exec = crate::model::Exec::new(n, 10);
        exec.w_gce_ref = Some(1.0);
        for i in 0..16 {
            let (ev, _) = ladder_tick(&mut exec, &mut params, held_ce_now_dummy(i), Some(1.0), true, 0.001, true);
            if i == 15 {
                assert_eq!(ev, WeightGateEvent::WPromote { from: Rung::R0, to: Rung::R1 });
            }
        }
        assert_eq!(exec.weight_rung, Rung::R1);
        let realize_carry = exec.w_gce_ref;
        // the realized-reference violation: prev > carried × 1.02 → REVERT
        let bad = realize_carry.expect("armed at promotion") * (1.0 + RGATE_DCE_BUDGET) * 1.001;
        let (ev, log) = ladder_tick(&mut exec, &mut params, 0.0, Some(bad), true, 0.0, true);
        assert_eq!(ev, WeightGateEvent::WRevert { to: Rung::R0 }, "the §4.7 mandatory revert");
        assert_eq!(exec.weight_rung, Rung::R0, "one rung down");
        assert!(!exec.w_ref_realized, "the bottom rung clears the realized posture");
        assert_eq!(exec.w_gate_tick, 0);
        assert!(log.iter().any(|l| l.contains("REVERT") && l.contains("mandatory")),
            "the revert line: {log:?}");
        assert_eq!(params.w_hv.rung, Rung::R0, "the matter reverted with the gate");
        assert_eq!(params.w_out.rung, Rung::R0);
        // the demoted rung's reference re-armed at the revert tick (a NaN/None-free carry)
        assert_eq!(exec.w_gce_ref, Some(0.0), "the demoted rung's reference arms at the revert tick");
    }

    /// A realized G-CE at the BOTTOM rung (R0, nothing to revert to) is the restart class.
    #[test]
    fn realized_gce_at_r0_bottom_is_restart_class() {
        let mut exec = crate::model::Exec::new(8, 10);
        exec.weight_rung = Rung::R0;
        exec.w_ref_realized = true; // the (impossible-at-R0) posture the loader guards
        exec.w_gce_ref = Some(1.0);
        let mut params = seeded_params(8, 4, Rung::R0, 0x51EED7);
        let (ev, log) = ladder_tick(&mut exec, &mut params, 0.0, Some(2.0f64), true, 0.0, true);
        assert_eq!(ev, WeightGateEvent::WGCERestart, "R0 is the bottom rung: the restart class (D-VH-7)");
        assert!(!log.iter().any(|l| l.contains("REVERT")));
        assert_eq!(exec.w_gate_tick, 0);
        assert_eq!(exec.weight_rung, Rung::R0);
    }

    // -------------------------------------------------------------- pin 5 (module)
    /// The window: 16 ticks then saturation; interrupt-class resets zero it; the top
    /// rung's hygiene zeroes it every tick (D-VH-14).
    #[test]
    fn window_saturates_at_16_and_top_rung_hygiene_zeroes() {
        let mut exec = crate::model::Exec::new(8, 10);
        exec.w_gce_ref = Some(1.0);
        let mut params = seeded_params(8, 4, Rung::R0, 0x51EED8);
        // 15 clean ticks: no event, the window counts
        for i in 0..15 {
            let (ev, _) = ladder_tick(&mut exec, &mut params, held_ce_now_dummy(i), Some(1.0), true, 0.0, true);
            assert!(matches!(ev, WeightGateEvent::WNone));
            assert_eq!(exec.w_gate_tick, (i + 1) as u64);
        }
        // the G-weight window with a ≤1% stuck window promotes (the extras' pass arm)
        let (ev, _) = ladder_tick(&mut exec, &mut params, 0.0, Some(1.0), true, 0.0, true);
        assert_eq!(ev, WeightGateEvent::WPromote { from: Rung::R0, to: Rung::R1 });
        // now AT R1 with w_r0_ref None: the refusal + the window keeps counting;
        // interrupt-class reset zeroes it; and at R2 the hygiene zeroes every tick.
        exec.w_gate_tick = 9;
        for _ in 0..3 {
            let (_ev, _) = ladder_tick(&mut exec, &mut params, 0.0, Some(1.0), true, 0.0, true);
        }
        assert_eq!(exec.w_gate_tick, 12, "counting resumed after the interrupt-class reset");
        exec.weight_rung = Rung::R2;
        for _ in 0..5 {
            let (ev, _) = ladder_tick(&mut exec, &mut params, 0.0, Some(1.0), true, 0.0, true);
            assert!(matches!(ev, WeightGateEvent::WNone));
            assert_eq!(exec.w_gate_tick, 0, "the top rung's hygiene zeroes every tick (never R3)");
        }
    }

    /// The state-gate coupling read's shape (D-VH-3): a full window OR the top rung
    /// reads stable; a fresh/reverted rung reads not-yet.
    #[test]
    fn weight_stable_coupling_shape() {
        let mut exec = crate::model::Exec::new(8, 10);
        assert!(!ladder_weight_stable(&exec), "a fresh rung: the window is empty");
        exec.w_gate_tick = RGATE_WINDOW - 1;
        assert!(!ladder_weight_stable(&exec));
        exec.w_gate_tick = RGATE_WINDOW;
        assert!(ladder_weight_stable(&exec), "the window satisfied ⇒ stable");
        exec.w_gate_tick = 0;
        exec.weight_rung = Rung::R2;
        assert!(ladder_weight_stable(&exec), "the top rung reads stable (D-VH-3)");
        exec.weight_rung = Rung::R1;
        assert!(!ladder_weight_stable(&exec), "a fresh non-top rung (e.g. a forced R1) waits for its window");
    }
}
