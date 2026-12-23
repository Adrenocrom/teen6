//! §4.4 State-requantization gate (R_gate) scheduler, evaluated ONCE per scheduled eval tick
//! (§4.4: all windows are counted in scheduled eval ticks; §4.7 transition table).
//!
//! Law recap (spec §4.4/§4.7, implemented here):
//! - state rung may leave fp32 (pre-gate posture) only after the G-weight condition: weight
//!   matter at the SAME rung for 16 consecutive scheduled eval ticks + (i) ΔCE_rel within
//!   budget between consecutive ticks + (ii) zero unscheduled interrupts in the window;
//! - G-SR: state writeback is ALWAYS SR once promoted (state_matter.rs, always-SR);
//! - G-CE: held-out CE must not regress > +2% relative to the pre-transition reference
//!   between consecutive scheduled eval ticks — violation is a mandatory revert of the
//!   CANDIDATE window, and a state-rung violation of ē_state > 0.05 is a MANDATORY one-rung
//!   DEMOTION (asymmetric gate, not advisory);
//! - e_state accounting (§2.2/§4.4): ē_state EMA (decay 0.999) lives on Exec, updated per
//!   token in engine_step (§3.5 step 6→7 wire-up);
//! - one rung per firing: fp32 → FP16+SR → int8+SR, never two.
//!
//! Deviations/decisions (documented in BUILD_NOTES 'Deviations & decisions'):
//! - D-rgate-weights: HISTORICAL note (waves ≤ G2) — the weight rung was fixed at the §7
//!   config-#1 start rung R0 for the whole run (the ladder's R1/R2 upgrades were then the
//!   wave-G driver item); the G-weight WINDOW requirement was therefore implemented as
//!   the "zero unscheduled interrupts in the window" arm (r_gate_tick counter) + a
//!   same-rung constant assertion at the fixed rung. At a single weight rung the "same
//!   rung for 16 ticks" conjunct was vacuous; its real content was the interrupt-free
//!   window. WAVE-H1 UPDATE: the §4.7 weight-ladder driver (src/ladder.rs) now drives the
//!   weight rung (R0→R1→R2, gated upgrades + the §4.7 revert); the G-weight conjunct is
//!   implemented LIVE as the promotion precondition `weight_stable`
//!   (ladder_weight_stable(exec): the ladder's own 16-tick window at the same rung, or
//!   the ladder's top rung — the D-VH-3 registry entry carries the full reading and the
//!   blocked-arm semantics).
//! - D-rgate-gce-ref: the G-CE pre-transition reference is the held-out CE at the first
//!   tick of the candidate window (the posture is fp32 pre-gate, so the reference CE is
//!   measured at the current, ungated state rung — the honest pre-transition value).

use crate::model::Exec;
use crate::state_matter::StateMatter;

/// R_gate constants (§4.4): 16 scheduled eval ticks; ΔCE_rel +2% budget; e_state 5% budget.
pub const RGATE_WINDOW: u64 = 16;
pub const RGATE_DCE_BUDGET: f64 = 0.02; // +2 % relative CE regression budget (G-CE)
pub const RGATE_ESTATE_BUDGET: f64 = 0.05; // ē_state mandatory-revert threshold (§4.4)

/// Outcome of one scheduled-tick consultation (for logs, tests and the P3 rung-reached row).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RGateEvent {
    None,
    /// mandatory revert: ē_state EMA > 0.05 → one rung DOWN (§4.4 asymmetric gate)
    RevertEState,
    /// G-CE violation: candidate window restarts (gate timers reset; §4.7)
    GCERestart,
    /// promotion: one rung UP after 16 clean scheduled eval ticks
    Promote,
}

/// G-CE non-regression budget helper (§4.4): prev ≤ reference × (1 + 2 %).
pub fn ce_within_budget(prev: f64, reference: f64) -> bool {
    prev <= reference * (1.0 + RGATE_DCE_BUDGET)
}

/// One scheduled-tick consultation of the R_gate.
///
/// `interrupts_now` = the exec's unscheduled-interrupt count BEFORE this tick's structural
/// gate ran is handled by the DRVER (the window resets there on any structural event); the
/// driver hands in `held_ce_now` (this tick's held-out slice CE), `held_ce_prev` (the
/// previous scheduled tick's held-out CE) and `g_ce_ref` (the pre-transition reference,
/// taken at the window's first tick), and gets back the event + update of exec.state /
/// r_gate_tick / the carried reference (returned as Some(new_ref) when the caller must
/// re-arm it).
///
/// `weight_stable` (wave H1, §4.4/D-VH-3): the §4.4 G-weight conjunct's read at THIS
/// promotion moment — `crate::ladder::ladder_weight_stable(&exec)` on the CPU V-A route
/// (the weight ladder's own 16-tick window at the same rung, or the ladder's top rung);
/// `true` on the GPU route (GPU_PORT_CONTRACT §5: the matter is fixed at the
/// construction rung for the whole run — the conjunct is trivially satisfied there).
/// The PRE-POSTURE semantics are unchanged: a false value blocks the promotion silently
/// at the completed-window moment (the same class as the top-rung hygiene arm) and does
/// NOT reset the state window (D-VH-3) — the conjunct is re-evaluated at every
/// completed-window boundary until it holds.
pub fn r_gate_tick(
    exec: &mut Exec,
    held_ce_now: f64,
    held_ce_prev: Option<f64>,
    g_ce_ref: Option<f64>,
    quiet: bool,
    weight_stable: bool,
) -> (RGateEvent, Option<f64>) {
    // ---- (revert arm, §4.4 mandatory): e_state EMA over budget → demote one rung.
    if exec.state != StateMatter::Fp32 && (exec.e_state_ema as f64) > RGATE_ESTATE_BUDGET {
        let from = exec.state;
        exec.demote_state();
        exec.r_gate_tick = 0;
        if !quiet {
            eprintln!(
                "R_gate REVERT: e_state EMA {:.4} > {:.2} — state rung {:?} lowered one rung (mandatory §4.4)",
                exec.e_state_ema, RGATE_ESTATE_BUDGET, from
            );
        }
        return (RGateEvent::RevertEState, None);
    }

    // ---- G-CE arm (§4.7 any→any revert on G-CE): between consecutive scheduled eval ticks,
    // the held-out CE must not regress beyond +2 % of the pre-transition reference. NaN
    // ticks (global burn-in in force) must NOT silently pass the budget: they simply cannot
    // fire the arm (a NaN CE carries no evidence either way; the window keeps counting).
    if let (Some(prev), Some(rf)) = (held_ce_prev, g_ce_ref) {
        if prev.is_finite() && rf.is_finite() && rf > 0.0 && !ce_within_budget(prev, rf) {
            exec.r_gate_tick = 0; // gate timers reset; the candidate window restarts (§4.7)
            if !quiet {
                eprintln!(
                    "R_gate G-CE: held-out CE {prev:.6} > reference {rf:.6} × (1+2%) — candidate window restarts"
                );
            }
            return (RGateEvent::GCERestart, Some(rf));
        }
    }

    if exec.state == StateMatter::Int8Sr {
        // top state rung (R3): nothing promotable; window hygiene only
        exec.r_gate_tick = 0;
        return (RGateEvent::None, g_ce_ref);
    }

    // ---- window arm (D-rgate-weights: same-rung + interrupt-free scheduled-tick count)
    exec.r_gate_tick += 1;
    if exec.r_gate_tick < RGATE_WINDOW {
        return (RGateEvent::None, g_ce_ref);
    }

    // ---- §4.4 (wave H1, D-VH-3): the G-weight conjunct at the promotion moment. The
    // weight matter must have sat at the same rung for the full window (the ladder's
    // own window read via ladder_weight_stable) before the state rung may leave the
    // pre-gate posture. UNsatisfied ⇒ blocked (silent, the top-rung-arm class); the
    // window is NOT reset — the conjunct is re-evaluated at every completed-window
    // boundary until the weights stabilize (the conjunct is about weight-rung
    // stability, not about this window's own earned progress).
    if !weight_stable {
        return (RGateEvent::None, g_ce_ref);
    }

    // ---- promote one rung (§4.4/§4.7); the new posture's reference arms at THIS tick's CE
    let from = exec.state;
    if exec.promote_state() {
        exec.r_gate_tick = 0;
        if !quiet {
            eprintln!(
                "R_gate PROMOTE: state rung {from:?} → {:?} (16 scheduled eval ticks, zero interrupts, G-CE within +2%)",
                exec.state
            );
        }
        (RGateEvent::Promote, Some(held_ce_now))
    } else {
        exec.r_gate_tick = 0;
        (RGateEvent::None, g_ce_ref)
    }
}
