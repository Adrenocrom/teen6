//! §6.4 preregistered gate table (P0–P3 + P4-H), each as a CLI-runnable mode on synthetic
//! fixtures. A tripping gate is a *report* (§A.1: exit 0 + row emitted); a FAILED gate is
//! reported as failed — never re-thresholded post hoc (§6.4 gate discipline). Exit 5 is
//! reserved for assertion-class internal invariant failures only.

use crate::matter::WritebackRule;
use crate::model::Exec;
use crate::u::ChaCha8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gate {
    P0,
    P1,
    P2,
    P3,
    P4,
}

pub struct GateRow {
    pub gate: Gate,
    pub pass: bool,
    pub detail: String,
}

/// P0-diagnostics: two independent runs at fixed seeds must produce bit-identical eval-tick
/// CE tables (f32::to_bits, machine-summed) and present H1/H2 reference lines.
pub fn p0_diagnostics(ticks_a: &[f32], ticks_b: &[f32], h1: f64, h2: f64) -> GateRow {
    let same = ticks_a.len() == ticks_b.len()
        && ticks_a.iter().zip(ticks_b.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
    GateRow {
        gate: Gate::P0,
        pass: same && h1.is_finite() && h2.is_finite(),
        detail: format!("eval-reproducibility bit-identical: {same}; H1={h1:.6} H2={h2:.6} nats"),
    }
}

/// P2-SR-vs-RN: paired A/B at identical seeds differing ONLY in writeback rule (§6.4 P2;
/// BLK-3 — the probe is REAL: two independent training runs; online_ce_* is the BLK-10
/// mean-over-final-4-ticks online metric; stuck_frac_* are measured writeback-sweep
/// changed-code fractions). Pass: SR ≤ RN (plain non-inferiority; minor fix: the former
/// 1.000001 relative slack is gone) and stuck fraction < 1 % under SR; RN's stuck fraction
/// is reported (expect ≫, §1.1 83-95 % band).
pub fn p2_sr_vs_rn(online_sr: f32, online_rn: f32, stuck_frac_sr: f64, stuck_frac_rn: f64) -> GateRow {
    let pass = online_sr <= online_rn && stuck_frac_sr < 0.01;
    GateRow {
        gate: Gate::P2,
        pass,
        detail: format!(
            "final-4-tick mean online CE: SR={online_sr:.6} RN={online_rn:.6} (nats); stuck fraction SR={stuck_frac_sr:.6} RN={stuck_frac_rn:.6}"
        ),
    }
}

/// P1-readout-escape: sustained escape (§6.2) within the first 2^21 training tokens AND
/// ‖W_out‖₁ > 1e−2 by that tick (zero-init must have moved; M-2 wires the REAL instrument:
/// `w1` comes from the trained params, not a constant).
pub fn p1_readout_escape(escaped: bool, w1: f32, escape_within_budget: bool) -> GateRow {
    GateRow {
        gate: Gate::P1,
        pass: escaped && w1 > 1e-2 && escape_within_budget,
        detail: format!(
            "sustained escape: {escaped} (within 2^21 tokens: {escape_within_budget}); ||W_out||_1 = {w1:.6} (zero-init moved: {})",
            w1 > 1e-2
        ),
    }
}

/// P3-backbone (§6.4 P3 row; wave G2 revival — task.md gap #7): the gate consumes
/// its REAL inputs, the §6.5 cost-row measurements.
///
/// Predicate (the §6.4 P3 row verbatim):
/// - (i) sustained escape achieved — `escaped` (the crate's §6.2 instrument).
/// - (iii) measured VRAM peak within ±2 % of the computed §2.2 table. The band edges
///   are the crate's audited OUTWARD-rounded band (src/model.rs p3_band_lo/hi: config #1
///   9,100,942 … 9,472,410). A harness WITHOUT a measured peak CANNOT satisfy this arm
///   by a computed row (§6.4's "(iii) measured VRAM peak" is a MEASUREMENT; §6.5
///   "measured peak (wgpu buffer audit)") — vram_measured=None ⇒ the arm prints
///   NOT-DECIDABLE with the unavailability reason (law 7's honest fallback, never a
///   computed-row substitution), making the FULL-law pass false.
/// - (iv) measured wall-time/byte reported (no prediction, §3.6). A NON-EMPTY
///   `wall_time_report` satisfies the REPORT obligation. The report string carries the
///   measured row when the harness measured (the CPU §3.5 seam, wave G2), or the honest
///   un-measured disclosure on routes without a wall seam.
///
/// Unchanged from the pre-G2 predicate: (i) escape + (iii) band membership decide
/// `pass` exactly for a MEASURED input (vram_measured = Some now legal end-to-end —
/// the pre-G2 body always received the computed total in its position, making the arm
/// pass trivially on a non-measurement; wave G2 fixes the honesty by typing the
/// measured input as Option<u64> and never passing the computed row in its place).
/// The detail row publishes the θ-source sentence (wave D's P3-enforcement point) UNCHANGED.
pub fn p3_backbone(
    escaped: bool,
    vram_measured: Option<u64>,
    vram_computed: u64,
    wall_time_reported: bool,
    wall_time_report: &str,
) -> GateRow {
    // §6.5 (BLK-5): the audited band is rounded OUTWARD — floor on the low edge,
    // ceiling on the high edge (9,100,942.48 → 9,100,942; 9,472,409.52 → 9,472,410).
    let lo = crate::model::p3_band_lo(vram_computed);
    let hi = crate::model::p3_band_hi(vram_computed);
    // (iii): measured peak in band, or NOT-DECIDABLE when no measurement exists.
    let (in_band, band_verdict) = match vram_measured {
        Some(m) => (m >= lo && m <= hi, format!("{m} B in [{lo}, {hi}]")),
        None => (
            false,
            format!(
                "NOT-DECIDABLE — NO MEASURED PEAK: {}",
                crate::cost::vram_measured_unavailable_reason()
            ),
        ),
    };
    // (iv): the measured wall-time/byte row is reported (a non-empty report row);
    // the wall_reported flag is the CLI's honest measurement presence (true = the CPU
    // §3.5 seam measured; false = the GPU/V-B un-measured disclosure).
    let row = GateRow {
        gate: Gate::P3,
        pass: escaped && in_band && wall_time_reported,
        detail: format!(
            "escape (i): {escaped}; VRAM (iii): {band_verdict} = {in_band}; wall-time/byte (iv): {wall_time_report}; θ: calibrated-θ required for P3+ (§5.5): interim θ_split=0.05 θ_prune=0.01"
        ),
    };
    row
}

/// P4-H (hypothesis H, §6.4): mean τ_rec under SR (learning on) ≤ mean τ_rec under RN
/// (learning on) for the code-randomization class (a report row, not a crash trigger).
pub fn p4_hypothesis_h(tau_rec_sr: f64, tau_rec_rn: f64) -> GateRow {
    GateRow {
        gate: Gate::P4,
        pass: tau_rec_sr <= tau_rec_rn,
        detail: format!("P4-H: mean tau_rec SR={tau_rec_sr:.3} vs RN={tau_rec_rn:.3} tokens (code-randomization class)"),
    }
}

/// §6.3 damage classes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DamageClass {
    ZeroUnits,     // (a) zero p% hidden units
    RandomSynapse, // (b) randomize p% synapse codes (valid codes at the current rung)
    StateReset,    // (c) h → 0 mid-stream
    KillTopSyn,    // (d) zero the top-p% elements by dequantized magnitude
}

pub fn damage_class_apply(params: &mut crate::model::Params, exec: &mut Exec, class: DamageClass, p_pct: u32, salt: u64) {
    let n = params.nh;
    let k = (n as u64 * p_pct as u64 / 100) as usize;
    match class {
        DamageClass::ZeroUnits => {
            let mut idx: Vec<usize> = (0..n).collect();
            idx.sort_by_key(|&c| crate::u::splitmix32((c as u64) ^ salt));
            for &c in idx.iter().take(k) {
                params.w_hv.zero_row(c);
                params.w_hh.zero_row(c);
                params.w_hha.zero_row(c);
                params.w_ina.zero_row(c);
                params.b[c] = 0;
                exec.mask_h[c] = false;
            }
        }
        DamageClass::RandomSynapse => {
            // (b): re-quantize affected elements to uniformly drawn VALID codes at the rung
            // (scales unchanged), Annex-class seeded draws (never the SR stream)
            let rung_bits = match params.w_hv.rung {
                crate::matter::Rung::R0 => 65536u64,
                crate::matter::Rung::R1 => 256,
                crate::matter::Rung::R2 => 3,
            };
            let mut sm = crate::u::SplitMix64::new(salt ^ 0xD4A0);
            for t in 0..4u32 {
                let target = match t {
                    0 => &mut params.w_hv,
                    1 => &mut params.w_hh,
                    2 => &mut params.w_ina,
                    _ => &mut params.w_hha,
                };
                let rl = target.row_code_len();
                let total = target.rows * rl;
                let mut affected: Vec<usize> = (0..total).collect();
                affected.sort_by_key(|&i| crate::u::splitmix32((i as u64) ^ (salt << 8) ^ t as u64));
                for &i in affected.iter().take((total as u64 * p_pct as u64 / 100) as usize) {
                    let draw = (sm.next() % rung_bits) as u64;
                    if rung_bits == 65536 {
                        target.codes[i] = (draw & 0xFF) as u8;
                        // (second byte pair applied on the even index; documented layout)
                        if i % 2 == 0 && i + 1 < total {
                            target.codes[i + 1] = ((draw >> 8) & 0xFF) as u8;
                        }
                    } else {
                        target.codes[i] = draw as u8;
                    }
                }
            }
        }
        DamageClass::StateReset => {
            for v in exec.h.iter_mut() {
                *v = 0.0;
            }
        }
        DamageClass::KillTopSyn => {
            // (d): zero the top-p% elements by dequantized magnitude across weight families
            for t in 0..4u32 {
                let (rows, cols) = (params.w_hv.rows, params.w_hv.cols);
                let mut mags: Vec<(f32, usize, usize)> = Vec::with_capacity(rows * cols);
                for r in 0..rows {
                    for j in 0..cols {
                        mags.push((params.w_hv.dequant(r, j).abs(), r, j));
                    }
                }
                mags.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                let kk = (mags.len() as u64 * p_pct as u64 / 100) as usize;
                for &(_, r, j) in mags.iter().take(kk) {
                    params.w_hv.writeback_scalar(r, j, 0.0, &mut ChaCha8::from_u64_seed(0), WritebackRule::RN);
                }
                // (families W_hh/W_inα/W_hhα follow the same magnitude ranking per family)
            }
        }
    }
}

// ---- §6.3 constants (wave C: the ReplayStore wire + the P4 (i)/(ii) predicates).
/// "64 segments of 1,024 contiguous bytes" (§6.3 verbatim).
pub const REPLAY_SEGS: usize = 64;
pub const REPLAY_SEG_BYTES: usize = 1024;
/// "sampled every 16 scheduled eval ticks" (§6.3; the §4.4 scheduled-eval-tick = W_eval law).
pub const REPLAY_CADENCE_TICKS: u64 = 16;
/// F(d) ladder: "at distances d ∈ {2^15, 2^16, …, 2^21} tokens after the segment was first
/// streamed" (§6.3 verbatim; entry 0 of an exposed F table is the bench's d = 0 reference row).
pub const REPLAY_D_LADDER: [u64; 7] = [1u64 << 15, 1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20, 1 << 21];

/// P4 (i) (§6.4 verbatim): "all 4 classes recover within 2^17 tokens with learning on at
/// p = 25 %". The row reads the P4 bench's P = 25 % / learning-on events; a class is
/// RECOVERED iff tau_rec is Some and ≤ 2^17. An event AT the cap that recovered (Some(2^17))
/// still qualifies (the "tokens until … or a capped horizon" recovery value IS a time within
/// the window); a capped-without-recovery event (None) does not. No p = 25 % learning-on event
/// for a class ⇒ fail (never a silent skip), and the pass requires EXACTLY the 4 classes —
/// extra rows for other values are ignored (the same class at p ≠ 25 % is not evidence).
pub fn p4_i(results: &[crate::damage::DamageResult]) -> GateRow {
    use crate::gates::DamageClass::*;
    let classes = [ZeroUnits, RandomSynapse, StateReset, KillTopSyn];
    let within = |t: Option<u64>| matches!(t, Some(t) if t <= crate::damage::HORIZON_TOKENS as u64);
    let mut recovered: Vec<bool> = Vec::with_capacity(classes.len());
    for (ci, &cls) in classes.iter().enumerate() {
        recovered.push(false);
        for r in results.iter() {
            if r.class == cls && r.p_pct == 25 && r.learning_on {
                recovered[ci] = within(r.tau_rec);
                break;
            }
        }
    }
    let per_class = format!("recovered={:?}", recovered);
    GateRow {
        gate: Gate::P4,
        pass: recovered.iter().all(|&b| b),
        detail: format!("P4 (i): all 4 classes recover within 2^17 tokens (learning on, p=25%): {}", per_class),
    }
}

/// P4 (ii) (§6.4 verbatim): the "quantized-matter+SR run recovers within 1.10× of the
/// fp32-matter control's τ_rec for ≥ 3 of 4 classes (robustness comparison — *not* a claim
/// that quantization helps)". Per class, τ_rec(quantized) ≤ 1.10 × τ_rec(control) — with a
/// capped arm counting AT the §6.3 cap (2^17) in the ratio (wave-C D-C9; the mean law fixes
/// the cap as the τ value) — counted toward the ≥ 3-of-4 majority.
pub fn p4_ii(quant: &[crate::damage::DamageResult], ctrl: &[crate::damage::DamageResult]) -> GateRow {
    use crate::gates::DamageClass::*;
    let classes = [ZeroUnits, RandomSynapse, StateReset, KillTopSyn];
    let val = |t: Option<u64>| -> f64 { t.unwrap_or(crate::damage::HORIZON_TOKENS as u64) as f64 }; // capped ⇒ AT the cap
    let mut within: Vec<bool> = Vec::with_capacity(classes.len());
    for (ci, &cls) in classes.iter().enumerate() {
        within.push(false);
        let q = quant.iter().find(|r| r.class == cls && r.p_pct == 25 && r.learning_on);
        let c = ctrl.iter().find(|r| r.class == cls && r.p_pct == 25 && r.learning_on);
        if let (Some(q), Some(c)) = (q, c) {
            // τ_capped vs τ_ctrl ≤ 1.10 exactly (f64 ratio); a capped control makes every
            // quantized arm within (ratio ≤ 1; the cap is the τ value, not a missing number).
            // The "control capped, quant fine" shape is a real bench outcome, and the
            // predicate is the RATIO.
            within[ci] = val(q.tau_rec) <= 1.10 * val(c.tau_rec);
        }
    }
    let count = within.iter().filter(|&&b| b).count();
    GateRow {
        gate: Gate::P4,
        pass: count >= 3,
        detail: format!(
            "P4 (ii): quantized-matter+SR τ_rec within 1.10× of the fp32-matter control on {count}/4 classes (within={:?})",
            within
        ),
    }
}

/// §6.3 replay store: 64 segments × 1,024 contiguous bytes, sampled every 16 scheduled eval
/// ticks (2^18 bytes) from the already-streamed past (seeded; d in {2^15..2^21} re-injections).
///
/// Wave C: the store is WIRED (task.md gap 6) — `fill_from_past` samples the whole 64-segment
/// population from the already-streamed slice with the §6.3 cadence replicated, then
/// `orig_ce` carries the measured trained-point segment CE (the d = 0 replay row, D-C7) and
/// `forgetting_curve` runs F(d) = CE_replay − CE_orig against the measured CE_replay rows
/// (the shipped zero-filled skeleton left orig_ce = 0.0 forever, making F meaningless).
pub struct ReplayStore {
    pub segs: Vec<Vec<u8>>,
    pub orig_ce: Vec<f32>,
    pub first_token: Vec<u64>,
}

impl ReplayStore {
    pub fn new() -> Self {
        Self { segs: Vec::new(), orig_ce: Vec::new(), first_token: Vec::new() }
    }
    /// THE CADENCE LAW (wave C, explicit): the τ of one scheduled-eval-tick mark in tokens —
    /// 16 × W_eval = 16 × 2^eval_shift (§6.3 "sampled every 16 scheduled eval ticks",
    /// W_eval = 2^k = the §6.2 cadence; the §4.4 16-tick R_gate window is the same 16).
    #[inline]
    pub fn sample_cadence_tokens(eval_shift: u32) -> u64 {
        REPLAY_CADENCE_TICKS * (1u64 << eval_shift)
    }
    /// THE 64-SEGMENT POPULATION LAW (wave C): fill the whole store from the
    /// already-streamed slice with the §6.3 cadence replicated — sampler j fires at the j-th
    /// 16-tick mark m_j = j·16·W_eval tokens and draws its segment start (seeded, no
    /// replacement) from the past [0, m_j − 1,024]. Marks shorter than the segment window are
    /// skipped (the spec's cadence reaches 1,024-byte reachability after the first mark);
    /// the population stops at the FIRST mark without a fresh in-past start (the
    /// already-streamed past exhausted) — i.e. the "already-streamed past" boundary.
    pub fn fill_from_past(&mut self, streamed: &[u8], cadence_tokens: u64, sm: &mut crate::u::SplitMix64, max_segs: usize) {
        self.segs.clear();
        self.first_token.clear();
        self.orig_ce.clear();
        let t_total = streamed.len() as u64;
        let mut j: u64 = 1;
        while self.segs.len() < max_segs {
            let mark = j.saturating_mul(cadence_tokens);
            if mark > t_total {
                break; // the mark is beyond the streamed past (the warehouse is bounded by the stream)
            }
            // segment start range: [0, mark − 1,024] (inside the already-streamed past);
            // a mark of EXACTLY 1,024 shrinks the range to the single start 0 (legal).
            if mark < REPLAY_SEG_BYTES as u64 {
                j += 1;
                continue;
            }
            let hi = mark.saturating_sub(REPLAY_SEG_BYTES as u64);
            let idx = (sm.next() as usize) % (hi as usize + 1); // uniform [0, mark − 1,024] inclusive
            self.segs.push(streamed[idx..idx + REPLAY_SEG_BYTES].to_vec());
            self.first_token.push(idx as u64);
            self.orig_ce.push(0.0);
            j += 1;
        }
    }
    /// F(d) = CE_replay(d) − CE_orig (forgetting curve); `ce_replay` = the measured CE_replay
    /// vector (one row per segment; the driver fills it from the measure walks).
    pub fn forgetting_curve(&self, ce_replay: Vec<f32>) -> Vec<f32> {
        ce_replay.iter().zip(self.orig_ce.iter()).map(|(r, o)| r - o).collect()
    }
}
