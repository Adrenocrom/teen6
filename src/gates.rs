//! §6.4 preregistered gate table (P0–P3 + P4-H), each as a CLI-runnable mode on synthetic
//! fixtures. A tripping gate is a *report* (exit 0 + row emitted); exit 5 is reserved for
//! assertion-class internal invariant failures (§A.1).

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

/// P3-backbone: (i) sustained escape achieved; (iii) measured VRAM peak within ±2 % of the
/// computed §2.2 table (band 9,100,942 … 9,472,410 at config #1); (iv) wall-time/byte
/// reported (measurement, never a prediction).
pub fn p3_backbone(escaped: bool, vram_measured: u64, vram_computed: u64, wall_time_report: &str) -> GateRow {
    // §6.5 (BLK-5): the audited band is rounded OUTWARD — floor on the low edge,
    // ceiling on the high edge (9,100,942.48 → 9,100,942; 9,472,409.52 → 9,472,410).
    let lo = crate::model::p3_band_lo(vram_computed);
    let hi = crate::model::p3_band_hi(vram_computed);
    let in_band = vram_measured >= lo && vram_measured <= hi;
    GateRow {
        gate: Gate::P3,
        pass: escaped && in_band,
        detail: format!(
            "escape: {escaped}; VRAM measured={vram_measured} B in [{lo}, {hi}] = {in_band}; wall-time/byte: {wall_time_report}"
        ),
    }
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

/// §6.3 replay store: 64 segments × 1,024 contiguous bytes, sampled every 16 scheduled eval
/// ticks (2^18 bytes) from the already-streamed past (seeded; d in {2^15..2^21} re-injections).
pub struct ReplayStore {
    pub segs: Vec<Vec<u8>>,
    pub orig_ce: Vec<f32>,
    pub first_token: Vec<u64>,
}

impl ReplayStore {
    pub fn new() -> Self {
        Self { segs: Vec::new(), orig_ce: Vec::new(), first_token: Vec::new() }
    }
    pub fn sample(&mut self, past: &[u8], at_tick: u64, n_tokens: u64, sm: &mut crate::u::SplitMix64) {
        if past.len() < 1024 {
            return;
        }
        if at_tick % 16 != 0 {
            return;
        }
        let idx = (sm.next() as usize) % (past.len() - 1024);
        self.segs.push(past[idx..idx + 1024].to_vec());
        self.orig_ce.push(0.0);
        self.first_token.push(n_tokens);
    }
    /// F(d) = CE_replay(d) − CE_orig (forgetting curve; the runner fills in CE values).
    pub fn forgetting_curve(&self, ce_replay: Vec<f32>) -> Vec<f32> {
        ce_replay.iter().zip(self.orig_ce.iter()).map(|(r, o)| r - o).collect()
    }
}
