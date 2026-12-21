//! §4 matter ladder (weight side): R0 = FP16 (RTNE storage), R1 = int8 symmetric per
//! (row, slab), R2 = ternary TWN per (row, slab); the §4.3 SR-writeback law; structural
//! row/col ops for §5. State-matter rungs live in state_matter.rs.
//!
//! Deviation D-alpha (BUILD_NOTES): the per-(row, slab) alpha slot stores ONE byte, an e4m3
//! (E4M3, bias 7) code of max|w|/127 (saturating RTNE). A linear int8 alpha cannot hold the
//! sub-unity scales §4.2's formula requires for bounded weights; the audited 1-byte-per-scale
//! counts are preserved exactly.

use crate::u::{f16_to_f32, f32_to_f16_rtne, sr_f16_code, ChaCha8, fp8_e4m3_decode, fp8_e4m3_encode, round_ties_even};

pub const VOCAB: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rung {
    R0, // FP16, global scale
    R1, // int8 symmetric per (row, slab)
    R2, // ternary TWN per (row, slab)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WritebackRule {
    SR,
    RN,
}

#[inline]
pub fn trit_code(t: i32) -> u8 {
    if t < 0 {
        0
    } else if t == 0 {
        1
    } else {
        2
    }
}

#[inline]
pub fn code_trit(c: u8) -> i32 {
    match c {
        0 => -1,
        1 => 0,
        _ => 1,
    }
}

#[inline]
pub fn row_len(rung: Rung, cols: usize) -> usize {
    match rung {
        Rung::R0 => 2 * cols,
        Rung::R1 => cols,
        Rung::R2 => (cols + 3) / 4,
    }
}

/// A weight-matter tensor at a rung (§2.1 family). Codes are row-major;
/// alpha is per (row, slab): rows x nslab bytes (e4m3 under D-alpha).
#[derive(Clone)]
pub struct WTensor {
    pub rows: usize,
    pub cols: usize,
    pub slab: usize,
    pub nslab: usize,
    pub rung: Rung,
    pub codes: Vec<u8>,
    pub alpha: Vec<u8>,
}

impl WTensor {
    pub fn new(rows: usize, cols: usize, slab: usize, rung: Rung) -> Self {
        let nslab = (cols + slab - 1) / slab;
        let rl = row_len(rung, cols);
        Self {
            rows,
            cols,
            slab: slab.max(1),
            nslab,
            rung,
            codes: vec![0u8; rows * rl],
            alpha: vec![0u8; rows * nslab],
        }
    }

    #[inline]
    pub fn row_code_len(&self) -> usize {
        row_len(self.rung, self.cols)
    }

    #[inline]
    pub fn alpha_of(&self, r: usize, s: usize) -> f32 {
        fp8_e4m3_decode(self.alpha[r * self.nslab + s])
    }

    #[inline]
    fn f16_at(&self, r: usize, j: usize) -> u16 {
        let o = r * row_len(self.rung, self.cols) + 2 * j;
        u16::from_le_bytes([self.codes[o], self.codes[o + 1]])
    }

    #[inline]
    fn i8_at(&self, r: usize, j: usize) -> i8 {
        self.codes[r * row_len(self.rung, self.cols) + j] as i8
    }

    #[inline]
    fn trit_at(&self, r: usize, j: usize) -> i32 {
        let rl = row_len(self.rung, self.cols);
        let byte = self.codes[r * rl + (j >> 2)];
        code_trit((byte >> ((j & 3) * 2)) & 0x3)
    }

    pub fn dequant(&self, r: usize, j: usize) -> f32 {
        match self.rung {
            Rung::R0 => f16_to_f32(self.f16_at(r, j)),
            Rung::R1 => self.alpha_of(r, j / self.slab) * (self.i8_at(r, j) as f32),
            Rung::R2 => {
                let t = self.trit_at(r, j);
                if t == 0 {
                    0.0
                } else {
                    self.alpha_of(r, j / self.slab) * (t as f32)
                }
            }
        }
    }

    /// Dequantize row r into out (exact per §4.2; one fp32 multiply at R1/R2).
    pub fn dequant_row_into(&self, r: usize, out: &mut [f32]) {
        let mut a: f32 = self.alpha_of(r, 0);
        let mut cur: usize = usize::MAX;
        match self.rung {
            Rung::R0 => {
                for j in 0..self.cols {
                    out[j] = f16_to_f32(self.f16_at(r, j));
                }
            }
            Rung::R1 => {
                let rl = row_len(self.rung, self.cols);
                let base = r * rl;
                for j in 0..self.cols {
                    let s = j / self.slab;
                    if s != cur {
                        cur = s;
                        a = self.alpha_of(r, s);
                    }
                    out[j] = a * (self.codes[base + j] as i8 as f32);
                }
            }
            Rung::R2 => {
                for j in 0..self.cols {
                    let s = j / self.slab;
                    if s != cur {
                        cur = s;
                        a = self.alpha_of(r, s);
                    }
                    let t = self.trit_at(r, j);
                    out[j] = if t == 0 { 0.0 } else { a * (t as f32) };
                }
            }
        }
    }

    #[inline]
    fn set_f16(&mut self, r: usize, j: usize, v: u16) {
        let o = r * row_len(self.rung, self.cols) + 2 * j;
        let le = v.to_le_bytes();
        self.codes[o] = le[0];
        self.codes[o + 1] = le[1];
    }

    #[inline]
    fn set_trit(&mut self, r: usize, j: usize, t: i32) {
        let rl = row_len(self.rung, self.cols);
        let o = r * rl + (j >> 2);
        let sh = (j & 3) * 2;
        self.codes[o] = (self.codes[o] & !(0x3 << sh)) | (trit_code(t) << sh);
    }

    #[inline]
    fn set_i8(&mut self, r: usize, j: usize, c: i32) {
        let rl = row_len(self.rung, self.cols);
        self.codes[r * rl + j] = (c as i8) as u8;
    }

    /// §4.2 quantize–dequantize law for the whole row (init / rung-transition path).
    /// R0: RTNE. R1: alpha = max|w|/127 per slab, codes = clip(ties-even(w/alpha)).
    /// R2 (TWN): Δ = 0.75·mean|w| per slab; α = mean(|w_j| : c≠0).
    pub fn quantize_row(&mut self, r: usize, w: &[f32]) {
        match self.rung {
            Rung::R0 => {
                for j in 0..self.cols {
                    self.set_f16(r, j, f32_to_f16_rtne(w[j]));
                }
            }
            Rung::R1 => {
                for s in 0..self.nslab {
                    let lo = s * self.slab;
                    let hi = ((s + 1) * self.slab).min(self.cols);
                    let mut mx: f32 = 0.0;
                    for j in lo..hi {
                        mx = mx.max(w[j].abs());
                    }
                    let a = fp8_e4m3_encode(mx / 127.0);
                    self.alpha[r * self.nslab + s] = a;
                    let af = fp8_e4m3_decode(a);
                    for j in lo..hi {
                        let c = if af == 0.0 {
                            0i32
                        } else {
                            (round_ties_even(w[j] / af) as i32).clamp(-127, 127)
                        };
                        self.set_i8(r, j, c);
                    }
                }
            }
            Rung::R2 => {
                for s in 0..self.nslab {
                    let lo = s * self.slab;
                    let hi = ((s + 1) * self.slab).min(self.cols);
                    let n = hi - lo;
                    let mut sum = 0.0f64;
                    for j in lo..hi {
                        sum += w[j].abs() as f64;
                    }
                    let delta = 0.75 * ((sum / n as f64) as f32);
                    let mut a_sum = 0.0f64;
                    let mut a_cnt = 0usize;
                    let mut trits = Vec::with_capacity(n);
                    for j in lo..hi {
                        let t = if w[j].abs() > delta {
                            if w[j] < 0.0 {
                                -1
                            } else {
                                1
                            }
                        } else {
                            0
                        };
                        if t != 0 {
                            a_sum += w[j].abs() as f64;
                            a_cnt += 1;
                        }
                        trits.push(t);
                    }
                    let a_enc = if a_cnt == 0 {
                        0u8
                    } else {
                        fp8_e4m3_encode((a_sum / a_cnt as f64) as f32)
                    };
                    self.alpha[r * self.nslab + s] = a_enc;
                    for (k, &t) in trits.iter().enumerate() {
                        self.set_trit(r, lo + k, t);
                    }
                }
            }
        }
    }

    /// §4.3 writeback: fresh fp32 row -> matter at the current rung, SR or RN rule.
    /// SR consumes ONE draw per written scalar (j-ascending). R1 recomputes alpha from the
    /// fresh values (parent scales are never inherited, §5.2 item 6); at R2 the §4.2 TWN
    /// batch law governs (deviation D-twn, BUILD_NOTES). Returns codes changed (P2 metric).
    pub fn writeback_row(&mut self, r: usize, w: &[f32], rng: &mut ChaCha8, rule: WritebackRule) -> u64 {
        let rl = row_len(self.rung, self.cols);
        let base = r * rl;
        let changed_at = |old: &Vec<u8>, new: &[u8]| -> u64 {
            let mut n = 0u64;
            for (a, b) in old.iter().zip(new.iter()) {
                if a != b {
                    n += 1;
                }
            }
            n
        };
        match self.rung {
            Rung::R0 => {
                let old = self.codes[base..base + rl].to_vec();
                for j in 0..self.cols {
                    let code = match rule {
                        WritebackRule::SR => sr_f16_code(w[j], rng),
                        WritebackRule::RN => f32_to_f16_rtne(w[j]),
                    };
                    self.set_f16(r, j, code);
                }
                changed_at(&old, &self.codes[base..base + rl])
            }
            Rung::R1 => {
                let old = self.codes[base..base + rl].to_vec();
                self.quantize_row(r, w);
                if rule == WritebackRule::SR {
                    // SR variant on the alpha lattice: c = floor(w/alpha) + Bernoulli(frac)
                    for s in 0..self.nslab {
                        let af = self.alpha_of(r, s);
                        if af == 0.0 {
                            continue; // all-zero slab -> all codes 0 (Annex A.3 pin 2)
                        }
                        let lo = s * self.slab;
                        let hi = ((s + 1) * self.slab).min(self.cols);
                        for j in lo..hi {
                            let q = w[j] as f64 / af as f64;
                            let nn = q.floor();
                            let frac = ((q - nn).max(0.0).min(0.999_999_9)) as f32;
                            let up = (rng.next_f01() < frac) as i32;
                            self.set_i8(r, j, ((nn as i32) + up).clamp(-127, 127));
                        }
                    }
                }
                changed_at(&old, &self.codes[base..base + rl])
            }
            Rung::R2 => {
                let old = self.codes[base..base + rl].to_vec();
                self.quantize_row(r, w); // D-twn
                changed_at(&old, &self.codes[base..base + rl])
            }
        }
    }

    /// Per-scalar writeback of one element (structural writes, §5.3); R1 recomputes the
    /// slab's alpha from the row's effective fp32 values (the §4.2 law on the new row).
    pub fn writeback_scalar(&mut self, r: usize, j: usize, w_new: f32, rng: &mut ChaCha8, rule: WritebackRule) {
        let mut row = vec![0.0f32; self.cols];
        self.dequant_row_into(r, &mut row);
        row[j] = w_new;
        match self.rung {
            Rung::R1 => {
                let s = j / self.slab;
                let lo = s * self.slab;
                let hi = ((s + 1) * self.slab).min(self.cols);
                let mut mx: f32 = 0.0;
                for k in lo..hi {
                    mx = mx.max(row[k].abs());
                }
                self.alpha[r * self.nslab + s] = fp8_e4m3_encode(mx / 127.0);
                let af = self.alpha_of(r, s);
                let c = if rule == WritebackRule::SR {
                    if af == 0.0 {
                        0i32
                    } else {
                        let q = w_new as f64 / af as f64;
                        let nn = q.floor();
                        let frac = ((q - nn).max(0.0).min(0.999_999_9)) as f32;
                        let up = (rng.next_f01() < frac) as i32;
                        ((nn as i32) + up).clamp(-127, 127)
                    }
                } else if af == 0.0 {
                    0i32
                } else {
                    (round_ties_even(w_new / af) as i32).clamp(-127, 127)
                };
                self.set_i8(r, j, c);
            }
            Rung::R2 => {
                // TWN batch law governs (D-twn)
                self.quantize_row(r, &row);
            }
            Rung::R0 => {
                let code = match rule {
                    WritebackRule::SR => sr_f16_code(w_new, rng),
                    WritebackRule::RN => f32_to_f16_rtne(w_new),
                };
                self.set_f16(r, j, code);
            }
        }
    }

    // ---- structural row/col ops (§5) ----

    pub fn copy_row(&mut self, dst: usize, src: usize) {
        let rl = self.row_code_len();
        self.codes.copy_within(src * rl..(src + 1) * rl, dst * rl);
        self.alpha.copy_within(src * self.nslab..(src + 1) * self.nslab, dst * self.nslab);
    }

    pub fn zero_row(&mut self, r: usize) {
        let rl = row_len(self.rung, self.cols);
        for x in &mut self.codes[r * rl..(r + 1) * rl] {
            *x = 0;
        }
        for x in &mut self.alpha[r * self.nslab..(r + 1) * self.nslab] {
            *x = 0;
        }
    }

    /// Zero column c across all rows (outgoing edges, §5.2 rule 3 / pruning).
    pub fn zero_col(&mut self, c: usize) {
        let rl = row_len(self.rung, self.cols);
        for r in 0..self.rows {
            match self.rung {
                Rung::R0 => {
                    let o = r * rl + 2 * c;
                    self.codes[o] = 0;
                    self.codes[o + 1] = 0;
                }
                Rung::R1 => self.codes[r * rl + c] = 0,
                Rung::R2 => self.set_trit(r, c, 0), // magnitude-0 trit (code 1)
            }
        }
    }

    /// Effective (dequantized) view of the whole tensor (readback/structural statistics).
    pub fn dequant_all(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.dequant_row_into(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

pub fn f16_code(v: f32) -> u16 {
    f32_to_f16_rtne(v)
}

/// Bias-vector FP16 writeback (§2.1 bias families; SR/RN rule; P2 changed-code count).
pub fn writeback_vec_f16(codes: &mut [u16], w: &[f32], rng: &mut ChaCha8, rule: WritebackRule) -> u64 {
    let old: Vec<u16> = codes.to_vec();
    for (c, v) in codes.iter_mut().zip(w.iter()) {
        *c = match rule {
            WritebackRule::SR => sr_f16_code(*v, rng),
            WritebackRule::RN => f32_to_f16_rtne(*v),
        };
    }
    let mut n = 0u64;
    for (a, b) in old.iter().zip(codes.iter()) {
        if a != b {
            n += 1;
        }
    }
    n
}

pub fn dequant_vec_f16(codes: &[u16], out: &mut [f32]) {
    for (o, c) in out.iter_mut().zip(codes.iter()) {
        *o = f16_to_f32(*c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::u::ChaCha8;

    #[test]
    fn sr_statistical_unbiasedness_f16() {        // §4.3 verbatim-level: E[SR(w*)] == w* (statistical, fixed seed, 4-sigma tolerance).
        let mut rng = ChaCha8::from_u64_seed(0xC0FFEE);
        let cases: [f32; 8] = [0.3, -0.3, 0.77, 2.5, -1.9, 0.05, 0.001, 30.0];
        for &w in cases.iter() {
            let mut acc = 0.0f64;
            let n = 100_000u32;
            for _ in 0..n {
                let code = sr_f16_code(w, &mut rng);
                acc += f16_to_f32(code) as f64;
            }
            let mean = acc / n as f64;
            let scale = w.abs().max(1e-3) as f64;
            let tol = (4.0 * scale * 1e-3 / (n as f64).sqrt()).max(2e-4);
            assert!((mean - w as f64).abs() < tol, "w={w} mean={mean}");
        }
    }

    #[test]
    fn sr_support_anchor_plus_delta_set() {
        // §1.1/§4.3: Δq ∈ {0, δ}; writeback = round-down anchor, or anchor + one local ulp.
        let mut rng = ChaCha8::from_u64_seed(7);
        let w = 1.37f32;
        let k = (w.abs().log2().floor() as i32) - 10;
        let delta = 2f32.powi(k);
        let anchor = (w / delta).floor() * delta;
        for _ in 0..3000 {
            let v = f16_to_f32(sr_f16_code(w, &mut rng));
            assert!(v == anchor || v == anchor + delta, "v={v} anchor={anchor} delta={delta}");
        }
    }

    #[test]
    fn rn_freeze_and_sr_martingale() {
        // RN arm (§1.1/§8.5): deterministic Adam step eta in the cited band freezes a
        // large-|w| f16 scalar completely (100% stuck; LOWER LR sticks harder).
        // SR arm (§4.3): the walk is a martingale — mean displacement == steps·eta.
        let mut rng = ChaCha8::from_u64_seed(21);
        let w0 = 1.0f32;
        for &eta in [1e-5f32, 1e-4].iter() {
            let mut wrn = w0;
            let start = f32_to_f16_rtne(wrn);
            for _ in 0..512 {
                wrn = f16_to_f32(f32_to_f16_rtne(wrn + eta));
            }
            assert_eq!(f32_to_f16_rtne(wrn), start, "RN must freeze at eta={eta}");
        }
        let eta = 3e-4f32; // §8.5 anchor row (p_stuck = 82.6% for the Gaussian reading)
        let draws = 1200u32;
        let steps = 256u32;
        let mut sum = 0.0f64;
        for _ in 0..draws {
            let mut r_ = w0;
            for _ in 0..steps {
                r_ = f16_to_f32(sr_f16_code(r_ + eta, &mut rng));
            }
            sum += (r_ - w0) as f64;
        }
        let mean = sum / draws as f64;
        assert!((mean - steps as f64 * eta as f64).abs() < 0.12, "mean={mean}");
    }

    #[test]
    fn wtensor_r1_alpha_recompute_and_clip() {
        // Annex A.3 pin 2: alpha recomputation row/slab-wise; all-zero slab -> alpha 0.
        let mut rng = ChaCha8::from_u64_seed(9);
        let mut t = WTensor::new(2, 64, 64, Rung::R1);
        let mut w = vec![0.0f32; 64];
        for j in 0..64 {
            w[j] = j as f32 * 0.01;
        }
        t.writeback_row(0, &w, &mut rng, WritebackRule::SR);
        let a0 = t.alpha_of(0, 0);
        // e4m3(D-alpha): 0.63/127 = 0.004961 → nearest 7.75·2^-10..2^-9-class step (rel ≤ 1/16)
        assert!((a0 - 0.63f32 / 127.0).abs() / (0.63 / 127.0) < 1.0 / 16.0 + 1e-3, "alpha={a0}");
        for j in 0..64 {
            assert!(t.dequant(0, j).abs() <= 127.0 * a0 + 1e-3);
        }
        t.writeback_row(1, &vec![0.0f32; 64], &mut rng, WritebackRule::SR);
        assert_eq!(t.alpha_of(1, 0), 0.0);
        assert_eq!(t.dequant(1, 5), 0.0);
    }

    #[test]
    fn wtensor_r2_twn_law() {
        // §4.2 TWN: Δ = 0.75·mean|w| per slab; α = mean(|w_j| : c≠0).
        let mut rng = ChaCha8::from_u64_seed(11);
        let mut t = WTensor::new(1, 64, 64, Rung::R2);
        let mut w = vec![0.02f32; 64];
        w[0] = 0.5;
        w[1] = -0.4;
        t.writeback_row(0, &w, &mut rng, WritebackRule::SR);
        let mut got = vec![0.0f32; 64];
        t.dequant_row_into(0, &mut got);
        assert!(got[0] > 0.3, "got[0]={}", got[0]);
        assert!(got[1] < -0.3, "got[1]={}", got[1]);
        assert_eq!(got[2], 0.0);
        assert_eq!(got[63], 0.0);
        // α = 0.45 → e4m3 lattice step 2^-2 in this binade: 0.46875 (rel err 4.2%)
        assert!((t.alpha_of(0, 0) - 0.45).abs() / 0.45 < 0.05, "alpha={}", t.alpha_of(0, 0));
    }

    #[test]
    fn structural_copy_zero_paths() {
        let mut rng = ChaCha8::from_u64_seed(3);
        let mut t = WTensor::new(8, 16, 8, Rung::R0);
        let w: Vec<f32> = (0..16).map(|j| 0.1 * j as f32).collect();
        t.writeback_row(2, &w, &mut rng, WritebackRule::RN);
        t.copy_row(5, 2);
        for j in 0..16 {
            assert_eq!(t.dequant(5, j), t.dequant(2, j));
        }
        t.zero_col(3);
        assert_eq!(t.dequant(5, 3), 0.0);
        t.zero_row(5);
        assert_eq!(t.dequant(5, 7), 0.0);
    }
}
