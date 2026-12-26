use crate::u::{f16_to_f32, f32_to_f16_rtne, sr_f16_code, ChaCha8, fp8_e4m3_decode, fp8_e4m3_encode, round_ties_even};

pub const VOCAB: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rung {
    R0,
    R1,
    R2,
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
                    for s in 0..self.nslab {
                        let af = self.alpha_of(r, s);
                        if af == 0.0 {
                            continue;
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
                self.quantize_row(r, w);
                changed_at(&old, &self.codes[base..base + rl])
            }
        }
    }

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
                Rung::R2 => self.set_trit(r, c, 0),
            }
        }
    }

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
