#[derive(Clone)]
pub struct SplitMix64 {
    pub s: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { s: seed }
    }
    #[inline]
    pub fn next(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub fn next_f01(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
}

#[inline]
pub fn splitmix32(x: u64) -> u32 {
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x21F0_AA19);
    z = (z ^ (z >> 15)).wrapping_mul(0x735A_2D97);
    (z ^ (z >> 15)) as u32
}

#[inline]
pub fn edge_parity(child: usize, j: usize, salt: u64) -> u32 {
    splitmix32(((child as u64) << 32) ^ (j as u64) ^ salt)
}

pub struct ChaCha8 {
    key: [u32; 8],
    counter: u64,
    buf: [u8; 64],
    pos: usize,
}

impl ChaCha8 {
    pub fn from_u64_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut key = [0u32; 8];
        for k in key.iter_mut() {
            *k = (sm.next() & 0xFFFF_FFFF) as u32;
        }
        Self::new(key, 0)
    }
    pub fn new(key: [u32; 8], counter: u64) -> Self {
        Self { key, counter, buf: [0u8; 64], pos: 64 }
    }
    fn refill(&mut self) {
        let mut st = [0u32; 16];
        st[0] = 0x6170_7865;
        st[1] = 0x3320_646E;
        st[2] = 0x7962_2D32;
        st[3] = 0x6B20_6574;
        st[4] = self.key[0];
        st[5] = self.key[1];
        st[6] = self.key[2];
        st[7] = self.key[3];
        st[8] = self.key[4];
        st[9] = self.key[5];
        st[10] = self.key[6];
        st[11] = self.key[7];
        st[12] = (self.counter & 0xFFFF_FFFF) as u32;
        st[13] = ((self.counter >> 32) & 0xFFFF_FFFF) as u32;
        st[14] = 0;
        st[15] = 0;
        let mut w = st;
        for _ in 0..4 {
            quarter(&mut w, 0, 4, 8, 12);
            quarter(&mut w, 1, 5, 9, 13);
            quarter(&mut w, 2, 6, 10, 14);
            quarter(&mut w, 3, 7, 11, 15);
            quarter(&mut w, 0, 5, 10, 15);
            quarter(&mut w, 1, 6, 11, 12);
            quarter(&mut w, 2, 7, 8, 13);
            quarter(&mut w, 3, 4, 9, 14);
        }
        for i in 0..16 {
            let x = w[i].wrapping_add(st[i]);
            self.buf[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
        self.counter = self.counter.wrapping_add(1);
        self.pos = 0;
    }
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.pos >= 64 {
            self.refill();
        }
        let v = u32::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1], self.buf[self.pos + 2], self.buf[self.pos + 3]]);
        self.pos += 4;
        v
    }
    #[inline]
    pub fn next_f01(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
    pub fn counter(&self) -> u64 {
        self.counter
    }
    pub fn skip_words(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        let avail = ((64 - self.pos) / 4) as u64;
        if n <= avail {
            if n == avail {
                self.pos = 64;
            } else {
                self.pos += (n as usize) * 4;
            }
            return;
        }
        self.pos = 64;
        let left = n - avail;
        let blocks = left / 16;
        let r = left % 16;
        self.counter = self.counter.wrapping_add(blocks);
        if r > 0 {
            self.refill();
            self.pos = (r * 4) as usize;
        }
    }
    pub fn key_snapshot(&self) -> [u32; 8] {
        self.key
    }
    pub fn buf_pos(&self) -> usize {
        self.pos
    }
    pub fn restore_from(&mut self, key: [u32; 8], counter: u64, prefill_pos: usize) {
        self.key = key;
        self.counter = counter;
        if prefill_pos >= 64 {
            self.buf = [0u8; 64];
            self.pos = 64;
            return;
        }
        self.counter = counter.wrapping_sub(1);
        self.pos = 64;
        self.refill();
        self.pos = prefill_pos;
    }
    pub fn stream_pos(&self) -> u64 {
        self.counter.wrapping_mul(16).wrapping_add((self.pos / 4) as u64)
    }
    pub fn true_draws(&self) -> u64 {
        if self.pos >= 64 {
            self.counter.wrapping_mul(16)
        } else {
            (self.counter.wrapping_sub(1)).wrapping_mul(16) + (self.pos / 4) as u64
        }
    }
}

#[inline]
fn quarter(w: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    w[a] = w[a].wrapping_add(w[b]);
    w[d] ^= w[a];
    w[d] = w[d].rotate_left(16);
    w[c] = w[c].wrapping_add(w[d]);
    w[b] ^= w[c];
    w[b] = w[b].rotate_left(12);
    w[a] = w[a].wrapping_add(w[b]);
    w[d] ^= w[a];
    w[d] = w[d].rotate_left(8);
    w[c] = w[c].wrapping_add(w[d]);
    w[b] ^= w[c];
    w[b] = w[b].rotate_left(7);
}

pub fn next_normal(rng: &mut ChaCha8) -> f32 {
    let u1 = rng.next_f01();
    let u2 = rng.next_f01();
    let u1 = if u1 <= f32::EPSILON { f32::EPSILON } else { u1 };
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

pub fn f32_to_f16_rtne(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let aexp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if aexp == 0xFF {
        return if mant == 0 { sign | 0x7C00 } else { sign | 0x7E00 };
    }
    let exp = aexp - 127 + 15;
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let shift = (14 - exp) as u32;
        let mant_h = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let dropped = mant_h & ((1u32 << shift) - 1);
        let mut q = mant_h >> shift;
        if dropped > half || (dropped == half && (q & 1) == 1) {
            q += 1;
        }
        if q >= 1024 {
            return sign | 0x0400;
        }
        return sign | (q as u16);
    }
    let half = 1u32 << 12;
    let dropped = mant & 0x1FFF;
    let mut q10 = mant >> 13;
    if dropped > half || (dropped == half && (q10 & 1) == 1) {
        q10 += 1;
    }
    if q10 == 0x400 {
        if exp + 1 >= 31 {
            return sign | 0x7C00;
        }
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | (((exp as u16) << 10) | (q10 as u16))
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x03FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            sign
        } else {
            let mut mm = m;
            let mut s: u32 = 0;
            while (mm & 0x0200) == 0 {
                mm <<= 1;
                s += 1;
            }
            let expf = (112i32 - s as i32) as u32;
            let frac = ((mm - 0x0200) << 14) & 0x007F_FFFF;
            sign | (expf << 23) | frac
        }
    } else if e == 31 {
        sign | 0x7F80_0000 | (m << 13)
    } else {
        sign | ((112 + e) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub const LN_1E3: f64 = -6.907_755_278_982_137;
pub const LN_8: f64 = 2.079_441_541_679_835_7;

pub fn sr_f16_code(w: f32, rng: &mut ChaCha8) -> u16 {
    let b = w.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let ax = f32::from_bits(b & 0x7FFF_FFFF);
    if ax == 0.0 {
        return sign;
    }
    if ax.is_nan() {
        return sign | 0x7E00;
    }
    if ax.is_infinite() {
        return sign | 0x7C00;
    }
    let axf = ax as f64;
    const MIN_NORMAL: f64 = 6.103515625e-5;
    if axf < MIN_NORMAL {
        let q = axf * 16_777_216.0;
        let n = q.floor();
        let frac = (q - n) as f32;
        let up = (rng.next_f01() < frac) as u32;
        let n = n as u32 + up;
        return sign | if n >= 1024 { 0x0400 } else { n as u16 };
    }
    let biased = ((b >> 23) & 0xFF) as i32;
    let k = biased - 127;
    if k > 15 {
        return sign | 0x7C00;
    }
    let delta = (2f64).powi(k - 10);
    let q = axf / delta;
    let n = q.floor();
    let frac = (q - n) as f32;
    let up = (rng.next_f01() < frac) as i64;
    let n = n as i64 + up;
    if n >= 2048 {
        let e = (k + 16) as u16;
        return if e >= 31 { sign | 0x7C00 } else { sign | (e << 10) };
    }
    let e = (k + 15) as u16;
    sign | (e << 10) | ((n - 1024) as u16)
}

pub fn fp8_e4m3_encode(v: f32) -> u8 {
    let b = v.to_bits();
    let sign = ((b >> 31) as u8) << 7;
    let ax = f32::from_bits(b & 0x7FFF_FFFF);
    if ax.is_nan() {
        return sign | 0x7F;
    }
    if ax <= 0.0 {
        return sign;
    }
    let aexp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    let exp = aexp - 127 + 7;
    if exp >= 15 {
        return sign | 0x7E;
    }
    if exp <= 0 {
        if exp < -3 {
            return sign;
        }
        let qf = (1.0 + (mant as f64) / 8_388_608.0) * (2f64).powi(exp + 2);
        let q = crate::u::rtne_u64(qf);
        if q >= 8 {
            return sign | 0x08;
        }
        return sign | (q as u8);
    }
    let qf = (1.0 + (mant as f64) / 8_388_608.0) * 8.0;
    let q = rtne_u64(qf) as i32;
    let (e_out, m_out) = if q >= 16 {
        (exp + 1, 0)
    } else {
        (exp, q - 8)
    };
    if e_out >= 15 {
        return sign | 0x7E;
    }
    sign | ((e_out as u8) << 3) | (m_out as u8)
}

pub(crate) fn rtne_u64(x: f64) -> u64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        (f + 1.0) as u64
    } else if d < 0.5 {
        f as u64
    } else if ((f as u64) & 1) == 0 {
        f as u64
    } else {
        (f + 1.0) as u64
    }
}

pub fn fp8_e4m3_decode(b: u8) -> f32 {
    let sign = ((b >> 7) as u32) << 31;
    let e = ((b >> 3) & 0xF) as u32;
    let m = (b & 0x7) as u32;
    if e == 15 && m == 7 {
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    let bits = if e == 0 {
        if m == 0 {
            sign
        } else {
            let mut mm = m;
            let mut s: u32 = 0;
            while (mm & 0x4) == 0 {
                mm <<= 1;
                s += 1;
            }
            let expf = (120i32 - s as i32) as u32;
            let frac = ((mm - 0x4) << 20) & 0x007F_FFFF;
            sign | (expf << 23) | frac
        }
    } else {
        sign | ((120 + e) << 23) | (m << 20)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn round_ties_even(x: f32) -> f32 {
    let r = x.floor();
    let d = x - r;
    if d > 0.5 {
        r + 1.0
    } else if d < 0.5 {
        r
    } else if ((r as i64) & 1) == 0 {
        r
    } else {
        r + 1.0
    }
}

pub fn fnv1a32(data: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn percentile(samples: &mut [f32], p: f64) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len();
    let idx = ((p / 100.0) * (n as f64 - 1.0)).round() as usize;
    samples[idx.min(n - 1)]
}

