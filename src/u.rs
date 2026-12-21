//! Deterministic primitives: RNG chains (ChaCha8 per §4.3/A.3, splitmix per A.4), f16/fp8
//! codecs (§4.2 RTNE; GPU pins Annex A.3), math helpers (Φ per §1.1/§8.5, sigmoid, percentile).
//!
//! Everything here is host-only, dependency-free, and bit-deterministic. The ChaCha8 draw is
//! one u32 output word per written scalar (§4.3 "one random draw per writeback"); Bernoulli
//! comparisons consume one draw each, in family-row-major order (documented draw order, A.3).

/// splitmix64 generator (Annex A.3/A.4 structural hashing + init streams).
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
    /// uniform in [0,1) at f64 (53-bit)
    #[inline]
    pub fn next_f01(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// uniform in [0,1) at f32 (24-bit)
    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
}

/// Shared 3-round splitmix32 hash on a u64 (structural edge parity, §5.2 rule 2 / A.3).
#[inline]
pub fn splitmix32(x: u64) -> u32 {
    let mut z = x;
    z = (z ^ (z >> 16)).wrapping_mul(0x21F0_AA19);
    z = (z ^ (z >> 15)).wrapping_mul(0x735A_2D97);
    (z ^ (z >> 15)) as u32
}

/// Edge-parity oracle for the exclusive 50/50 mitosis partition (§5.2 rule 2).
#[inline]
pub fn edge_parity(child: usize, j: usize, salt: u64) -> u32 {
    splitmix32(((child as u64) << 32) ^ (j as u64) ^ salt)
}

/// ChaCha8 DRBG (§4.3 RNG; the 8-round ChaCha core). Draw = one u32 output word.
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
        // state: c0, k0..k3, c1, k4..k7, c2 (block counter low word), c3 = 0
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
        st[12] = (self.counter & 0xFFFF_FFFF) as u32; // 64-bit block counter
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
    /// One draw: next u32 of the stream (§4.3 "one random draw per written scalar").
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.pos >= 64 {
            self.refill();
        }
        let v = u32::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1], self.buf[self.pos + 2], self.buf[self.pos + 3]]);
        self.pos += 4;
        v
    }
    /// Uniform [0,1) f32 from one draw (24 mantissa bits).
    #[inline]
    pub fn next_f01(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }
    pub fn counter(&self) -> u64 {
        self.counter
    }
    /// Advance the stream by `n` draws EXACTLY as `n × next_u32` would (the engine's
    /// GPU host-mirror drain: the draw window was consumed device-side, so the host
    /// must land its (counter, buf_pos) state on the same spot the draw loop would).
    /// Law: drain the buffered block's whole words first; then consume whole ChaCha
    /// blocks by advancing the counter; a mid-block remainder is re-derived by
    /// regenerating the block the skip lands in and advancing `pos` into it
    /// (mirrors restore_from's mid-block law, M-11). Pinned against the plain loop.
    pub fn skip_words(&mut self, n: u64) {
        if n == 0 {
            return;
        }
        let avail = ((64 - self.pos) / 4) as u64;
        if n <= avail {
            if n == avail {
                self.pos = 64; // buffered block fully drained (pos must NOT exceed 64)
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
            self.refill(); // buf = block (counter before increment), counter += 1
            self.pos = (r * 4) as usize;
        }
    }

    /// Snapshot of (key, counter, buf, pos) for §6.2 eval snapshot/restore.
    pub fn key_snapshot(&self) -> [u32; 8] {
        self.key
    }
    pub fn buf_pos(&self) -> usize {
        self.pos
    }
    /// Bit-exact mid-stream restore (§6.2/A.3 draw-order law, M-fix): restores the in-block
    /// buffer position too — the earlier version zeroed `buf` and dropped `prefill_pos`,
    /// silently skipping up to 15 ChaCha draws after each restore. To honour the exact
    /// draw sequence, the buffered words are re-derivable from (key, counter, pos), so we
    /// roll the counter back one block, refill, and fast-forward to the saved position.
    pub fn restore_from(&mut self, key: [u32; 8], counter: u64, prefill_pos: usize) {
        self.key = key;
        self.counter = counter;
        if prefill_pos >= 64 {
            // pre-gate snapshot (nothing buffered): empty buffer, refill on the next draw
            self.buf = [0u8; 64];
            self.pos = 64;
            return;
        }
        // the buffered block was produced from counter−1: regenerate it and resume at pos
        self.counter = counter.wrapping_sub(1);
        self.pos = 64;
        self.refill();
        self.pos = prefill_pos;
    }
    /// Stream position in draws (i64 stream position, §2.2; host-side only).
    pub fn stream_pos(&self) -> u64 {
        // draws consumed = counter*16 + pos/4 (each block yields 16 words)
        self.counter.wrapping_mul(16).wrapping_add((self.pos / 4) as u64)
    }

    /// TRUE draw count consumed so far (the device window law, Phase B1): when the
    /// buffer is empty (pos >= 64) the counter already points at the NEXT block —
    /// stream_pos() overcounts by 16 in that state (a stale-buffer convention).
    /// true_draws() = exactly the number of u32 draws consumed from the stream start;
    /// this is the value the K_rng draw_start and the GPU mirror bookkeeping use.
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

/// Standard normal draw from the ChaCha8 stream (Box-Muller; two draws, deterministic).
/// Returns (z, draws_used=2).
pub fn next_normal(rng: &mut ChaCha8) -> f32 {
    let u1 = rng.next_f01();
    let u2 = rng.next_f01();
    let u1 = if u1 <= f32::EPSILON { f32::EPSILON } else { u1 };
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// IEEE-754 round-to-nearest-even f32 -> f16 bit pattern (§4.2; Annex A.3 pin 1).
/// Hand-rolled bit path (lsnn EPSA precedent): exact subnormals, ±Inf/NaN mapping.
pub fn f32_to_f16_rtne(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let aexp = ((b >> 23) & 0xFF) as i32;
    let mant = b & 0x007F_FFFF;
    if aexp == 0xFF {
        return if mant == 0 { sign | 0x7C00 } else { sign | 0x7E00 };
    }
    let exp = aexp - 127 + 15; // f16-biased exponent
    if exp >= 31 {
        return sign | 0x7C00; // overflow -> Inf
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // underflow to ±0 (RTNE cannot reach subnormal grid)
        }
        // subnormal: Q = RTNE(mant_h / 2^(14 - exp)) on the 2^-24 lattice
        let shift = (14 - exp) as u32;
        let mant_h = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let dropped = mant_h & ((1u32 << shift) - 1);
        let mut q = mant_h >> shift;
        if dropped > half || (dropped == half && (q & 1) == 1) {
            q += 1;
        }
        if q >= 1024 {
            return sign | 0x0400; // bumped to min normal 2^-14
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

/// f16 -> f32, exact (§4.2 "FP16→FP32 is exact").
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x03FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            sign
        } else {
            // subnormal: value = m * 2^-24; normalize for the f32 field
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
        sign | 0x7F80_0000 | (m << 13) // Inf / NaN
    } else {
        sign | ((112 + e) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Log-uniform b_out-init bounds (M-8-reclass, [NEW-default]; declared here so the model
/// init and doc pins share one law).
pub const LN_1E3: f64 = -6.907_755_278_982_137; // ln 1e-3
pub const LN_8: f64 = 2.079_441_541_679_835_7; // ln 8

/// Stochastic-rounding f16 code of a fresh fp32 value on the f16 magnitude lattice (§4.3).
/// q = floor(|w|/delta) + Bernoulli(frac) on the local ulp grid; sign preserved; one draw.
/// All decomposition arithmetic is f64 and exact (products with powers of two, 53-bit mantissa).
pub fn sr_f16_code(w: f32, rng: &mut ChaCha8) -> u16 {
    let b = w.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let ax = f32::from_bits(b & 0x7FFF_FFFF);
    if ax == 0.0 {
        return sign; // ±0 exact on the lattice
    }
    if ax.is_nan() {
        return sign | 0x7E00;
    }
    if ax.is_infinite() {
        return sign | 0x7C00;
    }
    let axf = ax as f64;
    const MIN_NORMAL: f64 = 6.103515625e-5; // 2^-14
    if axf < MIN_NORMAL {
        // subnormal lattice: delta = 2^-24
        let q = axf * 16_777_216.0; // /2^-24, exact power-of-two scale
        let n = q.floor();
        let frac = (q - n) as f32;
        let up = (rng.next_f01() < frac) as u32;
        let n = n as u32 + up;
        return sign | if n >= 1024 { 0x0400 } else { n as u16 };
    }
    let biased = ((b >> 23) & 0xFF) as i32;
    let k = biased - 127; // ax in [2^k, 2^(k+1))
    if k > 15 {
        return sign | 0x7C00; // >= 2^16: saturated to Inf
    }
    let delta = (2f64).powi(k - 10);
    let q = axf / delta; // exact
    let n = q.floor();
    let frac = (q - n) as f32;
    let up = (rng.next_f01() < frac) as i64;
    let n = n as i64 + up; // in [1024, 2048]
    if n >= 2048 {
        // bumped across the binade boundary
        let e = (k + 16) as u16;
        return if e >= 31 { sign | 0x7C00 } else { sign | (e << 10) };
    }
    let e = (k + 15) as u16;
    sign | (e << 10) | ((n - 1024) as u16)
}

/// e4m3 (E4M3, bias 7) encode with RTNE and saturating clamps; 0x7F/0xFF are NaN; no Inf.
/// Used for the per-(row, slab) alpha slot (1 byte; see BUILD_NOTES deviation D-alpha).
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
    // e4m3 (bias 7, 3-bit mantissa): normals 2^(e−7)·(1+m/8), e ∈ 1..15, m ∈ 0..7 (0x7F=NaN;
    // max 448 = 0x7E). Subnormals: m·2^-9. RTNE is value-level on the exact f64 lattice.
    if exp >= 15 {
        return sign | 0x7E; // ≥ 2^8: saturate at 448
    }
    if exp <= 0 {
        if exp < -3 {
            return sign; // below 2^-10: RTNE cannot reach the subnormal grid
        }
        // Q = value / 2^-9 = (1+f)·2^(exp+2), f = mant/2^23 (exact in f64)
        let qf = (1.0 + (mant as f64) / 8_388_608.0) * (2f64).powi(exp + 2);
        let q = crate::u::rtne_u64(qf);
        if q >= 8 {
            return sign | 0x08; // bumped to min normal 2^-6
        }
        return sign | (q as u8);
    }
    // normal: Q = value / Δ where Δ = 0.125·2^(exp−7) (the 3-bit-mantissa grid);
    // q ∈ [8, 16): q == 8 → binade start (m = 0), q == 16 → carry into exp+1.
    let qf = (1.0 + (mant as f64) / 8_388_608.0) * 8.0;
    let q = rtne_u64(qf) as i32;    let (e_out, m_out) = if q >= 16 {
        (exp + 1, 0)
    } else {
        (exp, q - 8)
    };
    if e_out >= 15 {
        return sign | 0x7E; // saturate at 448
    }
    sign | ((e_out as u8) << 3) | (m_out as u8)
}

/// Ties-to-even round of a non-negative f64 to the integer lattice (exact).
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

/// e4m3 decode, exact.
pub fn fp8_e4m3_decode(b: u8) -> f32 {
    let sign = ((b >> 7) as u32) << 31;
    let e = ((b >> 3) & 0xF) as u32;
    let m = (b & 0x7) as u32;
    if e == 15 && m == 7 {
        return f32::from_bits(sign | 0x7FC0_0000); // NaN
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

/// Stable logistic sigmoid (fp32).
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// round-half-to-even for fp32 scalars (int8 code law, Annex A.4).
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

/// erfc via Abramowitz & Stegun 7.1.26 (|eps| <= 1.5e-7), x >= 0.
pub fn erfc_ahs(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc_ahs(-x);
    }
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429)))) * (-x * x).exp();
    y
}

/// Standard normal CDF (Φ, §1.1 two-sided law): Φ = 1 − ½·erfc(z/√2) for z ≥ 0.
pub fn phi(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 - 0.5 * erfc_ahs(z / std::f64::consts::SQRT_2)
    } else {
        0.5 * erfc_ahs(-z / std::f64::consts::SQRT_2)
    }
}

/// Two-sided RN sticking probability, §1.1/§8.4: p = 2Φ(Δ_W/(2·η·σ_g)) − 1.
pub fn p_stuck(eta: f64, sigma_g: f64, delta_w: f64) -> f64 {
    let z = delta_w / (2.0 * eta * sigma_g);
    (2.0 * phi(z) - 1.0).max(0.0)
}

/// FNV-1a 32-bit (lsnn savefile-checksum precedent).
pub fn fnv1a32(data: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// CLI keepalive shim (documented: Φ lives in crate::u).
pub fn h_phi_unused() -> f64 {
    phi(0.0)
}

/// Nearest-rank percentile of a sample (ascending sort applied internally).
pub fn percentile(samples: &mut [f32], p: f64) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = samples.len();
    let idx = ((p / 100.0) * (n as f64 - 1.0)).round() as usize;
    samples[idx.min(n - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_rtne_table_pins() {
        // hand-derived table (each value verified by binade decomposition)
        assert_eq!(f32_to_f16_rtne(0.0), 0x0000);
        assert_eq!(f32_to_f16_rtne(-0.0), 0x8000);
        assert_eq!(f32_to_f16_rtne(1.0), 0x3C00);
        assert_eq!(f32_to_f16_rtne(1.5), 0x3E00);
        assert_eq!(f32_to_f16_rtne(2.0), 0x4000);
        assert_eq!(f32_to_f16_rtne(0.5), 0x3800);
        assert_eq!(f32_to_f16_rtne(-1.0), 0xBC00);
        assert_eq!(f32_to_f16_rtne(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_rtne(65519.0), 0x7BFF); // < 65520 rounds to max normal
        assert_eq!(f32_to_f16_rtne(65529.0), 0x7C00); // > 65520 rounds to Inf
        assert_eq!(f32_to_f16_rtne(2f32.powi(-14)), 0x0400);
        assert_eq!(f32_to_f16_rtne(2f32.powi(-15)), 0x0200);
        // subnormal grid: 2^-24 exact; 2^-25 tie rounds to even (0); 1.5*2^-24 rounds up to 2^-23
        assert_eq!(f32_to_f16_rtne(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_rtne(2f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16_rtne(1.5 * 2f32.powi(-24)), 0x0002);
        // NaN -> quiet NaN
        let nan = f32::NAN;
        assert_eq!(f32_to_f16_rtne(nan) & 0xFE00, 0x7E00);
    }

    #[test]
    fn f16_roundtrip_exact() {
        for &h in [0x0001u16, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0x8100, 0x5555].iter() {
            let v = f16_to_f32(h);
            assert_eq!(v.is_nan(), (h & 0x7C00) == 0x7C00 && (h & 0x3FF) != 0);
            if !v.is_nan() && h != 0x7BFF {
                // roundtrip exactness for normals/subnormals (Inf excluded)
                if (h & 0x7C00) != 0x7C00 {
                    assert_eq!(f32_to_f16_rtne(v), h);
                }
            }
        }
        assert_eq!(f16_to_f32(0x0001).to_bits(), 0x3380_0000); // exactly 2^-24
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    }

    #[test]
    fn fp8_e4m3_pins() {
        assert_eq!(fp8_e4m3_decode(0x38), 1.0); // e=7, m=0 -> 2^0
        assert_eq!(fp8_e4m3_encode(1.0), 0x38);
        assert_eq!(fp8_e4m3_decode(0x01), 2f32.powi(-9)); // min subnormal
        assert_eq!(fp8_e4m3_decode(0x7E), 448.0); // max normal
        assert_eq!(fp8_e4m3_encode(600.0), 0x7E); // saturate
        assert_eq!(fp8_e4m3_decode(0x00 & 0xFF), 0.0);
        assert_eq!(fp8_e4m3_encode(0.0), 0x00);
        // 1/127 = 0.007874: e4m3 grid at 2^-7 is subnormal with 2^-9 steps → 0.0078125 (0x07)
        let a = fp8_e4m3_encode(1.0 / 127.0);
        assert_eq!(fp8_e4m3_decode(a), 0.0078125);
        // roundtrip sanity across the normal range
        for e in 1..14 {
            for m in 0..7 {
                let code = ((e as u8) << 3) | m;
                let v = fp8_e4m3_decode(code);
                assert_eq!(fp8_e4m3_encode(v), code, "code={code:#04x}");
            }
        }
    }

    #[test]
    fn phi_pins_match_spec() {
        // §8.5 hand values
        assert!((phi(0.0) - 0.5).abs() < 1e-9);
        assert!((phi(1.0) - 0.841_344_7).abs() < 2e-6);
        assert!((phi(2.0) - 0.977_249_9).abs() < 2e-6);
        assert!((phi(4.07) - 0.999_976_74).abs() < 2e-6);
    }

    #[test]
    fn p_stuck_rows() {
        // §1.1 table (σ_g = 0.06, Δ_W = 4.88e-5), tolerances 0.6 pt per §8.5
        let dw = 4.88e-5;
        let sg = 0.06;
        assert!(p_stuck(1e-4, sg, dw) > 0.999_949); // 99.995%
        assert!((p_stuck(3e-4, sg, dw) - 0.826).abs() < 0.006); // 82.6%
        assert!((p_stuck(1e-3, sg, dw) - 0.318).abs() < 0.006); // 31.8%
        assert!((p_stuck(3e-3, sg, dw) - 0.108).abs() < 0.006); // 10.8%
    }

    #[test]
    fn chacha8_determinism_and_stream_pos() {
        let mut a = ChaCha8::from_u64_seed(123);
        let mut b = ChaCha8::from_u64_seed(123);
        for _ in 0..100 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
        assert_eq!(a.stream_pos(), b.stream_pos());
        let mut c = ChaCha8::from_u64_seed(124);
        assert_ne!(c.next_u32(), a.next_u32());
    }

    /// skip_words law: (skip_words(n) state → next words) == the plain next_u32 loop,
    /// EXACTLY (u32 bits + stream_pos), across in-block, block-edge, mid-block and
    /// multi-block skip shapes (the Phase B1 GPU host-mirror drain pin).
    #[test]
    fn skip_words_equals_plain_loop() {
        for &n in [0u64, 1, 3, 4, 5, 15, 16, 17, 31, 63, 64, 65, 200, 10_003].iter() {
            let seed = 0xBEEF_0001u64 ^ (n << 24);
            // plain loop arm
            let mut plain = ChaCha8::from_u64_seed(seed);
            let mut want = Vec::with_capacity(5);
            for _ in 0..n {
                plain.next_u32();
            }
            for _ in 0..5 {
                want.push(plain.next_u32());
            }
            let want_pos = plain.stream_pos();
            let want_bufpos = plain.buf_pos();
            // skip arm
            let mut skipping = ChaCha8::from_u64_seed(seed);
            skipping.skip_words(n);
            let mut got = Vec::with_capacity(5);
            for _ in 0..5 {
                got.push(skipping.next_u32());
            }
            assert_eq!(got, want, "skip_words({n}) next-5 words");
            assert_eq!(skipping.stream_pos(), want_pos, "skip_words({n}) stream_pos");
            assert_eq!(skipping.buf_pos(), want_bufpos, "skip_words({n}) buf_pos");
        }
        // a 63-word skip: 16 buffered + 47 = 2 whole blocks + 15 → mid-block landing.
        let mut s = ChaCha8::from_u64_seed(0x5100);
        let mut p = ChaCha8::from_u64_seed(0x5100);
        s.skip_words(63);
        for _ in 0..63 {
            p.next_u32();
        }
        assert_eq!(s.next_u32(), p.next_u32());
        assert_eq!(s.stream_pos(), p.stream_pos());
        // the avail-boundary case: skip EXACTLY the buffered 16 words (pos == 64 law)
        let mut s2 = ChaCha8::from_u64_seed(0x5101);
        let mut p2 = ChaCha8::from_u64_seed(0x5101);
        s2.skip_words(16);
        for _ in 0..16 {
            p2.next_u32();
        }
        assert_eq!(s2.next_u32(), p2.next_u32(), "skip(16) == 16 draws (avail boundary)");
        assert_eq!(s2.stream_pos(), p2.stream_pos());
        // 16 + a further whole-block skip chain (the driver's skip path at r == 0)
        let mut s3 = ChaCha8::from_u64_seed(0x5102);
        let mut p3 = ChaCha8::from_u64_seed(0x5102);
        s3.skip_words(12544); // 784 whole blocks, r == 0
        for _ in 0..12544 {
            p3.next_u32();
        }
        assert_eq!(s3.next_u32(), p3.next_u32(), "skip(12544) == 784 blocks (r == 0 chain)");
        assert_eq!(s3.stream_pos(), p3.stream_pos());
    }
}
