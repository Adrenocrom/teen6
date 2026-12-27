// codec_lib.wgsl — Phase B1 SHARED CODEC LIBRARY (GPU_PORT_CONTRACT §0/§3).
//
// EXTRACTION POLICY (contract-required header duty):
//   · This file is the BINDLESS extraction of the pure helper functions of
//     src/gpu/shaders/codec.wgsl (Phase A2) — the f16 decode/encode bit paths, the SR
//     law, the e4m3 encode/decode, the parity tanh and the stable sigmoid. VERBATIM:
//     every body below is the pinned A2 text byte-for-byte (G-T4/G-T5/G-T6 pin codec.wgsl
//     BIT-EXACT on the live device; G-T2 re-validates these lib copies through the
//     engine kernels end-to-end).
//   · BINDLESS: no @group/@binding declarations, no uniforms, no @compute entry points —
//     codec_lib exists ONLY to be CONCATENATED in front of engine.wgsl. The runtime
//     engine module is built in Rust as
//         concat!(include_str!("shaders/codec_lib.wgsl"), include_str!("shaders/engine.wgsl"))
//     with codec_lib FIRST so the helpers are in scope for every engine kernel.
//   · codec.wgsl stays UNTOUCHED and remains the pinned reference: it keeps its OWN
//     UniCodec binding layout and its 7 entry points and is NEVER concatenated into an
//     engine pipeline as-is. No other file in this crate concatenates it.
// (codec.wgsl was deleted from the tree; its pinned historical text lives at the git tag
// teen6-full-pre-min.)
//
// The ONE deliberate delta from codec.wgsl (documented; everything else verbatim):
//   sr_decompose_f32 takes the per-element ChaCha draw WORD as a parameter. codec.wgsl
//   reads buf_b[d] through its binding slot; the lib has no bindings. The draw word is
//   the element's law word (the same u.rs next_f01 consumption: (draw >> 8) * 2^-24).

/// Round-to-nearest(-ties-to-even) a NON-NEGATIVE f32 to the integer lattice.
/// [VERBATIM from codec.wgsl — exact for the e4m3 call ranges; see codec.wgsl's proof.]
fn rtne_f32(x: f32) -> u32 {
    let f: f32 = floor(x);
    let d: f32 = x - f;
    if d > 0.5 {
        return u32(f + 1.0);
    }
    if d < 0.5 {
        return u32(f);
    }
    if (u32(f) & 1u) == 0u {
        return u32(f);
    }
    return u32(f + 1.0);
}

/// Exact f16 -> f32 bit path (u.rs f16_to_f32 1:1). [VERBATIM from codec.wgsl.]
fn f16_to_f32_bits(h: u32) -> u32 {
    let sign: u32 = (h & 0x8000u) << 16;
    let e: u32 = (h >> 10) & 0x1Fu;
    let m: u32 = h & 0x03FFu;
    var bits: u32 = sign;
    if e == 0u {
        if m == 0u {
            return sign;
        }
        // subnormal: value = m * 2^-24 = m * 2^-13 * 2^-11; normalize s.t. mm ∈ [0x200, 0x3FF]
        var mm: u32 = m;
        var sp: u32 = 0u;
        loop {
            if (mm & 0x0200u) != 0u {
                break;
            }
            mm = mm << 1;
            sp = sp + 1u;
        }
        // 112 - s, s ∈ [1, 9] ⇒ expf stays within [103, 111] — f32 normal range
        let expf: u32 = u32(f32(112) - f32(sp)) & 0xFFu;
        let frac: u32 = ((mm - 0x0200u) << 14) & 0x007FFFFFu;
        bits = sign | (expf << 23) | frac;
    } else if e == 31u {
        // Inf / NaN passthrough (NaN stays NaN: mantissa m ≠ 0 preserved << 13)
        bits = sign | 0x7F800000u | (m << 13);
    } else {
        bits = sign | ((112u + e) << 23) | (m << 13);
    }
    return bits;
}

/// f32 -> f16 RTNE (u.rs f32_to_f16_rtne 1:1). [VERBATIM from codec.wgsl.]
fn f32_to_f16_rtne_bits(v: u32) -> u32 {
    let sign: u32 = (v >> 16) & 0x8000u;
    let aexp: i32 = i32((v >> 23) & 0xFFu);
    let mant: u32 = v & 0x007FFFFFu;
    if aexp == 0xFF {
        // Inf -> Inf; NaN -> quiet NaN 0x7E00-class (CPU: mant == 0 ? 0x7C00 : 0x7E00)
        if mant == 0u {
            return sign | 0x7C00u;
        }
        return sign | 0x7E00u;
    }
    let exp: i32 = aexp - 127 + 15; // f16-biased exponent
    if exp >= 31 {
        return sign | 0x7C00u; // overflow -> Inf
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // underflow to +/-0 (RTNE cannot reach the subnormal grid)
        }
        // subnormal: RTNE on the 2^-24 lattice; u.rs:189 exp ∈ [-10, 0] ⇒ shift ∈ [14, 24]
        let shift: u32 = u32(14 - exp);
        let mant_h: u32 = mant | 0x00800000u;
        let half: u32 = 1u << (shift - 1u);
        let dropped: u32 = mant_h & ((1u << shift) - 1u);
        var q: u32 = mant_h >> shift;
        if (dropped > half) || ((dropped == half) && ((q & 1u) == 1u)) {
            q = q + 1u;
        }
        if q >= 1024u {
            return sign | 0x0400u; // bumped to min normal 2^-14
        }
        return sign | q;
    }
    // normal: RTNE to 10 mantissa bits; dropped field 13 bits, half = 2^12 (u.rs:212-216)
    let half: u32 = 1u << 12;
    let dropped: u32 = mant & 0x1FFFu;
    var q10: u32 = mant >> 13;
    if (dropped > half) || ((dropped == half) && ((q10 & 1u) == 1u)) {
        q10 = q10 + 1u;
    }
    if q10 == 0x400u {
        if (exp + 1) >= 31 {
            return sign | 0x7C00u;
        }
        return sign | u32((exp + 1) << 10);
    }
    return sign | (u32(exp << 10) | q10);
}

/// Packs two f16 codes little-endian: word = lo | hi << 16 (§1 law). [VERBATIM.]
fn pack_f16_pair(lo: u32, hi: u32) -> u32 {
    return lo | (hi << 16u);
}

/// SR f16 code (u.rs sr_f16_code 1:1) — the §4.3 law. DELTA from codec.wgsl (the ONE
/// documented change in this lib): the draw WORD is a PARAMETER (`draw`) instead of
/// `buf_b[d]`; the Bernoulli law consumes `next_f01(draw) = (draw >> 8) * 2^-24` exactly
/// like codec.wgsl's indexed read. EQUIVALENCE PROOF (contract §3): codec.wgsl's header
/// proof applies unchanged — q = |w|/delta = 1024 + m·2^-13 (and subnormal q = |w|·2^24)
/// carry ≤ 24 significand bits ⇒ f32-exact, frac is Sterbenz-exact, and the
/// draw_f01 < frac comparison is decomposition-width-blind; NaN/Inf/±0/k>15 and the
/// binade-carry branch are integer code paths independent of the read slot's shape.
fn sr_decompose_f32(w: u32, draw: u32) -> u32 {
    let sign: u32 = (w >> 16) & 0x8000u;
    let abits: u32 = w & 0x7FFFFFFFu;
    let ax: f32 = bitcast<f32>(abits);
    if ax == 0.0 {
        return sign; // +/-0 exact on the lattice
    }
    if abits > 0x7F800000u {
        return sign | 0x7E00u; // NaN
    }
    if abits == 0x7F800000u {
        return sign | 0x7C00u; // +/-Inf
    }
    let aexp: i32 = i32((w >> 23) & 0xFFu);
    let x: f32 = ax;
    let min_normal: f32 = 6.103515625e-05; // 2^-14 (u.rs:279 const MIN_NORMAL as f64)
    if x < min_normal {
        // subnormal lattice: delta = 2^-24; q = |w| * 2^24 (exact, see proof (b))
        let q: f32 = ax * 16777216.0; // / 2^-24 (exact, see proof (b))
        let nfloor: f32 = floor(q);
        let frac: f32 = q - nfloor; // q >= 1: Sterbenz-exact
        // next_f01 law: (draw >> 8) * 2^-24, exact in f32 (24-bit numerator)
        let draw_f01: f32 = f32(draw >> 8) * 5.960464477539063e-08; // 2^-24
        let up: u32 = select(0u, 1u, draw_f01 < frac);
        var n: u32 = u32(nfloor) + up; // < 1024 by branch condition (can only reach 1023+1)
        if n >= 1024u {
            return sign | 0x0400u; // bumped to min normal 2^-14
        }
        return sign | n;
    }
    let k: i32 = aexp - 127; // x in [2^k, 2^(k+1))
    if k > 15 {
        return sign | 0x7C00u; // >= 2^16: saturated to Inf
    }
    // normal binade: q = |w| / delta, delta = 2^(k-10); exact, see proof (a):
    // q = 1024 + m * 2^-13 < 2048 — at most 24 significand bits, f32-exact.
    let qn: f32 = ax * exp2(f32(10 - k)); // * 2^(10-k) == / 2^(k-10) (exact, see proof (a))
    let nfloor: f32 = floor(qn);
    let frac: f32 = qn - nfloor; // qn >= 1024: Sterbenz-exact
    let draw_f01: f32 = f32(draw >> 8) * 5.960464477539063e-08; // 2^-24
    let up: u32 = select(0u, 1u, draw_f01 < frac);
    var n: i32 = i32(nfloor) + i32(up); // in [1024, 2048]
    if n >= 2048 {
        // bumped across the binade boundary: exponent k+16 (u.rs:307-311)
        let e16: i32 = k + 16;
        if e16 >= 31 {
            return sign | 0x7C00u;
        }
        return sign | u32(e16 << 10);
    }
    let e: u32 = u32(k + 15);
    return sign | (e << 10) | u32(n - 1024);
}

/// e4m3 encode (u.rs fp8_e4m3_encode 1:1, bias 7, RTNE + saturation, NaN 0x7F/0xFF).
/// [VERBATIM from codec.wgsl — rtne_f32 ≡ rtne_u64 on the qf ∈ [1, 16) call range.]
fn e4m3_encode_byte(v: u32) -> u32 {
    let sign: u32 = (v >> 31) << 7;
    let abits: u32 = v & 0x7FFFFFFFu;
    if abits > 0x7F800000u {
        return sign | 0x7Fu; // NaN: e == 15 && m == 7
    }
    if abits == 0x7F800000u {
        return sign | 0x7Eu; // Inf does not exist in e4m3: clamp to max 448 (max-magnitude law)
    }
    var ax: f32 = bitcast<f32>(abits);
    if ax <= 0.0 {
        return sign; // +/-0 exact
    }
    let aexp: i32 = i32((v >> 23) & 0xFFu);
    let mant: u32 = v & 0x007FFFFFu;
    let exp: i32 = aexp - 127 + 7; // e4m3-biased exponent
    if exp >= 15 {
        return sign | 0x7Eu; // >= 2^8: saturate at 448
    }
    if exp <= 0 {
        if exp < -3 {
            return sign; // below 2^-10: RTNE cannot reach the subnormal grid
        }
        // Q = value / 2^-9 = (1 + f)·2^(exp+2), f = mant/2^23 (u.rs:334-343)
        let qf: f32 = (1.0 + f32(mant) * 1.1920928955078125e-07) * exp2(f32(exp + 2));
        let q: u32 = rtne_f32(qf);
        if q >= 8u {
            return sign | 0x08u; // bumped to min normal 2^-6
        }
        return sign | q;
    }
    // normal: Q = value / Δ, Δ = 0.125·2^(exp−7): q ∈ [8, 16) (u.rs:347-350)
    let qf: f32 = (1.0 + f32(mant) * 1.1920928955078125e-07) * 8.0;
    let q: i32 = i32(rtne_f32(qf));
    var e_out: i32 = exp;
    var m_out: i32 = q - 8;
    if q >= 16 {
        e_out = exp + 1;
        m_out = 0;
    }
    if e_out >= 15 {
        return sign | 0x7Eu; // saturate at 448
    }
    return sign | (u32(e_out) << 3) | u32(m_out);
}

/// e4m3 decode (u.rs fp8_e4m3_decode 1:1). [VERBATIM from codec.wgsl.]
fn e4m3_decode_byte(b: u32) -> u32 {
    let sign: u32 = (b >> 7) << 31;
    let e: u32 = (b >> 3) & 0xFu;
    let m: u32 = b & 0x7u;
    if e == 15u && m == 7u {
        return sign | 0x7FC00000u; // NaN
    }
    if e == 0u {
        if m == 0u {
            return sign;
        }
        // subnormal: value = m * 2^-9 (u.rs:383); normalize for the f32 field
        var mm: u32 = m;
        var sp: u32 = 0u;
        loop {
            if (mm & 0x4u) != 0u {
                break;
            }
            mm = mm << 1;
            sp = sp + 1u;
        }
        let expf: u32 = u32(f32(120) - f32(sp)) & 0xFFu;
        let frac: u32 = ((mm - 0x4u) << 20) & 0x007FFFFFu;
        return sign | (expf << 23) | frac;
    }
    return sign | ((120u + e) << 23) | (m << 20);
}

/// byte-slot accessor: byte k of a u32 word, LE layout. [VERBATIM from codec.wgsl.]
fn word_byte(word: u32, k: u32) -> u32 {
    return (word >> (k * 8u)) & 0xFFu;
}

/// Parity-grade tanh (contract §3; WGSL's built-in tanh is NOT parity-grade).
/// [VERBATIM from codec.wgsl incl. constants + the Sterbenz/overflow legs.]
const TANH_C1: f32 = -0.3333333333333333;
const TANH_C2: f32 = 0.1333333333333333;
const TANH_C3: f32 = -0.0539682539682539;
const TANH_C4: f32 = 0.0218694885361552;
const TANH_C5: f32 = -0.0088632362949540;
const TANH_SPLIT: f32 = 0.35;

fn parity_tanh_one(x: f32) -> f32 {
    if x == 0.0 {
        return x; // exact +/-0, sign preserved
    }
    if abs(x) < TANH_SPLIT {
        let x2: f32 = x * x;
        return x * (1.0 + x2 * (TANH_C1 + x2 * (TANH_C2 + x2 * (TANH_C3 + x2 * (TANH_C4 + x2 * TANH_C5)))));
    }
    // 2/(1+exp(-2x)) - 1 is algebraically tanh(x); the (1-e)/(1+e) spelling is the
    // Sterbenz-exact-numerator form A2 shipped through the ≤ 2 ulp grid pin (G-T6).
    var e: f32 = exp(x * -2.0);
    if e == 0.0 {
        return sign(x);
    }
    if bitcast<u32>(e) == 0x7F800000u {
        // exp overflowed to +Inf (x < -44.35-ish): tanh = -1 exactly; avoids Inf/Inf = NaN
        return -1.0;
    }
    if e > 1.0e20 {
        // e huge: (1 - e) rounds toward e and (1 + e) == e exactly (Sterbenz class):
        // the ratio is already -1 — skip the division (1 ulp cheaper, exact)
        return -1.0;
    }
    return (1.0 - e) / (1.0 + e);
}

/// Stable logistic sigmoid, u.rs:405 both-sides form (§3 law). [VERBATIM from codec.wgsl.]
fn sigmoid_one(x: f32) -> f32 {
    if x >= 0.0 {
        return 1.0 / (1.0 + exp(-x));
    }
    let e: f32 = exp(x);
    return e / (1.0 + e);
}
//<!-- ANCHOR:END -->
