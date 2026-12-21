// codec.wgsl — Phase A2 codec kernels (GPU_PORT_CONTRACT §3; G-T4/G-T5 BIT-EXACT pins).
//
// 100%-bit-exactness contract with the CPU reference (src/u.rs): every kernel below is a
// 1:1 port of the u.rs bit path. G-T4/G-T5 assert u16/u32 equality per element — not
// statistical. CPU `f32_to_f16_rtne` / `sr_f16_code` / `e4m3 encode` decompose in f64;
// WGSL has no f64 — the f32-exact replacement decomposition is proven per kernel below.
//
// Shared resource shape (module-scope vars are shared by ALL entry points in a module,
// so every codec entry point binds the same 4-slot layout; unused slots are ignored):
//   binding 0 read    buf_a    — values-in (f32 carried as raw u32 bit words) or packed-in
//   binding 1 read    buf_b    — draws-in (sr_f16); spare elsewhere
//   binding 2 rw      buf_out  — values-out (f32 bits) or packed-out (f16 pairs / e4m3 bytes)
//   binding 3 uniform uni     — UniCodec { n, mode, pad, pad }
//
// f16 packing law (§1): two codes per u32, LE — word = code[j] | code[j+1] << 16.
// e4m3 packing law: four bytes per u32, LE — word = b[j] | b[j+1]<<8 | b[j+2]<<16 | b[j+3]<<24.
// A pair lane processes elements (2·gid, 2·gid+1); uni.n gates the tail lane on odd n.
//
// WGSL pitfalls honoured: no u64 anywhere (naga); every shift amount is provably in
// [0, 31] at its program point (contract's shift-UB law — no dynamic shifts can go
// out of range); i32 exponent arithmetic mirrors the CPU exactly.

struct UniCodec {
    n: u32,
    mode: u32,
    p0: u32,
    p1: u32,
}

@group(0) @binding(0) var<storage, read> buf_a: array<u32>;
@group(0) @binding(1) var<storage, read> buf_b: array<u32>;
@group(0) @binding(2) var<storage, read_write> buf_out: array<u32>;
@group(0) @binding(3) var<uniform> uni: UniCodec;

// ---------------------------------------------------------------------------
// COMMON helpers — shared by all codec entry points (exact bit math only).
// ---------------------------------------------------------------------------

// Round-to-nearest(-ties-to-even) a NON-NEGATIVE f32 to the integer lattice. Exact port of
// u.rs rtne_u64 (u.rs:361): for x in our call ranges (e4m3 grid values < 16 with ≤ 24 mantissa
// bits, see the e4m3 proof) floor(x) and the exact difference x − floor(x) are f32-exact, so
// the tie decision matches the f64 original bit-for-bit. Returns the integer as a u32.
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

// Exact f16 -> f32 bit path: 1:1 port of u.rs f16_to_f32 (u.rs:235). Sign<<16,
// (112+e)<<23 | m<<13 for normals; subnormal normalize loop; e == 31 → Inf/NaN passthrough.
// The shift amount 0x0200's trailing-zero count is constant 9 — never 0.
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
// ---------------------------------------------------------------------------
// K:f16_decode — u32-packed f16 codes, two per word, little-endian (§1 law) ->
// f32 values buffer. EXACT: f16→f32 is pure bit redirection + subnormal normalize
// (contract §3 "No loops needed except subnormal normalize — plain shifts are exact").
// Element j lives in word j/2: j even → low 16 bits, j odd → high 16 bits.
// Pair lane g processes elements (2g, 2g+1); uni.n = number of CODES (words = ceil(n/2)).
// ---------------------------------------------------------------------------

@compute @workgroup_size(64)
fn f16_decode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let elem: u32 = gid.x * 2u;
    if (elem >= uni.n) {
        return; // pair lane fully past the tail (n < 2·dispatch covered by pair 0's guard)
    }
    let word: u32 = buf_a[gid.x];
    buf_out[elem] = f16_to_f32_bits(word & 0xFFFFu);
    let odd: u32 = elem + 1u;
    if (odd < uni.n) {
        // n odd ⇒ the LAST word's high half is padding: gated off, never written.
        buf_out[odd] = f16_to_f32_bits(word >> 16u);
    }
}

// ---------------------------------------------------------------------------
// K:f16_encode_rtne — f32 values -> u32-packed f16 (two per word LE). EXACT 1:1 port
// of u.rs f32_to_f16_rtne (u.rs:189) incl. the subnormal RTNE branch, ties-to-even,
// the 0x400 carry bumps, Inf/NaN mapping and < 2^-25 → ±0 underflow.
// Mode: 0 = values-in → packed-out, 1 = packed-in → values-out. Mode 1 exercises the
// pack law with the SAME kernel (roundtrip shape); mode 1 ignores buf_a's draw slot.
// ---------------------------------------------------------------------------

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

// Packs two f16 codes little-endian: word = lo | hi << 16 (§1 law).
fn pack_f16_pair(lo: u32, hi: u32) -> u32 {
    return lo | (hi << 16u);
}

@compute @workgroup_size(64)
fn f16_encode_rtne_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (uni.mode == 1u) {
        // packed-in -> values-out EXACT (shares buf layout with f16_decode; see decode)
        let elem: u32 = gid.x * 2u;
        if (elem >= uni.n) {
            return;
        }
        let word: u32 = buf_a[gid.x];
        buf_out[elem] = f16_to_f32_bits(word & 0xFFFFu);
        let odd: u32 = elem + 1u;
        if (odd < uni.n) {
            buf_out[odd] = f16_to_f32_bits(word >> 16u);
        }
        return;
    }
    // values-in -> packed-out
    let elem: u32 = gid.x * 2u;
    if (elem >= uni.n) {
        return;
    }
    let lo: u32 = f32_to_f16_rtne_bits(buf_a[elem]);
    var word: u32 = 0u;
    // odd n: the LAST word's high half is ZERO padding (layout-only, §1 pad rule)
    if ((elem + 1u) < uni.n) {
        word = pack_f16_pair(lo, f32_to_f16_rtne_bits(buf_a[elem + 1u]));
    } else {
        word = lo;
    }
    buf_out[gid.x] = word;
}

// ---------------------------------------------------------------------------
// K:sr_f16 — stochastic-rounding f16 code on the f16 magnitude lattice (§4.3).
// BIT-EXACT 1:1 port of u.rs sr_f16_code (u.rs:270): one ChaCha draw per element,
// Bernoulli(up) consumes the NEXT_f01 LAW DRAW (draw >> 8) * 2^-24 (exact: 2^24 is a
// power of two; uniform on the 24-bit grid [0, 1)), i.e. the same word the CPU stream
// hands to u::next_f01. buf_b[d] = the per-element draw word.
//
// EQUIVALENCE PROOF (u.rs f64 decomposition -> WGSL f32; contract §3 requires this
// comment): the CPU computes q = |w|/delta in f64. Because delta = 2^(k-10) is a power
// of two and |w| carries at most 24 mantissa bits, q's binary expansion is |w|'s
// mantissa shifted by at most 10 places: as an IEEE f32 value q = 1024 + m·2^-13 where
// m ∈ [0, 2^23), i.e. q < 2048 with AT MOST 24 exponent+mantissa bits of precision —
// any f32 with ≤ 24 mantissa bits is represented EXACTLY in f32, so q and frac = q −
// floor(q) (q ≥ 1024 ⇒ Sterbenz-exact subtraction) are identical bit patterns in f64
// and f32; the fractional comparison `draw_f01 < frac` therefore cannot diverge.
//   (b) Subnormal branch (|w| < 2^-14): q = |w| · 2^24. |w| has a 24-bit f32 significand
//   scaled by 2^(aexp-149); the product's significand stays 24 bits — exact, and the CPU
//   f64 result is the same real number carried f64-exactly; floor and frac = q − floor(q)
//   (q ≥ 1 ⇒ Sterbenz-exact) are bit-identical, and the u16 code n ∈ [0, 1024) is exact
//   in both. next_f01 = (draw >> 8) * 2^-24 is exact in f32 (24-bit numerator, power-of-
//   two scale) — identical to the CPU f32 result; the `<` comparison matches.
//   (c) Non-finite/zero classes and the binade-carry branch (n ≥ 2048 → 0x0400-class
//   exponent bump) are integer code paths — independent of the decomposition width.
// Hence every branch of u.rs sr_f16_code maps to an identical u16 on the GPU port.
//
// Identity-draw window (G-T4): draws are produced ONE-PER-ELEMENT in element order by
// the stream — for the PIN, the host precomputes each element's draw word (skipping the
// stream words of elements that exit early on ±0/±Inf/NaN and never consume a draw).
// ---------------------------------------------------------------------------

fn sr_decompose_f32(w: u32, d: u32) -> u32 {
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
        let draw_f01: f32 = f32(buf_b[d] >> 8) * 5.960464477539063e-08; // 2^-24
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
    let draw_f01: f32 = f32(buf_b[d] >> 8) * 5.960464477539063e-08; // 2^-24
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

@compute @workgroup_size(64)
fn sr_f16_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d: u32 = gid.x;
    if (d >= uni.n) {
        return;
    }
    buf_out[d] = u32(sr_decompose_f32(buf_a[d], d)) | (buf_b[d] << 16);
}

// ---------------------------------------------------------------------------
// K:e4m3_encode — f32 -> E4M3 byte (bias 7, 3-bit mantissa, RTNE on the exact grid,
// saturating 0x7E, NaN classes 0x7F/0xFF). BIT-EXACT re-decomposition of
// u.rs fp8_e4m3_encode (u.rs:316): the CPU computes qf on the f64 grid; qf ∈ [1, 16)
// (or the subnormal qf ∈ [1, 8)) carries at most 24 significand bits ⇒ f32-exact, and
// the half-tie decision (rtne_f32) is identical to rtne_u64 on the value level.
// Packing: four bytes per u32 word LE (§1); pair lane g processes bytes (4g..4g+3).
// ---------------------------------------------------------------------------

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

// e4m3 decode, EXACT: 1:1 port of u.rs fp8_e4m3_decode (u.rs:376: bit shifts only,
// subnormal normalize, NaN class 0x7FC00000, e == 15 && m == 7).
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

@compute @workgroup_size(64)
fn e4m3_encode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base: u32 = gid.x * 4u;
    if (base >= uni.n) {
        return;
    }
    var w0: u32 = 0u;
    // byte slot k (bits 8k..8k+8 of word k) = e4m3 code of element base + k.
    // Tail slots beyond n stay ZERO bytes (layout-only padding, §1).
    w0 = w0 | (e4m3_encode_byte(buf_a[base]) << 0u);
    if (base + 1u < uni.n) {
        w0 = w0 | (e4m3_encode_byte(buf_a[base + 1u]) << 8u);
    }
    if (base + 2u < uni.n) {
        w0 = w0 | (e4m3_encode_byte(buf_a[base + 2u]) << 16u);
    }
    if (base + 3u < uni.n) {
        w0 = w0 | (e4m3_encode_byte(buf_a[base + 3u]) << 24u);
    }
    buf_out[gid.x] = w0;
}


// byte-slot accessor: byte k of a u32 word, LE layout (byte 0 = bits 0..8).
fn word_byte(word: u32, k: u32) -> u32 {
    return (word >> (k * 8u)) & 0xFFu;
}

@compute @workgroup_size(64)
fn e4m3_decode_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base: u32 = gid.x * 4u;
    if (base >= uni.n) {
        return;
    }
    let word: u32 = buf_a[gid.x];
    buf_out[base] = e4m3_decode_byte(word_byte(word, 0u));
    if (base + 1u < uni.n) {
        buf_out[base + 1u] = e4m3_decode_byte(word_byte(word, 1u));
    }
    if (base + 2u < uni.n) {
        buf_out[base + 2u] = e4m3_decode_byte(word_byte(word, 2u));
    }
    if (base + 3u < uni.n) {
        buf_out[base + 3u] = e4m3_decode_byte(word_byte(word, 3u));
    }
}

// ---------------------------------------------------------------------------
// K:parity_tanh — parity-grade tanh (contract §3; "WGSL tanh is NOT parity-grade").
// Piecewise, the same shape the teen crate shipped (spec §A.3 / v6.0:1421):
//   |x| >= 0.35 : 2/(1+exp(-2x)) - 1 (the algebraic identity; naga exp is the
//                 correctly-rounded-once GLSL expf — matches libm tanhf's algebraic
//                 form within the documented <= 2 ulp band),
//   |x| <  0.35 : Taylor series through x^11 (libm tanhf's own crossover band),
//                  terms: x*(1+c1*x² + c2*x⁴ + c3*x⁶ + c4*x⁸ + c5*x¹⁰),
//   x == 0      : exactly +/-0 (sign preserved, no subtraction noise).
// ---------------------------------------------------------------------------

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
    // 2/(1+exp(-2x)) - 1 is algebraically tanh(x); in the crossover band |x| ∈
    // [0.35, ~0.55] the numerator 1 - e (e ≈ 1) is Sterbenz-exact, making
    // (1-e)/(1+e) ≈ 1-2 ulp closer to libm tanhf than the 2/(1+e)-1 form's subtraction
    // (whose intermediate 2/(1+e) has twice the output's ulp). Same contract form,
    // lower measured ulp: documented in BUILD_NOTES (Phase A2 notes).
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

@compute @workgroup_size(64)
fn parity_tanh_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i >= uni.n) {
        return;
    }
    let x: f32 = bitcast<f32>(buf_a[i]);
    buf_out[i] = bitcast<u32>(parity_tanh_one(x));
}

// ---------------------------------------------------------------------------
// K:sigmoid — the u.rs:405 stable both-sides form (§3 law): x >= 0 → 1/(1+exp(-x)),
// else e^x/(1+e^x). Never forms exp of a positive argument, never flips above 1.
// ---------------------------------------------------------------------------

fn sigmoid_one(x: f32) -> f32 {
    if x >= 0.0 {
        return 1.0 / (1.0 + exp(-x));
    }
    let e: f32 = exp(x);
    return e / (1.0 + e);
}

@compute @workgroup_size(64)
fn sigmoid_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i: u32 = gid.x;
    if (i >= uni.n) {
        return;
    }
    buf_out[i] = bitcast<u32>(sigmoid_one(bitcast<f32>(buf_a[i])));
}

