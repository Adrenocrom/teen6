//! Byte-stream fixtures + phase references (§6.1 H₁/H₂ unigram/bigram entropies).

/// Empirical unigram entropy of a byte slice (nats; §6.2 phase reference H₁).
pub fn h1_unigram(data: &[u8]) -> f64 {
    let mut c = vec![0u64; 256];
    for &b in data {
        c[b as usize] += 1;
    }
    let n = data.len() as f64;
    if n == 0.0 {
        return f64::NAN;
    }
    let mut h = 0.0;
    for &v in c.iter() {
        if v > 0 {
            let p = v as f64 / n;
            h -= p * p.ln();
        }
    }
    h
}

/// Empirical bigram entropy — JOINT over the 256×256 count table (nats; §6.2 H₂ reference,
/// M-fix): H₂ = Σ_{b0,b1} [c(b0,b1)/n · ln(c(b0,b1)/n)] with n = len−1 bigrams. The earlier
/// vbytes form Σ_{b0} P(b0)·H(·|b0) is the CONDITIONAL entropy H(b₁|b₀), which the spec does
/// not name; the joint law is (H(joint) = H(cond) + H(unigram-of-first-byte), so it differs
/// wherever the marginal of b₀ is nonuniform).
pub fn h2_bigram(data: &[u8]) -> f64 {
    if data.len() < 2 {
        return f64::NAN;
    }
    let mut c = vec![0u64; 65536];
    for w in data.windows(2) {
        c[(w[0] as usize) * 256 + (w[1] as usize)] += 1;
    }
    let n = (data.len() - 1) as f64;
    let mut h = 0.0f64;
    for &v in c.iter() {
        if v > 0 {
            let p = v as f64 / n;
            h -= p * p.ln();
        }
    }
    h
}

/// Conditional bigram entropy H(b₁|b₀) (diagnostic only; NOT the §6.2 H₂ law — kept public
/// for the joint-vs-conditional doc-pin test).
pub fn h2_conditional(data: &[u8]) -> f64 {
    let mut c = vec![0u64; 65536];
    let mut m = vec![0u64; 256];
    for w in data.windows(2) {
        c[(w[0] as usize) * 256 + (w[1] as usize)] += 1;
        m[w[0] as usize] += 1;
    }
    if data.len() < 2 {
        return f64::NAN;
    }
    let n = (data.len() - 1) as f64;
    let mut h = 0.0;
    for b0 in 0..256usize {
        let mm = m[b0] as f64;
        if mm == 0.0 {
            continue;
        }
        let mut hs = 0.0;
        for b1 in 0..256usize {
            let v = c[b0 * 256 + b1] as f64;
            if v > 0.0 {
                hs -= (v / mm) * (v / mm).ln();
            }
        }
        h += (mm / n) * hs;
    }
    h
}

/// Deterministic synthetic fixture (§smoke): SplitMix64 byte stream with a periodic pattern
/// embedded every 256th byte — learnable structure with bounded entropy.
pub fn synthetic_fixture(len: usize, seed: u64) -> Vec<u8> {
    let mut sm = crate::u::SplitMix64::new(seed);
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        if i < 128 {
            // deterministic embed: a repeating 4-byte motif at the head (learnable anchor)
            out.push(b'm');
            out.push(b't');
            out.push(b'x');
            out.push(seed as u8);
            i += 4;
            continue;
        }
        out.push((sm.next() >> 56) as u8);
        i += 1;
    }
    out.truncate(len);
    out
}

/// Simple periodic learnable fixture: "abc" repeated (t5/T27 convention), length = len.
pub fn periodic_fixture(len: usize, motif: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        out.extend_from_slice(motif);
    }
    out.truncate(len);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h1_uniform_is_ln256() {
        // uniform byte distribution -> H1 = ln 256 ≈ 5.545 nats
        let mut data = Vec::with_capacity(65536);
        for b in 0..256usize {
            for _ in 0..256 {
                data.push(b as u8);
            }
        }
        let h = h1_unigram(&data);
        assert!((h - std::f64::consts::LN_2 * 8.0_f64).abs() < 1e-12, "h={h}");
    }

    #[test]
    fn h1_periodic_fixture_low() {
        let data = periodic_fixture(9_000, b"abc");
        let h = h1_unigram(&data);
        assert!((h - 3.0f64.ln()).abs() < 1e-12, "h={h}");
        let h2 = h2_bigram(&data);
        // M-1 (JOINT law): "abcabc…" has exactly three bigrams ab/bc/ca ⇒ H₂(joint) ≈ ln 3.
        // (The old conditional reading wrongly reported 0.) The 1e-6 slack covers the ragged
        // boundary bigram of the finite 9000-length fixture (counts 3000/2999/3000 of 8999).
        assert!(
            (h2 - 3.0f64.ln()).abs() < 1e-6,
            "joint H2 of the 3-cycle must be ln 3 within the tail slack, got {h2}"
        );
    }

    #[test]
    fn h2_is_joint_not_conditional() {
        // M-fix pin: H₂(joint) = H(cond) + H₁(first-byte marginal) — the two laws differ on
        // every stream with a nonuniform first-byte marginal. "abba": pairs ab, bb, ba at
        // p = 1/3 ⇒ joint = ln 3; conditional = H(·|a)·(1/3) + H(·|b)·(2/3) = (2/3)·ln 2.
        let data = b"abba";
        let (h_j, h_c) = (h2_bigram(data), h2_conditional(data));
        let ln = |x: f64| x.ln();
        assert!((h_j - 3.0f64.ln()).abs() < 1e-12, "joint H2 {h_j} != ln 3");
        assert!((h_c - (2.0 / 3.0) * ln(2.0)).abs() < 1e-12, "conditional H2 {h_c}");
        // the joint value is strictly larger here (add the marginal-entropy term)
        assert!(h_j > h_c + 1e-9, "joint must exceed conditional when P(b0) is nonuniform");
    }

    #[test]
    fn synthetic_fixture_deterministic() {
        let a = synthetic_fixture(4096, 42);
        let b = synthetic_fixture(4096, 42);
        assert_eq!(a, b);
        assert_eq!(a.len(), 4096);
    }
}
