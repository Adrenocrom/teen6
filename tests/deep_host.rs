//! Host-only deep-stack invariants: forward numerics, rmsnorm, eval protocol
//! determinism. No GPU adapter is requested.
#![forbid(unsafe_code)]

use teen6::matter::Rung;
use teen6::model::{DeepLayer, DeepParams, Exec, Params};
use teen6::state_matter::StateMatter;
use teen6::u::SplitMix64;

fn mkparams(nh: usize, layers: usize, rung: Rung, scan: bool) -> DeepParams {
    let mut rng = SplitMix64::new(0xBEEF);
    let p = Params::new_deep_ex(nh, 64, layers, rung, false, scan, &mut rng);
    p.deep
}

fn mkparams_ssd(nh: usize, layers: usize, rung: Rung, p: usize) -> DeepParams {
    let mut rng = SplitMix64::new(0xBEEF);
    let m = Params::new_deep_ssd_ex(nh, 64, layers, rung, false, false, true, p, &mut rng);
    m.deep
}

fn zeros(d: &DeepParams) -> Vec<Vec<f32>> {
    teen6::eval::deep_zero_states(d)
}

/// A structured 256-byte synthetic slice (the synthetic corpus shape).
fn corpus256() -> Vec<u8> {
    const PHRASE: &[u8] = b"the quick brown fox jumps over the lazy dog. \
PACK MY BOX WITH FIVE DOZEN LIQUOR JUGS 0123456789! ";
    let mut out = Vec::with_capacity(256);
    for i in 0..256 {
        let p = PHRASE[i % PHRASE.len()];
        let gen: u8 = ((i / PHRASE.len()) % 4) as u8;
        out.push(if gen == 0 {
            p
        } else {
            0x20 + (p.wrapping_sub(0x20).wrapping_add(gen.wrapping_mul(19))) % 95
        });
    }
    out
}

#[test]
fn deep_forward_finite_and_state_moves() {
    let d = mkparams(64, 2, Rung::R0, false);
    let corpus = corpus256();
    let mut states = zeros(&d);
    for &b in &corpus {
        let (s2, logits) = teen6::eval::deep_forward(&d, &states, b);
        assert_eq!(logits.len(), 256);
        assert!(logits.iter().all(|v| v.is_finite()), "logits must stay finite");
        for (l, s) in s2.iter().enumerate() {
            assert_eq!(s.len(), d.nh);
            assert!(
                s.iter().all(|v| v.is_finite()),
                "layer {l} state must stay finite"
            );
        }
        states = s2;
    }
    // after 256 tokens the per-layer states must have moved off zero
    let moved: usize = states
        .iter()
        .filter(|s| s.iter().any(|v| v.abs() > 1e-12))
        .count();
    assert_eq!(moved, d.layers, "every layer's state must differ from zero");
    // CE is finite and non-negative
    let ce = teen6::eval::ce_from_logits(
        &teen6::eval::deep_forward(&d, &zeros(&d), b'a').1,
        b'b',
    );
    assert!(ce.is_finite() && ce >= 0.0, "CE {ce}");
}

#[test]
fn deep_forward_is_deterministic_on_repeat() {
    // Both architectures: two identical calls must agree bit-for-bit.
    for scan in [false, true] {
        let d = mkparams(scan_preset(scan), 3, Rung::R1, scan);
        let corpus = corpus256();
        let a = walk(&d, &corpus);
        let b = walk(&d, &corpus);
        assert_eq!(a.0, b.0, "scan={scan}: states must be bitwise reproducible");
        assert_eq!(a.1, b.1, "scan={scan}: logits must be bitwise reproducible");
    }
}

fn scan_preset(scan: bool) -> usize {
    let _ = scan;
    48
}

fn walk(d: &DeepParams, corpus: &[u8]) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut states = zeros(d);
    let mut last = vec![0.0f32; 256];
    for &b in corpus {
        let (s, l) = teen6::eval::deep_forward(d, &states, b);
        states = s;
        last = l;
    }
    (states, last)
}

#[test]
fn deep_heldout_protocol_ticks_are_finite() {
    for scan in [false, true] {
        let d = mkparams(48, 2, Rung::R0, scan);
        let corpus = corpus256();
        let h1 = teen6::vbytes::h1_unigram(&corpus);
        let ticks = teen6::eval::deep_heldout_protocol(&d, &corpus, 12, h1);
        assert_eq!(ticks.len(), 1, "a 256 B slice at shift 12 is one tick");
        // the 256-byte slice is smaller than the 4096-byte burn-in: NaN by law
        for t in &ticks {
            assert!(
                f32::is_nan(t.ce),
                "scan={scan}: a slice ≤ the 4096-byte burn-in must yield NaN"
            );
        }
        // with a longer slice, ticks arrive after the burn-in window
        let long: Vec<u8> = (0..16384)
            .map(|i| corpus[i % corpus.len()])
            .collect();
        let ticks = teen6::eval::deep_heldout_protocol(&d, &long, 12, h1);
        assert_eq!(ticks.len(), 4);
        assert!(
            f32::is_nan(ticks[0].ce),
            "the first 4096-byte window is fully inside the burn-in: NaN"
        );
        for t in &ticks[1..] {
            assert!(t.ce.is_finite(), "tick CE = {}", t.ce);
            assert!(t.delta1.is_finite(), "tick delta1 = {}", t.delta1);
        }
    }
}

#[test]
fn rmsnorm_matches_manual_formula() {
    for n in [1usize, 4, 33, 64, 260] {
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 5.0).sin()).collect();
        let g = vec![teen6::matter::f16_code(1.0); n];
        let out = teen6::eval::rmsnorm(&x, &g, teen6::eval::DEEP_RMS_EPS);
        // with g = 1: Σ(out²) = Σ(x²)·inv² = n·mean/(mean + eps) ≈ n
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let ss: f32 = out.iter().map(|v| v * v).sum();
        let want = n as f32 * mean_sq / (mean_sq + teen6::eval::DEEP_RMS_EPS);
        assert!(
            (ss - want).abs() < 1e-4 * want.max(1.0),
            "n={n}: norm-of-squares {ss} vs {want}"
        );
        assert!(
            (ss - n as f32).abs() < 0.5 + 1e-3 * n as f32,
            "n={n}: norm-of-squares must approximate n ({ss})"
        );
        // manual formula: out_i = x_i · inv · g_i, inv = 1/sqrt(mean(x²) + eps)
        // with g = 1 the output norm-of-squares is x·x · inv²  (up to eps)
        let mean = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let inv = 1.0 / (mean + teen6::eval::DEEP_RMS_EPS).sqrt();
        for i in 0..n {
            assert_eq!(out[i], x[i] * inv, "n={n} i={i}: matches the manual formula");
        }
    }
}

#[test]
fn deep_next_state_agrees_with_deep_forward() {
    let d = mkparams(64, 2, Rung::R0, false);
    let states = zeros(&d);
    let (next, _) = teen6::eval::deep_forward(&d, &states, 0x42);
    let only = teen6::eval::deep_next_state(&d, &states, 0x42);
    assert_eq!(next, only, "deep_next_state == deep_forward(...).0");
}

#[test]
fn scan_params_have_empty_recurrent_tensors() {
    let d = mkparams(32, 2, Rung::R0, true);
    for b in &d.blocks {
        assert_eq!(b.w_rec_c.rows, 0);
        assert_eq!(b.w_rec_c.cols, 0);
        assert_eq!(b.w_rec_g.rows, 0);
        assert_eq!(b.w_rec_g.cols, 0);
    }
    // and the param count reflects the omission
    let e = mkparams(32, 2, Rung::R0, false);
    assert_eq!(
        e.param_count() - d.param_count(),
        2 * 2 * 32 * 32,
        "scan omits 2L·n² recurrent parameters"
    );
}

#[test]
fn exec_roundtrip_via_savefile_keeps_layers() {
    let mut rng = SplitMix64::new(7);
    let p = Params::new_deep_ex(32, 64, 3, Rung::R0, false, false, &mut rng);
    let mut ex = Exec::new(32, 14);
    ex.state = StateMatter::Fp32;
    ex.h_layers = vec![vec![0.0; 32]; 3];
    ex.h_q_layers = vec![Vec::new(); 3];
    ex.n_tokens = 99;
    let meta = teen6::savefile::EvalMeta {
        heldout_start: 0,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    };
    let bytes = teen6::savefile::save(&p, &ex, &meta);
    let (p2, ex2, _) = teen6::savefile::load(&bytes).unwrap();
    assert_eq!(p2.deep.layers, 3);
    assert_eq!(ex2.n_tokens, 99);
    assert_eq!(ex2.h_layers.len(), 3);
}

// ==================================================================== ssd
//
// Host SSD forward laws. The single-step recurrent form is
//     x = RMSNorm(u)·norm_g
//     B = W_b·x, C = W_c·x, X = W_x·x + b, a = sigmoid(w_a·x)
//     S' = a·S + B ⊗ X          (S'[i,j] = a·S[i,j] + B[i]·X[j])
//     y  = S'^T·C + D⊙X         (y[j] = Σ_i C[i]·S'[i,j] + D[j]·X[j])
//     u' = u + y
// and the chunk (parallel) form over C steps with S_0 carried in is
//     A_t = Π_{r=1..t} a_r
//     M[t,s] = Π_{r=s+1..t} a_r  (M[t,t] = 1)   — running products, NEVER
//                                            A_t/A_s division (a_r may
//                                            underflow to exactly 0.0)
//     G[t,s] = dot(C_t, B_s)
//     y_t = A_t·(S_0^T·C_t) + Σ_{s<=t} M[t,s]·G[t,s]·X_s + D⊙X_t
//     S_next = A_C·S_0 + Σ_s M[C,s]·(B_s ⊗ X_s)
// The two forms are mathematically identical; the tests below pin that the
// host implementation and the chunk form agree within fp32 tolerance.

/// Hand-built ssd block: every projection is set from an explicit fp32 matrix
/// (quantized through the tensor's own codec so the test sees real codes).
struct HandBlock {
    n: usize,
    p: usize,
    blk: DeepLayer,
}

fn quantize_full(t: &mut teen6::matter::WTensor, w: &[f32]) {
    for r in 0..t.rows {
        t.quantize_row(r, &w[r * t.cols..(r + 1) * t.cols]);
    }
}

fn hand_block(n: usize, p: usize, wb: &[f32], wc: &[f32], wx: &[f32], wa: &[f32]) -> HandBlock {
    let mut blk = mkparams_ssd(n, 1, Rung::R0, p).blocks[0].clone();
    let mut t_b = teen6::matter::WTensor::new(p, n, 64, Rung::R0);
    quantize_full(&mut t_b, wb);
    blk.w_ssd_b = t_b;
    let mut t_c = teen6::matter::WTensor::new(p, n, 64, Rung::R0);
    quantize_full(&mut t_c, wc);
    blk.w_ssd_c = t_c;
    let mut t_x = teen6::matter::WTensor::new(n, n, 64, Rung::R0);
    quantize_full(&mut t_x, wx);
    blk.w_ssd_x = t_x;
    let mut t_a = teen6::matter::WTensor::new(1, n, 64, Rung::R0);
    quantize_full(&mut t_a, wa);
    blk.w_ssd_a = t_a;
    HandBlock { n, p, blk }
}

/// The per-step projections, computed directly from the hand-built weights
/// (an independent re-derivation of the block math).
fn hand_step(h: &HandBlock, u: &[f32], s: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (n, p) = (h.n, h.p);
    let x = teen6::eval::rmsnorm(u, &h.blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    let mut b = vec![0.0f32; p];
    for i in 0..p {
        for j in 0..n {
            b[i] += h.blk.w_ssd_b.dequant(i, j) * x[j];
        }
    }
    let mut c = vec![0.0f32; p];
    for i in 0..p {
        for j in 0..n {
            c[i] += h.blk.w_ssd_c.dequant(i, j) * x[j];
        }
    }
    let mut xv = vec![0.0f32; n];
    for j in 0..n {
        xv[j] = teen6::u::f16_to_f32(h.blk.b[j]);
        for i in 0..n {
            xv[j] += h.blk.w_ssd_x.dequant(j, i) * x[i];
        }
    }
    let mut logit = 0.0f32;
    for j in 0..n {
        logit += h.blk.w_ssd_a.dequant(0, j) * x[j];
    }
    let a = teen6::u::sigmoid(logit);
    let mut s2 = vec![0.0f32; p * n];
    for i in 0..p {
        for j in 0..n {
            s2[i * n + j] = a * s[i * n + j] + b[i] * xv[j];
        }
    }
    let mut y = vec![0.0f32; n];
    for j in 0..n {
        for i in 0..p {
            y[j] += c[i] * s2[i * n + j];
        }
        y[j] += teen6::u::f16_to_f32(h.blk.d_skip[j]) * xv[j];
    }
    (s2, y)
}

/// Chunk-form evaluation of one ssd block over `us` (the section-27 seam:
/// prefix-scan coefficient pairs for A, running products for M, Gram for G).
fn chunk_form(
    h: &HandBlock,
    s0: &[f32],
    us: &[Vec<f32>],
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let (n, p) = (h.n, h.p);
    let c = us.len();
    // per-step projections
    let mut bs = Vec::with_capacity(c);
    let mut cs = Vec::with_capacity(c);
    let mut xs = Vec::with_capacity(c);
    let mut as_ = Vec::with_capacity(c);
    for u in us {
        let x = teen6::eval::rmsnorm(u, &h.blk.norm_g, teen6::eval::DEEP_RMS_EPS);
        let mut b = vec![0.0f32; p];
        for i in 0..p {
            for j in 0..n {
                b[i] += h.blk.w_ssd_b.dequant(i, j) * x[j];
            }
        }
        let mut cv = vec![0.0f32; p];
        for i in 0..p {
            for j in 0..n {
                cv[i] += h.blk.w_ssd_c.dequant(i, j) * x[j];
            }
        }
        let mut xv = vec![0.0f32; n];
        for j in 0..n {
            xv[j] = teen6::u::f16_to_f32(h.blk.b[j]);
            for i in 0..n {
                xv[j] += h.blk.w_ssd_x.dequant(j, i) * x[i];
            }
        }
        let mut logit = 0.0f32;
        for j in 0..n {
            logit += h.blk.w_ssd_a.dequant(0, j) * x[j];
        }
        bs.push(b);
        cs.push(cv);
        xs.push(xv);
        as_.push(teen6::u::sigmoid(logit));
    }
    // A_t = Π_{r<=t} a_r — the section-27 prefix-scan compose law
    // (a,b) o (a',b') = (a·a', a·b'+b) with b = 0 computes exact products.
    let mut a_prod = Vec::with_capacity(c);
    let mut acc = 1.0f32;
    for &a in &as_ {
        acc *= a;
        a_prod.push(acc);
    }
    // M[t,s] = Π_{r=s+1..t} a_r, M[t,t] = 1 — EXACT running products per row
    // (M[t,s-1] = M[t,s]·a_s). NEVER A_t/A_s division: a_r can underflow to
    // exactly 0.0, which makes the ratio NaN while the product is finite.
    let mut m = vec![vec![0.0f32; c]; c];
    for t in 0..c {
        m[t][t] = 1.0;
        for s in (0..t).rev() {
            m[t][s] = m[t][s + 1] * as_[s + 1];
        }
    }
    // G[t,s] = dot(C_t, B_s)
    let mut g = vec![vec![0.0f32; c]; c];
    for t in 0..c {
        for s in 0..=t {
            let mut d = 0.0f32;
            for i in 0..p {
                d += cs[t][i] * bs[s][i];
            }
            g[t][s] = d;
        }
    }
    // y_t = A_t·(S_0^T·C_t) + Σ_{s<=t} M[t,s]·G[t,s]·X_s + D⊙X_t
    let mut ys = Vec::with_capacity(c);
    for t in 0..c {
        let mut y = vec![0.0f32; n];
        for j in 0..n {
            let mut carry = 0.0f32;
            for i in 0..p {
                carry += cs[t][i] * s0[i * n + j];
            }
            y[j] = a_prod[t] * carry;
        }
        for s in 0..=t {
            let w = m[t][s] * g[t][s];
            for j in 0..n {
                y[j] += w * xs[s][j];
            }
        }
        for j in 0..n {
            y[j] += teen6::u::f16_to_f32(h.blk.d_skip[j]) * xs[t][j];
        }
        ys.push(y);
    }
    // S_next = A_C·S_0 + Σ_s M[C,s]·(B_s ⊗ X_s)
    let mut s_next = vec![0.0f32; p * n];
    for i in 0..p {
        for j in 0..n {
            s_next[i * n + j] = a_prod[c - 1] * s0[i * n + j];
        }
    }
    for s in 0..c {
        for i in 0..p {
            for j in 0..n {
                s_next[i * n + j] += m[c - 1][s] * bs[s][i] * xs[s][j];
            }
        }
    }
    (ys, s_next)
}

/// Sequential (single-step) evaluation of one ssd block over `us`.
fn seq_form(h: &HandBlock, s0: &[f32], us: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut s = s0.to_vec();
    let mut ys = Vec::with_capacity(us.len());
    for u in us {
        let (s2, y) = teen6::eval::ssd_block_step(&h.blk, u, &s);
        s = s2;
        ys.push(y);
    }
    (ys, s)
}

fn max_abs_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .zip(b.iter())
        .flat_map(|(x, y)| x.iter().zip(y.iter()))
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max)
}

fn max_abs_diff_flat(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(u, v)| (u - v).abs())
        .fold(0.0f32, f32::max)
}

/// Deterministic pseudo-random fp32 in (-1,1) for hand-built weights.
fn prng(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as i32 as f32) / (1u32 << 31) as f32
    }
}

#[test]
fn ssd_sequential_form_matches_independent_rederivation() {
    // The host ssd_block_step agrees with an independent re-derivation of the
    // block math on hand-built weights (bitwise: both walk the same fp32 ops).
    let (n, p) = (8usize, 3usize);
    let mut r = prng(12345);
    let wb: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wc: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wx: Vec<f32> = (0..n * n).map(|_| r()).collect();
    let wa: Vec<f32> = (0..n).map(|_| r()).collect();
    let h = hand_block(n, p, &wb, &wc, &wx, &wa);
    let mut s = vec![0.0f32; p * n];
    for k in 0..5usize {
        let u: Vec<f32> = (0..n).map(|i| ((k * 7 + i) as f32 * 0.3 - 1.0).sin()).collect();
        let (s2, y) = teen6::eval::ssd_block_step(&h.blk, &u, &s);
        let (s3, y2) = hand_step(&h, &u, &s);
        assert_eq!(s2, s3, "state must match the re-derivation bitwise");
        assert_eq!(y, y2, "block output must match the re-derivation bitwise");
        s = s2;
    }
}

#[test]
fn ssd_zero_wb_keeps_state_a_scaled() {
    // zero W_b => the state only decays: S_t = A_t·S_0, and
    // y_t = A_t·(S_0^T·C_t) + D⊙X_t.
    let (n, p) = (8usize, 3usize);
    let mut r = prng(777);
    let wb = vec![0.0f32; p * n];
    let wc: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wx: Vec<f32> = (0..n * n).map(|_| r()).collect();
    let wa: Vec<f32> = (0..n).map(|_| 0.1 * r()).collect();
    let h = hand_block(n, p, &wb, &wc, &wx, &wa);
    let mut s0 = vec![0.0f32; p * n];
    for (i, v) in s0.iter_mut().enumerate() {
        *v = (i as f32 * 0.17).sin() * 0.5;
    }
    let mut s = s0.clone();
    let mut a_prod = 1.0f32;
    for k in 0..4usize {
        let u: Vec<f32> = (0..n).map(|i| ((k * 5 + i) as f32 * 0.4).cos()).collect();
        let x = teen6::eval::rmsnorm(&u, &h.blk.norm_g, teen6::eval::DEEP_RMS_EPS);
        // a from the hand-built row
        let mut logit = 0.0f32;
        for j in 0..n {
            logit += h.blk.w_ssd_a.dequant(0, j) * x[j];
        }
        let a = teen6::u::sigmoid(logit);
        a_prod *= a;
        let (s2, y) = teen6::eval::ssd_block_step(&h.blk, &u, &s);
        // state stays A-scaled
        for idx in 0..p * n {
            assert!(
                (s2[idx] - a_prod * s0[idx]).abs() < 1e-5,
                "zero W_b: S_t must equal A_t·S_0 (idx {idx}: {} vs {})",
                s2[idx],
                a_prod * s0[idx]
            );
        }
        // y = A_t·(S_0^T·C_t) + D⊙X_t
        let mut c = vec![0.0f32; p];
        for i in 0..p {
            for j in 0..n {
                c[i] += h.blk.w_ssd_c.dequant(i, j) * x[j];
            }
        }
        let mut xv = vec![0.0f32; n];
        for j in 0..n {
            xv[j] = teen6::u::f16_to_f32(h.blk.b[j]);
            for i in 0..n {
                xv[j] += h.blk.w_ssd_x.dequant(j, i) * x[i];
            }
        }
        for j in 0..n {
            let mut want = 0.0f32;
            for i in 0..p {
                want += c[i] * s0[i * n + j];
            }
            want *= a_prod;
            want += teen6::u::f16_to_f32(h.blk.d_skip[j]) * xv[j];
            assert!(
                (y[j] - want).abs() < 1e-5,
                "zero W_b: y[{j}] = {} vs A_t·(S_0^T C_t) + D·X_t = {}",
                y[j],
                want
            );
        }
        s = s2;
    }
}

#[test]
fn ssd_a_near_one_makes_state_additive() {
    // a_t forced to ~1 (a w_a row with large positive codes) =>
    // S_C = S_0 + Σ B ⊗ X.
    let (n, p) = (8usize, 3usize);
    let mut r = prng(4242);
    let wb: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wc: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wx: Vec<f32> = (0..n * n).map(|_| r()).collect();
    // large positive codes => sigmoid ≈ 1 (the u vectors are all-positive so
    // the RMSNormed x is too, keeping the logit large and positive)
    let wa = vec![40.0f32; n];
    let h = hand_block(n, p, &wb, &wc, &wx, &wa);
    let mut s0 = vec![0.0f32; p * n];
    for (i, v) in s0.iter_mut().enumerate() {
        *v = (i as f32 * 0.11).cos() * 0.3;
    }
    let us: Vec<Vec<f32>> = (0..5usize)
        .map(|k| (0..n).map(|i| 1.0 + (k * 3 + i) as f32 * 0.125).collect())
        .collect();
    // sanity: every step's decay really is ~1
    for u in &us {
        let x = teen6::eval::rmsnorm(u, &h.blk.norm_g, teen6::eval::DEEP_RMS_EPS);
        let mut logit = 0.0f32;
        for j in 0..n {
            logit += h.blk.w_ssd_a.dequant(0, j) * x[j];
        }
        let a = teen6::u::sigmoid(logit);
        assert!(
            (a - 1.0).abs() < 1e-6,
            "the hand-built logit must force a ≈ 1 (got {a})"
        );
    }
    let (_, s_end) = seq_form(&h, &s0, &us);
    // Σ B ⊗ X accumulated independently
    let mut sum = s0.clone();
    for u in &us {
        let x = teen6::eval::rmsnorm(u, &h.blk.norm_g, teen6::eval::DEEP_RMS_EPS);
        let mut b = vec![0.0f32; p];
        for i in 0..p {
            for j in 0..n {
                b[i] += h.blk.w_ssd_b.dequant(i, j) * x[j];
            }
        }
        let mut xv = vec![0.0f32; n];
        for j in 0..n {
            xv[j] = teen6::u::f16_to_f32(h.blk.b[j]);
            for i in 0..n {
                xv[j] += h.blk.w_ssd_x.dequant(j, i) * x[i];
            }
        }
        for i in 0..p {
            for j in 0..n {
                sum[i * n + j] += b[i] * xv[j];
            }
        }
    }
    assert!(
        max_abs_diff_flat(&s_end, &sum) < 1e-4,
        "a≈1: S_C must equal S_0 + Σ B⊗X (max diff {})",
        max_abs_diff_flat(&s_end, &sum)
    );
}

#[test]
fn ssd_zero_wc_gives_pure_skip_output() {
    // zero W_c => y = D⊙X (the state still evolves).
    let (n, p) = (8usize, 3usize);
    let mut r = prng(99);
    let wb: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wc = vec![0.0f32; p * n];
    let wx: Vec<f32> = (0..n * n).map(|_| r()).collect();
    let wa: Vec<f32> = (0..n).map(|_| r()).collect();
    let h = hand_block(n, p, &wb, &wc, &wx, &wa);
    let mut s = vec![0.0f32; p * n];
    for k in 0..4usize {
        let u: Vec<f32> = (0..n).map(|i| ((k * 11 + i) as f32 * 0.2).sin()).collect();
        let x = teen6::eval::rmsnorm(&u, &h.blk.norm_g, teen6::eval::DEEP_RMS_EPS);
        let mut xv = vec![0.0f32; n];
        for j in 0..n {
            xv[j] = teen6::u::f16_to_f32(h.blk.b[j]);
            for i in 0..n {
                xv[j] += h.blk.w_ssd_x.dequant(j, i) * x[i];
            }
        }
        let (s2, y) = teen6::eval::ssd_block_step(&h.blk, &u, &s);
        for j in 0..n {
            let want = teen6::u::f16_to_f32(h.blk.d_skip[j]) * xv[j];
            assert!(
                (y[j] - want).abs() < 1e-6,
                "zero W_c: y[{j}] = {} vs D·X = {}",
                y[j],
                want
            );
        }
        // the state still moves (B ⊗ X is added)
        assert!(s2.iter().any(|v| v.abs() > 1e-6));
        s = s2;
    }
}

#[test]
fn ssd_chunk_form_equals_sequential_form() {
    // The chunk matrix form (A/M/G per the spec) equals the sequential form
    // within fp32 tolerance — mathematically identical computations.
    let (n, p, c) = (8usize, 3usize, 5usize);
    let mut r = prng(2024);
    let wb: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wc: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wx: Vec<f32> = (0..n * n).map(|_| r()).collect();
    let wa: Vec<f32> = (0..n).map(|_| 2.0 * r()).collect();
    let h = hand_block(n, p, &wb, &wc, &wx, &wa);
    let mut s0 = vec![0.0f32; p * n];
    for (i, v) in s0.iter_mut().enumerate() {
        *v = (i as f32 * 0.07).sin() * 0.4;
    }
    let us: Vec<Vec<f32>> = (0..c)
        .map(|k| (0..n).map(|i| ((k * 13 + i) as f32 * 0.33).sin()).collect())
        .collect();
    let (ys_seq, s_seq) = seq_form(&h, &s0, &us);
    let (ys_chunk, s_chunk) = chunk_form(&h, &s0, &us);
    let dy = max_abs_diff(&ys_seq, &ys_chunk);
    assert!(
        dy < 1e-4,
        "chunk form must equal the sequential form (max |Δy| = {dy})"
    );
    // (c) state commit equivalence between the two forms
    let ds = max_abs_diff_flat(&s_seq, &s_chunk);
    assert!(
        ds < 1e-4,
        "state commit must agree between the forms (max |ΔS| = {ds})"
    );
}

#[test]
fn ssd_m_matrix_running_products_survive_underflow_to_zero() {
    // Some a_r underflow to EXACTLY 0.0 (a stable sigmoid of a very negative
    // logit). The division-based M construction would produce NaN there
    // (A_t/A_s = 0/0); the running-product construction must stay finite and
    // exact.
    let (n, p, c) = (8usize, 3usize, 5usize);
    let mut r = prng(31337);
    let wb: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wc: Vec<f32> = (0..p * n).map(|_| r()).collect();
    let wx: Vec<f32> = (0..n * n).map(|_| r()).collect();
    // a strongly negative w_a row => sigmoid underflows to exactly 0.0 (the
    // u vectors are all-positive so the RMSNormed x is too)
    let wa = vec![-100.0f32; n];
    let h = hand_block(n, p, &wb, &wc, &wx, &wa);
    let mut s0 = vec![0.0f32; p * n];
    for (i, v) in s0.iter_mut().enumerate() {
        *v = (i as f32 * 0.05).cos() * 0.2;
    }
    let us: Vec<Vec<f32>> = (0..c)
        .map(|k| (0..n).map(|i| 1.0 + (k * 9 + i) as f32 * 0.1).collect())
        .collect();
    // the per-step decay really is exactly 0.0
    for u in &us {
        let x = teen6::eval::rmsnorm(u, &h.blk.norm_g, teen6::eval::DEEP_RMS_EPS);
        let mut logit = 0.0f32;
        for j in 0..n {
            logit += h.blk.w_ssd_a.dequant(0, j) * x[j];
        }
        let a = teen6::u::sigmoid(logit);
        assert_eq!(a, 0.0, "the hand-built logit must underflow sigmoid to 0.0");
    }
    // the division-based construction would NaN: A_t/A_s = 0/0 for t > s
    let a_prod = vec![0.0f32; c];
    for t in 1..c {
        for s in 0..t {
            let ratio = a_prod[t] / a_prod[s];
            assert!(ratio.is_nan(), "the division construction must NaN here");
        }
    }
    // the running-product M stays finite and exact
    let (ys_chunk, s_chunk) = chunk_form(&h, &s0, &us);
    for y in &ys_chunk {
        assert!(
            y.iter().all(|v| v.is_finite()),
            "chunk outputs must stay finite when a_r underflows to 0.0"
        );
    }
    assert!(
        s_chunk.iter().all(|v| v.is_finite()),
        "the committed state must stay finite when a_r underflows to 0.0"
    );
    // and it still equals the sequential form within fp32 rounding (the two
    // accumulate in different orders; with a_r = 0 the state terms vanish
    // exactly, so only the y sums differ, and only by rounding)
    let (ys_seq, s_seq) = seq_form(&h, &s0, &us);
    let dy = max_abs_diff(&ys_seq, &ys_chunk);
    assert!(
        dy < 1e-4,
        "with a_r = 0 the two forms must agree to fp32 rounding (max |Δy| = {dy})"
    );
    assert!(
        max_abs_diff_flat(&s_seq, &s_chunk) < 1e-5,
        "the committed state must agree to fp32 rounding"
    );
    // the state commit is exactly S_0 scaled by A_C = 0 plus the last-step
    // outer product only (M[C,s] = 0 for s < C-1)
    let x_last = teen6::eval::rmsnorm(
        &us[c - 1],
        &h.blk.norm_g,
        teen6::eval::DEEP_RMS_EPS,
    );
    let mut b_last = vec![0.0f32; p];
    for i in 0..p {
        for j in 0..n {
            b_last[i] += h.blk.w_ssd_b.dequant(i, j) * x_last[j];
        }
    }
    let mut xv_last = vec![0.0f32; n];
    for j in 0..n {
        xv_last[j] = teen6::u::f16_to_f32(h.blk.b[j]);
        for i in 0..n {
            xv_last[j] += h.blk.w_ssd_x.dequant(j, i) * x_last[i];
        }
    }
    for i in 0..p {
        for j in 0..n {
            let want = b_last[i] * xv_last[j];
            assert!(
                (s_chunk[i * n + j] - want).abs() < 1e-6,
                "with a_r = 0 the commit keeps only the last outer product"
            );
        }
    }
}

#[test]
fn ssd_deep_forward_finite_and_state_moves() {
    // The full ssd stack (embed → L ssd blocks → out norm → head) stays finite
    // and the per-layer p×n states move off zero.
    let d = mkparams_ssd(16, 2, Rung::R0, 4);
    assert!(d.ssd);
    assert_eq!(d.dstate, 4);
    let corpus = corpus256();
    let mut states = zeros(&d);
    assert_eq!(states.len(), d.layers);
    assert_eq!(states[0].len(), 4 * 16);
    for &b in &corpus {
        let (s2, logits) = teen6::eval::deep_forward(&d, &states, b);
        assert_eq!(logits.len(), 256);
        assert!(logits.iter().all(|v| v.is_finite()));
        for s in &s2 {
            assert_eq!(s.len(), d.dstate * d.nh);
            assert!(s.iter().all(|v| v.is_finite()));
        }
        states = s2;
    }
    let moved = states
        .iter()
        .filter(|s| s.iter().any(|v| v.abs() > 1e-12))
        .count();
    assert_eq!(moved, d.layers, "every layer's state must differ from zero");
    let ce = teen6::eval::ce_from_logits(
        &teen6::eval::deep_forward(&d, &zeros(&d), b'a').1,
        b'b',
    );
    assert!(ce.is_finite() && ce >= 0.0, "CE {ce}");
}

#[test]
fn ssd_forward_is_deterministic_and_gen_warm_consistent() {
    let d = mkparams_ssd(16, 2, Rung::R1, 4);
    let corpus = corpus256();
    let a = walk(&d, &corpus);
    let b = walk(&d, &corpus);
    assert_eq!(a.0, b.0, "ssd states must be bitwise reproducible");
    assert_eq!(a.1, b.1, "ssd logits must be bitwise reproducible");
    // generation: greedy is deterministic and the zero-warm path equals cold
    let g1 = teen6::gen::deep_generate(&d, b"a", 8, false, None, 1);
    let g2 = teen6::gen::deep_generate(&d, b"a", 8, false, None, 1);
    assert_eq!(g1, g2);
    assert_eq!(g1.len(), 8);
    let warm_zero = teen6::eval::deep_zero_states(&d);
    let g3 = teen6::gen::deep_generate_warm(&d, warm_zero, b"a", 8, false, None, 1);
    assert_eq!(g3, g1, "zero warm states equal the cold-start generation");
    // temperature sampling is seed-deterministic
    let t1 = teen6::gen::deep_generate(&d, b"a", 8, false, Some(0.7), 5);
    let t2 = teen6::gen::deep_generate(&d, b"a", 8, false, Some(0.7), 5);
    assert_eq!(t1, t2);
}

#[test]
fn ssd_heldout_protocol_ticks_are_finite() {
    let d = mkparams_ssd(16, 2, Rung::R0, 4);
    let corpus = corpus256();
    let h1 = teen6::vbytes::h1_unigram(&corpus);
    let ticks = teen6::eval::deep_heldout_protocol(&d, &corpus, 12, h1);
    assert_eq!(ticks.len(), 1);
    for t in &ticks {
        assert!(f32::is_nan(t.ce), "a slice ≤ the burn-in must yield NaN");
    }
    let long: Vec<u8> = (0..16384)
        .map(|i| corpus[i % corpus.len()])
        .collect();
    let ticks = teen6::eval::deep_heldout_protocol(&d, &long, 12, h1);
    assert_eq!(ticks.len(), 4);
    assert!(f32::is_nan(ticks[0].ce));
    for t in &ticks[1..] {
        assert!(t.ce.is_finite(), "tick CE = {}", t.ce);
        assert!(t.delta1.is_finite());
    }
}

#[test]
fn ssd_next_state_agrees_with_deep_forward() {
    let d = mkparams_ssd(16, 2, Rung::R0, 4);
    let states = zeros(&d);
    let (next, _) = teen6::eval::deep_forward(&d, &states, 0x42);
    let only = teen6::eval::deep_next_state(&d, &states, 0x42);
    assert_eq!(next, only, "deep_next_state == deep_forward(...).0");
    assert_eq!(only[0].len(), d.dstate * d.nh);
}

#[test]
fn ssd_params_have_empty_mingru_tensors() {
    let d = mkparams_ssd(16, 2, Rung::R0, 4);
    for b in &d.blocks {
        for t in [&b.w_in_c, &b.w_in_g, &b.w_rec_c, &b.w_rec_g] {
            assert_eq!(t.rows * t.cols, 0, "ssd blocks carry no minGRU matrices");
        }
        assert_eq!(b.d_skip.len(), d.nh);
    }
    // and the param count reflects the ssd composition: per layer the
    // recurrent spine carries 4n²+2n and the ssd spine n²+2pn+4n, so the
    // difference is L·(3n² − 2pn − 2n).
    let e = mkparams(16, 2, Rung::R0, false);
    assert_eq!(
        e.param_count() - d.param_count(),
        (2 * (3 * 16 * 16 - 2 * 4 * 16 - 2 * 16)) as u64,
        "recurrent minus ssd = L·(3n² − 2pn − 2n)"
    );
}
