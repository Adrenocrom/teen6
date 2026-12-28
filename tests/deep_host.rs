//! Host-only deep-stack invariants: forward numerics, rmsnorm, eval protocol
//! determinism. No GPU adapter is requested.
#![forbid(unsafe_code)]

use teen6::matter::Rung;
use teen6::model::{DeepParams, Exec, Params};
use teen6::state_matter::StateMatter;
use teen6::u::SplitMix64;

fn mkparams(nh: usize, layers: usize, rung: Rung, scan: bool) -> DeepParams {
    let mut rng = SplitMix64::new(0xBEEF);
    let p = Params::new_deep_ex(nh, 64, layers, rung, false, scan, &mut rng);
    p.deep
}

fn zeros(d: &DeepParams) -> Vec<Vec<f32>> {
    vec![vec![0.0f32; d.nh]; d.layers]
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
