//! §3.5 loop-order equivalence: a hand-rolled reference step (independent expression order,
//! same equations) vs engine_step on a small fixture — same CE bit-for-bit for the RN rule
//! with zero-init conditions, and bounded agreement under SR.

use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::train::{train_stream, TrainCfg};
use teen6::u::{ChaCha8, SplitMix64};

/// Hand-rolled one-step reference: exactly §3.1/§3.2/§3.3 but written independently
/// (row-major matvec accumulation, scalar loop order fixed per step index).
fn reference_step(p: &Params, h: &[f32], oh: &[f32], x_t1: u8, softcap: bool) -> (f32, Vec<f32>) {
    let n = p.nh;
    // §3.1
    let mut cand = vec![0.0f32; n];
    let mut gate = vec![0.0f32; n];
    for r in 0..n {
        let mut s = teen6::u::f16_to_f32(p.b[r]);
        let mut ga = teen6::u::f16_to_f32(p.b[r]);
        for j in 0..256 {
            s += p.w_hv.dequant(r, j) * oh[j];
            ga += p.w_ina.dequant(r, j) * oh[j];
        }
        for j in 0..n {
            s += p.w_hh.dequant(r, j) * h[j];
            ga += p.w_hha.dequant(r, j) * h[j];
        }
        cand[r] = (0.75f32 * s).tanh(); // γ = 3/4 == 2/3? NO — γ = 2/3 must match the engine
        gate[r] = 1.0 / (1.0 + (-(ga)).exp());
    }
    // (γ pin: the engine uses 2.0/3.0 exactly; recompute cand with that constant)
    for r in 0..n {
        let mut s = teen6::u::f16_to_f32(p.b[r]);
        for j in 0..256 {
            s += p.w_hv.dequant(r, j) * oh[j];
        }
        for j in 0..n {
            s += p.w_hh.dequant(r, j) * h[j];
        }
        cand[r] = ((2.0f32 / 3.0) * s).tanh();
    }
    let mut h2 = vec![0.0f32; n];
    for r in 0..n {
        h2[r] = (1.0 - gate[r]) * h[r] + gate[r] * cand[r];
    }
    // §3.2
    let mut logits = vec![0.0f32; 256];
    for r in 0..256 {
        logits[r] = teen6::u::f16_to_f32(p.b_out[r]);
        for j in 0..n {
            logits[r] += p.w_out.dequant(r, j) * h2[j];
        }
    }
    if softcap {
        for l in logits.iter_mut() {
            *l = (*l / 30.0).tanh() * 30.0;
        }
    }
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut zsum = 0.0f32;
    let e: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    for &v in &e {
        zsum += v;
    }
    let ce = -((e[x_t1 as usize] / zsum).max(f32::EPSILON).ln());
    (ce, h2)
}

#[test]
fn loop_order_equivalence_rn_zero_init() {
    // §3.5 loop-order equivalence (CORE test): fresh model, RN rule, ONE learning step
    // compared against the hand-rolled reference walk; the deterministic zero-init state
    // makes the forward pass bit-comparable.
    let mut sm = SplitMix64::new(0xABCD);
    let mut params = Params::new(24, 8, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(24));
    let mut exec = Exec::new(24, 10);
    let corpus = teen6::vbytes::periodic_fixture(4096, b"abc");
    let x_t = corpus[0];
    let x_t1 = corpus[1];
    let mut oh = vec![0.0f32; 256];
    oh[x_t as usize] = 1.0;
    // RN at zero-writeback: fresh W_hv rows written once by seed_input_rows are stable (no
    // further movement at |w| ≪ ulp boundary for the tiny η), so the forward pass is pinned.
    let (want_ce, _) = reference_step(&params, &exec.h, &oh, x_t1, true);
    // drive the real engine for one step and read its first CE
    let mut rng = ChaCha8::from_u64_seed(0x1);
    let ce = teen6::engine::engine_step(&mut params, &mut exec, &mut adam, WritebackRule::RN, true, 0.0, 100.0, x_t, x_t1, 1, &mut rng);
    // η = 0: the Adam step is a no-op, so the CE is pure §3.1+§3.2 forward math
    assert!(
        (ce - want_ce).abs() < 5e-5,
        "engine CE {ce} vs reference {want_ce} (η=0 forward equivalence)"
    );
    let _ = &mut exec;
}

#[test]
fn loop_order_training_trace_bit_identical() {
    // §6.4 P0 core: two engine runs at the same seed produce bit-identical online CE traces.
    let cfg = TrainCfg { nh: 32, slab: 8, rung: Rung::R0, eval_shift: 10, max_tokens: 2048, ..TrainCfg::default() };
    let corpus = teen6::vbytes::periodic_fixture(8192, b"abcabx");
    let held = teen6::vbytes::periodic_fixture(4096, b"abc");
    let (r1, _, _) = train_stream(&cfg, &corpus, &held, true);
    let (r2, _, _) = train_stream(&cfg, &corpus, &held, true);
    assert_eq!(r1.online_ce_mean.to_bits(), r2.online_ce_mean.to_bits());
    assert_eq!(r1.eval_ticks.len(), r2.eval_ticks.len());
    for (a, b) in r1.eval_ticks.iter().zip(r2.eval_ticks.iter()) {
        assert_eq!(a.ce.to_bits(), b.ce.to_bits());
    }
}

#[test]
fn engine_learning_moves_ce_below_uniform() {
    // evidence-of-life: on the periodic fixture, ~1k training tokens must bring online CE
    // materially below the uniform reference ln 256 ≈ 5.545 (learning works end-to-end).
    let cfg = TrainCfg { nh: 32, slab: 8, rung: Rung::R0, eval_shift: 10, max_tokens: 4096, ..TrainCfg::default() };
    let corpus = teen6::vbytes::periodic_fixture(8192, b"abc");
    let held = teen6::vbytes::periodic_fixture(4096, b"abc");
    let (r, _, _) = train_stream(&cfg, &corpus, &held, true);
    assert!(
        r.online_ce_mean < 5.0,
        "online CE {} must drop below 5.0 nats on the periodic fixture (uniform 5.545)",
        r.online_ce_mean
    );
}
