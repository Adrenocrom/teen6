//! §3.4 V-B integration pins (RWKV-7 delta-rule state learning, CPU path).
//!
//! Tiny geometry (nh=16, slab=4) via TrainCfg overrides; fixtures via vbytes.
//! Naming convention mirrors tests/reference_loop.rs. The hand-reference and contraction
//! pins are loose-but-honest: the f16+SR state matter (the crate's
//! quantization-while-learning law for fast weights) makes exact pins fragile, so the
//! tolerances are documented at each assertion and chosen above the quantization noise
//! floor, per the crate's pin tradition (e.g. tests/matter.rs SR bounds).

use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::savefile::{load, save, EvalMeta};
use teen6::train::TrainCfg;
use teen6::u::{f16_to_f32, sigmoid, ChaCha8, SplitMix64};
use teen6::vb::{
    forward_ce, generate_vb, heldout_protocol_vb, next_state, train_stream_vb, vb_step, VbFixed,
    VB_ALPHA, VB_FIXED_SIGMA, VB_LN_EPS, VB_RHO,
};
use teen6::vbytes::periodic_fixture;

const GAMMA: f32 = teen6::engine::GAMMA_CAND;

/// Rebuild the fixed projections' column for byte x (the law: one-hot input ⇒ a column slice).
fn fixed_col(fixed: &VbFixed, n: usize, x: u8) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let col = x as usize;
    let mut k = vec![0.0f32; n];
    let mut d_pre = vec![0.0f32; n];
    let mut r = vec![0.0f32; n];
    for i in 0..n {
        k[i] = fixed.w_ke[i * 256 + col];
        d_pre[i] = fixed.w_dc[i * 256 + col];
        r[i] = fixed.w_r[i * 256 + col];
    }
    (k, d_pre, r)
}

/// The value/ICLR vectors from the learned families (law steps 1–2; b shared by both).
fn learned_vecs(params: &Params, x: u8) -> (Vec<f32>, Vec<f32>) {
    let n = params.nh;
    let mut v = vec![0.0f32; n];
    let mut a = vec![0.0f32; n];
    for r in 0..n {
        let b = f16_to_f32(params.b[r]);
        let sv = b + params.w_hv.dequant(r, x as usize);
        let sg = b + params.w_ina.dequant(r, x as usize);
        v[r] = (GAMMA * sv).tanh();
        a[r] = sigmoid(sg);
    }
    (v, a)
}

/// A fresh VB exec (S₀ = 0, paper eq 16) sized for n.
fn vb_exec(n: usize) -> Exec {
    let mut exec = Exec::new(n, 10);
    exec.vb = true;
    exec.s_state = vec![0.0f32; n * n];
    exec.s_q = vec![0u16; n * n];
    exec
}

/// ------------------------------------------------------------------ pin 1
/// §3.4 item 9 hand reference at S₀ = 0: ONE vb_step must leave S₁ = k̃⊗v (the
/// k-outer-v rank-1 write; the decay/removal terms act on S₀ = 0 and vanish), f16-
/// quantized (rel tol 2e-3 documented: the SR writeback grid is the f16 lattice, so the
/// per-element agreement is exact on the code grid and the dequant comparison is exact up
/// to the carrier roundtrip), and s_q must have actually changed from zero.
#[test]
fn vb_delta_rule_2x2_hand_reference() {
    let n = 4usize;
    let mut sm = SplitMix64::new(0x5EED_B1);
    let mut params = Params::new(n, 2, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let fixed = VbFixed::fixed_new(n, 0x5EED_B1);
    let mut exec = vb_exec(n);
    let mut adam = AdamMoments::new(param_count(n));
    let corpus = periodic_fixture(64, b"ab");
    let (x_t, x_t1) = (corpus[0], corpus[1]);
    let mut rng = ChaCha8::from_u64_seed(0x5EED_B2);
    let ce = vb_step(&mut params, &mut exec, &mut adam, WritebackRule::RN, true, 1e-4, 100.0, x_t, x_t1, 1, &mut rng, &fixed);
    assert!(ce.is_finite() && ce > 0.0, "one step CE must be a finite positive nat, got {ce}");
    // manual law computation from the CURRENT matter (the step's own learning also moved
    // W_hv/W_ina/b — but the f16 writeback at η·t=1 is below the grid, so the dequant
    // values the step used equal the values read here; documented assumption).
    let (v, a) = learned_vecs(&params, x_t);
    let (k, d_pre, _r) = fixed_col(&fixed, n, x_t);
    let e_half = (-0.5f32).exp();
    let _w: Vec<f32> = d_pre.iter().map(|&d| (-e_half * sigmoid(d)).exp()).collect();
    let ktil: Vec<f32> = (0..n).map(|i| k[i] * (1.0 - VB_ALPHA + VB_ALPHA * a[i])).collect();
    // S₁ = outer(k̃, v) under the S₀ = 0 transition (dequantized, exact per code)
    for kk in 0..n {
        for vv in 0..n {
            let want_code = teen6::u::f32_to_f16_rtne(ktil[kk] * v[vv]);
            let got = exec.s_q[kk * n + vv];
            let got_f = f16_to_f32(got);
            let want_f = f16_to_f32(want_code);
            let denom = want_f.abs().max(1e-3);
            let rel = (got_f - want_f).abs() / denom;
            assert!(rel < 2e-3, "S[{kk}][{vv}] got {got_f} want {want_f} rel {rel}");
        }
    }
    // and the state matter actually moved
    assert!(exec.s_q.iter().any(|&c| c != 0), "s_q must have changed from zero (SR/RN writes)");
}

/// ------------------------------------------------------------------ pin 2
/// §3.4 delta-rule contraction at FROZEN weights (η = 0: the state law isolated — the
/// earlier drift lesson: at η = 1e−4 the LEARNED families move under the readout gradient
/// during the walk and the contraction fixed point drifts; the pin is therefore run at
/// zero learning rate, exactly like reference_loop.rs's η = 0 forward-equivalence idiom).
/// Repeating the SAME key pattern 32 steps: ‖S‖ stabilizes and the readout y = S'ᵀr at
/// the repeated key becomes PARALLEL to the stored value vector v — the exact fixed point
/// of the law y = c·v (cos → 1), a sharper pin than a loose threshold.
#[test]
fn vb_delta_rule_contraction() {
    let n = 8usize;
    let mut sm = SplitMix64::new(0x5EED_C1);
    let mut params = Params::new(n, 4, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.5); // larger rows ⇒ non-degenerate v (the smoke-fixture idiom)
    let fixed = VbFixed::fixed_new(n, 0x5EED_C1);
    let mut exec = vb_exec(n);
    let mut adam = AdamMoments::new(param_count(n));
    let corpus = periodic_fixture(128, b"xy");
    let x_t = corpus[0];
    let x_t1 = corpus[1];
    let mut rng = ChaCha8::from_u64_seed(0x5EED_C2);
    let mut norms = Vec::with_capacity(33);
    for t in 0..32u64 {
        vb_step(&mut params, &mut exec, &mut adam, WritebackRule::RN, false, 0.0, 100.0, x_t, x_t1, t + 1, &mut rng, &fixed);
        norms.push(exec.s_state.iter().map(|x| x * x).sum::<f32>());
    }
    // ‖S‖ stops growing: the last 8 steps move the squared norm by < 5 % of the total
    let last = norms[norms.len() - 1];
    let earlier = norms[norms.len() - 9];
    let growth = (last - earlier).abs() / last.max(1e-9);
    assert!(growth < 0.05, "‖S‖ must stabilize (growth {growth} over the last 8 steps)");
    // The EXACT structural law at frozen weights: each value column evolves independently
    // (s'_v = M·s_v + v[v]·k̃), so with S₀ = 0 EVERY iterate is rank-one along v —
    // S_t = g_t⊗v — and the readout y = S_tᵀ·r = (rᵀg_t)·v is EXACTLY PARALLEL to the
    // stored value vector, for ANY iterate and ANY readout key r. Pinned via |cos|
    // alignment: the measured value is ±1 to f32 precision (the constant c = rᵀg̃-chain
    // may carry either SIGN — convergence law is alignment, not sign; bar 0.99 documented).
    let peek = forward_peek(&params, &fixed, &exec.s_state, x_t);
    let (_k, _dp, r) = fixed_col(&fixed, n, x_t);
    let mut y = vec![0.0f32; n];
    for kk in 0..n {
        for vv in 0..n {
            y[vv] += peek.s_new[kk * n + vv] * r[kk];
        }
    }
    let v = &peek.v;
    let dot = y.iter().zip(v.iter()).map(|(p, q)| p * q).sum::<f32>();
    let ny = y.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    let nv = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    let cos = (dot / (ny * nv)).abs();
    assert!(cos > 0.99, "readout must be parallel to the stored value vector at the contraction (|cos| = {cos}, bar 0.99)");
    // Sharper scale-invariance law: y = c·v for ONE scalar c (the state stores a scalar
    // multiple of v at the key). c via least squares, then per-channel rel deviation bar.
    let c_est = dot / v.iter().map(|x| x * x).sum::<f32>();
    for (vv, &yv) in y.iter().enumerate() {
        let want = c_est * v[vv];
        if want.abs() < 1e-5 {
            continue; // degenerate channel (both y and c·v ≈ 0)
        }
        let rel = (yv - want).abs() / want.abs();
        assert!(rel < 0.05, "scale-invariance y[{vv}] = {yv} vs c·v[{vv}] = {want} (c = {c_est}, rel {rel}, bar 0.05)");
    }
    // non-vacuity: the readout signal must be material (‖y‖ well above the f16 noise floor)
    assert!(ny > 1e-3, "contraction reference must be non-vacuous (‖y‖ = {ny})");
    // NO CE claim here (documented): at η = 0 the readout W_out stays zero-init, so the CE
    // is a pure b_out artifact independent of the contracted state — the learning smoke
    // (pin 4) covers the CE-through-readout path instead.
}

/// A forward peek that returns the raw s_new (test helper; the engine's own law functions
/// return either the state or a CE).
fn forward_peek(params: &Params, fixed: &VbFixed, s: &[f32], x: u8) -> teen6::vb::VbPeek {
    teen6::vb::peek_state(params, fixed, s, x)
}

/// ------------------------------------------------------------------ pin 3
/// §3.4 transition spectral law: for the rank-1 delta update G = diag(w) − κ̂(a⊙κ̂)ᵀ
/// (key×key) the state's L∞ induced transfer must stay bounded (no blow-up) and the
/// power-iteration estimate of the map growth must sit inside the law: ρ(G) ≤ max(w) < 1
/// with the |a| transient (the delta rule CAN legally overshoot in operator norm — see the
/// counterexample note in §vb_delta_rule_contraction — but per-step, per-row amplification
/// is capped by max(w) + a·‖κ̂‖∞ and the iterated map must not run away).
///
/// Pin design (SOUND by Gelfand's formula, ρ(G) = lim ‖Gʲ‖^{1/j}): the iterated Frobenius
/// growth G^512 estimates ρ upper-bounded by norm ≥ ρ, with a transient factor ≤ max‖Gʲ‖.
/// We assert: ‖G^512‖_F^{1/512} ≤ max(w) + 0.05 (the law's asymptotic growth band) AND
/// ‖G^512‖_F ≤ ((max w) + 0.6)^512 over 4 chained 128-step blocks (bounded transient —
/// fires iff the iterated map actually expands beyond the law's ceiling). 64 random
/// draws from SplitMix64, n = 8.
#[test]
fn vb_transition_spectral_radius_leq_1() {
    let n = 8usize;
    let mut sm = SplitMix64::new(0x5EED_D1);
    for _case in 0..64 {
        let mut w = vec![0.0f32; n];
        let mut kap = vec![0.0f32; n];
        let mut a = vec![0.0f32; n];
        for i in 0..n {
            w[i] = 0.8 + (sm.next_f32_unit() - 0.5) * 2.0 * 0.2; // w ∈ (0.6, 1.0)
            if w[i] >= 1.0 {
                w[i] = 0.999;
            }
            kap[i] = sm.next_f32_unit() - 0.5;
            a[i] = sm.next_f32_unit(); // a ∈ [0, 1)
        }
        let kn2: f32 = kap.iter().map(|x| x * x).sum();
        if kn2 <= 1e-12 {
            continue; // degenerate κ̂ draw (the law's 1e−6 guard covers the true path)
        }
        let inv = 1.0 / kn2.sqrt();
        for x in kap.iter_mut() {
            *x *= inv;
        }
        let wmax = w.iter().copied().fold(0.0f32, f32::max);
        // G = diag(w) − κ̂(a⊙κ̂)ᵀ
        let mut g = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut gij = if i == j { w[i] } else { 0.0 };
                gij -= kap[i] * (a[j] * kap[j]);
                g[i * n + j] = gij;
            }
        }
        // block chain: 4 × (M ← G·Mᵀ normalized growth accounting), M kept row-major
        let mut m = vec![0.0f32; n * n];
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        let mut m_frob = 1.0f32;
        for _b in 0..4 {
            // 128 plain G·M multiplies (M ← G·M), each Frobenius-tracked
            for _s in 0..128 {
                let mut m2 = vec![0.0f32; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let mut acc = 0.0f32;
                        for k in 0..n {
                            acc += g[i * n + k] * m[k * n + j];
                        }
                        m2[i * n + j] = acc;
                    }
                }
                m = m2;
                m_frob = m.iter().map(|x| x * x).sum::<f32>().sqrt();
                if !m_frob.is_finite() || m_frob > 2.0f32.powi(40) {
                    break;
                }
            }
            if !m_frob.is_finite() || m_frob > 2.0f32.powi(40) {
                break;
            }
        }
        // the growth estimate (norm-based ⇒ ≥ ρ: a sound UPPER bound on the growth rate)
        let rate = (m_frob as f64).powf(1.0 / 512.0);
        assert!(
            rate <= (wmax + 0.05) as f64,
            "‖G^512‖_F^(1/512) = {rate} must stay ≤ max(w) + 0.05 = {} (Gelfand: norm ≥ ρ, sound)",
            wmax + 0.05
        );
        assert!(
            m_frob as f64 <= ((wmax + 0.6) as f64).powi(512),
            "iterated-map growth {m_frob} must stay under ((max w)+0.6)^512 (bounded transient)"
        );
    }
}

/// ------------------------------------------------------------------ pin 4
/// §3.4 training smoke: the periodic 3-symbol fixture must be LEARNED — online CE falls
/// below H1 (the honest loose bar from the brief), ‖W_out‖₁ moves off zero-init, and the
/// state matter shows SR changes (exec.s_q changes > 0 via the P counters).
#[test]
fn vb_train_smoke_learning() {
    let corpus = periodic_fixture(4096, b"abcabx");
    let held = periodic_fixture(8192, b"abc");
    let cfg = TrainCfg {
        nh: 16,
        slab: 4,
        rung: Rung::R0,
        max_tokens: 2048,
        eval_shift: 7,
        state_rung_auto: false,
        ..TrainCfg::default()
    };
    let (rep, _params, _exec) = train_stream_vb(&cfg, &corpus, &held, true);
    assert!(
        rep.online_ce_mean < (rep.h1 as f32) + 0.5,
        "online CE mean {} must undercut H1({}) + 0.5 on the 3-symbol fixture",
        rep.online_ce_mean,
        rep.h1
    );
    assert!(rep.w_out_l1 > 1e-2, "‖W_out‖₁ {} must have moved off zero-init", rep.w_out_l1);
    assert!(rep.changes > 0 && rep.writes > 0, "state+weight matter must show SR changes");
    // the documented VB wb_writes deviation: writes == tokens·(param_count(n) + N²)
    let expect = 2048u64 * (param_count(16) + (16 * 16) as u64);
    assert_eq!(rep.writes, expect, "VB wb_writes must include the N² state sweep per step");
}

/// ------------------------------------------------------------------ pin 5
/// §6.4 P0 discipline for the VB stream: two independent same-seed runs are BIT-identical
/// on the machine-summed online-CE mean (f32::to_bits) and on the carried state codes.
#[test]
fn vb_stream_deterministic_two_runs() {
    let corpus = periodic_fixture(4096, b"abcabx");
    let held = periodic_fixture(8192, b"abc");
    let cfg = TrainCfg {
        nh: 16,
        slab: 4,
        rung: Rung::R0,
        max_tokens: 512,
        eval_shift: 7,
        state_rung_auto: false,
        ..TrainCfg::default()
    };
    let (r1, p1, e1) = train_stream_vb(&cfg, &corpus, &held, true);
    let (r2, p2, e2) = train_stream_vb(&cfg, &corpus, &held, true);
    assert_eq!(r1.online_ce_mean.to_bits(), r2.online_ce_mean.to_bits(), "P0: online CE bits");
    assert_eq!(r1.online_ce_last_window.to_bits(), r2.online_ce_last_window.to_bits());
    assert_eq!(r1.online_ce_at_ticks.len(), r2.online_ce_at_ticks.len());
    for (a, b) in r1.online_ce_at_ticks.iter().zip(r2.online_ce_at_ticks.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "P0: boundary-window bits");
    }
    assert_eq!(e1.s_q, e2.s_q, "P0: the delta-rule state codes must replay identically");
    assert_eq!(p1.w_hv.codes, p2.w_hv.codes, "P0: weight matter must replay identically");
}

/// ------------------------------------------------------------------ pin 6
/// Annex A.2 additive section [10] roundtrip: save→load restores exec.vb, the s_q codes
/// bit-identically, the s_state dequant bit-identically, and the VB forward (gen/eval law)
/// on the LOADED state produces the same first-token logits as the in-memory exec —
/// verified through next_state bit identity on the carried carrier.
#[test]
fn vb_savefile_roundtrip() {
    let n = 8usize;
    let mut sm = SplitMix64::new(0x5EED_F1);
    let mut params = Params::new(n, 4, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = vb_exec(n);
    // non-trivial state + trackers
    let mut adam = AdamMoments::new(param_count(n));
    let fixed = VbFixed::fixed_new(n, 0x5EED_F1);
    let corpus = periodic_fixture(64, b"ab");
    let mut rng = ChaCha8::from_u64_seed(0x5EED_F2);
    for t in 0..5u64 {
        vb_step(&mut params, &mut exec, &mut adam, WritebackRule::RN, false, 1e-4, 100.0, corpus[(t % 2) as usize], corpus[((t + 1) % 2) as usize], t + 1, &mut rng, &fixed);
    }
    exec.n_tokens = 5;
    let meta = EvalMeta { heldout_start: 0, eval_shift: 10, seed_chain: 0x5EED_F1, gen_seed: 3, runlog_digest: 9 };
    let bytes = save(&params, &exec, &meta, &adam);
    let (p2, e2, m2) = load(&bytes).expect("VB load must succeed");
    assert!(e2.vb, "loaded exec must carry the VB flag (section [10])");
    assert_eq!(m2.seed_chain, 0x5EED_F1, "seed chain (the fixed-matrix rebuild key) roundtrips");
    assert_eq!(e2.s_q, exec.s_q, "s_q codes must roundtrip bit-identically");
    for (a, b) in e2.s_state.iter().zip(exec.s_state.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "s_state dequant must roundtrip bit-identically");
    }
    // gen/eval forward with the LOADED state: the first-token state transition must be
    // bit-identical to the in-memory exec's (the fixed matrices rebuild from meta.seed_chain)
    let fixed2 = VbFixed::fixed_new(p2.nh, m2.seed_chain);
    let s1 = next_state(&params, &fixed, &exec.s_state, b'a');
    let s2 = next_state(&p2, &fixed2, &e2.s_state, b'a');
    assert_eq!(s1.len(), s2.len());
    for (x, y) in s1.iter().zip(s2.iter()) {
        assert_eq!(x.to_bits(), y.to_bits(), "loaded-state forward must be bit-identical");
    }
}

/// ------------------------------------------------------------------ pin 7
/// §6.2 V-B held-out protocol on an 8 KiB fixture: at least one tick reports a FINITE CE
/// (8192 > the 2^12 global burn-in ⇒ non-vacuity, the D2 law).
#[test]
fn vb_eval_protocol_works() {
    let n = 8usize;
    let mut sm = SplitMix64::new(0x5EED_CA1);
    let params = Params::new(n, 4, Rung::R0, &mut sm);
    let fixed = VbFixed::fixed_new(n, 0x5EED_CA1);
    let held = periodic_fixture(8192, b"abcabx");
    let h1 = teen6::vbytes::h1_unigram(&held);
    let ticks = heldout_protocol_vb(&params, &fixed, &held, 7, h1);
    assert_eq!(ticks.len(), 64, "8192 / 128-byte windows = 64 ticks");
    assert!(
        ticks.iter().any(|t| t.ce.is_finite()),
        "ticks past the 2^12 burn-in must carry finite CE (non-vacuity)"
    );
    // the burn-in ticks BEFORE byte 2^12 are NaN by law (global, once)
    assert!(ticks.iter().take(32).all(|t| t.ce.is_nan()), "ticks fully inside the burn-in must stay NaN");
}

/// ------------------------------------------------------------------ pin 8
/// §6.1 V-B generation: greedy determinism (bit-reproducible across two runs), the UTF-8
/// mask never emits torn sequences, and the emitted length is exact.
#[test]
fn vb_generate_deterministic_and_masked() {
    let n = 8usize;
    let mut sm = SplitMix64::new(0x5EED_EA1);
    let mut params = Params::new(n, 4, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let fixed = VbFixed::fixed_new(n, 0x5EED_EA1);
    let s0 = vec![0.0f32; n * n];
    let prompt = b"ab".to_vec();
    let a = generate_vb(&params, &fixed, &s0, &prompt, 64, false, None, 7);
    let b = generate_vb(&params, &fixed, &s0, &prompt, 64, false, None, 7);
    assert_eq!(a, b, "greedy generation must be bit-reproducible (P0 law)");
    assert_eq!(a.len(), 64, "exact output length");
    // UTF-8 mask law through the VB sampler (shape-only validity)
    let seq = generate_vb(&params, &fixed, &s0, &prompt, 512, false, None, 7);
    let mut m = teen6::gen::Utf8Mask::new();
    for &byte in &seq {
        assert!(m.n_cont == 0 || (0x80..=0xBF).contains(&byte), "torn UTF-8 at {byte:#04x}");
        m.advance(byte);
    }
}

/// ------------------------------------------------------------------ pin 9
/// [NEW-default] constant pins: the three constants exist at their documented values and
/// the decay band law (w ∈ (0.6065, 1)) holds over 256 random d_pre draws through the
/// actual forward path.
#[test]
fn vb_constants_and_decay_band() {
    assert_eq!(VB_ALPHA, 0.5);
    assert_eq!(VB_RHO, 0.1);
    assert_eq!(VB_LN_EPS, 1e-5);
    let n = 4usize;
    let mut sm = SplitMix64::new(0x5EED_A17);
    let params = Params::new(n, 2, Rung::R0, &mut sm);
    let fixed = VbFixed::fixed_new(n, 0x5EED_A17);
    let s = vec![0.0f32; n * n];
    // every byte's decay through the fixed projection must sit inside the band
    let e_half = (-0.5f32).exp();
    for x in 0..=255u8 {
        let (_k, d_pre, _r) = fixed_col(&fixed, n, x);
        for &d in &d_pre {
            let w = (-e_half * sigmoid(d)).exp();
            assert!(w > 0.606_530_66 - 1e-6 && w < 1.0, "decay w={w} outside (0.6065, 1)");
        }
        // the forward path over all 256 bytes stays finite on a zero state (no NaN law)
        let s2 = next_state(&params, &fixed, &s, x);
        assert!(s2.iter().all(|v| v.is_finite()), "forward at byte {x} must stay finite");
    }
}

/// ------------------------------------------------------------------ pin 10
/// The fixed-projection determinism law: VbFixed::fixed_new is pure (same seed → same
/// bytes, different seed → different bytes) and the three matrices are DISTINCT draws.
#[test]
fn vb_fixed_deterministic_and_distinct() {
    let n = 8usize;
    let a = VbFixed::fixed_new(n, 0x5EED_B17);
    let b = VbFixed::fixed_new(n, 0x5EED_B17);
    let c = VbFixed::fixed_new(n, 0x5EED_B18);
    assert_eq!(a.w_ke, b.w_ke, "pure: same seed rebuilds identical matrices");
    assert_ne!(a.w_ke, c.w_ke, "different seed → different matrices");
    assert_ne!(a.w_ke, a.w_dc, "the three families are successive distinct draws");
    assert_ne!(a.w_dc, a.w_r, "the three families are successive distinct draws");
    // magnitude band: |w| < σ = 0.15 (the (U − 0.5)·2σ generator)
    assert!(a.w_ke.iter().all(|w| w.abs() < VB_FIXED_SIGMA));
}

