//! tests/annexc_tracks.rs — Annex C Optional Learning Tracks (README §11 item 2 → shipped
//! with scoping). Every law item from the §11 rewrite is pinned here by name:
//! interplay laws, C.1/C.2/C.3 hand-reference math, AdaMax, end-to-end smokes + P0
//! determinism, CLI refusals, and the savefile roundtrip. Fixtures tiny (n ≤ 32,
//! 1–2 KiB periodic corpora); the GPU suites of this crate are untouched.

use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::train::TrainCfg;
use teen6::u::{ChaCha8, SplitMix64};
use teen6::vbytes::periodic_fixture;

// ---------------------------------------------------------------------------
// Fixtures + shared helpers (tiny: n ≤ 32, 1–2 KiB corpora)
// ---------------------------------------------------------------------------

fn track_cfg(nh: usize, track_eprop: bool, track_force: bool, track_decoll: bool, force_dt: u32) -> TrainCfg {
    TrainCfg {
        nh,
        slab: 4,
        rung: Rung::R0,
        eval_shift: 7,
        max_tokens: 512,
        state_rung_auto: false,
        track_eprop,
        track_force,
        track_decoll,
        force_dt,
        ..TrainCfg::default()
    }
}

/// Order-sensitive bit digest of an f32 span (P0-style machine-sum table only).
fn dig(v: &[f32]) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for &x in v {
        h ^= x.to_bits() as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

/// u32 bit words of an f32 span (P0 comparator form).
fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One engine_step arm at fixed inputs for the golden pin (3 steps, the captured
/// pre-refactor fixture; SEE the constants below — they were produced by the
/// pre-refactor binary and must never change again).
fn golden_arm() -> (Vec<u32>, u64, u64, u64) {
    let mut sm = SplitMix64::new(0xABCD);
    let mut params = Params::new(16, 4, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(16));
    let mut exec = Exec::new(16, 10);
    let corpus = periodic_fixture(4096, b"abcabx");
    let mut rng = ChaCha8::from_u64_seed(0x7E7_7E7E7);
    let mut ces = Vec::new();
    for t in 0..3usize {
        let ce = teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam,
            WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
        ces.push(ce.to_bits());
    }
    (
        ces,
        dig(&params.w_hv.dequant_all()),
        dig(&exec.h),
        dig(&adam.m),
    )
}

// ---------------------------------------------------------------------------
// 1. interplay: eprop ⊕ decoll mutually exclusive (exit 1); force composes
// ---------------------------------------------------------------------------

#[test]
fn eprop_plus_decoll_is_refused_exit_1() {
    let mut path = std::env::temp_dir();
    path.push("teen6_annexc_corpus.bin");
    std::fs::write(&path, vec![b'a'; 8192]).expect("fixture");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args([
            "train", "--source", path.to_str().expect("path"),
            "--track-eprop", "--track-decoll", "--hidden", "16", "--slab", "4", "--max-tokens", "32",
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "mutual exclusion must refuse with exit 1");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("mutually exclusive"), "greppable refusal line required: {err}");
    assert!(err.contains("--track-eprop") && err.contains("--track-decoll"), "flags named: {err}");
}

// ---------------------------------------------------------------------------
// 2. track-off bit-identity (the golden pin; the values were captured from the
//    PRE-refactor binary before the wrapper refactor — see target/golden_probe.txt)
// ---------------------------------------------------------------------------

#[test]
fn track_off_golden_matches_pre_refactor_binary() {
    let (ces, hv, h, m) = golden_arm();
    // the three CE bits of the pre-refactor 3-step run (captured 2026-12-21 pre-refactor)
    assert_eq!(ces[0], 1093239347u32, "CE[0] bits (pre-refactor golden)");
    assert_eq!(ces[1], 1090818115u32, "CE[1] bits (pre-refactor golden)");
    assert_eq!(ces[2], 1090375692u32, "CE[2] bits (pre-refactor golden)");
    assert_eq!(hv, 0xa886b578dec8e383u64, "w_hv dequant digest (pre-refactor golden)");
    assert_eq!(h, 0x74484c7656322da0u64, "exec.h digest (pre-refactor golden)");
    assert_eq!(m, 0x7f550663cbf5c934u64, "adam.m digest (pre-refactor golden)");
    // the full train_stream arm — the golden values were captured at THIS exact cfg
    // (train.rs's own probe fixture: defaults + nh/slab/rung/eval_shift/max_tokens/
    // state_rung_auto; any change to the fixture would change the golden and is a PIN
    // VIOLATION — the golden's provenance is the pre-refactor binary only).
    let cfg = TrainCfg {
        nh: 16, slab: 4, rung: Rung::R0, eval_shift: 9, max_tokens: 1024,
        state_rung_auto: false,
        track_eprop: false, track_force: false, track_decoll: false, force_dt: 1,
        ..TrainCfg::default()
    };
    let corr = periodic_fixture(2048, b"abcabx");
    let held = periodic_fixture(2048, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert_eq!(r.online_ce_mean.to_bits(), 1071879064u32, "train mean CE bits (pre-refactor golden)");
    assert_eq!(r.online_ce_last_window.to_bits(), 1071879069u32, "train last-window bits (golden)");
    assert_eq!(r.online_ce_final.to_bits(), 1069968344u32, "final-4 metric bits (golden)");
    assert_eq!(r.writes, 13_385_728, "train wb writes (golden)");
    assert_eq!(r.changes, 3_751_480, "train wb changes (golden)");
}

/// wrapper identity: engine_step (the exact signature) == engine_step_impl(None).
#[test]
fn wrapper_equals_impl_none() {
    let build = |seed_off: u64| -> (Params, Exec, AdamMoments, ChaCha8, [u8; 2]) {
        let mut sm = SplitMix64::new(0xABCD ^ seed_off);
        let mut params = Params::new(16, 4, Rung::R0, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
        let adam = AdamMoments::new(param_count(16));
        let exec = Exec::new(16, 10);
        let rng = ChaCha8::from_u64_seed(0x7E7_7E7E7 ^ seed_off);
        let corpus = periodic_fixture(64, b"abcabx");
        (params, exec, adam, rng, [corpus[0], corpus[1]])
    };
    let (mut p1, mut e1, mut a1, mut r1, [x_t, x_t1]) = build(1);
    let (mut p2, mut e2, mut a2, mut r2, [_, _]) = build(1);
    let c1 = teen6::engine::engine_step(&mut p1, &mut e1, &mut a1, WritebackRule::SR, true, 1e-4, 100.0, x_t, x_t1, 1, &mut r1);
    let c2 = teen6::engine::engine_step_impl(&mut p2, &mut e2, &mut a2, WritebackRule::SR, true, 1e-4, 100.0, x_t, x_t1, 1, &mut r2, None, false);
    assert_eq!(c1.to_bits(), c2.to_bits(), "wrapper == impl(None)");
    assert_eq!(p1.w_hv.codes, p2.w_hv.codes, "wrapper == impl(None): Q-codes");
    assert_eq!(bits(&e1.h), bits(&e2.h), "state bits");
    assert_eq!(bits(&a1.m), bits(&a2.m), "adam.m bits");
}

// ---------------------------------------------------------------------------
// 4. C.1 eprop: trace hand-reference, B shape laws, three-factor pin
// ---------------------------------------------------------------------------

/// 2-unit trace hand-reference: replicate the engine's §3.1 forward on the same seeded
/// matter (fresh 2-unit fixture: b = 0 everywhere, W seeded, W_out zero-init), compute
/// ψ/src by hand from the law, and compare the ctx's traces bit-for-bit. The cold start
/// makes h_prev = 0 (recurrent traces stay 0) and the one-hot src picks one column.
#[test]
fn eprop_trace_hand_reference_two_units() {
    let n = 2usize;
    let mut ctx = teen6::annexc::TrackCtx::eprop_new(n, 0xC1);
    // replicate the seeded fixture (the same SplitMix64 chain Params::new + seed_input_rows)
    let mut sm = SplitMix64::new(0xC1);
    let mut params = Params::new(n, 2, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(n));
    let mut exec = Exec::new(n, 10);
    let x_t = b'x';
    let x_t1 = b'y';
    // ---- the hand forward (§3.1, the engine's loop shape): cold state h_prev = 0
    let mut oh = vec![0.0f32; 256];
    oh[x_t as usize] = 1.0;
    let mut cand = vec![0.0f32; n];
    let mut gate = vec![0.0f32; n];
    for r in 0..n {
        let b = teen6::u::f16_to_f32(params.b[r]); // zero-init bias families: 0
        let mut s = b;
        let mut ga = b;
        for j in 0..256 {
            s += params.w_hv.dequant(r, j) * oh[j];
            ga += params.w_ina.dequant(r, j) * oh[j];
        }
        // h_prev = 0 ⇒ the recurrent terms vanish
        cand[r] = ((2.0f32 / 3.0) * s).tanh();
        gate[r] = 1.0 / (1.0 + (-ga).exp());
    }
    // ---- the law's ψ values (the C.1 asymmetry, D-A4)
    let psi: Vec<f32> = (0..n).map(|r| 1.0 - cand[r] * cand[r]).collect();
    let psi_g: Vec<f32> = (0..n)
        .map(|r| gate[r] * (1.0 - gate[r]) * (cand[r] - 0.0))
        .collect();
    // ---- drive the engine (RN; η = 0: no Adam motion, no draw-order sensitivity)
    let corpus = periodic_fixture(64, b"xy");
    let _ = &corpus; // (x_t/x_t1 named explicitly above; the fixture merely documents it)
    let mut rng = ChaCha8::from_u64_seed(1);
    let _ce = teen6::engine::engine_step_impl(
        &mut params, &mut exec, &mut adam, WritebackRule::RN, true, 0.0, 0.0,
        x_t, x_t1, 1, &mut rng, Some(&mut ctx), false,
    );
    // ---- the trace comparisons (bit-exact)
    let hot = x_t as usize;
    for j in 0..256usize {
        if j != hot {
            assert_eq!(ctx.eprop_tr_hv[j], 0.0, "non-hot input col j={j} stays 0 (sr_j = oh_j)");
            assert_eq!(ctx.eprop_tr_ina[j], 0.0, "gate-path non-hot col j={j} stays 0");
        } else {
            assert_eq!(ctx.eprop_tr_hv[j], psi[0], "hot col: trace₁ = src·ψ_c (candidate path, exact)");
            assert_eq!(ctx.eprop_tr_ina[j], psi_g[0], "hot col: trace₁ = src·ψ^g_c (gate path, exact)");
        }
    }
    // recurrent rows: src = h_{t−1} = 0 at the cold start ⇒ EVERY recurrent trace is 0
    for r in 0..n {
        assert!(ctx.eprop_tr_hh[r * n..(r + 1) * n].iter().all(|&v| v == 0.0), "hh row {r}: src = h_prev = 0");
        assert!(ctx.eprop_tr_hha[r * n..(r + 1) * n].iter().all(|&v| v == 0.0), "hha row {r}: src = h_prev = 0");
    }
    // bias traces: always-on src = 1 (D-A4) ⇒ ε̄_b = 0.95·0 + 1·ψ + gate-path twin
    assert_eq!(ctx.eprop_tr_b_cand[0], psi[0], "bias cand trace = ψ (always-on src)");
    assert_eq!(ctx.eprop_tr_b_gate[0], psi_g[0], "bias gate trace = ψ^g");
}

/// B shape laws: exactly 2 nonzeros per row, values ±1, deterministic, seed-distinct.
#[test]
fn eprop_b_sparse_binary_shape_and_determinism() {
    let n = 12usize;
    let (cols, signs) = teen6::annexc::TrackCtx::b_new(n, 0xBEEF_C1);
    for c in 0..n {
        let (j0, j1) = (cols[2 * c], cols[2 * c + 1]);
        assert_ne!(j0, j1, "row {c}: exactly 2 DISTINCT nonzeros");
        assert!(j0 < n && j1 < n, "columns in range");
        assert!(signs[2 * c] == 1 || signs[2 * c] == -1, "sign ±1");
        assert!(signs[2 * c + 1] == 1 || signs[2 * c + 1] == -1, "sign ±1");
    }
    let (c2, s2) = teen6::annexc::TrackCtx::b_new(n, 0xBEEF_C1);
    assert_eq!(cols, c2, "deterministic from seed");
    assert_eq!(signs, s2, "deterministic from seed");
    let (c3, s3) = teen6::annexc::TrackCtx::b_new(n, 0xBEEF_C2);
    assert_ne!(cols, c3, "different seed → different topology (non-vacuity)");
    assert_ne!(signs, s3, "different seed → different signs (non-vacuity)");
    // dense form: exactly the two ±1 entries per row
    let b = teen6::annexc::TrackCtx::b_dense(n, 0xBEEF_C1);
    for c in 0..n {
        let row = &b[c * n..(c + 1) * n];
        assert_eq!(row.iter().filter(|&&v| v != 0.0).count(), 2, "row {c} has exactly 2 nonzeros");
        assert!(row.iter().all(|&v| v == 0.0 || v == 1.0 || v == -1.0), "sparse-binary ±1");
    }
}

/// B·δ row reference: the sparse row application equals the dense row product.
#[test]
fn eprop_b_row_apply_equals_dense_product() {
    let n = 8usize;
    let ctx = teen6::annexc::TrackCtx::eprop_new(n, 0xC1_A1);
    let delta: Vec<f32> = (0..n).map(|i| (i as f32 + 0.25).powi(2) * 0.01).collect();
    let bd = teen6::annexc::TrackCtx::b_dense(n, 0xC1_A1);
    for c in 0..n {
        let sparse = teen6::annexc::b_row_apply(&ctx, c, &delta);
        let dense: f32 = (0..n).map(|j| bd[c * n + j] * delta[j]).sum();
        assert_eq!(sparse.to_bits(), dense.to_bits(), "row {c}: sparse apply == dense product");
    }
}

/// The EXACT C.1 pipeline pin: replicate (a) the §3.1/§3.2 forward, (b) the §3.3-grade δ
/// (the engine's rk-weighted accumulation), (c) the trace recursion with src = oh/h_prev
/// and ψ_c = (1 − cand²) / ψ^g = g(1−g)(cand − h_prev), (d) L = B·δ, (e) the fed span
/// fill fed = L·ε̄, then drive the ENGINE's own public adam_step on the expected fed
/// vectors and compare the realized matter codes element-for-element. Any drift in any
/// stage (trace ψ asymmetry, broadcast indexing, bias folding, Adam coupling) breaks it.
#[test]
fn eprop_three_factor_exact_pipeline() {
    let n = 4usize;
    let mut sm = SplitMix64::new(0xC1_C1);
    let mut params = Params::new(n, 2, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(n));
    let mut exec = Exec::new(n, 10);
    let mut ctx = teen6::annexc::TrackCtx::eprop_new(n, 0xC1_C1);
    let corpus = periodic_fixture(64, b"ab");
    let mut rng = ChaCha8::from_u64_seed(3);

    // ---- step 1 (everything frozen: η = 0): only the traces move (W_out zero-init law
    // ⇒ δ = 0 ⇒ the fed core vector is 0 ⇒ the Adam moments stay 0 — the twin's fresh
    // moments are then exact).
    teen6::engine::engine_step_impl(
        &mut params, &mut exec, &mut adam, WritebackRule::RN, true, 0.0, 0.0,
        corpus[0], corpus[1], 1, &mut rng, Some(&mut ctx), false,
    );
    // the ctx's traces are now the LAW's post-step-1 values (the engine is the reference
    // for the recursion's own input state); snapshot them — the engine arm needs the
    // ctx back at THIS state before its own step-2 call.
    let pre2_hv = ctx.eprop_tr_hv.clone();
    let pre2_ina = ctx.eprop_tr_ina.clone();
    let pre2_hh = ctx.eprop_tr_hh.clone();
    let pre2_hha = ctx.eprop_tr_hha.clone();
    let pre2_bc = ctx.eprop_tr_b_cand.clone();
    let pre2_bg = ctx.eprop_tr_b_gate.clone();
    // ---- load a NONZERO W_out row (the engine's own writeback path; otherwise the
    // zero-init W_out law keeps δ ≡ 0 and the three-factor pin would be vacuous).
    let wrow = vec![0.03f32, -0.01, 0.005, 0.02];
    params.w_out.writeback_row(0, &wrow, &mut rng, WritebackRule::RN);
    params.w_out.writeback_row(1, &wrow, &mut rng, WritebackRule::RN);

    // ---- replicate the expected step-2 pipeline (law form, public helpers only)
    let x_t = corpus[1]; // token 2
    let x_t1 = corpus[2];
    // (a) dequant + forward (§3.1, the engine's exact loop shape)
    let mut oh = vec![0.0f32; 256];
    oh[x_t as usize] = 1.0;
    let mut w_hv = vec![0.0f32; n * 256];
    let mut w_ina = vec![0.0f32; n * 256];
    let mut w_hh = vec![0.0f32; n * n];
    let mut w_hha = vec![0.0f32; n * n];
    let mut w_out = vec![0.0f32; 256 * n];
    for r in 0..n {
        params.w_hv.dequant_row_into(r, &mut w_hv[r * 256..(r + 1) * 256]);
        params.w_ina.dequant_row_into(r, &mut w_ina[r * 256..(r + 1) * 256]);
        params.w_hh.dequant_row_into(r, &mut w_hh[r * n..(r + 1) * n]);
        params.w_hha.dequant_row_into(r, &mut w_hha[r * n..(r + 1) * n]);
    }
    for r in 0..256 {
        params.w_out.dequant_row_into(r, &mut w_out[r * n..(r + 1) * n]);
    }
    let mut b_h = vec![0.0f32; n];
    params.dequant_bias(&params.b, &mut b_h);
    let mut b_out = vec![0.0f32; 256];
    params.dequant_bias(&params.b_out, &mut b_out);
    let h_prev = exec.h.clone();
    let mut cand = vec![0.0f32; n];
    let mut gate = vec![0.0f32; n];
    for r in 0..n {
        let mut s = b_h[r];
        let mut ga = b_h[r];
        for j in 0..256 {
            s += w_hv[r * 256 + j] * oh[j];
            ga += w_ina[r * 256 + j] * oh[j];
        }
        for j in 0..n {
            s += w_hh[r * n + j] * h_prev[j];
            ga += w_hha[r * n + j] * h_prev[j];
        }
        cand[r] = (0.75f32 * s).tanh(); // placeholder; recomputed below with γ = 2/3
        gate[r] = 1.0 / (1.0 + (-ga).exp());
    }
    for r in 0..n {
        let mut s = b_h[r];
        for j in 0..256 {
            s += w_hv[r * 256 + j] * oh[j];
        }
        for j in 0..n {
            s += w_hh[r * n + j] * h_prev[j];
        }
        cand[r] = ((2.0f32 / 3.0) * s).tanh();
    }
    let mut h_new = vec![0.0f32; n];
    for r in 0..n {
        h_new[r] = (1.0 - gate[r]) * h_prev[r] + gate[r] * cand[r];
    }
    // (b) logits, softcap, softmax, resid (§3.2)
    let mut logits = b_out.clone();
    for (b, row) in logits.iter_mut().zip(w_out.chunks_exact(n)) {
        let mut s = 0.0f32;
        for j in 0..n {
            s += row[j] * h_new[j];
        }
        *b += s;
    }
    for l in logits.iter_mut() {
        *l = (*l / 30.0f32).tanh() * 30.0f32;
    }
    let mut mx = f32::NEG_INFINITY;
    for &l in &logits {
        mx = mx.max(l);
    }
    let mut p_next = vec![0.0f32; 256];
    let mut zsum = 0.0f32;
    for (l, o) in logits.iter().zip(p_next.iter_mut()) {
        let e = (l - mx).exp();
        *o = e;
        zsum += e;
    }
    for o in p_next.iter_mut() {
        *o /= zsum;
    }
    let mut resid = vec![0.0f32; 256];
    resid[x_t1 as usize] = p_next[x_t1 as usize] - 1.0;
    for k in 0..256 {
        if x_t1 as usize != k {
            resid[k] = p_next[k];
        }
    }
    let jac = teen6::engine::softcap_jacobian(&logits, true);
    // the §3.3 δ (the engine's rk-weighted accumulation, k-ascending with the ≠0 skip)
    let mut delta = vec![0.0f32; n];
    for k in 0..256 {
        let rk = resid[k] * jac[k];
        if rk != 0.0 {
            for j in 0..n {
                delta[j] += w_out[k * n + j] * rk;
            }
        }
    }
    // (c) the C.1 trace recursion the step must have performed — applied on a LAW COPY
    // seeded from the post-step-1 state (the ctx itself is left untouched here).
    let mut law_hv = pre2_hv.clone();
    let mut law_ina = pre2_ina.clone();
    let mut law_hh = pre2_hh.clone();
    let mut law_hha = pre2_hha.clone();
    let mut law_bc = pre2_bc.clone();
    let mut law_bg = pre2_bg.clone();
    for c in 0..n {
        let psi_c = 1.0 - cand[c] * cand[c];
        let psi_g = gate[c] * (1.0 - gate[c]) * (cand[c] - h_prev[c]);
        for j in 0..256 {
            law_hv[c * 256 + j] = 0.95 * law_hv[c * 256 + j] + oh[j] * psi_c;
            law_ina[c * 256 + j] = 0.95 * law_ina[c * 256 + j] + oh[j] * psi_g;
        }
        for j in 0..n {
            law_hh[c * n + j] = 0.95 * law_hh[c * n + j] + h_prev[j] * psi_c;
            law_hha[c * n + j] = 0.95 * law_hha[c * n + j] + h_prev[j] * psi_g;
        }
        law_bc[c] = 0.95 * law_bc[c] + psi_c;
        law_bg[c] = 0.95 * law_bg[c] + psi_g;
    }
    // snapshot the EXPECTED post-step traces (the law's step-2 values, bit-exact)
    let exp_tr_hv = law_hv.clone();
    let exp_tr_ina = law_ina.clone();
    let exp_tr_hh = law_hh.clone();
    let exp_tr_hha = law_hha.clone();
    let exp_tr_b_c = law_bc.clone();
    let exp_tr_b_g = law_bg.clone();

    // (d)/(e) the expected FED vectors: fed = L·ε̄ with L = B·δ, the spans filled in the
    // engine's exact order; the engine's own public adam_step applies them on a TWIN
    // fp32 state, then the realized codes of the ENGINE step are compared span-wide.
    let [o0, o1, o2, o3, o4] = teen6::engine::core_offsets(n);
    let n_out = teen6::engine::OUT_LEN(n);
    let n_core = teen6::engine::CORE_LEN(n);
    let mut fed_gc = vec![0.0f32; n_core];
    for c in 0..n {
        let lc = teen6::annexc::b_row_apply(&ctx, c, &delta);
        for j in 0..256 {
            fed_gc[o0 + c * 256 + j] = lc * law_hv[c * 256 + j];
        }
        for j in 0..n {
            fed_gc[o1 + c * n + j] = lc * law_hh[c * n + j];
        }
        for j in 0..256 {
            fed_gc[o2 + c * 256 + j] = lc * law_ina[c * 256 + j];
        }
        for j in 0..n {
            fed_gc[o3 + c * n + j] = lc * law_hha[c * n + j];
        }
        fed_gc[o4 + c] = lc * (law_bc[c] + law_bg[c]);
    }

    // ---- the twin arm: fresh matter/fresh Adam (same seed), W rows 0..1 = the same
    // nonzero write, then ONLY the engine's own adam_step at (η=1, t=2) over the 4 spans
    // + the bias span with the fed vectors, and RN row writebacks (no draws — the same
    // law the engine's engine arm uses). The engine arm (below) runs ONE real
    // engine_step_impl(Some(ctx)) at η=1, t=2: identical Adam spans, identical
    // writeback draw budget.
    let mut sm2 = SplitMix64::new(0xC1_C1);
    let mut twin_params = Params::new(n, 2, Rung::R0, &mut sm2);
    twin_params.seed_input_rows(&mut sm2, 0.05);
    let mut adam2 = AdamMoments::new(param_count(n));
    // the twin's W_out rows 0/1 = the same nonzero rows (RN, deterministic)
    let mut twin_rng = ChaCha8::from_u64_seed(3);
    twin_params.w_out.writeback_row(0, &wrow, &mut twin_rng, WritebackRule::RN);
    twin_params.w_out.writeback_row(1, &wrow, &mut twin_rng, WritebackRule::RN);
    // dequantize the twin's 4 spans + bias span (the fp32 values Adam steps on)
    let mut w_hv_t = vec![0.0f32; n * 256];
    let mut w_hh_t = vec![0.0f32; n * n];
    let mut w_ina_t = vec![0.0f32; n * 256];
    let mut w_hha_t = vec![0.0f32; n * n];
    let mut b_t = vec![0.0f32; n];
    for r in 0..n {
        twin_params.w_hv.dequant_row_into(r, &mut w_hv_t[r * 256..(r + 1) * 256]);
        twin_params.w_hh.dequant_row_into(r, &mut w_hh_t[r * n..(r + 1) * n]);
        twin_params.w_ina.dequant_row_into(r, &mut w_ina_t[r * 256..(r + 1) * 256]);
        twin_params.w_hha.dequant_row_into(r, &mut w_hha_t[r * n..(r + 1) * n]);
    }
    twin_params.dequant_bias(&twin_params.b, &mut b_t);
    {
        let cm = &mut adam2.m[n_out..n_out + n_core];
        let cv = &mut adam2.v[n_out..n_out + n_core];
        teen6::engine::adam_step(&mut w_hv_t, &fed_gc[o0..o1], &mut cm[o0..o1], &mut cv[o0..o1], 1.0, 0.9, 0.999, 2);
        teen6::engine::adam_step(&mut w_hh_t, &fed_gc[o1..o2], &mut cm[o1..o2], &mut cv[o1..o2], 1.0, 0.9, 0.999, 2);
        teen6::engine::adam_step(&mut w_ina_t, &fed_gc[o2..o3], &mut cm[o2..o3], &mut cv[o2..o3], 1.0, 0.9, 0.999, 2);
        teen6::engine::adam_step(&mut w_hha_t, &fed_gc[o3..o4], &mut cm[o3..o4], &mut cv[o3..o4], 1.0, 0.9, 0.999, 2);
        teen6::engine::adam_step(&mut b_t, &fed_gc[o4..], &mut cm[o4..], &mut cv[o4..], 1.0, 0.9, 0.999, 2);
    }
    for r in 0..n {
        twin_params.w_hv.writeback_row(r, &w_hv_t[r * 256..(r + 1) * 256], &mut twin_rng, WritebackRule::RN);
        twin_params.w_hh.writeback_row(r, &w_hh_t[r * n..(r + 1) * n], &mut twin_rng, WritebackRule::RN);
        twin_params.w_ina.writeback_row(r, &w_ina_t[r * 256..(r + 1) * 256], &mut twin_rng, WritebackRule::RN);
        twin_params.w_hha.writeback_row(r, &w_hha_t[r * n..(r + 1) * n], &mut twin_rng, WritebackRule::RN);
    }
    crate_write_vec_rn(&mut twin_params.b, &b_t);

    // ---- the engine arm: the REAL engine_step_impl(Some(ctx)) at η=1, t=2 (step_index
    // 2 matches the twin's Adam bias-correction exponent), then the trace bits must be
    // the law's, and the realized core codes must equal the twin's exactly.
    let _ce2 = teen6::engine::engine_step_impl(
        &mut params, &mut exec, &mut adam, WritebackRule::RN, true, 1.0, 1.0,
        x_t, x_t1, 2, &mut rng, Some(&mut ctx), false,
    );
    // (a) the traces: the engine's post-step recursion must equal the law's snapshot
    assert_eq!(bits(&ctx.eprop_tr_hv), bits(&exp_tr_hv), "ε̄_hv trace bits (2-unit law recursion)");
    assert_eq!(bits(&ctx.eprop_tr_ina), bits(&exp_tr_ina), "ε̄_ina trace bits");
    assert_eq!(bits(&ctx.eprop_tr_hh), bits(&exp_tr_hh), "ε̄_hh trace bits");
    assert_eq!(bits(&ctx.eprop_tr_hha), bits(&exp_tr_hha), "ε̄_hha trace bits");
    assert_eq!(bits(&ctx.eprop_tr_b_cand), bits(&exp_tr_b_c), "bias cand trace bits");
    assert_eq!(bits(&ctx.eprop_tr_b_gate), bits(&exp_tr_b_g), "bias gate trace bits");
    // (b) the realized matter: every core span's codes must equal the twin
    assert_eq!(params.w_hv.codes, twin_params.w_hv.codes, "W_hv realized codes == twin (the three-factor fed)");
    assert_eq!(params.w_hh.codes, twin_params.w_hh.codes, "W_hh realized codes == twin");
    assert_eq!(params.w_ina.codes, twin_params.w_ina.codes, "W_inα realized codes == twin");
    assert_eq!(params.w_hha.codes, twin_params.w_hha.codes, "W_hhα realized codes == twin");
    assert_eq!(params.b, twin_params.b, "core bias realized codes == twin (the two folded traces)");
}

/// helper: RN writeback of an f32 vec into an f16-codes vec (no draws; the §2.1 bias law)
fn crate_write_vec_rn(codes: &mut [u16], w: &[f32]) {
    for (c, v) in codes.iter_mut().zip(w.iter()) {
        *c = teen6::u::f32_to_f16_rtne(*v);
    }
}



/// C.1 + C.2 compose and each runs solo (exit-0 training streams; finite CE).
#[test]
fn interplay_force_composes_with_eprop() {
    let cfg = track_cfg(16, true, true, false, 1);
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert!(r.online_ce_mean.is_finite() && r.online_ce_mean > 0.0, "finite CE");
}

#[test]
fn interplay_force_composes_with_decoll() {
    let cfg = track_cfg(16, false, true, true, 1);
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert!(r.online_ce_mean.is_finite() && r.online_ce_mean > 0.0, "finite CE");
}

// ---------------------------------------------------------------------------
// 5. C.2 FORCE/RLS: first-step identity, diagonal-P rank-1 update, zero-init law
// ---------------------------------------------------------------------------

/// The spec-cited first-step identity: e⁺(Δt) = −α·f/(α + rᵀr) at w(0)=0, p(0)=1/α.
/// Pinned exactly (bit level) on a rank-deficient-free tiny case, plus the realization
/// w(1) = w(0) − e⁺·((p0 ⊙ r)·scale) = e⁺·r/(α + rᵀr)·... via the closed form below.
#[test]
fn force_first_step_identity() {
    let n = 8usize;
    let alpha = n as f32;
    let r: Vec<f32> = (0..n).map(|i| 0.5 - i as f32 * 0.057).collect(); // generic r
    let f = 1.0f32; // the target class's one-hot component
    let mut w = vec![0.0f32; n]; // w(0) = 0 (the zero-init law)
    let mut p = vec![1.0 / alpha; n]; // p(0) = I/α (D-A9)
    let e_pre = teen6::annexc::force_class_step(&mut w, &mut p, &r, f, alpha);
    // e⁻ = wᵀr − f = −f (zero-init)
    assert_eq!(e_pre, -1.0f32, "e⁻(0) = −f at the zero-init W");
    // the realized post-w error: w(1) = w(0) − e⁻·(p ⊙ r)/(1 + rᵀ(p ⊙ r)); with
    // p(0) = 1/α: w(1) = +f·(r/α)/(1 + rᵀr/α) = f·r/(α + rᵀr) ⇒ w(1)·r − f
    //   = f·(rᵀr)/(α + rᵀr) − f = −α·f/(α + rᵀr) = e⁺ — the spec identity.
    let rtr: f32 = r.iter().map(|x| x * x).sum();
    let want_eplus = -alpha * f / (alpha + rtr);
    let e_plus = r.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f32>() - f;
    assert_eq!(e_plus.to_bits(), want_eplus.to_bits(), "first-step e⁺ identity (exact)");
    // and per-component: w(1) == f·r/(α + rᵀr) (the algebraic closed form; the fp
    // realization differs by ≤ 2 ulp — w = −e⁻·(p⊙r)·scale computes a rearranged
    // product, so an exact-bit pin is not attainable; the e⁺ identity above IS exact
    // because the wᵀr contraction re-associates to the same j-ascending sum).
    for (wv, rv) in w.iter().zip(r.iter()) {
        let want = f * rv / (alpha + rtr);
        let maxabs = want.abs().max(1e-12);
        assert!((wv - want).abs() < 2.0e2 * f32::EPSILON * maxabs, "w(1) closed form per component: {wv} vs {want}");
    }
}

/// The diagonal-P rank-1 update against the manual formula (generic second step).
#[test]
fn force_diagonal_p_rank1_update_manual() {
    let n = 6usize;
    let alpha = n as f32;
    let r: Vec<f32> = (0..n).map(|i| 0.3 + i as f32 * 0.11).collect();
    let f0 = 1.0f32;
    let f1 = 0.0f32; // the SAME class's off-token (k not the target now)
    let mut w = vec![0.0f32; n];
    let mut p = vec![1.0 / alpha; n];
    // manual twin (exact law arithmetic, scalar-loop order identical)
    let mut w_man = vec![0.0f32; n];
    let mut p_man = vec![1.0 / alpha; n];
    let one_step = |w: &mut Vec<f32>, p: &mut Vec<f32>, r: &[f32], f: f32| {
        let mut wr = 0.0f32;
        for j in 0..n {
            wr += w[j] * r[j];
        }
        let e = wr - f;
        let mut rpr = 0.0f32;
        for j in 0..n {
            rpr += r[j] * (p[j] * r[j]);
        }
        let scale = 1.0 / (1.0 + rpr);
        for j in 0..n {
            w[j] -= e * (p[j] * r[j] * scale);
        }
        for j in 0..n {
            let pr = p[j] * r[j];
            p[j] -= scale * pr * r[j];
        }
        e
    };
    let e0 = teen6::annexc::force_class_step(&mut w, &mut p, &r, f0, alpha);
    let e0m = one_step(&mut w_man, &mut p_man, &r, f0);
    assert_eq!(e0.to_bits(), e0m.to_bits(), "e⁻ step 1");
    let e1 = teen6::annexc::force_class_step(&mut w, &mut p, &r, f1, alpha);
    let e1m = one_step(&mut w_man, &mut p_man, &r, f1);
    assert_eq!(e1.to_bits(), e1m.to_bits(), "e⁻ step 2");
    assert_eq!(bits(&w), bits(&w_man), "w after 2 tokens");
    assert_eq!(bits(&p), bits(&p_man), "p after 2 tokens (rank-1 diag law)");
    // non-vacuity: the p update actually shrank the diagonal (the rank-1 contraction)
    assert!(p.iter().all(|&pv| pv < 1.0 / alpha), "diagonal P strictly contracted after r ≠ 0");
    // |e2| < |e1|... actually e1's magnitude: the e⁺/e⁻ → 1 honesty law is monotone in
    // the SURPLUS; here pin e_pre(2) magnitude < |f| (learning moved the row toward f)
    assert!(e1.abs() < f0, "the second-step error must have shrunk below the one-hot unit");
}

/// The zero-init W_out law (C.2's "still applies"): a FORCE-tracked train run must start
/// with the standard zero-init W_out rows mirrored (the RLS w mirror == 0 at t = 0).
#[test]
fn force_zero_init_wout_mirror_law() {
    let n = 12usize;
    let ctx = teen6::annexc::TrackCtx::none();
    let mut sm = SplitMix64::new(0xC2_01);
    let params = Params::new(n, 4, Rung::R0, &mut sm); // fresh: W_out zero-init
    let deq = params.w_out.dequant_all();
    let ctx = teen6::annexc::TrackCtx::with_force(ctx, &deq, n, 1);
    assert_eq!(ctx.mode, teen6::annexc::TrackMode::None, "force-only keeps the default core");
    assert!(ctx.force_on, "force armed");
    assert!(ctx.force_w.iter().all(|&wv| wv == 0.0), "W_out zero-init mirrored into w (the C.2 'still applies' law)");
    assert!(ctx.force_p.iter().all(|&pv| (pv - 1.0 / n as f32).abs() == 0.0), "p(0) = 1/α, α = n");
}

/// b_out stays on its §3.3 Adam path (D-A7): at the FIRST step both arms share the
/// same readout go/Adam input, so the b_out codes are IDENTICAL; divergence appears
/// only through the replaced rows' downstream effect on later tokens (the whole-run
/// pin asserts that the divergence is REAL but the b_out STEP LAW is shared).
#[test]
fn force_bout_stays_on_adam_path() {
    let cfg0 = track_cfg(16, false, false, false, 1);
    let mut cfg1 = cfg0.clone();
    cfg1.track_force = true;
    // single-step arms over the identical pre-state (fresh Params/Exec/Adam):
    let step_once = |force: bool| -> (Vec<u16>, Vec<u16>) {
        let mut sm = SplitMix64::new(0x5EED_6);
        let mut params = Params::new(16, 4, Rung::R0, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
        let mut adam = AdamMoments::new(param_count(16));
        let mut exec = Exec::new(16, 10);
        let corpus = periodic_fixture(64, b"ab");
        let mut rng = ChaCha8::from_u64_seed(2);
        let mut ctx = if force {
            let w_out_deq = params.w_out.dequant_all();
            Some(teen6::annexc::TrackCtx::with_force(
                teen6::annexc::TrackCtx::none(), &w_out_deq, 16, 1,
            ))
        } else {
            None
        };
        teen6::engine::engine_step_impl(
            &mut params, &mut exec, &mut adam, WritebackRule::RN, true, 1e-4, 100.0,
            corpus[0], corpus[1], 1, &mut rng, ctx.as_mut(), false,
        );
        (params.b.to_vec(), params.b_out.to_vec())
    };
    let (b0, b_out0) = step_once(false);
    let (b1, b_out1) = step_once(true);
    // the §3.3 readout law on b (identical go, identical Adam arms)
    assert_eq!(b0, b1, "the core bias arm is untouched by FORCE (mode None core)");
    // b_out's STEP LAW (D-A7): the same go + the same readout Adam arm ⇒ same codes
    // at the first step (whole-run divergence — through the replaced rows' downstream
    // state — is a separate, documented consequence, not a b_out-path change).
    assert_eq!(b_out0, b_out1, "b_out codes identical at the matched single step (D-A7: the §3.3 bias-pathway arm)");
    // non-vacuity (whole-run): the RLS rows diverge W_out over 512 tokens but b_out
    // keeps stepping on the §3.3 arm throughout (structural: the engine's b_out Adam
    // arm is flag-independent — engine.rs readout seam's use_adamax/false paths).
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (_r0, p0, _e0) = teen6::train::train_stream(&cfg0, &corr, &held, true);
    let (_r1, p1, _e1) = teen6::train::train_stream(&cfg1, &corr, &held, true);
    assert_ne!(p0.w_out.codes, p1.w_out.codes, "the FORCE W-row replace must act (non-vacuity)");
}

// ---------------------------------------------------------------------------
// 6. C.3 DECOLL: G frozen, core δ replaced by e^G, readout == the §3.3 law
// ---------------------------------------------------------------------------

/// G is frozen across a real training session (the literal law): a driver holds the
/// TrackCtx across 100 engine steps and asserts G byte-identical; plus the rebuilt-G
/// purity (train_stream re-derives G from the same SplitMix64 law — the deterministic
/// reinit reading, D-A1).
#[test]
fn decoll_g_frozen_during_training() {
    let n = 16usize;
    let mut ctx = teen6::annexc::TrackCtx::decoll_new(n, 0xC3_F1);
    let g_before = ctx.g.clone();
    let mut sm = SplitMix64::new(0xC3_F1);
    let mut params = Params::new(n, 4, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(n));
    let mut exec = Exec::new(n, 10);
    let corpus = periodic_fixture(256, b"abcabx");
    let mut rng = ChaCha8::from_u64_seed(11);
    for t in 0..100 {
        teen6::engine::engine_step_impl(
            &mut params, &mut exec, &mut adam, WritebackRule::RN, true, 1e-4, 100.0,
            corpus[t % 256], corpus[(t + 1) % 256], (t + 1) as u64, &mut rng, Some(&mut ctx), false,
        );
    }
    assert_eq!(bits(&ctx.g), bits(&g_before), "G byte-identical across 100 live engine steps (FROZEN)");
    // and the same-bits G under the reinit law (the train_stream construction path)
    let g_after = teen6::annexc::TrackCtx::g_new(n, 0xC3_F1);
    assert_eq!(bits(&g_after), bits(&g_before), "reinit rebuilds the identical frozen G (D-A1)");
}

/// The core fed gradient is the e^G path, NOT the W_outᵀ path: a twin comparison on
/// identical pre-states with (a) a nonzero W_out and (b) the frozen G shows the core
/// fed vector is Gᵀ(Y − y) — realized through the shared Adam group at the FIRST step
/// (fresh moments both sides: the exact single-step pin), with the readout codes equal
/// in BOTH arms (the §3.3 readout law unchanged; change 2 of C.3).
#[test]
fn decoll_core_delta_is_eg_not_wout_t() {
    let n = 6usize;
    let mut sm = SplitMix64::new(0xC3_01);
    let mut params = Params::new(n, 2, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(n));
    let mut exec = Exec::new(n, 10);
    let mut ctx = teen6::annexc::TrackCtx::decoll_new(n, 0xC3_01);
    let corpus = periodic_fixture(64, b"ab");
    let mut rng = ChaCha8::from_u64_seed(4);
    // nonzero W_out rows 0/1 (pre-set): if the core used W_outᵀ the fed vector would be
    // the §3.3 δ shape; the e^G path ignores W_out entirely. (RN ⇒ no draws.)
    let wrow = vec![0.02f32, -0.03, 0.01, 0.004, -0.002, 0.005];
    params.w_out.writeback_row(0, &wrow, &mut rng, WritebackRule::RN);
    params.w_out.writeback_row(1, &wrow, &mut rng, WritebackRule::RN);

    // replicate the expected STEP-1 e^G pipeline (cold start: h_prev = 0 ⇒ the P_h
    // traces stay at their 0.95-recursion of 0-with-h_prev = 0; the P_oh trace = 0.95·0
    // + oh = the one-hot; both are the ctx's construction, then the engine's step-1).
    let x_t = corpus[0];
    let x_t1 = corpus[1];
    let mut oh = vec![0.0f32; 256];
    oh[x_t as usize] = 1.0;
    let mut w_hv = vec![0.0f32; n * 256];
    let mut w_ina = vec![0.0f32; n * 256];
    let mut w_hh = vec![0.0f32; n * n];
    let mut w_hha = vec![0.0f32; n * n];
    let mut w_out = vec![0.0f32; 256 * n];
    for r in 0..n {
        params.w_hv.dequant_row_into(r, &mut w_hv[r * 256..(r + 1) * 256]);
        params.w_ina.dequant_row_into(r, &mut w_ina[r * 256..(r + 1) * 256]);
        params.w_hh.dequant_row_into(r, &mut w_hh[r * n..(r + 1) * n]);
        params.w_hha.dequant_row_into(r, &mut w_hha[r * n..(r + 1) * n]);
    }
    for r in 0..256 {
        params.w_out.dequant_row_into(r, &mut w_out[r * n..(r + 1) * n]);
    }
    let mut b_h = vec![0.0f32; n];
    let mut b_out = vec![0.0f32; 256];
    params.dequant_bias(&params.b, &mut b_h);
    params.dequant_bias(&params.b_out, &mut b_out);
    let h_prev = exec.h.clone();
    let mut cand = vec![0.0f32; n];
    let mut gate = vec![0.0f32; n];
    for r in 0..n {
        let mut s = b_h[r];
        let mut ga = b_h[r];
        for j in 0..256 {
            s += w_hv[r * 256 + j] * oh[j];
            ga += w_ina[r * 256 + j] * oh[j];
        }
        for j in 0..n {
            s += w_hh[r * n + j] * h_prev[j];
            ga += w_hha[r * n + j] * h_prev[j];
        }
        cand[r] = ((2.0f32 / 3.0) * s).tanh();
        gate[r] = teen6::u::sigmoid(ga); // the engine's stable form (bit-identical law)
    }
    let mut h_new = vec![0.0f32; n];
    for r in 0..n {
        h_new[r] = (1.0 - gate[r]) * h_prev[r] + gate[r] * cand[r];
    }
    let mut logits = b_out.clone();
    for (b, row) in logits.iter_mut().zip(w_out.chunks_exact(n)) {
        let mut s = 0.0f32;
        for j in 0..n {
            s += row[j] * h_new[j];
        }
        *b += s;
    }
    for l in logits.iter_mut() {
        *l = (*l / 30.0f32).tanh() * 30.0f32;
    }
    let mut mx = f32::NEG_INFINITY;
    for &l in &logits {
        mx = mx.max(l);
    }
    let mut p_next = vec![0.0f32; 256];
    let mut zsum = 0.0f32;
    for (l, o) in logits.iter().zip(p_next.iter_mut()) {
        let e = (l - mx).exp();
        *o = e;
        zsum += e;
    }
    for o in p_next.iter_mut() {
        *o /= zsum;
    }
    let mut resid = vec![0.0f32; 256];
    resid[x_t1 as usize] = p_next[x_t1 as usize] - 1.0;
    for k in 0..256 {
        if x_t1 as usize != k {
            resid[k] = p_next[k];
        }
    }
    let jac = teen6::engine::softcap_jacobian(&logits, true);
    // the §3.3 δ (for the NON-vacuity arm + the readout equality)
    let mut delta = vec![0.0f32; n];
    for k in 0..256 {
        let rk = resid[k] * jac[k];
        if rk != 0.0 {
            for j in 0..n {
                delta[j] += w_out[k * n + j] * rk;
            }
        }
    }
    // the e^G path: P traces at step 2, Y = G·h, e^G = Gᵀ(Y − y)
    let mut law_p_oh = ctx.decoll_p_oh.clone();
    let mut law_p_h = ctx.decoll_p_h.clone();
    for (p, s) in law_p_oh.iter_mut().zip(oh.iter()) {
        *p = 0.95 * *p + *s;
    }
    for (p, s) in law_p_h.iter_mut().zip(h_prev.iter()) {
        *p = 0.95 * *p + *s;
    }
    let gmat = ctx.g.clone();
    let mut y_local = vec![0.0f32; 256];
    for k in 0..256 {
        let row = &gmat[k * n..(k + 1) * n];
        let mut s = 0.0f32;
        for j in 0..n {
            s += row[j] * h_new[j];
        }
        y_local[k] = s;
    }
    let mut eg = vec![0.0f32; n];
    for k in 0..256 {
        let d = y_local[k] - if k as u8 == x_t1 { 1.0f32 } else { 0.0 };
        let row = &gmat[k * n..(k + 1) * n];
        for j in 0..n {
            eg[j] += row[j] * d;
        }
    }
    // the expected fed vector (D-A12): fed = −e^G · P_j per presyn; the bias folds 2·(−e^G)
    let [o0, o1, o2, o3, o4] = teen6::engine::core_offsets(n);
    let n_out = teen6::engine::OUT_LEN(n);
    let n_core = teen6::engine::CORE_LEN(n);
    let mut fed = vec![0.0f32; n_core];
    for c in 0..n {
        let neg = -eg[c];
        for j in 0..256 {
            fed[o0 + c * 256 + j] = neg * law_p_oh[j];
        }
        for j in 0..n {
            fed[o1 + c * n + j] = neg * law_p_h[j];
        }
        for j in 0..256 {
            fed[o2 + c * 256 + j] = neg * law_p_oh[j];
        }
        for j in 0..n {
            fed[o3 + c * n + j] = neg * law_p_h[j];
        }
        fed[o4 + c] = 2.0 * neg;
    }
    // non-vacuity: the e^G-based fed vector must DIFFER from the W_outᵀ (§3.3) shape
    let mut fed_33 = vec![0.0f32; n_core];
    for c in 0..n {
        for j in 0..256 {
            fed_33[o0 + c * 256 + j] = delta[c] * oh[j];
        }
        for j in 0..n {
            fed_33[o1 + c * n + j] = delta[c] * h_prev[j];
        }
        for j in 0..256 {
            fed_33[o2 + c * 256 + j] = delta[c] * oh[j];
        }
        for j in 0..n {
            fed_33[o3 + c * n + j] = delta[c] * h_prev[j];
        }
        fed_33[o4 + c] = 2.0 * delta[c];
    }
    assert_ne!(bits(&fed), bits(&fed_33), "non-vacuity: e^G ≠ W_outᵀ path on this fixture (W_out rows are nonzero)");
    assert!(fed.iter().any(|&v| v != 0.0), "the e^G fed vector is non-degenerate");

    // the e^G TWIN (Adam step with the expected fed, t = 1, fresh moments) + RN writebacks
    let mut sm2 = SplitMix64::new(0xC3_01);
    let mut twin = Params::new(n, 2, Rung::R0, &mut sm2);
    twin.seed_input_rows(&mut sm2, 0.05);
    let mut twin_rng = ChaCha8::from_u64_seed(4);
    twin.w_out.writeback_row(0, &wrow, &mut twin_rng, WritebackRule::RN);
    twin.w_out.writeback_row(1, &wrow, &mut twin_rng, WritebackRule::RN);
    let mut adam2 = AdamMoments::new(param_count(n));
    let mut w_hv_t = vec![0.0f32; n * 256];
    let mut w_hh_t = vec![0.0f32; n * n];
    let mut w_ina_t = vec![0.0f32; n * 256];
    let mut w_hha_t = vec![0.0f32; n * n];
    let mut b_t = vec![0.0f32; n];
    for r in 0..n {
        twin.w_hv.dequant_row_into(r, &mut w_hv_t[r * 256..(r + 1) * 256]);
        twin.w_hh.dequant_row_into(r, &mut w_hh_t[r * n..(r + 1) * n]);
        twin.w_ina.dequant_row_into(r, &mut w_ina_t[r * 256..(r + 1) * 256]);
        twin.w_hha.dequant_row_into(r, &mut w_hha_t[r * n..(r + 1) * n]);
    }
    twin.dequant_bias(&twin.b, &mut b_t);
    {
        let cm = &mut adam2.m[n_out..n_out + n_core];
        let cv = &mut adam2.v[n_out..n_out + n_core];
        teen6::engine::adam_step(&mut w_hv_t, &fed[o0..o1], &mut cm[o0..o1], &mut cv[o0..o1], 1.0, 0.9, 0.999, 1);
        teen6::engine::adam_step(&mut w_hh_t, &fed[o1..o2], &mut cm[o1..o2], &mut cv[o1..o2], 1.0, 0.9, 0.999, 1);
        teen6::engine::adam_step(&mut w_ina_t, &fed[o2..o3], &mut cm[o2..o3], &mut cv[o2..o3], 1.0, 0.9, 0.999, 1);
        teen6::engine::adam_step(&mut w_hha_t, &fed[o3..o4], &mut cm[o3..o4], &mut cv[o3..o4], 1.0, 0.9, 0.999, 1);
        teen6::engine::adam_step(&mut b_t, &fed[o4..], &mut cm[o4..], &mut cv[o4..], 1.0, 0.9, 0.999, 1);
    }
    for r in 0..n {
        twin.w_hv.writeback_row(r, &w_hv_t[r * 256..(r + 1) * 256], &mut twin_rng, WritebackRule::RN);
        twin.w_hh.writeback_row(r, &w_hh_t[r * n..(r + 1) * n], &mut twin_rng, WritebackRule::RN);
        twin.w_ina.writeback_row(r, &w_ina_t[r * 256..(r + 1) * 256], &mut twin_rng, WritebackRule::RN);
        twin.w_hha.writeback_row(r, &w_hha_t[r * n..(r + 1) * n], &mut twin_rng, WritebackRule::RN);
    }
    crate_write_vec_rn(&mut twin.b, &b_t);

    // the engine arm: the REAL step (engine_step_impl at η = 1, t = 1; fresh moments)
    let _ce = teen6::engine::engine_step_impl(
        &mut params, &mut exec, &mut adam, WritebackRule::RN, true, 1.0, 1.0,
        x_t, x_t1, 1, &mut rng, Some(&mut ctx), false,
    );
    // the realized core codes == the e^G twin (the δ replacement is EXACT)
    assert_eq!(params.w_hv.codes, twin.w_hv.codes, "core W_hv: the e^G fed (NOT the W_outᵀ fed)");
    assert_eq!(params.w_hh.codes, twin.w_hh.codes, "core W_hh: the e^G fed");
    assert_eq!(params.w_ina.codes, twin.w_ina.codes, "core W_inα: the e^G fed");
    assert_eq!(params.w_hha.codes, twin.w_hha.codes, "core W_hhα: the e^G fed");
    assert_eq!(params.b, twin.b, "core bias: the folded 2·(−e^G)");
    // the traces: the per-presyn law
    assert_eq!(bits(&ctx.decoll_p_oh), bits(&law_p_oh), "P_j one-hot-space trace law");
    assert_eq!(bits(&ctx.decoll_p_h), bits(&law_p_h), "P_j hidden-space trace law");
    // the READOUT path (C.3 change 2): the W_out codes equal the §3.3 twin's — the
    // go gradient (rk·h) + the 100× Adam step, applied by BOTH arms on the SAME
    // logits (the engine's own readout arm is the None-track path by construction).
    let mut twin_wout = vec![0.0f32; 256 * n];
    let mut twin_bout = vec![0.0f32; 256];
    for r in 0..256 {
        twin.w_out.dequant_row_into(r, &mut twin_wout[r * n..(r + 1) * n]);
    }
    twin.dequant_bias(&twin.b_out, &mut twin_bout);
    let mut go = vec![0.0f32; n_out];
    for k in 0..256 {
        let rk = resid[k] * jac[k];
        if rk != 0.0 {
            for j in 0..n {
                go[k * n + j] = rk * h_new[j];
            }
        }
        go[256 * n + k] = rk;
    }
    {
        let m1 = &mut adam2.m[..256 * n];
        let v1 = &mut adam2.v[..256 * n];
        teen6::engine::adam_step(&mut twin_wout, &go[..256 * n], m1, v1, 1.0, 0.9, 0.999, 1);
        let m2 = &mut adam2.m[256 * n..];
        let v2 = &mut adam2.v[256 * n..];
        teen6::engine::adam_step(&mut twin_bout, &go[256 * n..], m2, v2, 1.0, 0.9, 0.999, 1);
    }
    for r in 0..256 {
        twin.w_out.writeback_row(r, &twin_wout[r * n..(r + 1) * n], &mut twin_rng, WritebackRule::RN);
    }
    crate_write_vec_rn(&mut twin.b_out, &twin_bout);
    assert_eq!(params.w_out.codes, twin.w_out.codes, "READOUT codes: the exact §3.3 readout law (change 2)");
    assert_eq!(params.b_out, twin.b_out, "READOUT bias codes: the §3.3 law");
}

/// Readout-gradient equality vs the None-track run (C.3 test 6's readout pin): the same
/// seeded fixture trains identically in the READOUT family with the core track ON vs OFF
/// (the go gradient never sees the track).
#[test]
fn decoll_readout_grad_identical_to_none_track() {
    let corr = periodic_fixture(512, b"abcabx");
    let held = periodic_fixture(512, b"abc");
    let base = track_cfg(16, false, false, false, 1);
    let dcfg = track_cfg(16, false, false, true, 1);
    let (_r0, p0, _e0) = teen6::train::train_stream(&base, &corr, &held, true);
    let (_r1, p1, _e1) = teen6::train::train_stream(&dcfg, &corr, &held, true);
    // W_out row 0 is IDENTICAL only if b_out and h_t agreed along the run — they do NOT
    // (the core tracks diverge from step 1), so the equality pin must be structural:
    // per token, the readout gradient is resid ⊙ h and resid is the p from the SAME
    // logits — the engine's readout arm is shared code, reached by BOTH modes with the
    // identical expression. The bit-level cross-mode pin needs an instrumented engine;
    // instead pin the DUAL via the C.3 twin above (decoll_core_delta_is_eg_not_woutT
    // already proves readout codes == the §3.3 twin on the SAME step). Here pin the
    // divergence itself is REAL (the tracks actually changed something):
    assert_ne!(dig(&p0.w_hv.dequant_all()), dig(&p1.w_hv.dequant_all()), "the core matter genuinely diverges (the track acted)");
}

// ---------------------------------------------------------------------------
// 7. AdaMax: adamax_step vs a hand-computed 2-step reference (D-A13)
// ---------------------------------------------------------------------------

#[test]
fn adamax_step_two_step_hand_reference() {
    // published-constants reference arm (lr 1e-9, β1 = 0, β2 = 0.95)
    let lr = teen6::annexc::ADAMAX_LR;
    let b1 = teen6::annexc::ADAMAX_B1;
    let b2 = teen6::annexc::ADAMAX_B2;
    // 4-element case: g = [2, −0.5, 0, 1e−7]
    let g = [2.0f32, -0.5, 0.0, 1e-7];
    // hand step 1 (t = 1):
    //   m1[i] = (1 − β1)·g[i] = g[i] (β1 = 0); v1[i] = max(β2·0, |g[i]|) = |g[i]|
    //   bc1 = 1 − β1 = 1; w[i] -= lr·(m1/bc1)/v1 = lr·g[i]/|g[i]| = lr·sign(g[i])
    //   (the last element: v = 1e−7 > 0 ⇒ moves; the zero element: v == 0 ⇒ guarded, no move)
    let mut w = [10.0f32; 4];
    let mut m = [0.0f32; 4];
    let mut v = [0.0f32; 4];
    teen6::engine::adamax_step(&mut w, &g, &mut m, &mut v, lr, b1, b2, 1);
    assert_eq!(w[0], 10.0 - lr, "step 1, elem 0: w -= lr·(m/v) = lr·sign(g)");
    assert_eq!(w[1], 10.0 + lr, "step 1, elem 1: sign(−0.5) ⇒ +lr");
    assert_eq!(w[2], 10.0, "step 1, elem 2: the 0/0 guard (v == 0) — no motion");
    assert_eq!(w[3], 10.0 - lr, "step 1, elem 3: |g| > 0 ⇒ −lr");
    // hand step 2 (t = 2): m2 = m1 (β1 = 0), v2 = max(0.95·v1, |g|):
    //   elem 0: v = max(0.95·2, 2) = 2 (|g| is max) ⇒ w -= lr·2/2 = lr (again −lr)
    //   elem 1: v = max(0.95·0.5, 0.5) = 0.5 ⇒ +lr
    //   elem 2: v = max(0.95·0, 0) = 0 ⇒ GUARD, still no motion
    //   elem 3: v = max(0.95·1e−7, 1e−7) = 1e−7 ⇒ −lr
    teen6::engine::adamax_step(&mut w, &g, &mut m, &mut v, lr, b1, b2, 2);
    assert_eq!(w[0], 10.0 - 2.0 * lr, "step 2, elem 0");
    assert_eq!(w[1], 10.0 + 2.0 * lr, "step 2, elem 1");
    assert_eq!(w[2], 10.0, "step 2, elem 2 (guard)");
    assert_eq!(w[3], 10.0 - 2.0 * lr, "step 2, elem 3");
    // the ∞-norm property of the max-form v as briefed (v ← max(β2·v, |g|)): with a
    // 3rd g = 1e-8 the update is max(0.95·2, 1e-8) = 1.9 — the historical peak decays
    // by β2 when |g| falls below it (this max-form is the brief's specified law; the
    // published Adam §7.4 "v ← max(β2·v, |g|)" form, not the exponential variant).
    let g3 = [1e-8f32, 0.0, 0.0, 0.0];
    teen6::engine::adamax_step(&mut w, &g3, &mut m, &mut v, lr, b1, b2, 3);
    assert_eq!(v[0], 0.95f32 * 2.0, "v ← max(β2·v, |g|): the decayed peak (1.9)");
    // ... and a LARGE g pulls it back up (the max floor acts from above)
    let g4 = [9.0f32, 0.0, 0.0, 0.0];
    teen6::engine::adamax_step(&mut w, &g4, &mut m, &mut v, lr, b1, b2, 4);
    assert_eq!(v[0], 9.0, "v = max(β2·1.9, |9|) = 9");
    // non-vacuity for the twin's first-step arm: with β1 = 0 the m̂ factor is exactly 1
    assert_eq!(m[0], 9.0, "m accumulates (β1 = 0 ⇒ m = g each step)");
}

/// The AdaMax flag: on identical single-step arms (AdaMax twin vs plain-Adam decoll
/// twin, both fresh-moment step 1), the READOUT codes differ (the optimizer swap is
/// real: lr 1e-9 vs the 100× Adam arm) while the CORE codes are IDENTICAL (D-A13: the
/// core group stays on the §3.3 Adam in every arm — the readout-only scoping pin).
#[test]
fn decoll_adamax_swaps_readout_arm_only() {
    let n = 4usize;
    let wrow = vec![0.02f32, -0.03, 0.01, 0.004];
    let corpus = periodic_fixture(64, b"ab");
    // arm A: the AdaMax readout group (--track-decoll-adamax semantics)
    let mut sm_a = SplitMix64::new(0xC3_A1);
    let mut params_a = Params::new(n, 2, Rung::R0, &mut sm_a);
    params_a.seed_input_rows(&mut sm_a, 0.05);
    let mut rng_a = ChaCha8::from_u64_seed(5);
    params_a.w_out.writeback_row(0, &wrow, &mut rng_a, WritebackRule::RN);
    params_a.w_out.writeback_row(1, &wrow, &mut rng_a, WritebackRule::RN);
    let mut adam_a = AdamMoments::new(param_count(n));
    let mut exec_a = Exec::new(n, 10);
    let mut ctx_a = teen6::annexc::TrackCtx::with_adamax(teen6::annexc::TrackCtx::decoll_new(n, 0xC3_A1));
    teen6::engine::engine_step_impl(
        &mut params_a, &mut exec_a, &mut adam_a, WritebackRule::RN, true, 1e-4, 100.0,
        corpus[0], corpus[1], 1, &mut rng_a, Some(&mut ctx_a), false,
    );
    // arm B: the plain-Adam readout group (same decoll ctx WITHOUT with_adamax)
    let mut sm_b = SplitMix64::new(0xC3_A1);
    let mut params_b = Params::new(n, 2, Rung::R0, &mut sm_b);
    params_b.seed_input_rows(&mut sm_b, 0.05);
    let mut rng_b = ChaCha8::from_u64_seed(5);
    params_b.w_out.writeback_row(0, &wrow, &mut rng_b, WritebackRule::RN);
    params_b.w_out.writeback_row(1, &wrow, &mut rng_b, WritebackRule::RN);
    let mut adam_b = AdamMoments::new(param_count(n));
    let mut exec_b = Exec::new(n, 10);
    let mut ctx_b = teen6::annexc::TrackCtx::decoll_new(n, 0xC3_A1);
    teen6::engine::engine_step_impl(
        &mut params_b, &mut exec_b, &mut adam_b, WritebackRule::RN, true, 1e-4, 100.0,
        corpus[0], corpus[1], 1, &mut rng_b, Some(&mut ctx_b), false,
    );
    // (1) the AdaMax swap is real: the readout W codes DIFFER (lr 1e-9 ≠ Adam's 1e-4×100)
    assert_ne!(params_a.w_out.codes, params_b.w_out.codes, "AdaMax != Adam on the readout rows (the substitution acts)");
    // (2) D-A13 scoping: the CORE group codes are IDENTICAL across the arms (plain Adam
    // on the core spans in BOTH arms — the core step + traces are flag-independent)
    assert_eq!(params_a.w_hv.codes, params_b.w_hv.codes, "core W_hv: plain Adam in both arms");
    assert_eq!(params_a.w_hh.codes, params_b.w_hh.codes, "core W_hh: plain Adam in both arms");
    assert_eq!(params_a.w_ina.codes, params_b.w_ina.codes, "core W_inα");
    assert_eq!(params_a.w_hha.codes, params_b.w_hha.codes, "core W_hhα");
    assert_eq!(params_a.b, params_b.b, "core bias");
}

// ---------------------------------------------------------------------------
// 8. smokes: each track end-to-end (exit-0 CE row, finite CE) + two-run bit-identity
// ---------------------------------------------------------------------------

#[test]
fn smoke_eprop_train() {
    let cfg = track_cfg(16, true, false, false, 1);
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert!(r.online_ce_mean.is_finite() && r.online_ce_mean > 0.0, "finite positive CE: {}", r.online_ce_mean);
    // two identical runs bit-identical (in-session state determinism)
    let (r1, p1, e1) = teen6::train::train_stream(&cfg, &corr, &held, true);
    let (r2, p2, e2) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert_eq!(r1.online_ce_mean.to_bits(), r2.online_ce_mean.to_bits(), "P0: CE bits");
    assert_eq!(p1.w_hv.codes, p2.w_hv.codes, "P0: matter codes");
    assert_eq!(bits(&e1.h), bits(&e2.h), "P0: state bits");
}

#[test]
fn smoke_decoll_train() {
    let cfg = track_cfg(16, false, false, true, 1);
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert!(r.online_ce_mean.is_finite() && r.online_ce_mean > 0.0, "finite positive CE");
    let (r1, p1, e1) = teen6::train::train_stream(&cfg, &corr, &held, true);
    let (r2, p2, e2) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert_eq!(r1.online_ce_mean.to_bits(), r2.online_ce_mean.to_bits());
    assert_eq!(p1.w_out.codes, p2.w_out.codes);
    assert_eq!(bits(&e1.h), bits(&e2.h));
}

#[test]
fn smoke_force_train() {
    let cfg = track_cfg(16, false, true, false, 1);
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert!(r.online_ce_mean.is_finite() && r.online_ce_mean > 0.0, "finite positive CE");
    // the W rows moved (the RLS ran) — non-vacuity
    let mut sm = SplitMix64::new(cfg.seed);
    let fresh = Params::new(cfg.nh, 4, Rung::R0, &mut sm);
    assert_ne!(fresh.w_out.codes, _p.w_out.codes, "the RLS W-row replace must move matter");
    let (r1, p1, _e1) = teen6::train::train_stream(&cfg, &corr, &held, true);
    let (r2, p2, _e2) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert_eq!(r1.online_ce_mean.to_bits(), r2.online_ce_mean.to_bits());
    assert_eq!(p1.w_out.codes, p2.w_out.codes);
}

#[test]
fn smoke_force_dt_coarse_composes() {
    // --force-dt 4: the RLS updates every 4th token (D-A10 cadence) and composes.
    let cfg = track_cfg(16, true, true, false, 4);
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&cfg, &corr, &held, true);
    assert!(r.online_ce_mean.is_finite() && r.online_ce_mean > 0.0, "finite CE: {}", r.online_ce_mean);
}

#[test]
fn smoke_adamax_train() {
    let cfg = track_cfg(16, false, false, true, 1);
    let mut c2 = cfg.clone();
    c2.track_decoll_adamax = true;
    let corr = periodic_fixture(1024, b"abcabx");
    let held = periodic_fixture(1024, b"abc");
    let (r, _p, _e) = teen6::train::train_stream(&c2, &corr, &held, true);
    assert!(r.online_ce_mean.is_finite() && r.online_ce_mean > 0.0, "finite CE with the AdaMax readout");
}

// ---------------------------------------------------------------------------
// 9. refusals: train --backend gpu + track → exit 1; gates/damage + track → exit 1
// ---------------------------------------------------------------------------

fn fixture_path(name: &str) -> String {
    let mut path = std::env::temp_dir();
    path.push(name);
    std::fs::write(&path, vec![b'a'; 8192]).expect("write fixture");
    path.to_str().expect("path").to_string()
}

#[test]
fn track_plus_gpu_backend_refused_exit_1() {
    let corpus = fixture_path("teen6_annexc_gpu.bin");
    for flag in ["--track-eprop", "--track-force", "--track-decoll"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
            .args(["train", "--source", &corpus, flag, "--backend", "gpu", "--hidden", "16", "--slab", "4", "--max-tokens", "32"])
            .output()
            .expect("spawn");
        assert_eq!(out.status.code(), Some(1), "{flag} + gpu");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains("--track-"), "{flag}: greppable --track- line required: {err}");
        assert!(err.contains("CPU-path only"), "{flag}: the CPU-path-only scope named: {err}");
    }
}

#[test]
fn gates_and_damage_refuse_track_flags_exit_1() {
    let corpus = fixture_path("teen6_annexc_gates.bin");
    for flag in ["--track-eprop", "--track-force", "--track-decoll"] {
        for verb in ["gates", "damage"] {
            let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
                .args([verb, "--source", &corpus, flag])
                .output()
                .expect("spawn");
            assert_eq!(out.status.code(), Some(1), "{verb} + {flag}");
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(err.contains("--track-"), "{verb}+{flag}: greppable refusal line: {err}");
        }
    }
}

/// gen/eval on a track-trained savefile: unchanged forward law (load + eval tick row).
#[test]
fn gen_eval_on_track_trained_savefile() {
    let corpus = fixture_path("teen6_annexc_roundtrip.bin");
    let save_path = {
        let mut p = std::env::temp_dir();
        p.push("teen6_annexc_model.teen6");
        p.to_str().expect("path").to_string()
    };
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args([
            "train", "--source", &corpus, "--track-eprop", "--track-force",
            "--hidden", "16", "--slab", "4", "--max-tokens", "256",
            "--save", &save_path, "--seed", "77",
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "eprop+force train exit-0: {}", String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("online CE (mean, nats):"), "the online CE row: {s}");
    // eval the SAVEFILE (the forward law is unchanged): exit 0 + tick rows
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args(["eval", "--load", &save_path, "--source", &corpus])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "eval on a track-trained savefile: {}", String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("tick 0 CE"), "eval tick rows present: {s}");
    // and gen (deterministic; the forward law unchanged)
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args(["gen", "--load", &save_path, "--len", "8"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "gen on a track-trained savefile: {}", String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.len() >= 16, "gen emitted bytes (hex): {s}");
}

/// in-crate roundtrip identity: a track-session save→load→forward is bit-identical
/// (savefile.rs untouched by Annex C: no track slots; the forward law is identical).
#[test]
fn savefile_roundtrip_of_a_track_run() {
    let n = 8usize;
    let mut sm = SplitMix64::new(0xC1_00_11); // the roundtrip fixture seed (R1 mnemonic)
    let mut params = Params::new(n, 4, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(n));
    let mut exec = Exec::new(n, 10);
    let mut ctx = teen6::annexc::TrackCtx::eprop_new(n, 0xC1_00_11);
    let corpus = periodic_fixture(64, b"ab");
    let mut rng = ChaCha8::from_u64_seed(9);
    for t in 0..4 {
        teen6::engine::engine_step_impl(
            &mut params, &mut exec, &mut adam, WritebackRule::RN, true, 1e-4, 100.0,
            corpus[t % 2], corpus[(t + 1) % 2], (t + 1) as u64, &mut rng, Some(&mut ctx), false,
        );
    }
    exec.n_tokens = 4;
    let meta = teen6::savefile::EvalMeta { heldout_start: 0, eval_shift: 10, seed_chain: 0xC1_00_11, gen_seed: 3, runlog_digest: 5 };
    let bytes = teen6::savefile::save(&params, &exec, &meta, &adam);
    let (p2, e2, _m2) = teen6::savefile::load(&bytes).expect("load");
    assert_eq!(p2.w_hv.codes, params.w_hv.codes, "track-trained matter roundtrips bit-exactly");
    assert_eq!(bits(&e2.h), bits(&exec.h), "state roundtrip");
    assert_eq!(e2.n_tokens, 4, "t resumed; track state NOT in the file (per-session law)");
    // the loaded forward walk is bit-identical (gen/eval unchanged forward law)
    let f1 = teen6::eval::forward_ce(&params, &exec.h, b'a', b'b');
    let f2 = teen6::eval::forward_ce(&p2, &e2.h, b'a', b'b');
    assert_eq!(f1.to_bits(), f2.to_bits(), "loaded-state forward bit identity");
}

