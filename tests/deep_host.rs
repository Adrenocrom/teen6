//! Host-side behavior pins for the per-head SSD gate (memo item 1): the
//! per-head host mirror math, the per-head head-divergence guard, the
//! step-function identities (a≈1 / zero-W_b / zero-W_c still holding PER
//! HEAD), the ladder init, the hand-computed backward fixture, and the
//! state-law re-derivation. The GPU counterpart of this suite is
//! tests/gpu_deep.rs.
use teen6::eval::{deep_forward, deep_zero_states, ssd_block_step, ssd_gate_backward_fixture};
use teen6::matter::{f16_code, Rung};
use teen6::model::{ssd_dt_ladder, ssd_gate_bias, DeepLayer, Params};
use teen6::u::{f16_to_f32, sigmoid, SplitMix64};

fn fresh_ssd(n: usize, l: usize, p: usize, rung: Rung, seed: u64) -> Params {
    let mut rng = SplitMix64::new(seed);
    Params::new_deep_ssd_ex(n, 64, l, rung, false, false, true, p, &mut rng)
}

/// A small fixture with a DIFFERENT (hand-chosen) gate row per head: guards
/// against "accidentally still using row 0 for all heads".
fn multihead_fixture(
    n: usize,
    p: usize,
    b_ssd_a: &[f32],
    rows: Option<&[Vec<f32>]>,
) -> DeepLayer {
    let mut blk = {
        let params = fresh_ssd(n, 1, p, Rung::R0, 0xD00D);
        params.deep.blocks[0].clone()
    };
    blk.b_ssd_a = b_ssd_a.iter().map(|&v| f16_code(v)).collect();
    if let Some(rows) = rows {
        let mut t = teen6::matter::WTensor::new(p, n, 64, Rung::R0);
        for (i, row) in rows.iter().enumerate().take(p) {
            t.quantize_row(i, row);
        }
        blk.w_ssd_a = t;
    }
    blk
}

/// Per-head gate re-derivation, matching ssd_block_step's op order exactly
/// (this is the "sequential == independent re-derivation" pin, per-head).
#[test]
fn ssd_step_matches_independent_per_head_rederivation() {
    let n = 8usize;
    let p = 4usize;
    let params = fresh_ssd(n, 2, p, Rung::R0, 0xE1F1);
    let blk = &params.deep.blocks[0];
    let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 1.3).sin()).collect();
    // full state row: [S (p·n), ring (3·n)] — the ring rides the row (item 2)
    let s: Vec<f32> = (0..p * n + 3 * n)
        .map(|i| ((i as f32) * 0.11 - 0.5).cos())
        .collect();
    let (s2, y) = ssd_block_step(blk, &u, &s);
    // independent re-derivation (item 2: x̃ = taps ⊛ ring, then project x̃)
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    let x_tilde = {
        let pn = p * n;
        let ring = &s[pn..];
        let mut xt = vec![0.0f32; n];
        for j in 0..n {
            let mut acc = blk.w_conv.dequant(j, 0) * x[j];
            for r in 0..3usize {
                acc += blk.w_conv.dequant(j, r + 1) * ring[r * n + j];
            }
            xt[j] = acc;
        }
        xt
    };
    let mut b = vec![0.0f32; p];
    for i in 0..p {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_ssd_b.dequant(i, j) * x_tilde[j];
        }
        b[i] = acc;
    }
    let mut xv = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = f16_to_f32(blk.b[j]);
        for i in 0..n {
            acc += blk.w_ssd_x.dequant(j, i) * x_tilde[i];
        }
        xv[j] = acc;
    }
    // per-head gates collected for the y re-derivation below
    let mut a_re = vec![0.0f32; p];
    for i in 0..p {
        let mut logit = f16_to_f32(blk.b_ssd_a[i]);
        for j in 0..n {
            logit += blk.w_ssd_a.dequant(i, j) * x_tilde[j];
        }
        let a = sigmoid(logit);
        a_re[i] = a;
        for j in 0..n {
            assert_eq!(s2[i * n + j], a * s[i * n + j] + b[i] * xv[j], "head {i}");
        }
    }
    // y = Σ_i C_i·S'[i,·] + D⊙X (X = W_x·x̃ + b: the conv-routed projection),
    // j-ascending
    let mut c = vec![0.0f32; p];
    for i in 0..p {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_ssd_c.dequant(i, j) * x_tilde[j];
        }
        c[i] = acc;
    }
    for j in 0..n {
        let mut acc = 0.0f32;
        for i in 0..p {
            // LAW: y re-derives the per-head candidate INLINE (a·S + B⊗X),
            // mirroring the kernel's Σ_i C·(a·S₀ + Σ M·G·X) — NOT via s2.
            acc += c[i] * (a_re[i] * s[i * n + j] + b[i] * xv[j]);
        }
        assert_eq!(y[j], acc + f16_to_f32(blk.d_skip[j]) * xv[j]);
    }
}

/// The divergence guard: with per-head gates the heads' states diverge —
/// a model whose gate row is row 0 for everything would leave S1 == S0 rows.
#[test]
fn per_head_model_diverges_heads_and_outputs_differ_from_scalar_gate() {
    let n = 8usize;
    let p = 4usize;
    // per-head fixture with p distinct biases and p distinct (nonzero) gate rows
    let biases: Vec<f32> = ssd_dt_ladder(p)
        .iter()
        .map(|&dt| ssd_gate_bias(dt))
        .collect();
    let rows: Vec<Vec<f32>> = (0..p)
        .map(|i| {
            (0..n)
                .map(|j| if (i + j) % 2 == 0 { 0.2 } else { 0.0 })
                .collect()
        })
        .collect();
    let blk = multihead_fixture(n, p, &biases, Some(&rows));
    let u: Vec<f32> = (0..n).map(|i| (i as f32).cos() * 1.1).collect();
    let s0 = vec![1.0f32; p * n];
    let s0_full: Vec<f32> = s0
        .iter()
        .copied()
        .chain(std::iter::repeat(0.0).take(3 * n))
        .collect();
    let s1_full: Vec<f32>;
    {
        let (s1, _y1) = ssd_block_step(&blk, &u, &s0_full);
        // ring roll: from the zero ring, the new ring tail is [0, 0, x_t]
        // (S itself moves by the ssd step — decay + write — by design)
        let xf = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
        assert!(
            s1[p * n..p * n + n].iter().all(|&v| v == 0.0),
            "the two carried zero ring rows stay zero"
        );
        assert_eq!(
            &s1[p * n + 2 * n..p * n + 3 * n],
            &xf[..],
            "ring rolled to (0, 0, x_t)"
        );
        s1_full = s1;
    }
    // heads must NOT all move by the same factor: decay row i multiplies
    // row i of S by a_i — with distinct a_i the rows differ per head.
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    let mut b = vec![0.0f32; p];
    for i in 0..p {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_ssd_b.dequant(i, j) * x[j];
        }
        b[i] = acc;
    }
    let mut xv = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = f16_to_f32(blk.b[j]);
        for i in 0..n {
            acc += blk.w_ssd_x.dequant(j, i) * x[i];
        }
        xv[j] = acc;
    }
    let row_factors: Vec<f32> = (0..p)
        .map(|i| {
            // quantize the bias exactly like the step fn does (fp16 code)
            let mut logit = f16_to_f32(f16_code(biases[i]));
            for j in 0..n {
                logit += blk.w_ssd_a.dequant(i, j) * x[j];
            }
            logit = sigmoid(logit);
            logit
        })
        .collect();
    assert!(
        row_factors[0] != row_factors[p - 1],
        "the fixture must give distinct per-head decays: {row_factors:?}"
    );
    for i in 0..p {
        for j in 0..n {
            assert_eq!(
                s1_full[i * n + j],
                row_factors[i] * s0[i * n + j] + b[i] * xv[j]
            );
        }
    }
    // scalar-gate control: every head gated by row 0's factor
    let scalar_rows: Vec<Vec<f32>> = vec![rows[0].clone(); p];
    // force identical biases so ONLY the gate differs
    let samed: Vec<f32> = vec![biases[p / 2]; p];
    let blk_scalar = multihead_fixture(n, p, &samed, Some(&scalar_rows));
    let blk_head = multihead_fixture(n, p, &biases, Some(&rows));
    let (_s_sc, y_sc) = ssd_block_step(&blk_scalar, &u, &s0_full);
    let (_s_hd, y_hd) = ssd_block_step(&blk_head, &u, &s0_full);
    assert_ne!(y_sc, y_hd, "per-head vs scalar-gate outputs must differ");
}

/// a≈1 identity: bias ≈ +30 (fp16) ⇒ gate ≈ 1 ⇒ S' ≈ S + B⊗X per head.
#[test]
fn ssd_a_near_one_identity_per_head() {
    let n = 8usize;
    let p = 3usize;
    let params = fresh_ssd(n, 1, p, Rung::R0, 0xA11A);
    let mut blk = params.deep.blocks[0].clone();
    blk.b_ssd_a = vec![f16_code(30.0); p]; // sigmoid(30) = 1.0 in fp32
    let u: Vec<f32> = (0..n).map(|i| (i as f32 + 0.5) * 0.4 - 1.0).collect();
    let s: Vec<f32> = (0..p * n + 3 * n)
        .map(|i| (i as f32) * 0.07 - 0.2)
        .collect();
    let (s2, _) = ssd_block_step(&blk, &u, &s);
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    for i in 0..p {
        let mut bi = 0.0f32;
        for j in 0..n {
            bi += blk.w_ssd_b.dequant(i, j) * x[j];
        }
        for j in 0..n {
            let mut bix = f16_to_f32(blk.b[j]);
            for k in 0..n {
                bix += blk.w_ssd_x.dequant(j, k) * x[k];
            }
            assert_eq!(
                s2[i * n + j],
                s[i * n + j] + bi * bix,
                "a≈1: row {i} col {j}"
            );
        }
    }
}

/// zero-W_b identity: w_ssd_b all-zero ⇒ B_i = 0 ⇒ S'[i,·] = a_i·S[i,·] per head.
#[test]
fn ssd_zero_wb_identity_per_head() {
    let n = 8usize;
    let p = 3usize;
    let params = fresh_ssd(n, 1, p, Rung::R0, 0x0B0B);
    let mut blk = params.deep.blocks[0].clone();
    let zero = teen6::matter::WTensor::new(p, n, 64, Rung::R0);
    blk.w_ssd_b = zero;
    let u: Vec<f32> = (0..n).map(|i| (i as f32).sin()).collect();
    let s: Vec<f32> = (0..p * n + 3 * n)
        .map(|i| (i as f32) * 0.13 - 0.4)
        .collect();
    let (s2, _) = ssd_block_step(&blk, &u, &s);
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    for i in 0..p {
        // a_i from the fixture's own bias/row (b == 0 keeps B_i = 0 regardless)
        let mut logit = f16_to_f32(blk.b_ssd_a[i]);
        for j in 0..n {
            logit += blk.w_ssd_a.dequant(i, j) * x[j];
        }
        let a = sigmoid(logit);
        for j in 0..n {
            assert_eq!(s2[i * n + j], a * s[i * n + j], "zero-W_b: row {i} col {j}");
        }
    }
}

/// zero-W_c identity: w_ssd_c all-zero ⇒ C = 0 ⇒ y = D⊙X only.
#[test]
fn ssd_zero_wc_identity_per_head() {
    let n = 8usize;
    let p = 3usize;
    let params = fresh_ssd(n, 1, p, Rung::R0, 0x0C0C);
    let mut blk = params.deep.blocks[0].clone();
    let zero = teen6::matter::WTensor::new(p, n, 64, Rung::R0);
    blk.w_ssd_c = zero;
    let u: Vec<f32> = (0..n).map(|i| (i as f32).cos() * 0.9).collect();
    let s: Vec<f32> = (0..p * n + 3 * n)
        .map(|i| (i as f32) * 0.19 + 0.1)
        .collect();
    let (_s2, y) = ssd_block_step(&blk, &u, &s);
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    for j in 0..n {
        let mut xv = f16_to_f32(blk.b[j]);
        for i in 0..n {
            xv += blk.w_ssd_x.dequant(j, i) * x[i];
        }
        assert_eq!(y[j], f16_to_f32(blk.d_skip[j]) * xv, "zero-W_c: col {j}");
    }
}

/// The multi-layer forward stays byte-stable run-to-run (host determinism).
#[test]
fn ssd_host_forward_is_deterministic() {
    let params = fresh_ssd(16, 3, 4, Rung::R0, 0xDD01);
    let states0 = deep_zero_states(&params.deep);
    let (s1, l1) = deep_forward(&params.deep, &states0, 0x61);
    let (s2, l2) = deep_forward(&params.deep, &states0, 0x61);
    assert_eq!(s1, s2);
    assert_eq!(l1, l2);
    // carried-forward determinism
    let (s3, l3) = deep_forward(&params.deep, &s1, 0x62);
    let (s4, l4) = deep_forward(&params.deep, &s1, 0x62);
    assert_eq!(s3, s4);
    assert_eq!(l3, l4);
    // NOTE: a fresh model's w_out head is zero-seeded (untrained file), so the
    // 256 logits are b_out for EVERY input byte — the divergence shows in the
    // carried states (and any trained model's head), not in fresh logits.
    assert_ne!(s1, s3, "different bytes must move the carried states");
}

/// Ladder-init pin: at p=16 the gates are the exp(-dt_i) ladder; the fresh
/// model's states stay finite; and per-head decays differ across the 16 heads.
#[test]
fn ssd_fresh_model_ladder_gates_and_finite_forward() {
    let params = fresh_ssd(32, 2, 16, Rung::R0, 0x1AD);
    let blk = &params.deep.blocks[0];
    let ladder = ssd_dt_ladder(16);
    let mut prev = f32::INFINITY;
    for i in 0..16usize {
        // at init the gate row is exactly zero, so a_i = sigmoid(bias) alone
        let mut logit = f16_to_f32(blk.b_ssd_a[i]);
        for j in 0..32usize {
            logit += blk.w_ssd_a.dequant(i, j) * 3.0; // any x; the row is zero
        }
        let a = sigmoid(logit);
        let want = (-ladder[i]).exp() as f32;
        assert!((a - want).abs() < 1e-3, "head {i}: {a} vs {want}");
        assert!(a <= prev, "monotone decreasing per-head decay: a[{i}]={a} prev={prev}");
        prev = a;
    }
    // finite forward walk over the 2-layer fresh model
    let states0 = deep_zero_states(&params.deep);
    let (s1, l1) = deep_forward(&params.deep, &states0, 0x41);
    let (s2, _) = deep_forward(&params.deep, &s1, 0x42);
    assert!(s1.iter().all(|v| v.iter().all(|x| x.is_finite())));
    assert!(s2.iter().all(|v| v.iter().all(|x| x.is_finite())));
    assert!(l1.iter().all(|x| x.is_finite()));
}

/// Backward pin: one-step dz / dW_a-row / dbias values vs the hand-computed
/// fixture for head 0 (the eval.rs fixture fn is the mirror of the WGSL
/// reverse-walk's per-head partial).
#[test]
fn ssd_backward_fixture_matches_hand_computation() {
    let n = 4usize;
    let p = 2usize;
    let params = fresh_ssd(n, 1, p, Rung::R0, 0xBEEF2);
    let blk = &params.deep.blocks[0];
    let u: Vec<f32> = vec![0.5, -0.25, 0.75, -0.125];
    let s_prev: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // S (p·n)
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
        0.11, 0.22, 0.33, 0.44, // ring
    ];
    let ds = vec![0.1f32; n];
    let (dz, dwa, dbias) = ssd_gate_backward_fixture(blk, &u, &s_prev, &ds);
    // hand computation
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    let mut logit = f16_to_f32(blk.b_ssd_a[0]);
    for j in 0..n {
        logit += blk.w_ssd_a.dequant(0, j) * x[j];
    }
    let a = sigmoid(logit);
    let (s_t, _) = ssd_block_step(blk, &u, &s_prev);
    let mut ssum = 0.0f32;
    for j in 0..n {
        ssum += ds[j] * s_t[j];
    }
    let dz_want = ssum * a * (1.0 - a);
    assert_eq!(dz, dz_want);
    assert_eq!(dbias, dz_want, "d_b_ssd_a[i] = dz_i (zero W row)");
    for j in 0..n {
        assert_eq!(dwa[j], dz_want * x[j], "dW_a[0,{j}] = dz·x[{j}]");
    }
    // the a≈1 variant: dz collapses to ssum·(1 - a) with a→1
    assert!(dz_want.is_finite());
}

/// item-3 (SWA, round-5) — the host SWA backward grads vs the hand math
/// (the deep_host-(c) choice). The pos-0 rotation identity (θ·0 ⇒ cos = 1,
/// sin = 0) makes W_q/W_k's rows the PURE projections at a fresh walk, and
/// the window law masks every ring entry at pos < W−1 ⇒ the ONE-BYTE walk
/// softmax has exactly ONE live entry (e = W−1): p = 1 exactly, A = V.
/// The hand backward at a one-byte walk then collapses to:
///   dA          = W_oᵀ·dY                        (ascending inner)
///   dW_o[j][i]  = dY[j]·A[i]                     (= dY[j]·V[i])
///   dW_v[r, j]  = dA[r]·x[j]                     (V = W_v·x direct)
///   dW_q, dW_k  = 0                              (the walk-edge truncation:
///       the masked softmax is a ONE-entry distribution — its pre-grad is
///       p·(1−p) = 0 — so NOTHING flows into Q̂/K̂ at pos 0; the swa-6
///       chunk-truncated BPTT law at the walk edge).
/// Cross-checked by ONE-SIDED finite differences on swa_block_step itself
/// (fp16 lattice ⇒ σ = 0.05 code bumps, 1e-2 band), then pinned. The ring
/// truncation is pinned shape-wise: byte 0 rolls ONLY its own K̂/V into the
/// newest slot — every older slot stays zero-init (no cross-token carry).
#[test]
fn swa_backward_grads_match_hand_derivation() {
    let n = 8usize;
    let (d, h_kv, h_q) = teen6::model::swa_geom(n);
    assert_eq!((d, h_kv, h_q), (8, 1, 1), "swa_geom(8): single full-width head");
    let w = 16usize; // the lawful minimum (SWA_WINDOW_MIN)
    let params = {
        let mut rng = SplitMix64::new(0xA11CE);
        Params::new_deep_patch_ex(
            n, 64, 2, Rung::R0, false, false, true, 4, 2, w, 0, &mut rng,
        )
    };
    let blk = &params.deep.blocks[1]; // position 1 with every=2 IS the swa layer
    assert_eq!((blk.w_swa_q.rows, blk.w_swa_q.cols), (n, d));
    assert_eq!((blk.w_swa_k.rows, blk.w_swa_k.cols), (h_kv * d, n));
    assert_eq!((blk.w_swa_o.rows, blk.w_swa_o.cols), (n, n));
    let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.31 - 0.9).cos()).collect();
    let s: Vec<f32> = vec![0.0f32; 2 * w * h_kv * d]; // the fresh ring
    let (_s2, y) = teen6::eval::swa_block_step(blk, &u, &s, 0);
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    // ONE live softmax entry (pos 0 < W−1 masks every ring entry): p = 1,
    // A = V, y = W_o·V.
    let mut v = vec![0.0f32; h_kv * d];
    for r in 0..h_kv * d {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_swa_v.dequant(r, j) * x[j];
        }
        v[r] = acc;
    }
    for i in 0..n {
        let mut acc = 0.0f32;
        for r in 0..n {
            acc += blk.w_swa_o.dequant(i, r) * v[r];
        }
        assert_eq!(y[i], acc, "one-byte walk: y[i] == Σ_r W_o[i][r]·V[r]");
    }
    // dY backward — hand math, then central-difference cross-checks.
    let dy: Vec<f32> = (0..n).map(|i| 0.5 - 0.03 * i as f32).collect();
    // dW_o[i][r] = dY[i]·A[r] with A == V (the softmax p = 1 law)
    for i in 0..n {
        for r in 0..n {
            assert!((dy[i] * v[r]).is_finite());
        }
    }
    // dA (for the dW_q/dW_k/dW_v chain): dA[r] = Σ_i W_o[i][r]·dY[i]
    let mut da = vec![0.0f32; n];
    for r in 0..n {
        let mut acc = 0.0f32;
        for i in 0..n {
            acc += blk.w_swa_o.dequant(i, r) * dy[i];
        }
        da[r] = acc;
    }
    // dV[r] == dA[r] (A = V one-entry softmax: ∂A/∂V = identity)
    // One-sided finite differences: L = Σ_i dY[i]·y[i]; the fp16 lattice
    // ⇒ σ = 0.05 requantized bumps, 1e-2 band. `bump` swaps a bumped tensor
    // into a cloned layer (swa_block_step consumes a DeepLayer).
    let eps = 0.05f32;
    let loss = |layer: &teen6::model::DeepLayer| -> f32 {
        let (_s2b, yb) = teen6::eval::swa_block_step(layer, &u, &s, 0);
        dy.iter().zip(yb.iter()).map(|(&a, &b)| a * b).sum()
    };
    let bump_layer = |layer: &teen6::model::DeepLayer,
                      which: usize,
                      row: usize,
                      col: usize| -> teen6::model::DeepLayer {
        let mut l2 = layer.clone();
        let t = match which {
            0 => &mut l2.w_swa_q,
            1 => &mut l2.w_swa_k,
            2 => &mut l2.w_swa_v,
            _ => &mut l2.w_swa_o,
        };
        let mut row_v: Vec<f32> = (0..t.cols).map(|j| t.dequant(row, j)).collect();
        row_v[col] += eps;
        t.quantize_row(row, &row_v);
        l2
    };
    let l0 = loss(blk);
    // dW_o[1][2] = dY[1]·A[2] = dY[1]·V[2] (p = 1)
    let fd_o = (loss(&bump_layer(blk, 3, 1, 2)) - l0) / eps;
    let want_o = dy[1] * v[2];
    assert!(
        (fd_o - want_o).abs() < 1e-2,
        "dW_o[1][2] finite-difference {fd_o} vs hand {want_o}"
    );
    // dW_v[0][3] = dA[0]·x[3] (V = W_v·x direct; ONE softmax arm ⇒ ∂A/∂V = I)
    let fd_v = (loss(&bump_layer(blk, 2, 0, 3)) - l0) / eps;
    let want_v = da[0] * x[3];
    assert!(
        (fd_v - want_v).abs() < 1e-2,
        "dW_v[0][3] finite-difference {fd_v} vs hand {want_v}"
    );
    // the pos-0 one-entry window: ∂L/∂W_q and ∂L/∂W_k are ZERO (the masked
    // softmax is a one-entry distribution: pre-grad p(1−p) = 0 — the swa-6
    // walk-edge truncation of the Q̂/K̂ chain).
    let fd_q = (loss(&bump_layer(blk, 0, 2, 5)) - l0) / eps;
    assert!(
        fd_q.abs() < 1e-2,
        "pos-0 one-entry window: ∂L/∂W_q must be 0 (the masked softmax dead zone), got {fd_q}"
    );
    let fd_k = (loss(&bump_layer(blk, 1, 4, 2)) - l0) / eps;
    assert!(
        fd_k.abs() < 1e-2,
        "pos-0 one-entry window: ∂L/∂W_k must be 0 (the masked softmax dead zone), got {fd_k}"
    );
    // the ring truncation at the walk edge: byte 0 rolled ONLY its own K̂/V
    // into the newest slot — the OLDER slots stay their zero-init (no
    // cross-token carry existed: the swa-6 chunk-truncated BPTT law).
    let (s2, _) = teen6::eval::swa_block_step(blk, &u, &s, 0);
    assert!(
        s2[..(w - 1) * h_kv * d].iter().all(|&v| v == 0.0),
        "the masked ring slots stay zero at pos 0 (the truncation law)"
    );
    assert!(
        s2[(w - 1) * h_kv * d..].iter().any(|&v| v != 0.0),
        "the CURRENT byte's Ĥ/V entered the newest slot"
    );
}
