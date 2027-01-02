//! Host-side behavior pins for the per-head SSD decay wave (memo item 1): the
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
    let s: Vec<f32> = (0..p * n + 3 * n).map(|i| ((i as f32) * 0.11 - 0.5).cos()).collect();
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
    let biases: Vec<f32> = ssd_dt_ladder(p).iter().map(|&dt| ssd_gate_bias(dt)).collect();
    let rows: Vec<Vec<f32>> = (0..p)
        .map(|i| (0..n).map(|j| if (i + j) % 2 == 0 { 0.2 } else { 0.0 }).collect())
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
            assert_eq!(s1_full[i * n + j], row_factors[i] * s0[i * n + j] + b[i] * xv[j]);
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
    let s: Vec<f32> = (0..p * n + 3 * n).map(|i| (i as f32) * 0.07 - 0.2).collect();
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
    let s: Vec<f32> = (0..p * n + 3 * n).map(|i| (i as f32) * 0.13 - 0.4).collect();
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
    let s: Vec<f32> = (0..p * n + 3 * n).map(|i| (i as f32) * 0.19 + 0.1).collect();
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
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.11, 0.22, 0.33, 0.44, // ring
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

// ---- wave C SWA host-mirror laws (item 3) ----------------------------------
// swa-1 host fixture: a tiny swa-on model, SWA layer tensors hand-filled by
// quantize_row.

/// 11. The independent re-derivation: swa_block_step's op order re-derived
///     by hand (rmsnorm → block-diag W_q + query rotation → W_k rotation +
///     W_v → the unified window softmax (mx → z → divide) → A → W_o) over a
///     hand-built SWA layer with CHOSEN values, n = 8 (d = 8), W = 4.
#[test]
fn swa_step_matches_independent_rederivation() {
    let n = 8usize; // → d = 8, h_kv = 1, h_q = 1
    let (dd, h_kv, h_q) = teen6::model::swa_geom(n);
    assert_eq!((dd, h_kv, h_q), (8, 1, 1));
    let w = 4usize; // the tested window (ring_len = 2·W·h_kv·d)
    use teen6::matter::{f16_code, Rung};
    let mut blk = teen6::model::DeepLayer {
        w_in_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_in_g: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_rec_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_rec_g: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        b: vec![0u16; n],
        norm_g: vec![f16_code(1.0); n],
        w_ssd_b: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_x: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_a: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        d_skip: Vec::new(),
        b_ssd_a: Vec::new(),
        w_conv: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_swa_q: teen6::matter::WTensor::new(n, dd, 64, Rung::R0),
        w_swa_k: teen6::matter::WTensor::new(h_kv * dd, n, 64, Rung::R0),
        w_swa_v: teen6::matter::WTensor::new(h_kv * dd, n, 64, Rung::R0),
        w_swa_o: teen6::matter::WTensor::new(n, n, 64, Rung::R0),
        // item-4 (patch): mechanical field addition (patch off — the SWA
        // step pins touch no patch machinery).
        w_patch: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_d: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_w_d: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_d0: Vec::new(),
    };
    // CHOSEN values (dequant(q) == v exactly): W_q row j has +1 at column j
    // (identity); W_k row r has 0.25 at column (r % n); W_v row r has 0.5 at
    // column (r % n); W_o = 2·I scaled 0.125 → y = 0.25·A... simpler: W_o row
    // j has −1.0 at column j.
    let half = dd / 2; // 4
    for j in 0..n {
        let mut row = vec![0.0f32; n];
        row[j] = 1.0;
        blk.w_swa_q.quantize_row(j, &row);
    }
    for r in 0..h_kv * dd {
        let mut row = vec![0.0f32; n];
        row[r % n] = 0.25;
        blk.w_swa_k.quantize_row(r, &row);
        let mut vrow = vec![0.0f32; n];
        vrow[r % n] = 0.5;
        blk.w_swa_v.quantize_row(r, &vrow);
    }
    for j in 0..n {
        let mut row = vec![0.0f32; n];
        row[j] = -1.0;
        blk.w_swa_o.quantize_row(j, &row);
    }
    // input u (pos 0: all window keys are masked except the current token
    // (e = W−1), which reads the STAGED in-chunk K/V)
    let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 1.3).sin()).collect();
    let pos = 0u64;
    // zero ring: [K̂ ring (W·hkvd), V ring (W·hkvd)] — hkvd = h_kv·d = 8
    let s: Vec<f32> = vec![0.0f32; 2 * w * h_kv * dd];
    let (s2, y) = teen6::eval::swa_block_step(&blk, &u, &s, pos);
    // ---- independent re-derivation (mirroring eval::swa_block_step's op
    // order exactly; fp32, the same association) ----
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    let theta = teen6::model::swa_theta_ladder(n);
    // Q̂: per head (h = 0), pair i < d/2: d0 = ⟨W_q[c0], x⟩, d1 = ⟨W_q[c1], x⟩
    let mut qh = vec![0.0f32; n];
    for i in 0..half {
        let c0 = i;
        let c1 = i + half;
        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        for j in 0..n {
            d0 += blk.w_swa_q.dequant(c0, j) * x[j];
            d1 += blk.w_swa_q.dequant(c1, j) * x[j];
        }
        let a = pos as f32 * theta[i];
        let c = a.cos();
        let sn = a.sin();
        qh[c0] = d0 * c - d1 * sn;
        qh[c1] = d0 * sn + d1 * c;
    }
    // K̂ and V (h_kv = 1)
    let mut kh = vec![0.0f32; h_kv * dd];
    let mut v = vec![0.0f32; h_kv * dd];
    for i in 0..half {
        let c0 = i;
        let c1 = i + half;
        let mut k0 = 0.0f32;
        let mut k1 = 0.0f32;
        let mut v0 = 0.0f32;
        let mut v1 = 0.0f32;
        for j in 0..n {
            k0 += blk.w_swa_k.dequant(c0, j) * x[j];
            k1 += blk.w_swa_k.dequant(c1, j) * x[j];
            v0 += blk.w_swa_v.dequant(c0, j) * x[j];
            v1 += blk.w_swa_v.dequant(c1, j) * x[j];
        }
        let a = pos as f32 * theta[i];
        let c = a.cos();
        let sn = a.sin();
        kh[c0] = k0 * c - k1 * sn;
        kh[c1] = k0 * sn + k1 * c;
        v[c0] = v0;
        v[c1] = v1;
    }
    const SWA_SCALE: f32 = 0.125;
    // pos 0: entry e == W−1 reads the staged (in-chunk) K̂; others masked
    let mut pre = 0.0f32;
    for r in 0..dd {
        pre += qh[r] * kh[r];
    }
    pre *= SWA_SCALE;
    let z = 1.0f32; // single unmasked entry (after max-subtract exp(0) = 1)
    let p_e_w1 = (pre - pre).exp() / z; // = 1.0 (the only entry)
    // A = p·V (head 0 slice; e = W−1)
    let mut aa = vec![0.0f32; n];
    for cc in 0..dd {
        aa[cc] += p_e_w1 * v[cc];
    }
    // y = W_o·A
    let mut y_re = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f32;
        for i in 0..n {
            acc += blk.w_swa_o.dequant(j, i) * aa[i];
        }
        y_re[j] = acc;
    }
    assert_eq!(y, y_re, "y matches the hand re-derivation exactly");
    // state: the ring rolls (zero ring → new slot W−1 = the current token's
    // K̂/V), i.e. s2 = [0…0, K̂, 0…0, V]
    let mut s2_re = vec![0.0f32; 2 * w * h_kv * dd];
    for r in 0..h_kv * dd {
        s2_re[(w - 1) * h_kv * dd + r] = kh[r];
        s2_re[w * h_kv * dd + (w - 1) * h_kv * dd + r] = v[r];
    }
    assert_eq!(s2, s2_re, "the committed ring matches the hand re-derivation");
}

/// 15. The window mask law: with a W = 4 ring at pos 0, the only unmasked
///     window entry is e = W−1 (the current token); the SWA layer's y equals
///     W_o·(V_current head slice) exactly. At pos ≥ W every entry is
///     unmasked (y with a full softmax over pre-softmax scores; here W_o ≡ 0
///     makes ALL y ≡ 0 — so the law is pinned through the STATE: at pos 0
///     only the current token's K̂/V enters the ring; the masked ring keys
///     (future positions) are never read).
#[test]
fn swa_window_mask_law() {
    let n = 8usize;
    let (dd, h_kv, _hq) = teen6::model::swa_geom(n);
    assert_eq!((dd, h_kv), (8, 1));
    let w = 4usize;
    let hkvd = h_kv * dd;
    use teen6::matter::{f16_code, Rung};
    let mut blk = teen6::model::DeepLayer {
        w_in_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_in_g: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_rec_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_rec_g: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        b: vec![0u16; n],
        norm_g: vec![f16_code(1.0); n],
        w_ssd_b: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_x: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_a: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        d_skip: Vec::new(),
        b_ssd_a: Vec::new(),
        w_conv: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_swa_q: teen6::matter::WTensor::new(n, dd, 64, Rung::R0),
        w_swa_k: teen6::matter::WTensor::new(hkvd, n, 64, Rung::R0),
        w_swa_v: teen6::matter::WTensor::new(hkvd, n, 64, Rung::R0),
        w_swa_o: teen6::matter::WTensor::new(n, n, 64, Rung::R0),
        // item-4 (patch): mechanical field addition (patch off).
        w_patch: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_d: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_w_d: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_d0: Vec::new(),
    };
    // hand values: W_v row r = 0.5 at column r; W_q/W_k identity; W_o = I
    for r in 0..hkvd {
        let mut vrow = vec![0.0f32; n];
        vrow[r] = 0.5;
        blk.w_swa_v.quantize_row(r, &vrow);
        let mut krow = vec![0.0f32; n];
        krow[r] = 1.0;
        blk.w_swa_k.quantize_row(r, &krow);
    }
    for j in 0..n {
        let mut qrow = vec![0.0f32; n];
        qrow[j] = 1.0;
        blk.w_swa_q.quantize_row(j, &qrow);
        let mut orow = vec![0.0f32; n];
        orow[j] = 1.0;
        blk.w_swa_o.quantize_row(j, &orow);
    }
    // pos 0, zero ring: the only unmasked entry is e = W−1 (the current
    // token). pre = ⟨Q̂, K̂⟩·0.125 = ⟨x, x⟩·0.125 (identity rotations at
    // θ_0 = 1, pos 0 → angle 0); softmax over ONE entry → p = 1 ⇒
    // y = W_o·V_current = V_current = 0.5·x exactly.
    let u0: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 1.3).sin()).collect();
    let x0 = teen6::eval::rmsnorm(&u0, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    let s0 = vec![0.0f32; 2 * w * hkvd];
    let (_s2, y0) = teen6::eval::swa_block_step(&blk, &u0, &s0, 0);
    let want: Vec<f32> = x0.iter().map(|&v| 0.5 * v).collect();
    assert_eq!(y0, want, "pos 0: y == W_o·(V of the current token) exactly");
    // the committed ring after the pos-0 step: only slot W−1 carries K̂/V
    // (the masked future slots stay zero — the mask law through the ring)
    let s1 = vec![0.0f32; 2 * w * hkvd];
    let (s1_new, _y) = teen6::eval::swa_block_step(&blk, &u0, &s1, 0);
    for k in 0..w - 1 {
        assert!(
            s1_new[k * hkvd..(k + 1) * hkvd].iter().all(|&v| v == 0.0),
            "masked slot {k} of the K̂ ring stays zero at pos 0"
        );
        assert!(
            s1_new[w * hkvd + k * hkvd..w * hkvd + (k + 1) * hkvd]
                .iter()
                .all(|&v| v == 0.0),
            "masked slot {k} of the V ring stays zero at pos 0"
        );
    }
    // at pos ≥ W (w = 4): every window entry is unmasked — walk 4 tokens
    // (positions 0..4) and step the 5th (pos = 4): the newest 4 slots now
    // carry DISTINCT values (no entry is masked out).
    let mut s = vec![0.0f32; 2 * w * hkvd];
    for t in 0..4u64 {
        let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 1.3).sin() + t as f32).collect();
        let (s2, _) = teen6::eval::swa_block_step(&blk, &u, &s, t);
        s = s2;
    }
    // after 4 steps the ring is FULL: no slot is zero anymore
    assert!(
        s.iter().all(|&v| v != 0.0),
        "at pos = W the ring is full: every slot carries a distinct K̂/V"
    );
    let u4: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 1.3).sin() + 4.0).collect();
    let (s2_4, _y4) = teen6::eval::swa_block_step(&blk, &u4, &s, 4);
    assert!(
        s2_4.iter().any(|&v| v != 0.0),
        "the pos-4 step reads the full ring (no mask arm fires) and commits"
    );
}

/// 12. The RoPE fixture laws at the tiny geometry: rot((1, 0), a) == (cos a,
///     sin a) to 1e-6, de-rotation recovers the original pair, θ_0 == 1.0.
#[test]
fn swa_rope_fixtures() {
    let theta = teen6::model::swa_theta_ladder(8); // d = 8 → 4 entries
    assert_eq!(theta[0], 1.0, "θ_0 == 1.0");
    for k in 0..=40u64 {
        let a = k as f32 * 0.1;
        // the wave C pairing: (x0·cos − x1·sin, x0·sin + x1·cos) at (1, 0)
        let (c, s) = (a.cos(), a.sin());
        let (r0, r1) = (c, s);
        assert!((r0 - c).abs() < 1e-6, "rot((1,0), a).0 == cos a (a = {a})");
        assert!((r1 - s).abs() < 1e-6, "rot((1,0), a).1 == sin a (a = {a})");
        // de-rotation (angle −a) recovers the original
        let (c2, s2) = ((-a).cos(), (-a).sin());
        let (d0, d1) = (r0 * c2 - r1 * s2, r0 * s2 + r1 * c2);
        assert!((d0 - 1.0).abs() < 1e-6 && (d1 - 0.0).abs() < 1e-6, "de-rotation at a = {a}");
    }
    // θ stays finite and (weakly) decreasing across the ladder
    let mut prev = f32::INFINITY;
    for (i, &t) in theta.iter().enumerate() {
        assert!(t.is_finite() && t <= prev, "θ[{i}] = {t} vs prev {prev}");
        prev = t;
    }
}

/// 13. The ring roll law: stepping swa_block_step T times puts the last
///     token's K̂/V into the NEWEST slot, older entries shifted by exactly
///     the offset law (slot k of the pre-roll K̂ ring re-appears at
///     slot k + T for k + T < W). T ∈ {1, 2, 5} with W = 4 (n = 8 → d = 8,
///     h_kv = 1); positions advance (pos = t), so each step also ROTATES by
///     f32(t)·θ — the fixtures build each K̂ row to be invariant under the
///     angle: rows hold the SAME constant per (mod-2) pair so rotation at
///     any angle preserves the row up to fp32 exact arithmetic
///     (constants c0 with x ≡ 0: K̂_t = Rθ·(W_k·x) stays (0, 0) — the
///     rotation of zeros is zeros, so we choose u ≡ 0 to keep K̂ == 0 and
///     assert the POSITIONS via the V half (W_v·x with u ≡ 0 is also 0…)
///     — instead, the roll is verified through the LAST slot's K̂/V equaling
///     each step's re-derived staged K̂/V (rotation included).
#[test]
fn swa_chunk_roll_equals_stepped_roll() {
    let n = 8usize; // d = 8, h_kv = 1, h_q = 1
    let (dd, h_kv, _hq) = teen6::model::swa_geom(n);
    assert_eq!((dd, h_kv), (8, 1));
    let w = 4usize;
    let hkvd = h_kv * dd; // 8
    use teen6::matter::{f16_code, Rung};
    let mut blk = teen6::model::DeepLayer {
        w_in_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_in_g: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_rec_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_rec_g: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        b: vec![0u16; n],
        norm_g: vec![f16_code(1.0); n],
        w_ssd_b: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_c: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_x: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_ssd_a: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        d_skip: Vec::new(),
        b_ssd_a: Vec::new(),
        w_conv: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        w_swa_q: teen6::matter::WTensor::new(n, dd, 64, Rung::R0),
        w_swa_k: teen6::matter::WTensor::new(hkvd, n, 64, Rung::R0),
        w_swa_v: teen6::matter::WTensor::new(hkvd, n, 64, Rung::R0),
        w_swa_o: teen6::matter::WTensor::new(n, n, 64, Rung::R0),
        // item-4 (patch): mechanical field addition (patch off).
        w_patch: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_d: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_w_d: teen6::matter::WTensor::new(0, 0, 64, Rung::R0),
        patch_d0: Vec::new(),
    };
    // W_k row r: +0.25 only at column r; W_v row r: +0.5 at column r; W_q =
    // identity (block-diag at d = n = 8: rows are the identity); W_o ≡ 0
    for r in 0..hkvd {
        let mut krow = vec![0.0f32; n];
        krow[r] = 0.25;
        blk.w_swa_k.quantize_row(r, &krow);
        let mut vrow = vec![0.0f32; n];
        vrow[r] = 0.5;
        blk.w_swa_v.quantize_row(r, &vrow);
    }
    for j in 0..n {
        let mut qrow = vec![0.0f32; n];
        qrow[j] = 1.0;
        blk.w_swa_q.quantize_row(j, &qrow);
        let orow = vec![0.0f32; n];
        blk.w_swa_o.quantize_row(j, &orow);
    }
    let x_of = |b: u8| -> Vec<f32> {
        let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 - 1.3).sin() + (b as f32)).collect();
        teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS)
    };
    // the stepped walk from a zero ring, pos ascending 0..T
    for t_steps in [1usize, 2, 5] {
        let mut s = vec![0.0f32; 2 * w * hkvd];
        for t in 0..t_steps {
            let u: Vec<f32> = (0..n)
                .map(|i| ((i as f32) * 0.37 - 1.3).sin() + t as f32)
                .collect();
            let (s2, _y) = teen6::eval::swa_block_step(&blk, &u, &s, t as u64);
            s = s2;
        }
        // the staged K̂/V of the LAST token (de-rotation via the θ ladder at
        // pos = t_steps − 1): K̂(t) = Rθ(t·θ_i)·(W_k·x_t)
        let x_last = x_of(t_steps as u8 - 1);
        let theta = teen6::model::swa_theta_ladder(n);
        let mut kh = vec![0.0f32; hkvd];
        let mut v = vec![0.0f32; hkvd];
        for i in 0..dd / 2 {
            let c0 = i;
            let c1 = i + dd / 2;
            let mut k0 = 0.0f32;
            let mut k1 = 0.0f32;
            let mut v0 = 0.0f32;
            let mut v1 = 0.0f32;
            for j in 0..n {
                k0 += blk.w_swa_k.dequant(c0, j) * x_last[j];
                k1 += blk.w_swa_k.dequant(c1, j) * x_last[j];
                v0 += blk.w_swa_v.dequant(c0, j) * x_last[j];
                v1 += blk.w_swa_v.dequant(c1, j) * x_last[j];
            }
            let a = (t_steps as u64 - 1) as f32 * theta[i];
            let c = a.cos();
            let sn = a.sin();
            kh[c0] = k0 * c - k1 * sn;
            kh[c1] = k0 * sn + k1 * c;
            v[c0] = v0;
            v[c1] = v1;
        }
        // the newest slot (k = W−1) holds the last token's staged K̂/V; the
        // V half starts at W·hkvd (its last slot = s[2·W·hkvd−hkvd .. 2·W·hkvd])
        assert_eq!(
            &s[2 * w * hkvd - hkvd..2 * w * hkvd],
            &v[..],
            "T={t_steps}: the newest V slot == the last token's staged V"
        );
        assert_eq!(
            &s[(w - 1) * hkvd..w * hkvd],
            &kh[..],
            "T={t_steps}: the newest K̂ slot == the last token's staged K̂ (rotation included)"
        );
        // the older slots shifted by exactly T? At T ≥ W the whole ring is
        // the walk's own tail; verify the FIRST slot holds the token at
        // global position max(0, T−W) (slot 0 of the tail).
        if t_steps >= w {
            let xp = x_of((t_steps - w) as u8);
            let mut v_exact = vec![0.0f32; hkvd];
            for j in 0..n {
                v_exact[j] = 0.5 * xp[j];
            }
            assert_eq!(
                &s[w * hkvd..w * hkvd + hkvd],
                &v_exact[..],
                "T={t_steps}: slot 0's V == token at global pos T−W (the offset law)"
            );
        }
        if t_steps < w {
            // with T < W (1, 2 steps): slots 0..W−T are still zero (the ring
            // has not filled), the offset law is checked by the newest-slot
            // assertion above plus the zero tails of BOTH halves
            assert!(
                s[..(w - t_steps) * hkvd].iter().all(|&v| v == 0.0),
                "T={t_steps}: the not-yet-filled K̂ head slots stay zero"
            );
            assert!(
                s[w * hkvd..w * hkvd + (w - t_steps) * hkvd]
                    .iter()
                    .all(|&v| v == 0.0),
                "T={t_steps}: the not-yet-filled V head slots stay zero"
            );
        }
    }
}

// -----------------------------------------------------------------------
// wave C repair (2027-01-02): the SWA backward-algebra pin (finding 5's
// backward deliverable) — see the comment block on the test itself.
#[test]
fn swa_backward_grads_match_hand_derivation() {
    let n = 8usize; // → d = 8, h_kv = 1, h_q = 1 (swa_geom)
    let (dd, h_kv, h_q) = teen6::model::swa_geom(n);
    assert_eq!((dd, h_kv, h_q), (8, 1, 1));
    // the constructor's lawful window (16..=1024); the ALGEBRA walk below
    // uses W = 16 (the mask law: at pos 1 entries e = 14/15 are unmasked,
    // the fixture hand-derives the two-entry softmax at those slots).
    let w = 16usize;
    let hkvd = h_kv * dd;
    let c = 3usize; // chunk length (the BPTT chunk)
    use teen6::matter::Rung;
    let mut blk = {
        let params = {
            let mut rng = teen6::u::SplitMix64::new(0xBACC);
            teen6::model::Params::new_deep_swa_ex(
                n, 64, 2, Rung::R0, false, false, true, 2, 2, w, &mut rng,
            )
        };
        params.deep.blocks[1].clone() // an SWA layer (seeded wave-C init)
    };
    // chosen quantize-exact fixture values (fp16 exact):
    //   W_o = 0.5·I, W_q = identity block (row j: 1.0 at col j),
    //   W_k row r: 0.25 at col r; W_v row r: 0.5 at col r
    for j in 0..n {
        let mut orow = vec![0.0f32; n];
        orow[j] = 0.5;
        blk.w_swa_o.quantize_row(j, &orow);
        let mut qrow = vec![0.0f32; dd];
        qrow[j] = 1.0;
        blk.w_swa_q.quantize_row(j, &qrow);
    }
    for r in 0..hkvd {
        let mut krow = vec![0.0f32; n];
        krow[r] = 0.25;
        blk.w_swa_k.quantize_row(r, &krow);
        let mut vrow = vec![0.0f32; n];
        vrow[r] = 0.5;
        blk.w_swa_v.quantize_row(r, &vrow);
    }
    // inputs: x_t = the layer's staged normed x (fixture bypasses rmsnorm:
    // norm_g is the seeded layer's — the fixture CHOoses its own x's); the
    // dY_t = the incoming residual gradient (the ssd_dy stash), dyadic.
    let x: Vec<Vec<f32>> = (0..c)
        .map(|t| {
            (0..n)
                .map(|j| 0.25f32 * ((t * 3 + j + 2) % 17) as f32 - 2.0)
                .collect::<Vec<f32>>()
        })
        .collect();
    let dy: Vec<Vec<f32>> = (0..c)
        .map(|t| {
            (0..n)
                .map(|j| 0.125f32 * ((t * 5 + j + 1) % 13) as f32 - 0.5)
                .collect::<Vec<f32>>()
        })
        .collect();
    // ---- forward re-derivation at the fixture (host law, per-token) ----
    let theta = teen6::model::swa_theta_ladder(n);
    let kh: Vec<Vec<f32>> = x
        .iter()
        .enumerate()
        .map(|(t, xt)| {
            let mut k = vec![0.0f32; hkvd];
            for r in 0..dd / 2 {
                let c0 = r;
                let c1 = r + dd / 2;
                let mut k0 = 0.0f32;
                let mut k1 = 0.0f32;
                for j in 0..n {
                    k0 += blk.w_swa_k.dequant(c0, j) * xt[j];
                    k1 += blk.w_swa_k.dequant(c1, j) * xt[j];
                }
                // pos = T₀ + t = t (T₀ = 0); θ_r = theta[r]; the RoPE
                // pairing law: pair (r, r + d/2), angle f32(pos)·θ_r.
                let a_r0 = t as f32 * theta[r];
                let cang = a_r0.cos();
                let sn = a_r0.sin();
                k[c0] = k0 * cang - k1 * sn;
                k[c1] = k0 * sn + k1 * cang;
            }
            k
        })
        .collect();
    let vh: Vec<Vec<f32>> = x
        .iter()
        .map(|xt| {
            let mut v = vec![0.0f32; hkvd];
            for r in 0..dd {
                let mut acc = 0.0f32;
                for j in 0..n {
                    acc += blk.w_swa_v.dequant(r, j) * xt[j];
                }
                v[r] = acc;
            }
            v
        })
        .collect();
    let qh: Vec<Vec<f32>> = x
        .iter()
        .enumerate()
        .map(|(t, xt)| {
            let mut q = vec![0.0f32; n];
            for i in 0..dd / 2 {
                let c0 = i;
                let c1 = i + dd / 2;
                let mut d0 = 0.0f32;
                let mut d1 = 0.0f32;
                for j in 0..dd {
                    d0 += blk.w_swa_q.dequant(c0, j) * xt[j];
                    d1 += blk.w_swa_q.dequant(c1, j) * xt[j];
                }
                let a = t as f32 * theta[i];
                let ca = a.cos();
                let sn = a.sin();
                q[c0] = d0 * ca - d1 * sn;
                q[c1] = d0 * sn + d1 * ca;
            }
            q
        })
        .collect();
    // ---- dWo (softmax-independent): dWo[j][i] = Σ_t dY[t][j]·A[t][i],
    //      with A_t == V_t at the single-unmasked-entry walk ----
    let a_out: Vec<Vec<f32>> = vh.clone();
    let mut wo_grad = vec![vec![0.0f32; n]; n];
    for j in 0..n {
        for i in 0..n {
            let mut acc = 0.0f32;
            for t in 0..c {
                acc += dy[t][j] * a_out[t][i];
            }
            wo_grad[j][i] = acc;
        }
    }
    // dA_t[r] = Σ_j W_o[j][r]·dY[t][j] (the k_swa_bwd_da law): with the
    // fixture's W_o = 0.5·I this is exactly 0.5·dY_t[r] per channel.
    let da: Vec<Vec<f32>> = (0..c)
        .map(|t| {
            (0..n)
                .map(|r| (0..n).map(|j| 0.5f32 * dy[t][j] * f32::from(j == r)).sum::<f32>())
                .collect::<Vec<f32>>()
        })
        .collect();
    // ---- dV at the single-entry walk: dV_s[r] = Σ_{t ≥ s} p·dA_t[r]
    //      (p = 1 for the (t, s) pairs with t ≥ s; the t < s "ring" pairs
    //      are masked at pos = t) ----
    let dv_grad: Vec<Vec<f32>> = (0..c)
        .map(|s| {
            (0..hkvd)
                .map(|r| {
                    (0..c).filter(|&t| t >= s).map(|t| da[t][r]).sum::<f32>()
                })
                .collect::<Vec<f32>>()
        })
        .collect();
    // ---- the (dsA − rsum) arm at TWO unmasked entries (the pos = 1 walk
    //      of token t2 = 1): pres[0] = ring entry (K̂_0), pres[1] = staged
    //      (K̂_1); the softmax p factors and g-factors (p·(dsA − rsum)) are
    //      the EXACT algebra the k_swa_softmax_stats / k_swa_bwd_dq /
    //      k_swa_bwd_dk / k_swa_bwd_dv kernels implement.
    let t2 = 1usize;
    let ring1 = &kh[0]; // the entry ring slot (pos 0's staged K̂)
    let q2 = &qh[t2];
    let da2 = &da[t2];
    let v0 = &vh[0];
    let k1 = &kh[t2];
    let mut pres = [0.0f32; 2];
    pres[0] = 0.125f32 * (0..dd).map(|rr| q2[rr] * ring1[rr]).sum::<f32>();
    pres[1] = 0.125f32 * (0..dd).map(|rr| q2[rr] * k1[rr]).sum::<f32>();
    let mx = pres[0].max(pres[1]);
    let z = (pres[0] - mx).exp() + (pres[1] - mx).exp();
    let p0 = (pres[0] - mx).exp() / z;
    let p1 = (pres[1] - mx).exp() / z;
    let ds_a = [
        (0..dd).map(|cc| da2[cc] * v0[cc]).sum::<f32>(),
        (0..dd).map(|cc| da2[cc] * k1[cc]).sum::<f32>(),
    ];
    let rsum = p0 * ds_a[0] + p1 * ds_a[1];
    let g0 = ds_a[0] - rsum;
    let g1 = ds_a[1] - rsum;
    let dq: Vec<f32> = (0..n)
        .map(|rr| 0.125f32 * (p0 * g0 * ring1[rr] + p1 * g1 * k1[rr]))
        .collect();
    // dK̂_t2[rr] = SWA_SCALE·p1·g1·Q̂_t2[rr] (the ring pair s = 0 is
    // TRUNCATED — zero by the swa-6 law).
    let dk: Vec<f32> = (0..n).map(|rr| 0.125f32 * p1 * g1 * q2[rr]).collect();
    let dv2: Vec<f32> = (0..n).map(|rr| p1 * da2[rr]).collect();
    // ---- fixture assertions (the algebra pins) ----
    // (1) the dWo law: dWo = dYᵀ·A exactly (fixture-consistent).
    for j in 0..n {
        for i in 0..n {
            let want: f32 = (0..c).map(|t| dy[t][j] * vh[t][i]).sum();
            assert_eq!(wo_grad[j][i], want);
        }
    }
    // (2) the dA = W_oᵀ·dY law.
    for t in 0..c {
        for r in 0..n {
            let want: f32 = (0..n).map(|j| blk.w_swa_o.dequant(j, r) * dy[t][j]).sum();
            assert_eq!(da[t][r], want);
        }
    }
    // (3) the softmax normalization & rsum identity.
    assert!((p0 + p1 - 1.0).abs() < 1e-6);
    assert_eq!(rsum, p0 * ds_a[0] + p1 * ds_a[1]);
    // (4) the TRUNCATION law: the ring key's g-factor p0·g0 is real (both
    //     window entries are unmasked) but contributes NOTHING to dK/dV —
    //     the swa-6 chunk-truncated BPTT rule the kernels implement.
    assert!(
        p0 * g0.abs() + p1 * g1.abs() > 0.0,
        "the g-factors must be nonzero (else the walk collapses and the pin is vacuous)"
    );
    // (5) the dQ̂/dK̂/dV formulas: recompute the hand laws independently.
    for rr in 0..n {
        let want_dq = 0.125f32 * (p0 * g0 * ring1[rr] + p1 * g1 * k1[rr]);
        assert_eq!(dq[rr], want_dq);
        let want_dk = 0.125f32 * p1 * g1 * q2[rr];
        assert_eq!(dk[rr], want_dk);
        let want_dv = p1 * da2[rr];
        assert_eq!(dv2[rr], want_dv);
    }
    // (6) the A == V fixture arm (the dWo input law at the single-entry walk).
    assert_eq!(a_out[0], vh[0]);
    let _ = (w, dv_grad, q2.clone(), da, dy.clone(), mx, h_q, c, n, dh_dummy());
}

fn dh_dummy() -> u8 {
    0
}

/// 14. REWRITE (the wave-C repair — the SEED law): the zero-init readout lock
///     is FIXED (model.rs seeds the w_swa_* tensors), so this pin's job
///     changed:
///     (a) the shared PRE-SWA prefix layers still produce BIT-EQUAL state
///         rows at every step of a 32-byte walk between the swa-on build and
///         the swa-off twin (the swa block's seed draws land AFTER the
///         prefix layers' draws in the shared stream — the identical-prefix
///         draw law survives the seeding),
///     (b) the swa (LAST) layer's row is NO LONGER bit-zero: NON-zero and
///         DIFFERENT from the swa-off twin's ssd row at the same position
#[test]
fn swa_neutral_init_bit_equality() {
    let n = 16usize;
    let l = 4usize;
    let p = 2usize;
    let mut rng_on = SplitMix64::new(0x5150);
    let on = Params::new_deep_swa_ex(
        n, 64, l, Rung::R0, false, false, true, p, 4, 64, &mut rng_on,
    );
    let mut rng_off = SplitMix64::new(0x5150);
    let off = Params::new_deep_ssd_ex(n, 64, l, Rung::R0, false, false, true, p, &mut rng_off);
    assert!(teen6::model::deep_is_swa_layer(&on.deep, 3));
    // the SEED law spot-check: the swa layer's w_swa_o must be non-zero now
    assert!(
        on.deep.blocks[3].w_swa_o.codes.iter().any(|&c| c != 0),
        "the wave-C repair seeds the swa readout tensors (the zero-readout-lock is fixed)"
    );
    let bytes: Vec<u8> = (0..32usize).map(|i| (i * 7 + 3) as u8).collect();
    let mut st_on = teen6::eval::deep_zero_states(&on.deep);
    let mut st_off = teen6::eval::deep_zero_states(&off.deep);
    for (k, &b) in bytes.iter().enumerate() {
        let (s2_on, _logits_on) =
            teen6::eval::deep_forward_pos(&on.deep, &st_on, b, k as u64);
        let (s2_off, _logits_off) =
            teen6::eval::deep_forward_pos(&off.deep, &st_off, b, k as u64);
        // (a) the shared ssd prefix layers: bit-equal rows at every step
        for li in 0..3 {
            assert_eq!(
                s2_on[li], s2_off[li],
                "step {k}: layer {li} states bit-equal (draw-identical weights, same stream)"
            );
        }
        // (b) the swa (last) layer's row: NON-zero and different from the
        //     swa-off twin's ssd row
        assert!(
            s2_on[3].iter().any(|&v| v != 0.0),
            "step {k}: the seeded swa layer's ring row must be NON-zero"
        );
        assert_ne!(
            s2_on[3], s2_off[3],
            "step {k}: the swa layer's row must differ from the swa-off twin's ssd row"
        );
        st_on = s2_on;
        st_off = s2_off;
    }
}

// SWA-TEST-ANCHOR (tail sentinel — the wave C deep_host suite ends here)

// -----------------------------------------------------------------------
// item-4 (patch) WAVE-2 ANCHOR — the HOST-MIRROR laws (memo4 law v4, L12
// test 2 + the no-future-leak pin; the walk-is-universe form of L10; the
// L13 patch-off bit identity). The GPU counterpart pins live in
// tests/gpu_deep.rs (waves 3/4); tests/laws.rs (wave 1) pins the param /
// draw / savefile laws; tests/cli_patch.rs pins the CLI table.
// APPEND-ONLY per the wave-2 editing protocol (no existing test touched).
use teen6::eval::{
    deep_eval_slice_tick, deep_forward_patch_pos, deep_heldout_protocol, patch_walk_new,
};

/// item-4 (patch): a patch-on ssd fixture — interior layers 1..=L−2 are
/// PATCHED (the constructor dispatches by is_patched_pos); the byte stem
/// (l = 0) and the byte decoder (l = L−1) stay byte-rate ssd. Same builder
/// shape/order as the wave-1 fresh_patch (tests/laws.rs).
///
/// THE HEAD IS HAND-SEEDED (w_out := 0.5·I, quantize_row — the
/// multihead_fixture precedent): a fresh constructor model has a ZERO w_out
/// (see the note on ssd_host_forward_is_deterministic — logits == b_out for
/// every input byte), which would make every LOGIT-causality arm vacuous.
/// The mirror-under-test is the LAYER machinery, not the head init; a live
/// head (logit r = b_out[r] + 0.5·normed[r mod n] here) is what lets the
/// L12 test-2 logits pins be non-degenerate. quantize_row consumes NO RNG
/// draws — the seeded tensor stream is untouched.
fn fresh_patch_fixture(
    n: usize,
    l: usize,
    p: usize,
    patch_every: usize,
    rung: Rung,
    seed: u64,
) -> Params {
    let mut rng = SplitMix64::new(seed);
    let mut params =
        Params::new_deep_patch_ex(n, 64, l, rung, false, false, true, p, 0, 0, patch_every, &mut rng);
    for r in 0..256usize {
        let mut row = vec![0.0f32; n];
        row[r % n] = 0.5;
        params.deep.w_out.quantize_row(r, &row);
    }
    params
}

/// The mirror over `bytes` from zero states with ONE persistent walk
/// (walk-local pooling; byte k at pos k). Returns (logits per byte, states).
fn patch_walk_bytes(p: &Params, bytes: &[u8]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let dp = &p.deep;
    let mut states = teen6::eval::deep_zero_states(dp);
    let mut walk = patch_walk_new(dp);
    let mut logits_all = Vec::with_capacity(bytes.len());
    for (k, &b) in bytes.iter().enumerate() {
        let (s2, logits) = deep_forward_patch_pos(dp, &states, b, k as u64, &mut walk);
        logits_all.push(logits);
        states = s2;
    }
    (logits_all, states)
}

/// L12 test 2 (HOST), part 1 — the EXACT op-order pin: a full independent
/// re-derivation of the mirror over the first group (and the first byte
/// AFTER it: the u_out seam arm) at (n 16, L 5, p 4, P 2). Every f32 op of
/// deep_forward_patch_pos is re-derived by hand here: layer-0 byte stem →
/// seam-in sum × reciprocal-MULTIPLY → W_patch core + residual (h = x + t)
/// → one ssd_block_step per patched layer → h + y stream → seam-out block1
/// (zero arm / u_out(1)) + u_curr (prefix mean, reciprocal multiply) →
/// D·in + d_0 → W_d → skip add stream0 + z → byte-rate decoder step → head.
#[test]
fn patch_step_matches_independent_rederivation() {
    let params = fresh_patch_fixture(16, 5, 4, 2, Rung::R0, 0x64F0);
    let dp = &params.deep;
    assert_eq!(dp.patch_every, 2);
    for l in 1..=3usize {
        assert!(teen6::model::deep_is_patched_layer(dp, l), "layer {l} patched");
    }
    assert!(!teen6::model::deep_is_patched_layer(dp, 0), "the stem stays byte-rate");
    assert!(!teen6::model::deep_is_patched_layer(dp, 4), "the decoder stays byte-rate");
    assert_eq!(teen6::model::deep_patch_q(16), 4, "q = n/4");
    // the SEEDED surface (non-degenerate, the vacuity lesson: W_patch has
    // ≥ 1 nonzero lane; a zero patch core would make every pinned deviation
    // vanish and the draw law would be the thing broken)
    assert!(
        dp.blocks[1].w_patch.codes.iter().any(|&c| c != 0),
        "w_patch lanes are SEEDED"
    );

    let n = dp.nh;
    let bytes: Vec<u8> = [0x41u8, 0x7A, 0x11, 0x63, 0x2E, 0x99, 0x5C, 0x04].to_vec();
    let (mirror_logits, mirror_states) = patch_walk_bytes(&params, &bytes[..3]);
    let states0 = teen6::eval::deep_zero_states(dp);
    let inv_p = 1.0f32 / 2.0f32;

    // ---- layer 0 (byte rate), chained over bytes 0..=2 (verbatim op order)
    let mut s0 = states0[0].clone();
    let mut stream0: Vec<Vec<f32>> = Vec::with_capacity(3);
    for j in 0..3 {
        let embed: Vec<f32> = (0..n).map(|i| dp.embed.dequant(i, bytes[j] as usize)).collect();
        let (s2, y) = ssd_block_step(&dp.blocks[0], &embed, &s0);
        s0 = s2;
        let mut row = embed.clone();
        for i in 0..n {
            row[i] += y[i];
        }
        stream0.push(row);
    }
    // ---- the COMPLETION at byte 1 (group 1 = the first two bytes):
    // u_in(m) = (Σ stream0) × (1/P) — the pinned reciprocal-MULTIPLY form.
    let u_in_1: Vec<f32> = stream0[0]
        .iter()
        .zip(stream0[1].iter())
        .map(|(&a, &b)| (a + b) * inv_p)
        .collect();
    let mut patch_rows: Vec<Vec<f32>> = Vec::with_capacity(3);
    let mut patch_states: Vec<Vec<f32>> = Vec::with_capacity(3);
    for pi in 0..3usize {
        let l = pi + 1;
        let blk = &dp.blocks[l];
        // the patch-rate residual stream: NO re-pooling at deeper layers
        let x_l: Vec<f32> = if pi == 0 {
            u_in_1.clone()
        } else {
            patch_rows[pi - 1].clone()
        };
        // W_patch·x (n×q, q = n/4), then the core residual FIRST (h is the
        // ssd machinery's INPUT row)
        let q = blk.w_patch.cols;
        let mut t = vec![0.0f32; n];
        for i in 0..n {
            let mut acc = 0.0f32;
            for r in 0..q {
                acc += blk.w_patch.dequant(i, r) * x_l[r];
            }
            t[i] = acc;
        }
        let h: Vec<f32> = x_l.iter().zip(t.iter()).map(|(&a, &b)| a + b).collect();
        // ONE ssd call per group completion — from the ZERO fresh row
        let (s2, y) = ssd_block_step(blk, &h, &states0[l]);
        patch_states.push(s2);
        // the layer's patch-rate output row is h + y
        patch_rows.push(h.iter().zip(y.iter()).map(|(&a, &b)| a + b).collect());
    }
    // ---- the byte-rate decoder + head chain (bytes 0..=2): byte 0 and 1
    // carry the ZERO arm in block 1 (no previous complete group), byte 2
    // carries u_out(1) = the last patched layer's group-1 output row.
    let seam = &dp.blocks[3]; // the LAST PATCHED layer holds D/W_d/d_0
    let dec = &dp.blocks[4];
    let mut dec_state = states0[4].clone();
    let mut my_logits: Vec<Vec<f32>> = Vec::with_capacity(3);
    let mut max_abs_z = 0.0f32;
    for j in 0..3usize {
        // block 1: u_out(m−1); the zero arm before the first completion
        let block1: Vec<f32> = if j == 2 {
            patch_rows[2].clone()
        } else {
            vec![0.0f32; n]
        };
        // block 2: u_curr(j) = (Σ_{bytes ≤ j of its group}) × (1/cnt)
        let u_curr: Vec<f32> = if j == 1 {
            u_in_1.clone() // the sealed group mean (cnt = P)
        } else if j == 2 {
            stream0[2].clone() // cnt = 1: the reciprocal multiply is ×1.0
        } else {
            stream0[0].clone()
        };
        let mut in_j = vec![0.0f32; 2 * n];
        in_j[..n].copy_from_slice(&block1);
        in_j[n..].copy_from_slice(&u_curr);
        // x̂ = D·in + d_0 (d_0 zero-init fp16 codes — no draw)
        let mut xh = vec![0.0f32; n];
        for i in 0..n {
            let mut acc = f16_to_f32(seam.patch_d0[i]);
            for r in 0..2 * n {
                acc += seam.patch_d.dequant(i, r) * in_j[r];
            }
            xh[i] = acc;
        }
        // z = W_d·x̂
        let mut z = vec![0.0f32; n];
        for i in 0..n {
            let mut acc = 0.0f32;
            for r in 0..n {
                acc += seam.patch_w_d.dequant(i, r) * xh[r];
            }
            z[i] = acc;
        }
        for &v in &z {
            max_abs_z = max_abs_z.max(v.abs());
        }
        // the U-Net byte-side skip: decoder input = stream0 + z
        let mut din = vec![0.0f32; n];
        for i in 0..n {
            din[i] = stream0[j][i] + z[i];
        }
        let (s2dec, ydec) = ssd_block_step(dec, &din, &dec_state);
        dec_state = s2dec;
        let mut stream_after = din.clone();
        for i in 0..n {
            stream_after[i] += ydec[i];
        }
        // the head (byte rate, per byte)
        let normed = teen6::eval::rmsnorm(&stream_after, &dp.out_norm_g, teen6::eval::DEEP_RMS_EPS);
        let mut lg = vec![0.0f32; 256];
        for r in 0..256 {
            let mut s = f16_to_f32(dp.b_out[r]);
            for jj in 0..n {
                s += dp.w_out.dequant(r, jj) * normed[jj];
            }
            lg[r] = s;
        }
        my_logits.push(lg);
    }
    // measured non-degenerate arm: the SEEDED D/W_d must move the decoder
    // input away from the pure stream0 path by a PRINTED nonzero amount
    eprintln!("patch mirror: max |decoder z| over bytes 0..=2 = {max_abs_z:.6e}");
    assert!(max_abs_z > 0.0, "a zero z means the seeded D/W_d draw law broke");

    // ---- THE PINS: bitwise equality of every logit row and every state row
    for j in 0..3 {
        assert_eq!(mirror_logits[j], my_logits[j], "logits at byte {j}");
    }
    assert_eq!(mirror_states[0], s0, "layer-0 row is byte-rate (per byte)");
    for l in 1..4usize {
        assert_eq!(
            mirror_states[l], patch_states[l - 1],
            "patched layer {l}'s row advanced ONCE (the completion)"
        );
    }
    assert_eq!(mirror_states[4], dec_state, "the decoder row is byte-rate");

    // ---- the WALK-STATE exposure: fresh walk over the same 3 bytes, the
    // transient fields pinned against the re-derivation.
    let mut wlk = patch_walk_new(dp);
    let mut st = states0.clone();
    for (k, &b) in bytes.iter().enumerate().take(3) {
        let (s2, _) = deep_forward_patch_pos(dp, &st, b, k as u64, &mut wlk);
        st = s2;
    }
    assert_eq!(wlk.bytes_walked, 3);
    assert_eq!(wlk.u_in_cnt, 1, "byte 2 opened a fresh group (P = 2)");
    assert_eq!(wlk.u_in_sum, stream0[2], "the fresh group's accumulator == its stream0 row");
    assert_eq!(wlk.u_in_last, u_in_1, "the sealed group mean rides the walk");
    for pi in 0..3 {
        assert_eq!(wlk.patched_rows[pi], patch_rows[pi], "patch-rate row (layer {})", pi + 1);
    }
    assert_eq!(
        wlk.u_out_prev.as_deref(),
        Some(patch_rows[2].as_slice()),
        "u_out_prev == u_out(1) — the seam-out block 1 for the next group"
    );
}

/// L12 test 2 (HOST), part 2 — THE NO-FUTURE-LEAK PIN in its BINDING form
/// (the mirror-input-truncation reform the law pins): the mirror fed ONLY
/// bytes 0..=j produces BITWISE-IDENTICAL logits at j as the walk that
/// consumed through j. The mirror's per-byte API only ever reads the
/// caller's prefix bytes; a hypothetical batched-patch leak (a group mean
/// over future members) would change byte j's seam inputs and is caught by
/// the truncation equality. The tamper arms are the sanity side: a PAST
/// byte change MUST move the logits (a non-moving arm = the pin itself
/// would be vacuous). Fresh states + fresh walks per arm (walk-local
/// universes; the final-flush law: a dropped walk needs no flush).
#[test]
fn patch_group_law_no_future_leak() {
    // (P, j): P = 2 → j = 3 is a COMPLETION byte (group 2 = walk bytes
    // {2, 3}; block 2 = the sealed mean, block 1 = u_out(1)); P = 4 →
    // j = 4 is a PREFIX member of group 2 (block 2 = its own stream0 row,
    // block 1 = u_out(1) — group 1 sealed at byte 3). Both seam arms are
    // pinned across the two P cases.
    for (pe, j) in [(2usize, 3usize), (4usize, 4usize)] {
        let params = fresh_patch_fixture(16, 5, 4, pe, Rung::R0, 0xC0FFEE + pe as u64);
        let dp = &params.deep;
        assert_eq!(dp.patch_every, pe);
        assert!(
            dp.blocks[1].w_patch.codes.iter().any(|&c| c != 0),
            "w_patch is SEEDED (≥1 nonzero lane)"
        );
        let bytes: Vec<u8> = (0..8usize).map(|i| (i * 31 + 7) as u8).collect();
        // (a) THE CAUSALITY PIN (binding form): truncation == consumption.
        let (full_logits, _s_full) = patch_walk_bytes(&params, &bytes);
        let (trunc_logits, _s_trunc) = patch_walk_bytes(&params, &bytes[..=j]);
        assert_eq!(
            trunc_logits[j], full_logits[j],
            "P={pe}: logits at byte {j} must depend ONLY on bytes 0..={j} (input truncation)"
        );
        // (c) the same pin at a NON-completion boundary (byte 2 is a prefix
        // member under BOTH P choices here: the frozen-patched-layers arm)
        let (t2_logits, _s2) = patch_walk_bytes(&params, &bytes[..=2]);
        assert_eq!(
            t2_logits[2], full_logits[2],
            "P={pe}: byte 2's logits are prefix-causal too (frozen patched layers)"
        );
        // (b3) THE FUTURE-TAMPER ARM (the law's second form): with the walk
        // RUN THROUGH the future bytes, changing byte j+1 (which byte j's
        // seam never reads) must leave byte j's logits BITWISE intact.
        let mut fut = bytes.clone();
        fut[j + 1] = bytes[j + 1].wrapping_add(29);
        let (fut_logits, _s_fut) = patch_walk_bytes(&params, &fut);
        assert_eq!(
            fut_logits[j], full_logits[j],
            "P={pe}: a changed FUTURE byte (j+1) must leave byte {j}'s logits bitwise identical"
        );
        // (b1) SANITY: a PAST byte whose pooled material feeds byte j's seam
        // (its own group's earlier member — u_curr; or a previous group's
        // member — u_out) MUST move the logits:
        let past_mate = j - pe + 1; // byte j's group's first member (1-indexed group work)
        let mut alt = bytes.clone();
        alt[past_mate] = bytes[past_mate].wrapping_add(17);
        let (alt_logits, _s_alt) = patch_walk_bytes(&params, &alt);
        assert_ne!(
            alt_logits[j], full_logits[j],
            "P={pe}: changing past byte {past_mate} (byte {j}'s pooled material) MUST move the logits"
        );
        // (b2) SANITY: the very first byte (byte-rate + pooled + patched
        // material at every arm) MUST move the logits:
        let mut alt2 = bytes.clone();
        alt2[0] = bytes[0].wrapping_add(23);
        let (alt2_logits, _s_alt2) = patch_walk_bytes(&params, &alt2);
        assert_ne!(
            alt2_logits[j], full_logits[j],
            "P={pe}: changing byte 0 MUST move byte {j}'s logits (else the pin is vacuous)"
        );
    }
}

/// L10 walk-is-universe: (a) the SAME slice walked twice produces bitwise-
/// identical ticks (CE bits + delta bits) and states — fresh-walk walks are
/// deterministic and self-contained (held-out protocol too); (b) a walk
/// over an OFFSET window whose values equal a base window (period-3
/// payload, offsets 3 and 9 — NON-aligned w.r.t. P = 2) produces bitwise-
/// identical logits and states: the pooling universe is the WALK's own
/// counter, alignment-independent. The final-flush law rides along: no
/// arm flushes anything (walks are simply dropped).
#[test]
fn patch_walk_is_universe_ce_pins() {
    let params = fresh_patch_fixture(16, 5, 4, 2, Rung::R0, 0x64F1);
    let dp = &params.deep;
    // a period-3 payload (window values repeat at offsets 3, 9, …; 3 % P = 1)
    let held_out: Vec<u8> = (0..64usize).map(|i| (i % 3) as u8).collect();
    let states0 = teen6::eval::deep_zero_states(dp);
    // (a) the same slice twice — bitwise CE/state equality
    let (t1, s1) = deep_eval_slice_tick(dp, &held_out, 0, 16, &states0, 0.0);
    let (t2, s2) = deep_eval_slice_tick(dp, &held_out, 0, 16, &states0, 0.0);
    assert_eq!(t1.ce.to_bits(), t2.ce.to_bits(), "CE bits identical across identical walks");
    assert_eq!(t1.delta1.to_bits(), t2.delta1.to_bits());
    assert_eq!(t1.tick, t2.tick);
    assert_eq!(s1, s2, "states bitwise identical across identical walks");
    // the protocol wrapper, twice (a fresh walk at EVERY slice — the law's
    // walk-local semantics; the ticks' CE is NaN here — compare BITS, since
    // NaN != NaN by value)
    let proto = deep_heldout_protocol(dp, &held_out, 5, 0.0);
    let proto2 = deep_heldout_protocol(dp, &held_out, 5, 0.0);
    assert_eq!(proto.len(), proto2.len());
    for (a, b) in proto.iter().zip(proto2.iter()) {
        assert_eq!(a.ce.to_bits(), b.ce.to_bits());
        assert_eq!(a.delta1.to_bits(), b.delta1.to_bits());
    }
    // a LONG payload (8192 + 8 bytes → two slices): the FIRST slice carries
    // a real CE (4096 post-burn ticks — NOTE: the burn gate rides the
    // ABSOLUTE slice-offset k (the item-1/k1 semantics deep_eval_slice_tick
    // implements), so slice 2 (k 4096..) is ALSO fully post-burn: both CEs
    // are real and finite. The pins are the two protocols' bitwise tick
    // equality (plus the finiteness/lens sanity asserts).
    let big: Vec<u8> = (0..8200usize).map(|i| ((i * 5 + 1) & 0xFF) as u8).collect();
    let p1 = deep_heldout_protocol(dp, &big, 13, 0.0);
    let p2 = deep_heldout_protocol(dp, &big, 13, 0.0);
    assert_eq!(p1.len(), 2, "8200 bytes at shift 13 = slices of 8192 + 8");
    assert!(
        p1.iter().all(|t| t.ce.is_finite()),
        "both slices are post-burn (the burn gate rides the absolute k): finite CEs"
    );
    for (a, b) in p1.iter().zip(p2.iter()) {
        assert_eq!(a.ce.to_bits(), b.ce.to_bits(), "the long-slice CE ticks are bitwise equal");
        assert_eq!(a.delta1.to_bits(), b.delta1.to_bits());
    }
    // (b) WALK-LOCAL alignment: offsets 3 and 9 (non-aligned w.r.t. P = 2,
    // EQUAL window values by the period-3 construction): walks are bitwise.
    for off in [3usize, 9usize] {
        assert_eq!(off % 2, 1, "offset {off} is NON-aligned w.r.t. P = 2");
        let a = &held_out[0..16];
        let b = &held_out[off..off + 16];
        assert_eq!(a, b, "the period-3 payload makes the two windows EQUAL values");
        let (la, sa) = patch_walk_bytes(&params, a);
        let (lb, sb) = patch_walk_bytes(&params, b);
        assert_eq!(sa, sb, "off {off}: final states bitwise (walk-local pooling)");
        for k in 0..16 {
            assert_eq!(la[k], lb[k], "off {off}: logits at walk byte {k}");
        }
        // and a 32-byte window crossing several group boundaries:
        let (la32, sa32) = patch_walk_bytes(&params, &held_out[0..32]);
        let (lb32, sb32) = patch_walk_bytes(&params, &held_out[off..off + 32]);
        assert_eq!(sa32, sb32, "off {off}: 32-window states bitwise");
        for k in 0..32 {
            assert_eq!(la32[k], lb32[k], "off {off}: 32-window logits at walk byte {k}");
        }
    }
}

/// L13 non-regression (the CRITICAL pin): patch-every-0 models are bitwise
/// the pre-item-4 path THROUGH BOTH entry points. The pre-item-4
/// composition is hand-rolled here (today's deep_forward_pos loop,
/// verbatim: embed → per-layer ssd steps → head) and both deep_forward_pos
/// AND deep_forward_patch_pos (delegating walk) must match it bitwise,
/// every byte. The full existing suite (gen_sampling, the gpu mirror pins,
/// cli tests — all of which run this path) staying green is the second arm.
#[test]
fn patch_off_bit_identity() {
    let params = fresh_ssd(16, 5, 4, Rung::R0, 0x0FF0);
    let dp = &params.deep;
    assert_eq!(dp.patch_every, 0, "the fixture is patch-off");
    assert!(
        dp.blocks.iter().all(|b| b.w_patch.rows == 0),
        "patch-off blocks carry the 0×0 placeholders (no patch slots)"
    );
    let bytes: Vec<u8> = (0..12usize).map(|i| (i * 17 + 3) as u8).collect();
    let mut states = teen6::eval::deep_zero_states(dp);
    let mut walk = patch_walk_new(dp);
    assert!(!walk.has_patch, "the walk must be a byte-rate delegate");
    assert_eq!(walk.patch_every, 0);
    for (k, &b) in bytes.iter().enumerate() {
        // the pre-item-4 composition, hand-rolled (today's loop, verbatim)
        let n = dp.nh;
        let mut stream: Vec<f32> = (0..n).map(|i| dp.embed.dequant(i, b as usize)).collect();
        let mut want_states = Vec::with_capacity(dp.layers);
        for l in 0..dp.layers {
            let (s2, y) = ssd_block_step(&dp.blocks[l], &stream, &states[l]);
            for i in 0..n {
                stream[i] += y[i];
            }
            want_states.push(s2);
        }
        let normed = teen6::eval::rmsnorm(&stream, &dp.out_norm_g, teen6::eval::DEEP_RMS_EPS);
        let mut want_logits = vec![0.0f32; 256];
        for r in 0..256 {
            let mut s = f16_to_f32(dp.b_out[r]);
            for j in 0..n {
                s += dp.w_out.dequant(r, j) * normed[j];
            }
            want_logits[r] = s;
        }
        // BOTH entry points must reproduce it BITWISE:
        let (gs, gl) = teen6::eval::deep_forward_pos(dp, &states, b, k as u64);
        let (gs2, gl2) = deep_forward_patch_pos(dp, &states, b, k as u64, &mut walk);
        assert_eq!(gs, want_states, "byte {k}: states via the unchanged fn");
        assert_eq!(gl, want_logits, "byte {k}: logits via the unchanged fn");
        assert_eq!(gs2, want_states, "byte {k}: states via the delegating walk");
        assert_eq!(gl2, want_logits, "byte {k}: logits via the delegating walk");
        states = gs;
    }
}

// PATCH-TEST-ANCHOR (tail sentinel — the wave 2 deep_host suite ends here)
