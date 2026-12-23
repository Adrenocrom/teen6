//! §3.4 V-B variant: RWKV-7 "Goose" generalized delta-rule state learning (arXiv:2503.14456
//! §4.1) on the CPU path — the second implemented variant of the crate.
//!
//! The persistent state S_t (N×N, row-major, ROW index = key channel, COL index = value
//! channel) is learned per token with the generalized delta rule and stored f16 (SR or RN
//! per the writeback rule) — the audited `vram_table_bytes` V-B row (N²·2 B): the crate's
//! quantization-while-learning law applied to fast weights. Learned families: W_hv + the
//! shared core bias b (value/candidate path) and W_ina + b (ICLR-rate path) — reusing the
//! V-A §2.1 families so the audited param count is unchanged. FIXED (never learned, never
//! persisted; deterministic reinit from the seed — the crate's fixed-random-matrix
//! precedent): W_ke (key), W_dc (decay), W_r (receptance), ξ (removal multiplier, identity),
//! α (replacement-rate booster), ρ (bonus weight), LN γ/β.
//!
//! Documented deviations/scoping (§11 README item 1 mirrors this list):
//! - W_hh/W_hhα receive ZERO gradients in VB mode (unused families); they still walk the
//!   Adam spans and the writeback sweep so the §2.1 layout, the audited offsets and the P2
//!   wb counters stay law-consistent.
//! - exec.wb_writes per step == param_count(n) + N² in VB mode: the state's f16 sweep joins
//!   the weight sweep, so the P2 stuck-fraction measures the REAL sweep (a deviation vs the
//!   V-A == param_count law, documented at the counter site below).
//! - No structural ticks, no §5 machinery, no R_gate state ladder consultation: S lives at
//!   a FIXED f16 posture, h stays zero so e_state_ema stays 0.
//! - No d_act/d_gate updates (no h-channel in VB state); m_freq/n_tokens/CE instruments
//!   mirror engine_step exactly.
//! - The per-token readout consumes the fp32 S' BEFORE the f16 writeback (V-A precedent:
//!   engine logits read h_new before store_state; the NEXT step and every eval/gen walk
//!   read the exact dequant carrier).
//! - Grad associations follow the law verbatim: E = outer(r, dy) with elements r[k]·dy[v];
//!   every gradient sum contracts those elements in the written order (no refactoring into
//!   factored scalars — the determinism law forbids reassociation).

use crate::engine::{
    adam_step, core_offsets, onehot, softcap_jacobian, ADAM_B1, ADAM_B2, CE_DECAY, CORE_LEN,
    GAMMA_CAND, OUT_LEN, SOFTCAP,
};
use crate::eval::{EvalTick, sustained_escape, sustained_escape_tick};
use crate::gen::Utf8Mask;
use crate::matter::{VOCAB, WritebackRule};
use crate::model::{param_count, vram_table_bytes, AdamMoments, Exec, Params};
use crate::state_matter::StateMatter;
use crate::train::{TrainCfg, TrainReport, w_out_l1, cost_rows_unmeasured};
use crate::u::{f16_to_f32, sigmoid, ChaCha8, SplitMix64};
use crate::vbytes::{h1_unigram, h2_bigram};

/// [NEW-default] replacement-rate booster α (the paper lerps 1→a per channel with a LEARNED
/// α; fixed here at 0.5 so k̃ = k·(1 − α + α·a) = k·(0.5 + 0.5·a)).
pub const VB_ALPHA: f32 = 0.5;
/// [NEW-default] bonus weight ρ (the paper learns ρ per channel; fixed here at 0.1).
pub const VB_RHO: f32 = 0.1;
/// [NEW-default] LayerNorm ε with FIXED γ = 1, β = 0 (the paper learns the LN parameters).
pub const VB_LN_EPS: f32 = 1e-5;
/// [NEW-default] σ of the fixed random projections (the Params::seed_input_rows σ analog).
pub const VB_FIXED_SIGMA: f32 = 0.15;
/// The decay law's e^{−0.5} factor (paper eq 12: w_t = exp(−e^{−0.5}·sigmoid(d_t))).
const E_MINUS_HALF: f32 = 0.606_530_66;

// ---------------------------------------------------------------------------
// Fixed (never-learned, never-persisted) projections
// ---------------------------------------------------------------------------

/// The three FIXED random projections of V-B: W_ke (key, N×256), W_dc (decay pre-act,
/// N×256), W_r (receptance/querent, N×256) — all row-major, one f32 per entry. Deterministic
/// reinit from the cfg seed via SplitMix64 (σ = VB_FIXED_SIGMA small Gaussian analog of
/// `Params::seed_input_rows`); pure, so tests/eval/gen rebuild it from the persisted seed.
pub struct VbFixed {
    pub w_ke: Vec<f32>,
    pub w_dc: Vec<f32>,
    pub w_r: Vec<f32>,
}

impl VbFixed {
    /// Deterministic fixed-matrix generator (matrix order ke → dc → r, entry-ascending).
    pub fn fixed_new(n: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut fill = |m: &mut [f32]| {
            for v in m.iter_mut() {
                *v = (rng.next_f32_unit() - 0.5) * 2.0 * VB_FIXED_SIGMA;
            }
        };
        let mut w_ke = vec![0.0f32; n * VOCAB];
        fill(&mut w_ke);
        let mut w_dc = vec![0.0f32; n * VOCAB];
        fill(&mut w_dc);
        let mut w_r = vec![0.0f32; n * VOCAB];
        fill(&mut w_r);
        Self { w_ke, w_dc, w_r }
    }
}

// ---------------------------------------------------------------------------
// Forward: the §3.4 state transition (items 1–9 of the law)
// ---------------------------------------------------------------------------

/// One token's forward pass over the persistent state: reads S (the fp32 carrier), returns
/// the NEW fp32 S' plus every intermediate the readout/gradient path consumes. S_{t−1} is
/// FROZEN for the gradient path (one-step truncation, §3.3-grade).
struct VbFwd {
    v: Vec<f32>,
    khat: Vec<f32>,
    ktil: Vec<f32>,
    a: Vec<f32>,
    r: Vec<f32>,
    s_new: Vec<f32>,
}

/// The §3.4 forward state update. Orientation law: S is N×N row-major, S[k*n + v] with ROW
/// = key channel k, COL = value channel v.
fn forward_state(params: &Params, fixed: &VbFixed, s: &[f32], x_t: u8) -> VbFwd {
    let n = params.nh;
    let mut oh = vec![0.0f32; VOCAB];
    onehot(x_t, &mut oh);

    // dequantize the learned matter read this step (§4.2, exact)
    let mut w_hv = vec![0.0f32; n * VOCAB];
    let mut w_ina = vec![0.0f32; n * VOCAB];
    for r in 0..n {
        params.w_hv.dequant_row_into(r, &mut w_hv[r * VOCAB..(r + 1) * VOCAB]);
        params.w_ina.dequant_row_into(r, &mut w_ina[r * VOCAB..(r + 1) * VOCAB]);
    }
    let mut b_h = vec![0.0f32; n];
    params.dequant_bias(&params.b, &mut b_h);

    // 1. value/candidate: v_t = tanh(γ·(W_hv·oh + b)) — the V-A candidate family (learned),
    //    with the SAME accumulation order as engine_step (bias first, W·oh j-ascending).
    // 2. ICLR-rate pre-activation ka_t = W_ina·oh + b; a_t = sigmoid(ka_t) ∈ (0,1).
    let mut v = vec![0.0f32; n];
    let mut a = vec![0.0f32; n];
    for r in 0..n {
        let mut sv = b_h[r];
        let mut sg = b_h[r];
        for j in 0..VOCAB {
            let oj = oh[j];
            if oj != 0.0 {
                sv += w_hv[r * VOCAB + j];
                sg += w_ina[r * VOCAB + j];
            }
        }
        v[r] = (GAMMA_CAND * sv).tanh();
        a[r] = sigmoid(sg);
    }

    // 3/4/5. FIXED random projections of the one-hot input (a column slice each):
    //    k_t = W_ke·oh, d_pre = W_dc·oh, r_t = W_r·oh — never learned, never persisted.
    let mut k = vec![0.0f32; n];
    let mut d_pre = vec![0.0f32; n];
    let mut r = vec![0.0f32; n];
    let col = x_t as usize;
    for i in 0..n {
        k[i] = fixed.w_ke[i * VOCAB + col];
        d_pre[i] = fixed.w_dc[i * VOCAB + col];
        r[i] = fixed.w_r[i * VOCAB + col];
    }

    // 4. decay w_t = exp(−e^{−0.5}·sigmoid(d_pre)) ∈ (0.6065, 1) exactly (paper eq 12).
    let w_t: Vec<f32> = d_pre
        .iter()
        .map(|&d| (-E_MINUS_HALF * sigmoid(d)).exp())
        .collect();

    // 6. removal key κ_t = k_t⊙ξ with ξ ≡ 1 [NEW-default: the paper learns ξ]; L2-normalized
    //    per head (single head here): κ̂ = κ/(1e−6 + ‖κ‖₂).
    let kkn2: f32 = k.iter().map(|x| x * x).sum();
    let inv = 1.0 / (1e-6 + kkn2.sqrt());
    let khat: Vec<f32> = k.iter().map(|&ki| ki * inv).collect();

    // 7. replacement key k̃ = k⊙(1 − α + α·a) with α = VB_ALPHA [NEW-default].
    let ktil: Vec<f32> = (0..n)
        .map(|i| k[i] * (1.0 - VB_ALPHA + VB_ALPHA * a[i]))
        .collect();

    // 9. the generalized delta rule on S (paper eq 13/16; S₀ = 0 at the driver):
    //    u_row = (a⊙κ̂)ᵀ·S  (1×N over value columns — the values stored at the removal key)
    //    S' = S⊙(w per ROW over columns) − outer(κ̂, u_row) + outer(k̃, v)
    //    i.e. S'[k][v] = S[k][v]·w_t[k] − κ̂[k]·u_row[v] + k̃[k]·v[v], rows k-ascending.
    let mut u_row = vec![0.0f32; n];
    for krow in 0..n {
        let c = a[krow] * khat[krow]; // the (a⊙κ̂)[k] element, computed once per row (a VECTOR law)
        if c != 0.0 {
            let sb = krow * n;
            for vcol in 0..n {
                u_row[vcol] += c * s[sb + vcol];
            }
        }
    }
    let mut s_new = vec![0.0f32; n * n];
    for kk in 0..n {
        let wk = w_t[kk];
        let kh = khat[kk];
        let kt = ktil[kk];
        let sb = kk * n;
        for vv in 0..n {
            s_new[sb + vv] = s[sb + vv] * wk - kh * u_row[vv] + kt * v[vv];
        }
    }
    VbFwd { v, khat, ktil, a, r, s_new }
}

// ---------------------------------------------------------------------------
// Readout (§3.4 items 10–11): y = Sᵀr → LN(γ=1,β=0) → + bonus → W_out logits
// ---------------------------------------------------------------------------

/// Readout bundle (private plumbing shared by the train step and the forward walks).
struct ReadoutOut {
    logits: Vec<f32>,
    h_vb: Vec<f32>,
    p_ln: Vec<f32>,
    denom: f32,
    sc: f32,
}

/// The V-B readout on a fresh state S': y = Sᵀ·r (y[v] = Σ_k S[k][v]·r[k], k-ascending),
/// LayerNorm over the N channels with FIXED γ=1, β=0, ε=VB_LN_EPS, plus the bonus
/// (paper eq 21) sc·v with sc = r·(ρ⊙k̃), ADDED AFTER the LN; logits = W_out·h_vb + b_out
/// with the V-A softcap law (cap applied only when `softcap` — the eval/gen walks pass false).
#[allow(clippy::too_many_lines)]
fn readout_full(params: &Params, s_new: &[f32], r: &[f32], ktil: &[f32], v: &[f32], softcap: bool) -> ReadoutOut {
    let n = params.nh;
    // y[v] = Σ_k S'[k][v]·r[k]  (S row-major key×value → a column-oriented read, k-ascending)
    let mut y = vec![0.0f32; n];
    for kk in 0..n {
        let rk = r[kk];
        if rk != 0.0 {
            let sb = kk * n;
            for vv in 0..n {
                y[vv] += s_new[sb + vv] * rk;
            }
        }
    }
    // LN with fixed scale/shift: μ, σ², then p = (y − μ)/√(σ²+ε) (literal division, law).
    let ymean = y.iter().sum::<f32>() / n as f32;
    let yvar = y.iter().map(|&x| { let d = x - ymean; d * d }).sum::<f32>() / n as f32;
    let denom = (yvar + VB_LN_EPS).sqrt();
    let mut p_ln = vec![0.0f32; n];
    for (p, &x) in p_ln.iter_mut().zip(y.iter()) {
        *p = (x - ymean) / denom;
    }
    // bonus: sc = r·(ρ⊙k̃) (scalar) times the value vector, added AFTER the LN
    let mut sc = 0.0f32;
    for i in 0..n {
        sc += r[i] * (VB_RHO * ktil[i]);
    }
    let mut h_vb = vec![0.0f32; n];
    for (h, &p) in h_vb.iter_mut().zip(p_ln.iter()) {
        *h = p;
    }
    for i in 0..n {
        h_vb[i] += sc * v[i];
    }
    // logits = W_out·h_vb + b_out (V-A readout law, verbatim accumulation shape)
    let mut logits = vec![0.0f32; VOCAB];
    params.dequant_bias(&params.b_out, &mut logits);
    for row in 0..VOCAB {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += params.w_out.dequant(row, j) * h_vb[j];
        }
        logits[row] += acc;
    }
    if softcap {
        for l in logits.iter_mut() {
            *l = (*l / SOFTCAP).tanh() * SOFTCAP;
        }
    }
    ReadoutOut { logits, h_vb, p_ln, denom, sc }
}

/// softmax over the logits (engine association: stable max shift, exp, once-divided).
fn softmax_probs(logits: &[f32]) -> Vec<f32> {
    let mut mx = f32::NEG_INFINITY;
    for &l in logits {
        mx = mx.max(l);
    }
    let mut p = vec![0.0f32; logits.len()];
    let mut zsum = 0.0f32;
    for (l, o) in logits.iter().zip(p.iter_mut()) {
        let e = (l - mx).exp();
        *o = e;
        zsum += e;
    }
    for o in p.iter_mut() {
        *o /= zsum;
    }
    p
}

/// CE in nats at x_t1 (V-A law: −ln p[x_t1] floored at machine epsilon).
fn ce_of_probs(p_next: &[f32], x_t1: u8) -> f32 {
    -(p_next[x_t1 as usize].max(f32::EPSILON)).ln()
}

// ---------------------------------------------------------------------------
// The per-token training step (forward + truncated grads + Adam + writebacks)
// ---------------------------------------------------------------------------

/// One full V-B training token: forward state evolution + readout, 1-step-truncated
/// gradients (S_{t−1} frozen), Adam on the SAME spans/groups as V-A, the full writeback
/// sweep (weights + biases + the state S at its fixed f16 posture), then the exact dequant
/// of s_q into the carrier the NEXT step reads. Returns the CE (nats).
///
/// DOCUMENTED DEVIATION (V-B scope): exec.wb_writes per step == param_count(n) + N² — the
/// state's N²-element f16 sweep joins the weight sweep, so the P2 stuck-fraction measures
/// the REAL sweep. W_hh/W_hhα receive zero gradients (unused families) but still walk their
/// spans. No d_act/d_gate updates (no h-channel); no R_gate consult (fixed S posture).
#[allow(clippy::too_many_lines)]
pub fn vb_step(
    params: &mut Params,
    exec: &mut Exec,
    adam: &mut AdamMoments,
    rule: WritebackRule,
    softcap: bool,
    eta_core: f32,
    eta_out_factor: f32,
    x_t: u8,
    x_t1: u8,
    step_index: u64,
    rng: &mut ChaCha8,
    fixed: &VbFixed,
) -> f32 {
    let n = params.nh;
    debug_assert_eq!(exec.s_state.len(), n * n, "VB mode requires the S carrier (N² fp32)");
    // ---- forward: state evolution from the CURRENT carrier (read before any update)
    let fwd = forward_state(params, fixed, &exec.s_state, x_t);
    let s_prev = exec.s_state.clone(); // FROZEN S_{t−1} for the truncated gradient path

    // ---- readout on the fresh fp32 S' (V-A precedent: logits read h_new before writeback)
    let ro = readout_full(params, &fwd.s_new, &fwd.r, &fwd.ktil, &fwd.v, softcap);
    let p_next = softmax_probs(&ro.logits);
    let ce = ce_of_probs(&p_next, x_t1);

    // ---- §3.3-grade gradient path (residual/Jacobian law identical to V-A)
    let mut resid = vec![0.0f32; VOCAB];
    resid[x_t1 as usize] = p_next[x_t1 as usize] - 1.0;
    for k in 0..VOCAB {
        if x_t1 as usize != k {
            resid[k] = p_next[k];
        }
    }
    let jac = softcap_jacobian(&ro.logits, softcap);

    // dequant the readout family once (used by both the gradient and the Adam span)
    let mut w_out = vec![0.0f32; VOCAB * n];
    for row in 0..VOCAB {
        params.w_out.dequant_row_into(row, &mut w_out[row * n..(row + 1) * n]);
    }
    let mut b_out_f = vec![0.0f32; VOCAB];
    params.dequant_bias(&params.b_out, &mut b_out_f);

    // δ[k] = resid[k]·jac[k]; dL/dh_vb = W_outᵀ·δ (V-A, verbatim loop shape)
    let mut dh = vec![0.0f32; n];
    for k in 0..VOCAB {
        let rk = resid[k] * jac[k];
        if rk != 0.0 {
            for j in 0..n {
                dh[j] += w_out[k * n + j] * rk;
            }
        }
    }

    // W_out/b_out grads: EXACTLY V-A's (go[k*N+j] = rk·h_vb[j]; go[bias slot] = rk)
    let n_out = OUT_LEN(n);
    let mut go = vec![0.0f32; n_out];
    for k in 0..VOCAB {
        let rk = resid[k] * jac[k];
        if rk != 0.0 {
            for j in 0..n {
                go[k * n + j] = rk * ro.h_vb[j];
            }
        }
        go[VOCAB * n + k] = rk;
    }
    let mut w_out_f = w_out.clone();
    {
        let (m, v) = (&mut adam.m[..n_out], &mut adam.v[..n_out]);
        let (m1, v1) = (&mut m[..VOCAB * n], &mut v[..VOCAB * n]);
        adam_step(&mut w_out_f, &go[..VOCAB * n], m1, v1, eta_core * eta_out_factor, ADAM_B1, ADAM_B2, step_index);
        let (m2, v2) = (&mut m[VOCAB * n..], &mut v[VOCAB * n..]);
        adam_step(&mut b_out_f, &go[VOCAB * n..], m2, v2, eta_core * eta_out_factor, ADAM_B1, ADAM_B2, step_index);
    }

    // h_vb = p_ln + bonus ⇒ dp = dh pointwise on the LN path (the bonus is additive).
    // LN backward (γ=1, β=0): dy = (dp − mean(dp) − p_ln·mean(dp⊙p_ln)) / √(σ²+ε),
    // with √(σ²+ε) the SAME forward denominator (recaptured from the forward bundle).
    let mut dp_mean = 0.0f32;
    let mut dp_pln_mean = 0.0f32;
    for i in 0..n {
        dp_mean += dh[i];
        dp_pln_mean += dh[i] * ro.p_ln[i];
    }
    dp_mean /= n as f32;
    dp_pln_mean /= n as f32;
    let mut dy = vec![0.0f32; n];
    for i in 0..n {
        dy[i] = (dh[i] - dp_mean - ro.p_ln[i] * dp_pln_mean) / ro.denom;
    }

    // E = outer(r, dy) — THE ∂L/∂S'. Every sum below contracts E's elements
    // (r[k]·dy[v]) in the written order; no factored-refactoring reassociation.
    // bonus-chain piece: dL/dsc = Σ_i dh_i·v_i (i-ascending)
    let mut dsc = 0.0f32;
    for i in 0..n {
        dsc += dh[i] * fwd.v[i];
    }
    // value grad: dv_total[v] = (Eᵀk̃)[v] + sc·dh[v],  (Eᵀk̃)[v] = Σ_k (r[k]·dy[v])·k̃[k]
    let mut dv_total = vec![0.0f32; n];
    for vv in 0..n {
        let dyv = dy[vv];
        let mut acc = 0.0f32;
        for k in 0..n {
            acc += (fwd.r[k] * dyv) * fwd.ktil[k];
        }
        dv_total[vv] = acc + ro.sc * dh[vv];
    }
    // replacement-key grad: dk̃[i] = (E·v)[i] + dL/dsc·(ρ·r[i]),  (E·v)[i] = Σ_v (r[i]·dy[v])·v[v]
    // (dkt is computed + documented because the law's gradient table lists it; it flows to
    // NOTHING learned — k̃'s inputs are the FIXED k and the a-path already covered by dka —
    // so tests pin it numerically rather than into matter.)
    let mut dkt = vec![0.0f32; n];
    for ii in 0..n {
        let ri = fwd.r[ii];
        let mut acc = 0.0f32;
        for vv in 0..n {
            acc += (ri * dy[vv]) * fwd.v[vv];
        }
        dkt[ii] = acc + dsc * (VB_RHO * fwd.r[ii]);
    }
    let _ = &dkt;
    // decay+ICLR shared contraction (needs S_{t−1} — BEFORE the state overwrite):
    // dy_s[i] = Σ_v (r[i]·dy[v])·S_prev[i][v] = the [i]-row contraction of E with S_prev.
    let mut dy_s = vec![0.0f32; n];
    for ii in 0..n {
        let ri = fwd.r[ii];
        let sb = ii * n;
        let mut acc = 0.0f32;
        for vv in 0..n {
            acc += (ri * dy[vv]) * s_prev[sb + vv];
        }
        dy_s[ii] = acc;
    }
    // decay grad: dL/dw[i] = Σ_v E[i][v]·S_prev[i][v] = dy_s[i].
    // ICLR grad: dL/d(a·κ̂)[i] = −κ̂[i]·dy_s[i]; dL/da_i = that·κ̂[i] (κ̂ the fixed
    // multiplier); through sigmoid: dka = dL/da·a(1−a).
    let mut dka = vec![0.0f32; n];
    for i in 0..n {
        let da = (-fwd.khat[i] * dy_s[i]) * fwd.khat[i];
        dka[i] = da * fwd.a[i] * (1.0 - fwd.a[i]);
    }

    // through tanh(γ·(W_hv·oh + b)): dv_t = dv_total·(1−v²)·γ
    let mut dv_t = vec![0.0f32; n];
    for r in 0..n {
        dv_t[r] = dv_total[r] * (1.0 - fwd.v[r] * fwd.v[r]) * GAMMA_CAND;
    }

    // core group gradients (SAME offsets/spans as V-A): W_hv ← dv_t·oh; W_inα ← dka·oh;
    // b ← dv_t + dka (the shared §2.1 core bias, V-A's ∂L/∂b = δc + δg convention);
    // W_hh/W_hhα spans stay ZERO (documented VB scoping: no gradient flows through the
    // FIXED key/decay/receptance projections and the frozen-S path).
    let n_core = CORE_LEN(n);
    let [o0, o1, o2, o3, o4] = core_offsets(n);
    let mut gc_all = vec![0.0f32; n_core];
    let mut oh = vec![0.0f32; VOCAB];
    onehot(x_t, &mut oh);
    for r in 0..n {
        if dv_t[r] != 0.0 {
            for j in 0..VOCAB {
                gc_all[r * VOCAB + j] = dv_t[r] * oh[j];
            }
        }
        if dka[r] != 0.0 {
            for j in 0..VOCAB {
                gc_all[o2 + r * VOCAB + j] = dka[r] * oh[j];
            }
        }
    }
    for r in 0..n {
        gc_all[o4 + r] = dv_t[r] + dka[r];
    }

    // core Adam step (η_core; step_index = tokens seen — the V-A counter convention)
    let mut w_hv_f = vec![0.0f32; n * VOCAB];
    let mut w_ina_f = vec![0.0f32; n * VOCAB];
    let mut w_hh_f = vec![0.0f32; n * n];
    let mut w_hha_f = vec![0.0f32; n * n];
    for r in 0..n {
        params.w_hv.dequant_row_into(r, &mut w_hv_f[r * VOCAB..(r + 1) * VOCAB]);
        params.w_ina.dequant_row_into(r, &mut w_ina_f[r * VOCAB..(r + 1) * VOCAB]);
        params.w_hh.dequant_row_into(r, &mut w_hh_f[r * n..(r + 1) * n]);
        params.w_hha.dequant_row_into(r, &mut w_hha_f[r * n..(r + 1) * n]);
    }
    let mut b_f = vec![0.0f32; n];
    params.dequant_bias(&params.b, &mut b_f);
    {
        let cm = &mut adam.m[n_out..n_out + n_core];
        let cv = &mut adam.v[n_out..n_out + n_core];
        adam_step(&mut w_hv_f, &gc_all[o0..o1], &mut cm[o0..o1], &mut cv[o0..o1], eta_core, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut w_hh_f, &gc_all[o1..o2], &mut cm[o1..o2], &mut cv[o1..o2], eta_core, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut w_ina_f, &gc_all[o2..o3], &mut cm[o2..o3], &mut cv[o2..o3], eta_core, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut w_hha_f, &gc_all[o3..o4], &mut cm[o3..o4], &mut cv[o3..o4], eta_core, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut b_f, &gc_all[o4..], &mut cm[o4..], &mut cv[o4..], eta_core, ADAM_B1, ADAM_B2, step_index);
    }

    // ---- writeback sweep (§4.3; ONE draw per written scalar, j-ascending per row):
    // W_hv, W_inα, W_hh (zero-grad, walk kept), W_hhα (same), W_out rows, b, b_out, AND the
    // delta-rule state S at its FIXED f16 posture (N² writes — see the counter deviation).
    let mut wb_changed = 0u64;
    for r in 0..n {
        wb_changed += params.w_hv.writeback_row(r, &w_hv_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
        wb_changed += params.w_ina.writeback_row(r, &w_ina_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
        wb_changed += params.w_hh.writeback_row(r, &w_hh_f[r * n..(r + 1) * n], rng, rule);
        wb_changed += params.w_hha.writeback_row(r, &w_hha_f[r * n..(r + 1) * n], rng, rule);
    }
    for row in 0..VOCAB {
        wb_changed += params.w_out.writeback_row(row, &w_out_f[row * n..(row + 1) * n], rng, rule);
    }
    wb_changed += crate::matter::writeback_vec_f16(&mut params.b, &b_f, rng, rule);
    wb_changed += crate::matter::writeback_vec_f16(&mut params.b_out, &b_out_f, rng, rule);

    // the state matter write: s_q ← f16(S') per the rule (SR consumes one draw per written
    // scalar, element-ascending); the fp32 carrier is then the EXACT dequant of the codes.
    if exec.s_q.len() != n * n {
        exec.s_q = vec![0u16; n * n];
    }
    for (i, &val) in fwd.s_new.iter().enumerate() {
        let code = match rule {
            WritebackRule::SR => crate::u::sr_f16_code(val, rng),
            WritebackRule::RN => crate::matter::f16_code(val),
        };
        if exec.s_q[i] != code {
            wb_changed += 1;
        }
        exec.s_q[i] = code;
    }
    // instrumentation: writes == the weight sweep (param_count) + the N² state sweep —
    // the DOCUMENTED V-B deviation (the P2 instrument measures the real sweep from here on).
    exec.wb_writes = exec.wb_writes.saturating_add(param_count(n) + (n * n) as u64);
    exec.wb_changes = exec.wb_changes.saturating_add(wb_changed);

    // ---- state carrier: exact dequant of the codes (§4.2 read law; the next step and any
    // eval/gen resume read THIS — quantization-while-learning applies to the fast weight).
    for (s, &c) in exec.s_state.iter_mut().zip(exec.s_q.iter()) {
        *s = f16_to_f32(c);
    }

    // ---- instrumentation (engine_step mirror; V-B scoping documented in the module header):
    // m_freq/n_tokens/CE ring + decay EMA YES; d_act/d_gate NO (no h-channel); e_state
    // stays 0 (h is never written in VB; S's posture is fixed f16 → no R_gate ladder).
    exec.m_freq[x_t as usize] += 1;
    exec.n_tokens += 1;
    let idx = exec.ce_pos & ((1usize << exec.eval_shift) - 1);
    exec.ce_window[idx] = ce;
    exec.ce_pos += 1;
    exec.ce_decay_ema = if exec.ce_decay_ema.is_nan() {
        ce
    } else {
        CE_DECAY * exec.ce_decay_ema + (1.0 - CE_DECAY) * ce
    };
    exec.onehot_prev = x_t1 as i32;
    ce
}

// ---------------------------------------------------------------------------
// Forward-only walk variants (§6.1/§6.2 law: eval/gen, NO RNG, NO learning)
// ---------------------------------------------------------------------------

/// Forward-only state transition (the §3.4 law, no learning): S' from S. The VB analogue of
/// eval::next_state.
pub fn next_state(params: &Params, fixed: &VbFixed, s: &[f32], x_t: u8) -> Vec<f32> {
    forward_state(params, fixed, s, x_t).s_new
}

/// Public peek bundle for tests/inspection: the fresh state AND the projections of the
/// token (r, v) plus the frozen-transition intermediates the law's hand-checks need.
pub struct VbPeek {
    pub s_new: Vec<f32>,
    pub r: Vec<f32>,
    pub v: Vec<f32>,
    pub a: Vec<f32>,
    pub khat: Vec<f32>,
    pub ktil: Vec<f32>,
}

/// Forward-only peek: the state update plus the intermediates (test/inspection law port).
pub fn peek_state(params: &Params, fixed: &VbFixed, s: &[f32], x_t: u8) -> VbPeek {
    let f = forward_state(params, fixed, s, x_t);
    VbPeek {
        s_new: f.s_new,
        r: f.r,
        v: f.v,
        a: f.a,
        khat: f.khat,
        ktil: f.ktil,
    }
}

/// Forward-only CE for one token (no learning, no RNG, softcap OFF — the eval walk never
/// caps, byte-identical law to eval::forward_ce). Reads S at fp32 carrier precision.
pub fn forward_ce(params: &Params, fixed: &VbFixed, s: &[f32], x_t: u8, x_t1: u8) -> f32 {
    let fwd = forward_state(params, fixed, s, x_t);
    let ro = readout_full(params, &fwd.s_new, &fwd.r, &fwd.ktil, &fwd.v, false);
    let p_next = softmax_probs(&ro.logits);
    ce_of_probs(&p_next, x_t1)
}

// ---------------------------------------------------------------------------
// Held-out protocol (§6.2, V-B walk)
// ---------------------------------------------------------------------------

/// One held-out slice walked forward-only with CARRIED S (the interleaved-tick shape of
/// eval::eval_slice_tick, VB edition). Burn-in: the FIRST 2^12 bytes of H, global, once.
pub fn vb_eval_slice_tick(
    params: &Params,
    fixed: &VbFixed,
    held_out: &[u8],
    start: usize,
    weval: usize,
    s_in: &[f32],
    h1: f64,
) -> (EvalTick, Vec<f32>) {
    let burn = 1usize << 12; // 4 KiB context budget (global over H, once)
    let end = (start + weval).min(held_out.len());
    let mut s = s_in.to_vec();
    let mut ce_sum = 0.0f64;
    let mut ce_n = 0usize;
    for k in start..end {
        let ce = forward_ce(params, fixed, &s, held_out[k], held_out.get(k + 1).copied().unwrap_or(held_out[k]));
        s = next_state(params, fixed, &s, held_out[k]);
        if k >= burn {
            ce_sum += ce as f64;
            ce_n += 1;
        }
    }
    let ce = if ce_n > 0 { (ce_sum / ce_n as f64) as f32 } else { f32::NAN };
    (EvalTick { tick: 0, ce, delta1: ce - h1 as f32 }, s)
}

/// Full §6.2 held-out protocol, V-B edition (zero-init S; the standalone `eval` verb walk):
/// one reported tick per W_eval bytes with the state carried; the §6.2 burn-in is the FIRST
/// 2^12 bytes of H (global once), excluded from every reported CE.
pub fn heldout_protocol_vb(
    params: &Params,
    fixed: &VbFixed,
    held_out: &[u8],
    eval_shift: u32,
    h1: f64,
) -> Vec<EvalTick> {
    let weval = 1usize << eval_shift;
    let n = params.nh;
    let mut s = vec![0.0f32; n * n];
    let mut out = Vec::new();
    let mut tick = 0u64;
    let mut i = 0usize;
    while i < held_out.len() {
        let (t, s2) = vb_eval_slice_tick(params, fixed, held_out, i, weval, &s, h1);
        out.push(EvalTick { tick, ..t });
        s = s2;
        tick += 1;
        i += weval;
    }
    out
}

// ---------------------------------------------------------------------------
// Generation (§6.1, V-B walk)
// ---------------------------------------------------------------------------

/// Sample one byte from pre-computed logits (Utf8Mask + greedy/temperature law verbatim
/// from gen.rs::sample_byte's tail; argmax bit-reproducible, ties → lowest byte index).
pub fn sample_byte_from_logits(
    logits: &[f32],
    mask: &Utf8Mask,
    temp: Option<f32>,
    gen_rng: &mut ChaCha8,
) -> u8 {
    let mut logits = logits.to_vec();
    mask.apply(&mut logits);
    if let Some(t) = temp {
        let inv = 1.0 / t;
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; logits.len()];
        let mut z = 0.0f32;
        for (p, l) in probs.iter_mut().zip(logits.iter()) {
            let e = ((*l - mx) * inv).exp();
            *p = e;
            z += e;
        }
        for p in probs.iter_mut() {
            *p /= z;
        }
        let u = gen_rng.next_f01();
        let mut acc = 0.0f32;
        for (b, p) in probs.iter().enumerate() {
            acc += *p;
            if u < acc {
                return b as u8;
            }
        }
        255
    } else {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (b, l) in logits.iter().enumerate() {
            if *l > bv {
                bv = *l;
                best = b;
            }
        }
        best as u8
    }
}

/// §6.1 generation, V-B edition: walk the prompt bytes through the forward state update
/// (S_t accumulates over the prompt), then the SAME Utf8Mask + sample loop as gen.rs.
/// Readout convention: the logits predicting x_{t+1} come from token x_t's projections
/// (r_t, k̃_t, v_t) against S_t — the state AFTER x_t's update (the training step's own
/// convention). An empty prompt is treated as the CLI's documented default prompt byte
/// 0x61. `gen_softcap` applies the cap only when explicitly requested (generation never
/// caps by default, byte-identical law to V-A).
pub fn generate_vb(
    params: &Params,
    fixed: &VbFixed,
    s0: &[f32],
    prompt: &[u8],
    len: usize,
    gen_softcap: bool,
    temp: Option<f32>,
    gen_seed: u64,
) -> Vec<u8> {
    let prompt_eff: Vec<u8> = if prompt.is_empty() { vec![0x61] } else { prompt.to_vec() };
    let mut s = s0.to_vec();
    let mut mask = Utf8Mask::new();
    let mut fwd: VbFwd = forward_state(params, fixed, &s, prompt_eff[0]);
    for &b in &prompt_eff {
        mask.advance(b);
        fwd = forward_state(params, fixed, &s, b);
        s = fwd.s_new.clone();
    }
    let mut gen_rng = ChaCha8::from_u64_seed(gen_seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let ro = readout_full(params, &fwd.s_new, &fwd.r, &fwd.ktil, &fwd.v, gen_softcap);
        let b = sample_byte_from_logits(&ro.logits, &mask, temp, &mut gen_rng);
        out.push(b);
        mask.advance(b);
        fwd = forward_state(params, fixed, &s, b);
        s = fwd.s_new.clone();
    }
    out
}

// ---------------------------------------------------------------------------
// The training stream driver (train.rs::train_stream's shape, VB walk)
// ---------------------------------------------------------------------------

/// §3.4 V-B training driver: the SAME interleaved held-out protocol, burn-in, snapshot/
/// restore law, H1/H2 references, sustained-escape instruments and report shape as
/// train.rs::train_stream — but the per-token step is `vb_step` and the persistent state is
/// the delta-rule S at its fixed f16 posture. NO R_gate scheduler consult, NO structural
/// ticks, NO d_act/d_gate updates (documented V-B scoping). `births/prunes/noops` are 0;
/// `struct_run_log`/`gpu_ce_series`/`gpu_batch_len_log` are empty by construction;
/// `state_matter` reports S's fixed posture (Fp16Sr unless manually overridden). The
/// `quick_mode` flag doubles as the quiet flag (it silences the stderr summary line).
#[allow(clippy::too_many_lines)]
pub fn train_stream_vb(
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quick_mode: bool,
) -> (TrainReport, Params, Exec) {
    // init ritual copied from train_stream (Params::new + seed_input_rows + the seeded
    // ChaCha8 step chain); the structural salt draw is kept so the SplitMix64 chain state
    // matches the V-A shape (no structural ticks consume it in VB mode — documented).
    let mut sm = SplitMix64::new(cfg.seed);
    let mut params = Params::new(cfg.nh, cfg.slab, cfg.rung, &mut sm);
    params.seed_input_rows(&mut sm, 0.05); // [NEW-default] small seeded input rows (D-init)
    let n_params = param_count(cfg.nh);
    let mut adam = AdamMoments::new(n_params);
    let mut exec = Exec::new(cfg.nh, cfg.eval_shift);
    exec.vb = true;
    // wave H1 (§4.7/D-VH-3): the V-B route is the R0-only posture ("R0 only", §3.4/
    // §2.3-row-4) — the ladder is scope-refused at the CLI (LADDER_SCOPE_VB_MSG, exit 1)
    // and this driver asserts the invariant (§A.1: exit 5 is the assertion class; the CLI
    // refusals make the surface unreachable).
    debug_assert!(
        matches!(cfg.rung, crate::matter::Rung::R0),
        "§4.7 weight-ladder scope: the V-B route is the R0-only posture; a non-R0 START rung must be refused at the CLI (src/cli.rs cmd_train)"
    );
    exec.weight_rung = cfg.rung;
    exec.s_state = vec![0.0f32; cfg.nh * cfg.nh]; // S₀ = 0 (paper eq 16)
    exec.s_q = vec![0u16; cfg.nh * cfg.nh];
    // posture: S lives at a FIXED f16+SR posture (the audited N²·2 B V-B VRAM row); the h
    // channel is never written in VB (e_state_ema rests at 0). A logged manual --state-rung
    // override is still honoured for bookkeeping (inert: the scheduler is never consulted).
    exec.state = StateMatter::Fp16Sr;
    if let Some(m) = cfg.state_rung_override {
        exec.state = m;
    }
    let fixed = VbFixed::fixed_new(cfg.nh, cfg.seed);
    let h1 = h1_unigram(held_out);
    let h2 = h2_bigram(held_out);

    let step_rng = &mut ChaCha8::from_u64_seed(cfg.seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let _salt = sm.next(); // chain-parity draw (structural ticks absent in VB mode)

    let train_len = corpus.len().saturating_sub(1);
    let mut online_sum = 0.0f64;
    let mut online_n: u64 = 0;
    let target = train_len.min(cfg.max_tokens as usize);

    // BLK-10: online CE of the LIVE stream at each scheduled eval-tick boundary.
    let mut online_at_ticks: Vec<f32> = Vec::new();
    let mut online_last: Vec<f32> = Vec::with_capacity(1024);
    // M-6: INTERLEAVED held-out eval state (cold start; the carried S between ticks)
    let weval = 1usize << cfg.eval_shift;
    let mut held_s: Vec<f32> = vec![0.0f32; cfg.nh * cfg.nh];
    let mut held_cursor: usize = 0;
    let mut eval_ticks: Vec<EvalTick> = Vec::new();
    // P1 instruments (M-2): escape tracking + ‖W_out‖₁ at tick boundaries (shared machinery)
    let mut escape_at: Option<u64> = None;
    let mut wout_l1_at_ticks: Vec<f32> = Vec::new();
    let mut last_wout_l1 = 0.0f32; // zero-init W_out ⇒ the instrument starts at 0 (V-A parity)

    for t in 0..target {
        let x_t = corpus[t];
        let x_t1 = corpus[t + 1];
        let ce = vb_step(
            &mut params, &mut exec, &mut adam, cfg.rule, cfg.softcap, cfg.eta_core,
            cfg.eta_out_factor, x_t, x_t1, (t + 1) as u64, step_rng, &fixed,
        );
        online_sum += ce as f64;
        online_n += 1;
        if online_last.len() == 1024 {
            online_last.remove(0);
        }
        online_last.push(ce);

        // ---- §3.5 step 9 (M-6) VB edition: scheduled held-out eval, INTERLEAVED — pause,
        // snapshot (Snapshot carries the VB state additively), walk ONE W_eval slice of H
        // forward-only (VB walk: no RNG, no learning), restore bit-exactly. The R_gate
        // scheduler is NOT consulted: S's posture is fixed f16 (documented scoping).
        if (t + 1) % weval == 0 && held_cursor < held_out.len() {
            let boundary_tokens = (t + 1) as u64;
            let snap = crate::eval::snapshot(&exec, &adam, &params, step_rng);
            let (et, held_after) = vb_eval_slice_tick(
                &params, &fixed, held_out, held_cursor, weval, &held_s, h1,
            );
            eval_ticks.push(EvalTick { tick: boundary_tokens / (weval as u64), ..et });
            held_s = held_after;
            held_cursor += weval;
            online_at_ticks.push(exec.ce_decay_ema);
            crate::eval::restore(&mut exec, &mut adam, step_rng, snap);
            if escape_at.is_none() {
                if let Some(ix) = sustained_escape_tick(&eval_ticks, h1) {
                    escape_at = Some((ix as u64 + 1) * (weval as u64));
                }
            }
            let l1 = w_out_l1(&params);
            wout_l1_at_ticks.push(l1);
            last_wout_l1 = l1;
        }
    }

    let vram = vram_table_bytes(cfg.nh, cfg.slab, cfg.rung, cfg.eval_shift, true);
    let escaped = sustained_escape(&eval_ticks, h1);
    let mean = (online_sum / online_n.max(1) as f64) as f32;
    let last_window_mean = if online_last.is_empty() {
        mean
    } else {
        (online_last.iter().sum::<f32>() / online_last.len() as f32) as f32
    };
    // BLK-10: mean online CE over the FINAL 4 scheduled eval ticks (fallback = stream mean
    // when no tick completed — the same documented fallback as the V-A driver).
    let online_ce_final = if online_at_ticks.is_empty() {
        mean
    } else {
        let k = online_at_ticks.len().min(4);
        online_at_ticks[online_at_ticks.len() - k..].iter().sum::<f32>() / k as f32
    };
    let stuck_frac = if exec.wb_writes > 0 {
        exec.wb_changes as f64 / exec.wb_writes as f64
    } else {
        0.0
    };
    if !quick_mode {
        eprintln!(
            "train(VB): tokens={target} online CE={mean:.6} last-window={last_window_mean:.6} H1={h1:.6} H2={h2:.6} births=0 prunes=0 noops=0 state={:?} e_state={:.5} ||W_out||1={:.4} stuck-fraction={stuck_frac:.6}",
            exec.state, exec.e_state_ema, last_wout_l1,
        );
    }
    let rep = TrainReport {
        online_ce_mean: mean,
        online_ce_last_window: last_window_mean,
        eval_ticks,
        h1,
        h2,
        births: 0, // no structural machinery in VB mode (documented scoping)
        prunes: 0,
        vram_computed: vram,
        online_ce_final,
        online_ce_at_ticks: online_at_ticks,
        escaped_sustained: escaped,
        escape_at,
        w_out_l1: last_wout_l1,
        wout_l1_at_ticks,
        stuck_frac,
        writes: exec.wb_writes,
        changes: exec.wb_changes,
        birth_limited_noops: exec.birth_limited_noops,
        state_matter: exec.state,
        struct_run_log: Vec::new(), // no structural ticks in VB mode
        gpu_ce_series: Vec::new(), // the CPU-only VB route has no G13 accessor
        gpu_batch_len_log: Vec::new(), // no GPU batches (VB is CPU-path only)
        calibrated_theta: cfg.calibrated_theta.clone(), // §5.5 (wave D): unchanged (VB has no structural gate)
        save_every_snapshots: 0, // the VB route: no D-G5 snapshot seam (CLI refuses the arm)
        // wave G2: the V-B route carries no wall seam either (honest un-measured rows).
        w_out_l1_at_escape: None,
        w_out_l1_rows: Vec::new(),
        cost_measured: None,
        cost_rows: cost_rows_unmeasured(cfg.nh, cfg.rung, cfg.slab, cfg.eval_shift),
        // ---- wave H1 (§4.7): the V-B route carries NO ladder driver (scope-refused at
        // the CLI; D-VH-3) — the outcome fields honestly report the R0 posture and no
        // events; the last-window instrument is un-measured here (report field, not a
        // CLI row — the row only prints on event runs).
        ladder_rung: cfg.rung,
        ladder_w_gate_tick: 0,
        ladder_events: 0,
        stuck_frac_last_window: 0.0,
        // wave H2 (§5.4/D-VY-11): the V-B route never arms the young law (the "R0 only"
        // posture, scope-refused at the CLI) — honest false/0s.
        young_matter_armed_end: false,
        young_matter_units_end: 0,
        young_matter_a_young: 0,
        // wave K (D-K-2/D-K-4): the V-B route carries no fdinfo sampler (the zero-touch
        // law); the vram verb's measured_engine_session is the opt-in arm — None here.
        vram_peak_delta: None,
    };
    (rep, params, exec)
}
