//! §3 execution loop (V-A spine, equation level, per token) + §5 growth machinery.
//!
//! One step of §3.5 = `engine_step` (steps 1–7 numbered inline); the hand-rolled reference
//! walk in tests/reference_loop.rs proves loop-order equivalence on a small fixture.
//!
//! §3.1 (minGRU form, γ = 2/3 candidate normalization):
//!   h̃_t = tanh(γ·(W_in·oh + W_hh·h_{t−1} + b_h));  g_t = σ(W_inα·oh + W_hhα·h_{t−1} + b_α)
//!   h_t = (1 − g_t)⊙h_{t−1} + g_t⊙h̃_t
//! §3.2: logits = W_out·h_t + b_out; softcap tanh(z/30)·30 (default ON, training only);
//!   CE nats; W_out zero-init.
//! §3.3: readout gradient exact; core one-step-truncated (h_{t−1} frozen); Adam groups
//!   core(η) / readout(η_out = 100η). The ONLY route into matter is §4.3 SR writeback.
//!
//! NOTE: the training step keeps a transient fp32 copy of each family for the optimizer
//! (the A-matter accumulator of §3.3/§4.6 — never stored long-term; it lives and dies
//! within one call).

use crate::matter::{WTensor, VOCAB, WritebackRule};
use crate::model::{AdamMoments, Params, Exec};
use crate::u::{sigmoid, ChaCha8};
// Annex C tracks (per-session state): Eprop/Decoll/force arms + trace state.
use crate::annexc::{TrackCtx, TRACE_DECAY};

pub const GAMMA_CAND: f32 = 2.0 / 3.0; // §3.1 γ
pub const SOFTCAP: f32 = 30.0; // §3.2 C=30
pub const DISS_EMA: f32 = 0.95; // §5.1 γ EMA
pub const TEVO: u64 = 128; // §5.2 T_evo tokens
pub const TWARM: u64 = 65_536; // §5.2 t_warm = 2^16
pub const TCOOL: i64 = 51_200; // §5 cooldown (lineage 400 via T_evo)
pub const A_MIN: u32 = 25_600; // §5.2/§5.3 A_min = A_prune
pub const K_SPLIT: usize = 8;
pub const K_PRUNE: usize = 8;

/// §5 growth constants as a cfg-projection (wave G1, D-G2): the §7 CLI knob table
/// exposes `--warmup`, `--cooldown-tokens`, `--age-min`, `--k-split`, `--k-prune`
/// (defaults 65,536 / 51,200 / 25,600 / 8 / 8 — the §5 constants table's values, which
/// were hard-coded here as TWARM/TCOOL/A_MIN/K_SPLIT/K_PRUNE and REMAIN as those
/// constants). structural_tick consumes THIS bundle; the DEFAULT bundle is
/// field-for-field the old constants, so the pre-wave-G1 default path is bit-identical.
/// (Denominations: t_warm warmup guard and cooldown/age are TOKEN-denominated per the
/// §5 constants table ("t_warm = 2^16 tokens", "T_cool = 400·T_evo = 51,200 tokens",
/// "A_min = 200·T_evo = 25,600 tokens"); the tracker BURN cadence is per structural
/// tick (§5.1 per-tick law; wave-A D-struct-burn). The CLI knobs set the THRESHOLDS,
/// never the TEVO cadence — D-G2.)
pub struct GrowthBounds {
    /// §5.2 trigger 1: the warmup guard t ≥ t_warm (tokens; §7 default 65,536).
    pub warmup: u64,
    /// §5.2 rule 5 (both cooldowns ← T_cool), tokens; §7 default 51,200.
    pub tcool: i64,
    /// §5.2 conjunct (3) / §5.3 A_prune, tokens; §7 default 25,600.
    pub age_min: u32,
    /// §5.2 births per tick budget (§7 default 8).
    pub k_split: usize,
    /// §5.3 prunes per tick budget (§7 default 8).
    pub k_prune: usize,
}

impl Default for GrowthBounds {
    fn default() -> Self {
        // The DEFAULTS are the §5 constants table values — the same numbers that were
        // hard-coded below (bit-for-bit default law; wave-G1 golden discipline).
        GrowthBounds { warmup: TWARM, tcool: TCOOL, age_min: A_MIN, k_split: K_SPLIT, k_prune: K_PRUNE }
    }
}
pub const K_SYN: usize = 4;
pub const THETA_SYN: f32 = 0.02;
pub const W_SYN: f32 = 0.01;
pub const W_MIN: f32 = 0.005;
pub const SIGMA_M: f32 = 0.2;
pub const BRIDGE: f32 = 0.05;
pub const ETA_OUT_FACTOR: f32 = 100.0; // §1.2-1/§3.3 (strong end of the 10–100× range)
/// §2.2 canonical CE-window decay (0.995, instrumentation row; also used by r_gate.rs's
/// G-CE window and the CLI online rows).
pub const CE_DECAY: f32 = 0.995;
pub const ADAM_B1: f32 = 0.9;
pub const ADAM_B2: f32 = 0.999; // [NEW-default] Adam β pair (published standard; spec pins LRs only)

pub fn onehot(x: u8, oh: &mut [f32]) {
    oh.iter_mut().for_each(|v| *v = 0.0);
    oh[x as usize] = 1.0;
}

/// Adam step on an fp32 span (bias-corrected; §3.3 Adam groups).
pub fn adam_step(w: &mut [f32], grad: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, b1: f32, b2: f32, t: u64) {
    let (l, mm, vv) = (lr, m, v);
    let bc1 = 1.0 - b1.powi(t as i32);
    let bc2 = 1.0 - b2.powi(t as i32);
    for i in 0..w.len() {
        mm[i] = b1 * mm[i] + (1.0 - b1) * grad[i];
        vv[i] = b2 * vv[i] + (1.0 - b2) * grad[i] * grad[i];
        let mh = mm[i] / bc1;
        let vh = vv[i] / bc2;
        w[i] -= l * mh / (vh.sqrt() + 1e-8);
    }
}

/// AdaMax step on an fp32 span (the Adam variant, Kingma & Ba §7; Annex C.3 published
/// DECOLLE constants ride THIS form via --track-decoll-adamax, D-A13):
///   m ← β1·m + (1 − β1)·g;  v ← max(β2·v, |g|);
///   w ← w − lr · (m/(1 − β1^t)) / v.
/// Zero-grad guard: a zero gradient with v still 0 produces no motion (the published
/// update's value; defensive only — m is 0 there as well). Same accumulation order as
/// the engine's adam_step (the determinism law: no reassociation).
pub fn adamax_step(w: &mut [f32], grad: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, b1: f32, b2: f32, t: u64) {
    let bc1 = 1.0 - b1.powi(t as i32);
    for i in 0..w.len() {
        m[i] = b1 * m[i] + (1.0 - b1) * grad[i];
        v[i] = (b2 * v[i]).max(grad[i].abs());
        if v[i] == 0.0 {
            continue; // 0/0 guard (no motion when nothing has ever been seen)
        }
        w[i] -= lr * (m[i] / bc1) / v[i];
    }
}

/// Span offsets of the core Adam group [W_hv, W_hh, W_inα, W_hhα, b] — the §2.1 single core
/// bias; spans are relative to the core group base (= OUT_LEN, i.e. after W_out + b_out).
pub fn core_offsets(n: usize) -> [usize; 5] {
    let n256 = n * VOCAB;
    let nn = n * n;
    [0, n256, n256 + nn, 2 * n256 + nn, 2 * n256 + 2 * nn]
}

/// §4.5 (wave G1, D-G8): the Zipf-normalized input learning rate, the law VERBATIM:
///   η_b = η / sqrt(f_b + 0.01)
/// with f_b = m[b] / n (the per-byte count over the tracker's total; the tracker's §2.1
/// carrier is (m: 256 i32, n: 1 i64)). The +0.01 smoothing constant prevents an infinite
/// rate at unseen bytes (f = 0 ⇒ η/0.1 = 10η) and keeps f64 accuracy under small counts.
/// Returns η when freq-lr is off (the default: the flag-off bit-identity law).
pub fn eta_zipf(eta: f32, m_freq: &[i32], n_tokens: u64) -> f32 {
    let mb = m_freq.len().saturating_sub(1);
    let m = m_freq[mb] as f64;
    let f = m / (n_tokens.max(1) as f64);
    (eta as f64 / (f + 0.01).sqrt()) as f32
}

pub const CORE_LEN: fn(usize) -> usize = |n| 2 * n * VOCAB + 2 * n * n + n;
pub const OUT_LEN: fn(usize) -> usize = |n| n * VOCAB + VOCAB; // W_out then b_out (row-major 256×n)

#[allow(clippy::too_many_lines)]
/// The §3.5 step with NO track: the exact pre-Annex-C behaviour (flag-off bit-identity
/// law). Track mode = None ⇒ identical arithmetic, byte-for-byte (pinned by the golden
/// pin against the pre-refactor binary in tests/annexc_tracks.rs).
pub fn engine_step(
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
) -> f32 {
    // (freq-lr, wave G1 D-G8): absent here = the flag-off wrapper — `exec.m_freq`'s last
    // entry is read by engine_step_impl's η law only through the `freq_lr` flag, which
    // this default-path wrapper pins OFF (bit-identical pre-G1 path).
    let freq = false;
    engine_step_impl(params, exec, adam, rule, softcap, eta_core, eta_out_factor, x_t, x_t1, step_index, rng, None, freq)
}

#[allow(clippy::too_many_lines)]
pub fn engine_step_impl(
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
    track: Option<&mut TrackCtx>,
    freq_lr: bool,
) -> f32 {
    let mut track = track;
    let n = params.nh;
    // ---- §4.5 Zipf LR (wave G1, D-G8): WHEN --freq-lr is armed, the token's input LR is
    // η_b = η / √(f_b + 0.01) with f_b = m_freq[b]/n (the §2.1 tracker (m, n)). IMPORTANT:
    // the η_b read happens BEFORE step 7 increments m_freq[x_t] and n_tokens, so the rate
    // is a function of the PAST counts only — the token being learned does not raise its
    // own rate (a per-step causal read; D-G8). `freq_lr` false keeps eta_t = η_core
    // bit-identically (the flag-off law; §4.5 "optional (off by default)").
    let eta_t = if freq_lr {
        eta_zipf(eta_core, &exec.m_freq, exec.n_tokens)
    } else {
        eta_core
    };
    // ---- Step 1: onehot (i32 → fp32 onehot)
    let mut oh = vec![0.0f32; VOCAB];
    onehot(x_t, &mut oh);

    // ---- Step 2: dequantize all Q-matter read this step (§4.2; exact).
    // Wave H2 (§5.4, D-VY-3): with the young-matter armed the four matrix families
    // dequantize per-unit (unit r's row from the YOUNG tensor iff the unit is young);
    // W_out and the bias families are NOT dispatched (D-VY-5). Flag-off (the default):
    // the plain §4.2 reads, byte-identical to the pre-wave path.
    let mut w_hv = match &params.young {
        Some(ys) => dequant_young(&params.w_hv, 0, ys, n, VOCAB),
        None => parameters_dequant(&params.w_hv, n, VOCAB),
    };
    let mut w_ina = match &params.young {
        Some(ys) => dequant_young(&params.w_ina, 2, ys, n, VOCAB),
        None => parameters_dequant(&params.w_ina, n, VOCAB),
    };
    let mut w_hh = match &params.young {
        Some(ys) => dequant_young(&params.w_hh, 1, ys, n, n),
        None => parameters_dequant(&params.w_hh, n, n),
    };
    let mut w_hha = match &params.young {
        Some(ys) => dequant_young(&params.w_hha, 3, ys, n, n),
        None => parameters_dequant(&params.w_hha, n, n),
    };
    let mut w_out = parameters_dequant(&params.w_out, VOCAB, n);
    let mut b_h = vec![0.0f32; n];
    let mut b_out = vec![0.0f32; VOCAB];
    params.dequant_bias(&params.b, &mut b_h);
    params.dequant_bias(&params.b_out, &mut b_out);

    exec.load_state();
    let h_prev = exec.h.clone();

    // ---- Step 3: forward recurrence (§3.1)
    let mut cand = vec![0.0f32; n];
    let mut gate = vec![0.0f32; n];
    for r in 0..n {
        let mut s = b_h[r];
        let mut ga = b_h[r];
        for j in 0..VOCAB {
            s += w_hv[r * VOCAB + j] * oh[j];
            ga += w_ina[r * VOCAB + j] * oh[j];
        }
        for j in 0..n {
            s += w_hh[r * n + j] * h_prev[j];
            ga += w_hha[r * n + j] * h_prev[j];
        }
        cand[r] = (GAMMA_CAND * s).tanh();
        gate[r] = sigmoid(ga);
    }
    let h_new: Vec<f32> = (0..n)
        .map(|r| (1.0 - gate[r]) * h_prev[r] + gate[r] * cand[r])
        .collect();

    // logits fp32 always (§3.2); softcap optional default ON (training only)
    let mut logits = b_out.clone();
    for (b, row) in logits.iter_mut().zip(w_out.chunks_exact(n)) {
        let mut s = 0.0f32;
        for j in 0..n {
            s += row[j] * h_new[j];
        }
        *b += s;
    }
    if softcap {
        for l in logits.iter_mut() {
            *l = (*l / SOFTCAP).tanh() * SOFTCAP;
        }
    }
    let mut mx = f32::NEG_INFINITY;
    for &l in &logits {
        mx = mx.max(l);
    }
    let mut p_next = vec![0.0f32; VOCAB];
    let mut zsum = 0.0f32;
    for (l, o) in logits.iter().zip(p_next.iter_mut()) {
        let e = (l - mx).exp();
        *o = e;
        zsum += e;
    }
    for o in p_next.iter_mut() {
        *o /= zsum;
    }
    let ce = -(p_next[x_t1 as usize].max(f32::EPSILON)).ln();

    // ---- Step 4: gradients (§3.3) + Adam
    let mut resid = vec![0.0f32; VOCAB];
    resid[x_t1 as usize] = p_next[x_t1 as usize] - 1.0;
    for k in 0..VOCAB {
        if x_t1 as usize != k {
            resid[k] = p_next[k];
        }
    }
    // §3.2 softcap chain rule (BLK-M; D-softcap-grad, training-only): any gradient that
    // flows out of the CAPPED logits must cross the cap's Jacobian ∂z/∂s = 1 − (z/C)²,
    // evaluated at the capped value; with the cap off the factor is exactly 1.
    let jac = softcap_jacobian(&logits, softcap);
    let mut delta = vec![0.0f32; n];
    for k in 0..VOCAB {
        let rk = resid[k] * jac[k];
        if rk != 0.0 {
            for j in 0..n {
                delta[j] += w_out[k * n + j] * rk;
            }
        }
    }
    let mut gc = vec![0.0f32; n];
    let mut gg = vec![0.0f32; n];
    // ---- Annex C seam (spec Annex C lines 1521–1627; src/annexc.rs registry D-A3..A6):
    // the core credit assignment is REPLACED per track mode; the default arm below is
    // byte-identical to the pre-Annex-C code (flag-off bit-identity law).
    // C.1 eprop: update the ψ-weighted eligibility traces, then L_t = B·δ with δ the
    // EXACT vector above (the readout path and the broadcast share the same δ); gc/gg
    // carry the broadcast signal (the per-synapse trace multiply happens at the gc_all
    // fill below — the three-factor Δw = −η_core·L·ε̄ form).
    // C.3 decoll: per-presyn traces (two spaces), the frozen-random local readout
    // Y = G·h_t and local error e^G = Gᵀ(Y − y); gc/gg carry e^G (the readout path on
    // the TRUE CE stays byte-identical — C.3 law change 2).
    let mode = track.as_ref().map_or(crate::annexc::TrackMode::None, |t| t.mode);
    match mode {
        crate::annexc::TrackMode::None => {
            for r in 0..n {
                gc[r] = delta[r] * gate[r] * (1.0 - cand[r] * cand[r]); // ∂h/∂h̃ path
                gg[r] = delta[r] * (cand[r] - h_prev[r]); // ∂h/∂g path
            }
        }
        crate::annexc::TrackMode::Eprop => {
            let t = track.as_mut().expect("eprop TrackCtx");
            for c in 0..n {
                let psi_c = 1.0 - cand[c] * cand[c]; // candidate-path ψ (spec C.1 trace form)
                let psi_g = gate[c] * (1.0 - gate[c]) * (cand[c] - h_prev[c]); // gate-path ψ^g
                let tr = &mut t.eprop_tr_hv[c * VOCAB..(c + 1) * VOCAB];
                for (tv, s) in tr.iter_mut().zip(oh.iter()) {
                    *tv = TRACE_DECAY * *tv + s * psi_c;
                }
                let tr = &mut t.eprop_tr_hh[c * n..(c + 1) * n];
                for (tv, s) in tr.iter_mut().zip(h_prev.iter()) {
                    *tv = TRACE_DECAY * *tv + s * psi_c;
                }
                let tr = &mut t.eprop_tr_ina[c * VOCAB..(c + 1) * VOCAB];
                for (tv, s) in tr.iter_mut().zip(oh.iter()) {
                    *tv = TRACE_DECAY * *tv + s * psi_g;
                }
                let tr = &mut t.eprop_tr_hha[c * n..(c + 1) * n];
                for (tv, s) in tr.iter_mut().zip(h_prev.iter()) {
                    *tv = TRACE_DECAY * *tv + s * psi_g;
                }
                t.eprop_tr_b_cand[c] = TRACE_DECAY * t.eprop_tr_b_cand[c] + psi_c;
                t.eprop_tr_b_gate[c] = TRACE_DECAY * t.eprop_tr_b_gate[c] + psi_g;
            }
            // L = B·δ (D-A2: the O(1)-per-row sparse-binary broadcast)
            for c in 0..n {
                let lc = crate::annexc::b_row_apply(t, c, &delta);
                gc[c] = lc;
                gg[c] = lc;
            }
        }
        crate::annexc::TrackMode::Decoll => {
            let t = track.as_mut().expect("decoll TrackCtx");
            for (p, s) in t.decoll_p_oh.iter_mut().zip(oh.iter()) {
                *p = TRACE_DECAY * *p + *s;
            }
            for (p, s) in t.decoll_p_h.iter_mut().zip(h_prev.iter()) {
                *p = TRACE_DECAY * *p + *s;
            }
            // Y = G·h_t (row-major frozen G over the fp32 state; j-ascending)
            let mut yl = vec![0.0f32; VOCAB];
            for k in 0..VOCAB {
                let row = &t.g[k * n..(k + 1) * n];
                let mut s = 0.0f32;
                for j in 0..n {
                    s += row[j] * h_new[j];
                }
                yl[k] = s;
            }
            // e^G = Gᵀ(Y − y): k-ascending accumulation into the hidden error
            let mut eerr = vec![0.0f32; n];
            for k in 0..VOCAB {
                let d = yl[k] - if k as u8 == x_t1 { 1.0f32 } else { 0.0 };
                let row = &t.g[k * n..(k + 1) * n];
                for j in 0..n {
                    eerr[j] += row[j] * d;
                }
            }
            for r in 0..n {
                gc[r] = eerr[r];
                gg[r] = eerr[r];
            }
        }
    }

    // readout group (η_out) — gradients THROUGH the capped logits (BLK-M): the residual of
    // the softmax-CE readout gradient is jacobian-weighted (∂L/∂logits_pre = resid ⊙ (1 − (z/C)²)).
    let n_out = OUT_LEN(n);
    let mut go = vec![0.0f32; n_out];
    for k in 0..VOCAB {
        let rk = resid[k] * jac[k];
        if rk != 0.0 {
            for j in 0..n {
                go[k * n + j] = rk * h_new[j];
            }
        }
        go[VOCAB * n + k] = rk;
    }
    let mut w_out_f = w_out.clone();
    let mut b_out_f = b_out.clone();
    {
        let (m, v) = (&mut adam.m[..n_out], &mut adam.v[..n_out]);
        // ---- Annex C seams (C.2/C.3): the FORCE arm replaces the W_out ROW optimizer
        // (the w_k RLS mirror is updated at the writeback seam below; the m/v spans are
        // bypassed, D-A7). AdaMax (--track-decoll-adamax, D-A13) swaps the group's
        // step; without a track (mode None, force OFF) this is the exact §3.3 path.
        let force_bypasses_w = track.as_ref().map_or(false, |t| t.force_on);
        let use_adamax = track.as_ref().map_or(false, |t| t.decoll_adamax);
        let (m1, v1) = (&mut m[..VOCAB * n], &mut v[..VOCAB * n]);
        if force_bypasses_w {
            // the readout go vector is still built (b_out needs it) but the rows the
            // FORCE arm replaces MUST NOT move under it: the spans are skipped entirely
            // (the m/v entries receive no increments either — the bypass is total, D-A7).
        } else if use_adamax {
            // published DECOLLE AdaMax constants on the W rows (D-A13)
            adamax_step(
                &mut w_out_f, &go[..VOCAB * n], m1, v1,
                crate::annexc::ADAMAX_LR, crate::annexc::ADAMAX_B1, crate::annexc::ADAMAX_B2, step_index,
            );
        } else {
            adam_step(&mut w_out_f, &go[..VOCAB * n], m1, v1, eta_core * eta_out_factor, ADAM_B1, ADAM_B2, step_index);
        }
        let (m2, v2) = (&mut m[VOCAB * n..], &mut v[VOCAB * n..]);
        // b_out: the spec-literal C.2 reading keeps the bias pathway on the §3.3 readout
        // Adam arm (100× LR) on every track (D-A7); AdaMax swaps it WITH the group (D-A13).
        if use_adamax {
            adamax_step(
                &mut b_out_f, &go[VOCAB * n..], m2, v2,
                crate::annexc::ADAMAX_LR, crate::annexc::ADAMAX_B1, crate::annexc::ADAMAX_B2, step_index,
            );
        } else {
            adam_step(&mut b_out_f, &go[VOCAB * n..], m2, v2, eta_t * eta_out_factor, ADAM_B1, ADAM_B2, step_index);
        }
    }

    // core group (η_core): W_hv, W_hh, W_inα, W_hhα, b (the single §2.1 core bias, used by
    // BOTH the candidate and gate pre-activations; ∂L/∂b = δc + δg)
    let n_core = CORE_LEN(n);
    let [o0, o1, o2, o3, o4] = core_offsets(n);
    let mut gc_all = vec![0.0f32; n_core];
    match mode {
        crate::annexc::TrackMode::None => {
            // ---- the exact §3.3 pre-Annex-C core fill (flag-off bit-identity law).
            for r in 0..n {
                if gc[r] != 0.0 {
                    for j in 0..VOCAB {
                        gc_all[r * VOCAB + j] = gc[r] * oh[j];
                    }
                }
                if gc[r] != 0.0 {
                    for j in 0..n {
                        gc_all[o1 + r * n + j] = gc[r] * h_prev[j];
                    }
                }
                if gg[r] != 0.0 {
                    for j in 0..VOCAB {
                        gc_all[o2 + r * VOCAB + j] = gg[r] * oh[j];
                    }
                }
                if gg[r] != 0.0 {
                    for j in 0..n {
                        gc_all[o3 + r * n + j] = gg[r] * h_prev[j];
                    }
                }
            }
            for r in 0..n {
                gc_all[o4 + r] = gc[r] + gg[r];
            }
        }
        crate::annexc::TrackMode::Eprop => {
            // C.1: the three-factor form. FED gradient = +L_c·ε̄ (D-A5: Adam's own descent
            // applies the minus ⇒ Δw/η_core = −(L ⊗ ε̄) exactly — the pin asserts this).
            let t = track.as_ref().expect("eprop TrackCtx");
            for r in 0..n {
                let lc = gc[r]; // == gg[r] (the broadcast signal L_c)
                for j in 0..VOCAB {
                    gc_all[r * VOCAB + j] = lc * t.eprop_tr_hv[r * VOCAB + j];
                }
                for j in 0..n {
                    gc_all[o1 + r * n + j] = lc * t.eprop_tr_hh[r * n + j];
                }
                for j in 0..VOCAB {
                    gc_all[o2 + r * VOCAB + j] = lc * t.eprop_tr_ina[r * VOCAB + j];
                }
                for j in 0..n {
                    gc_all[o3 + r * n + j] = lc * t.eprop_tr_hha[r * n + j];
                }
                // the shared core bias: the two per-path traces summed (D-A4)
                gc_all[o4 + r] = lc * (t.eprop_tr_b_cand[r] + t.eprop_tr_b_gate[r]);
            }
        }
        crate::annexc::TrackMode::Decoll => {
            // C.3: PER-PRESYN traces (NOT per synapse, the O(N) DECOLLE point).
            // fed_grad[c][j] = −e^G_c·P_j (D-A12). The core spans split by src space:
            // input rows src = oh (256-dim), recurrent rows src = h_{t−1} (n-dim).
            let t = track.as_ref().expect("decoll TrackCtx");
            for r in 0..n {
                let neg_eg = -gc[r]; // gc == e^G_c here
                for j in 0..VOCAB {
                    gc_all[r * VOCAB + j] = neg_eg * t.decoll_p_oh[j];
                }
                for j in 0..n {
                    gc_all[o1 + r * n + j] = neg_eg * t.decoll_p_h[j];
                }
                for j in 0..VOCAB {
                    gc_all[o2 + r * VOCAB + j] = neg_eg * t.decoll_p_oh[j];
                }
                for j in 0..n {
                    gc_all[o3 + r * n + j] = neg_eg * t.decoll_p_h[j];
                }
                // the shared core bias folds both paths (D-A12: 2·e^G via always-on src)
                gc_all[o4 + r] = 2.0 * neg_eg;
            }
        }
    }
    let mut w_hv_f = w_hv.clone();
    let mut w_hh_f = w_hh.clone();
    let mut w_ina_f = w_ina.clone();
    let mut w_hha_f = w_hha.clone();
    let mut b_f = b_h.clone();
    {
        let cm = &mut adam.m[n_out..n_out + n_core];
        let cv = &mut adam.v[n_out..n_out + n_core];
        // ---- D-A13: the AdaMax substitution governs ONLY the readout group (the C.3
        // published constants are an output-layer law); the core group stays on the
        // exact §3.3 Adam on EVERY track (spec "v6 keeps the §3.3 Adam groups" — plural,
        // the core arms unchanged on all three tracks). §4.5 (wave G1, D-G8): with the
        // Zipf law ARMED the per-token rate η_b scopes to the INPUT-side core maps
        // (the two 256-wide W_hv/W_inα rows read by the token's own byte); W_hh/W_hhα
        // and the shared core bias stay on the plain η_core (the recurrent spans and
        // the bias carrier have no per-token byte identity).
        adam_step(&mut w_hv_f, &gc_all[o0..o1], &mut cm[o0..o1], &mut cv[o0..o1], eta_t, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut w_hh_f, &gc_all[o1..o2], &mut cm[o1..o2], &mut cv[o1..o2], eta_core, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut w_ina_f, &gc_all[o2..o3], &mut cm[o2..o3], &mut cv[o2..o3], eta_t, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut w_hha_f, &gc_all[o3..o4], &mut cm[o3..o4], &mut cv[o3..o4], eta_core, ADAM_B1, ADAM_B2, step_index);
        adam_step(&mut b_f, &gc_all[o4..], &mut cm[o4..], &mut cv[o4..], eta_core, ADAM_B1, ADAM_B2, step_index);
    }

    // ---- Annex C.2 FORCE seam (D-A7/D-A8/D-A10): the RLS w rows (the fp32 mirror of
    // the W_out reader) update BEFORE the W_out writeback; the written rows are then the
    // FORCE-updated fp32 values (not the Adam-updated w_out_f). b_out's Adam-updated
    // rows are untouched by FORCE (D-A7: the bias pathway stays on the §3.3 arm).
    if let Some(t) = track.as_mut() {
        if t.force_on {
            let alpha = n as f32; // D-A9
            for k in 0..VOCAB {
                let dt = t.force_dt.max(1) as u64;
                if step_index % dt != 0 {
                    continue; // D-A10: the coarser update interval (--force-dt)
                }
                let wrow = &mut t.force_w[k * n..(k + 1) * n];
                let prow = &mut t.force_p[k * n..(k + 1) * n];
                let f_k = if k as u8 == x_t1 { 1.0f32 } else { 0.0 }; // y_{t+1}[k] (D-A8)
                let _e = crate::annexc::force_class_step(wrow, prow, &h_new, f_k, alpha);
            }
            for r in 0..n {
                for k in 0..VOCAB {
                    w_out_f[k * n + r] = t.force_w[k * n + r]; // the RLS rows write (§4.3)
                }
            }
            // (the W-row Adam arm is bypassed BY CONSTRUCTION above: force_bypasses_w
            // skips the readout adam_step; the rows the RLS wrote dominate at the
            // writeback seam — no residual grad can leak into the replaced span.)
        }
    }

    // ---- Step 5: SR writeback (§4.3; one draw per written scalar, j-ascending per row).
    // §6.4 P2 instrumentation: the changed-code count is accumulated across the whole
    // writeback sweep — writes per step == param_count (one writeback per weight + bias).
    // Wave H2 (§5.4, D-VY-6): with the young-matter armed the sweep writes EACH UNIT'S
    // OWN RUNG per family (young rows into the YOUNG tensor, mature rows into the MAIN
    // tensor — both populations' changed codes accumulate into the same wb_changed
    // counter, so the P2 stuck instrumentation keeps measuring the REAL sweep): the
    // writes stay param_count per step (D-VY-6). Flag-off: the plain family loop.
    let young_armed = params.young.as_ref().map_or(false, |ys| ys.armed);
    let mut wb_changed = 0u64;
    if young_armed {
        let ys = params.young.as_mut().expect("armed");
        let young_t = ys.tensors.as_mut().expect("armed young tensors");
        for r in 0..n {
            if ys.mature[r] {
                wb_changed += params.w_hv.writeback_row(r, &w_hv_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
                wb_changed += params.w_ina.writeback_row(r, &w_ina_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
                wb_changed += params.w_hh.writeback_row(r, &w_hh_f[r * n..(r + 1) * n], rng, rule);
                wb_changed += params.w_hha.writeback_row(r, &w_hha_f[r * n..(r + 1) * n], rng, rule);
            } else {
                wb_changed += young_t.w_hv.writeback_row(r, &w_hv_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
                wb_changed += young_t.w_ina.writeback_row(r, &w_ina_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
                wb_changed += young_t.w_hh.writeback_row(r, &w_hh_f[r * n..(r + 1) * n], rng, rule);
                wb_changed += young_t.w_hha.writeback_row(r, &w_hha_f[r * n..(r + 1) * n], rng, rule);
            }
        }
    } else {
        for r in 0..n {
            wb_changed += params.w_hv.writeback_row(r, &w_hv_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
            wb_changed += params.w_ina.writeback_row(r, &w_ina_f[r * VOCAB..(r + 1) * VOCAB], rng, rule);
            wb_changed += params.w_hh.writeback_row(r, &w_hh_f[r * n..(r + 1) * n], rng, rule);
            wb_changed += params.w_hha.writeback_row(r, &w_hha_f[r * n..(r + 1) * n], rng, rule);
        }
    }
    for r in 0..VOCAB {
        wb_changed += params.w_out.writeback_row(r, &w_out_f[r * n..(r + 1) * n], rng, rule);
    }
    wb_changed += crate::matter::writeback_vec_f16(&mut params.b, &b_f, rng, rule);
    wb_changed += crate::matter::writeback_vec_f16(&mut params.b_out, &b_out_f, rng, rule);
    exec.wb_writes = exec.wb_writes.saturating_add(crate::model::param_count(n));
    exec.wb_changes = exec.wb_changes.saturating_add(wb_changed);

    // ---- Step 6: state matter update (§3.5 step 6; ALWAYS SR once the gate fired)
    exec.h.copy_from_slice(&h_new);
    let state_rel = exec.store_state(rng);
    // §4.4 e_state accounting (wire-up, BLK-9): ē_state = EMA (decay 0.999) of
    // ‖h − deq(SR(h))‖/‖h‖; the R_gate scheduler (§4.4/§4.7, r_gate.rs) lowers the rung by
    // one when the EMA exceeds 0.05. While the posture is fp32 (pre-gate) the writeback is
    // absent and the EMA rests at 0.
    exec.e_state_ema = if exec.e_state_ema.is_nan() {
        state_rel
    } else {
        0.999 * exec.e_state_ema + 0.001 * state_rel
    };

    // ---- Step 7: instrumentation (m; CE ring window (§2.2, 2^k f32); dissonance EMAs)
    exec.m_freq[x_t as usize] += 1;
    exec.n_tokens += 1;
    let idx = (exec.ce_pos) & ((1usize << exec.eval_shift) - 1);
    exec.ce_window[idx] = ce;
    exec.ce_pos += 1;
    // §2.2 canonical online instrument: decaying CE window (decay 0.995) — see Exec field.
    exec.ce_decay_ema = if exec.ce_decay_ema.is_nan() {
        ce
    } else {
        CE_DECAY * exec.ce_decay_ema + (1.0 - CE_DECAY) * ce
    };
    for r in 0..n {
        exec.d_act[r] = DISS_EMA * exec.d_act[r] + (h_new[r] - h_prev[r]).abs();
        exec.d_gate[r] = DISS_EMA * exec.d_gate[r] + 4.0 * gate[r] * (1.0 - gate[r]);
    }
    // d_out registers |p_t[b] − y_t[b]| for ALL 256 byte registers (§5.1 law is per-byte;
    // the earlier target-only update left 255 registers untouched).
    update_d_out(&mut exec.d_out, &p_next, x_t1);
    exec.onehot_prev = x_t1 as i32;
    ce
}

/// §5.1 d_out law, all 256 registers: d_out[b] ← γ·d_out[b] + |p[b] − y[b]| with y the
/// one-hot target byte (M-fix: formerly only the target register was updated).
pub fn update_d_out(d_out: &mut [f32], p: &[f32], y: u8) {
    for (b, d) in d_out.iter_mut().enumerate() {
        let dy = if b as u8 == y { 1.0f32 } else { 0.0f32 };
        *d = DISS_EMA * *d + (p[b] - dy).abs();
    }
}

/// §3.2 softcap Jacobian (BLK-M): ∂z/∂s = 1 − (z/C)² at the capped logit z; factor 1 when
/// the cap is off. Extracted for the unit pin + the engine's two gradient sites.
pub fn softcap_jacobian(logits: &[f32], softcap: bool) -> Vec<f32> {
    let mut jac = vec![1.0f32; logits.len()];
    if softcap {
        for (jv, l) in jac.iter_mut().zip(logits.iter()) {
            let t = *l / SOFTCAP;
            *jv = 1.0 - t * t;
        }
    }
    jac
}

/// §4.2 dequantize of all Q-matter read this step (§3.5 step 2, exact) — wave H2 (§5.4,
/// D-VY-3/D-VY-6): with the young-matter armed state the FOUR matrix families dequantize
/// with the per-unit ownership dispatch (unit r's row from the YOUNG tensor when r is
/// young, from the MAIN tensor otherwise). Flag-off: the pre-wave body verbatim.
/// W_out + the bias families are NOT dispatched (D-VY-5).
fn parameters_dequant(t: &WTensor, rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(t.rows, rows);
    debug_assert_eq!(t.cols, cols);
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        t.dequant_row_into(r, &mut out[r * cols..(r + 1) * cols]);
    }
    out
}

/// The young-armed row dispatch (D-VY-3): dequantize `t`'s full shape with the per-unit
/// ownership law. `young` = Some when armed; unit r's row from the YOUNG tensor iff
/// mature[r] == false. (young.rs carries the registry + the young-state machinery.)
fn dequant_young(t: &WTensor, slot: usize, young: &crate::young::YoungState, rows: usize, cols: usize) -> Vec<f32> {
    let yt = match &young.tensors {
        Some(y) if young.armed => y.slot_ref(slot),
        _ => return parameters_dequant(t, rows, cols), // an un-armed state cannot be read through the dispatch
    };
    debug_assert_eq!(yt.rows, rows, "the young tensor's full-shape law (slot {slot})");
    debug_assert_eq!(yt.cols, cols, "the young tensor's full-shape law (slot {slot})");
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        if young.mature[r] {
            t.dequant_row_into(r, &mut out[r * cols..(r + 1) * cols]);
        } else {
            yt.dequant_row_into(r, &mut out[r * cols..(r + 1) * cols]);
        }
    }
    out
}

/// §5 structural gate (§3.5 step 8, every T_evo tokens): pruning → mitosis → synaptogenesis.
/// Every structural fire is an unscheduled §4.7 G-weight interrupt (the caller increments
/// exec.interrupts and resets gate timers). The §5 growth constants ride the `bounds`
/// projection (wave G1, D-G2): GrowthBounds::default() is field-for-field the historical
/// hard-coded constants, so the plain call site is bit-identical.
pub fn structural_tick_bounded(
    params: &mut Params,
    exec: &mut Exec,
    theta_split: f32,
    theta_prune: f32,
    t_now: u64,
    salt: u64,
    rng: &mut ChaCha8,
    bounds: &GrowthBounds,
) -> (usize, usize) {
    structural_tick_inner(params, None, exec, theta_split, theta_prune, t_now, salt, rng, bounds)
}

/// The internal structural pass (wave H2 seam): with a young-matter state Some'd,
/// every §5.2 birth absorbs the child into the YOUNG population AFTER the pre-wave
/// mitosis machinery wrote its rows (D-VY-8: the child is born young, age 0 < A_young;
/// the jitter/partition writes ALREADY ran on the MAIN row copies — the absorb's
/// re-quantization at the fine rung then carries those values into the young tensors,
/// byte-exact at an fp16 fine rung), every §5.3-pruned slot's young shadow zeroes, and
/// the maturation pass runs LAST (D-VY-7). With young = None the call is the exact
/// pre-wave body (the armed-only invariant; no params.young read whatsoever).
#[allow(clippy::too_many_lines)]
fn structural_tick_inner(
    params: &mut Params,
    mut ys: Option<&mut crate::young::YoungState>,
    exec: &mut Exec,
    theta_split: f32,
    theta_prune: f32,
    t_now: u64,
    salt: u64,
    rng: &mut ChaCha8,
    bounds: &GrowthBounds,
) -> (usize, usize) {
    let n = params.nh;
    let mut pruned = 0usize;
    let mut births = 0usize;
    // wave H2: the young-aware post-pass needs the MAIN rows' PRE-TICK bytes (only an
    // armed state snapshots — the unarmed body stays allocation-free/pre-wave).
    let main_before: Vec<Vec<u8>> = match ys.as_ref() {
        Some(y) if y.armed => (0..4)
            .map(|slot| {
                let t = match slot {
                    0 => &params.w_hv,
                    1 => &params.w_hh,
                    2 => &params.w_ina,
                    _ => &params.w_hha,
                };
                t.codes.clone()
            })
            .collect(),
        _ => Vec::new(),
    };
    let mut born_this_tick: Vec<usize> = Vec::new();

    // ---- §5.3 pruning (before mitosis so freed slots are immediately reusable, ≤ K_prune)
    let mut cand_prune: Vec<usize> = (0..n)
        .filter(|&c| {
            exec.mask_h[c]
                && exec.age[c * 4] >= bounds.age_min
                && exec.d_act[c] < theta_prune
                && exec.d_gate[c] < theta_prune
        })
        .filter(|&c| {
            // wave H2 (D-VY-3): the weak-edge dequant reads the OWNING population
            // (the unit's own rung — the unarmed path is the plain §4.2 read)
            let rho_hv = (0..VOCAB).map(|j| params.row_dequant(0, c, j).abs()).fold(0.0f32, f32::max);
            let rho_hh = (0..n).map(|j| params.row_dequant(1, c, j).abs()).fold(0.0f32, f32::max);
            rho_hv.max(rho_hh) < W_MIN
        })
        .collect();
    cand_prune.sort_by(|a, b| exec.d_act[*a].partial_cmp(&exec.d_act[*b]).unwrap_or(std::cmp::Ordering::Equal));
    for &c in cand_prune.iter().take(bounds.k_prune) {
        params.w_hv.zero_row(c);
        params.w_hh.zero_row(c);
        params.w_hha.zero_row(c);
        params.w_ina.zero_row(c);
        params.w_hh.zero_col(c);
        params.w_hha.zero_col(c);
        params.b[c] = 0;
        exec.mask_h[c] = false;
        for f in 0..4 {
            exec.age[c * 4 + f] = 0;
        }
        exec.d_act[c] = 0.0;
        exec.d_gate[c] = 0.0;
        exec.cooldown[c] = 0;
        // wave H2 (D-VY-4): a pruned slot re-enters only via a fresh birth — its young
        // shadow (if any) must hold the zero shape the fresh-birth absorb overwrites.
        if let Some(y) = ys.as_mut() {
            if let Some(yt) = y.tensors.as_mut() {
                for slot in 0..4 {
                    yt.slot(slot).zero_row(c);
                }
                y.mature[c] = true;
            }
        }
        pruned += 1;
    }

    // ---- §5.2 mitosis. Trigger = ALL six conjuncts (§5.2): (1) t ≥ t_warm; (2) cooldown 0;
    // (3) age ≥ A_min; (4) D_act > θ_split; (5) M_h = 1; (6) free capacity N_max − N_active > 0.
    // Conjuncts (1)–(5) qualify units; (6) gates the BIRTH: with an empty pool the qualified
    // gate still fires, but the event is a LOGGED no-op with a persisted counter (§5.2
    // "never silently retried") — NOT a silent empty loop.
    if t_now >= bounds.warmup {
        let n_active = exec.mask_h.iter().filter(|&&m| m).count();
        let mut trigger: Vec<usize> = (0..n)
            .filter(|&c| {
                exec.mask_h[c]
                    && exec.cooldown[c] == 0
                    && exec.age[c * 4] >= bounds.age_min
                    && exec.d_act[c] > theta_split
            })
            .collect();
        // top-K_split by D_act descending; deterministic tie-break by splitmix hash (A.3)
        trigger.sort_by(|a, b| {
            exec.d_act[*b].partial_cmp(&exec.d_act[*a]).unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| crate::u::splitmix32((*a as u64) ^ salt).cmp(&crate::u::splitmix32((*b as u64) ^ salt)))
        });
        if trigger.is_empty() {
            // D-struct-burn (wave A): fall through — NO early return. The §5.1 age/cooldown
            // tracker burn below is a PER-STRUCTURAL-TICK law ("per active unit per tick");
            // the former early return skipped it on every warm empty-trigger event, which
            // froze every unit's age at the t_warm crossing (age < A_MIN could never mature
            // — the burn is skipped exactly when it would be needed) and made §5.2 conjunct
            // (3), and therefore every real-run birth, unreachable under the shipped §5
            // constants (A_min 25,600 vs t_warm 65,536). Discovered by the wave-A real-run
            // birth pin (probe evidence: age capped at 511 across 30k post-warm events
            // while d_act = 5–25 ≫ θ_split and the pool had N_max/2 free slots). The
            // non-empty-trigger path and every pre-warm tick already burned; no pin or
            // golden observed the old early-return regime.
        } else if n_active >= n {
            // (6) pool exhausted at a qualifying gate: logged no-op + persisted counter (§5.2)
            exec.birth_limited_noops += 1;
        } else {
            // Per-wave (parent, child) assignment guard (BLK-1): each free index is handed out
            // at most once, and neither the parent nor any index consumed this wave (freed by
            // pruning or created by a birth) may be a later parent's child in the same wave.
            let mut consumed: Vec<usize> = Vec::with_capacity(bounds.k_split);
            for (_, &parent) in trigger.iter().enumerate().take(bounds.k_split) {
                if exec.cooldown[parent] != 0 || !exec.mask_h[parent] {
                    continue; // excluded by an earlier action in this wave (dedupe)
                }
                let child = (0..n).find(|&c| !exec.mask_h[c] && c != parent && !consumed.contains(&c));
                match child {
                    Some(child) => {
                        mitosis(params, exec, parent, child, bounds.tcool, salt, rng);
                        synaptogenesis(params, exec, child, rng);
                        consumed.push(child);
                        born_this_tick.push(child);
                        // rule 5 (BLK-1): BOTH cooldowns ← T_cool — twin cooldowns stop the
                        // same parent from re-splitting every structural tick.
                        exec.cooldown[parent] = bounds.tcool as i32;
                        births += 1;
                    }
                    None => {
                        // pool drained mid-wave at a qualifying gate: logged no-op (never a
                        // silent empty retried loop)
                        exec.birth_limited_noops += 1;
                        break;
                    }
                }
            }
        }
    }

    // ---- age/cooldown trackers (§5.1 family; per active unit per tick)
    for c in 0..n {
        if exec.mask_h[c] {
            for f in 0..4 {
                exec.age[c * 4 + f] = exec.age[c * 4 + f].saturating_add(1);
            }
        }
        if exec.cooldown[c] > 0 {
            exec.cooldown[c] -= 1;
        }
    }
    // -- wave H2 (§5.4/D-VY-8): the young post-pass. The PRE-WAVE machinery above wrote
    // the §5.2/§5.3 events on the MAIN tensors verbatim (the pre-wave byte path); THIS
    // pass moves every touched row into its OWNING population at the §4.2 copy law —
    // DRAW-FREE (quantize_row/zero_row consume no SR draws, so the engine's SR stream
    // is the pre-wave one bit-for-bit): (a) the born children (age 0 < A_YOUNG, D-VY-8)
    // are BORN YOUNG — their fresh rows move into the young tensors; (b) rule 3's
    // outgoing columns are zeroed on the young copies too (the MAIN half mitosis
    // already zeroed its half; the young half zeroes in the moved copy). Un-armed
    // states skip the whole pass (the pre-wave behaviour, byte-identical).
    if let Some(y) = ys.as_mut() {
        for &child in born_this_tick.iter() {
            // rule 3's young half: the child's outgoing column zeroes in the young
            // copies (the §5.2 receive-only-at-birth law across BOTH populations).
            if let Some(yt) = y.tensors.as_mut() {
                yt.w_hh.zero_col(child);
                yt.w_hha.zero_col(child);
            }
            y.mature[child] = false; // born young (D-VY-8)
        }
        for slot in 0..4 {
            let t = crate::young::params_family_main_mut(params, slot);
            let rl = t.row_code_len();
            let before = &main_before[slot];
            for r in 0..t.rows {
                let changed = t.codes[r * rl..(r + 1) * rl] != before[r * rl..(r + 1) * rl];
                if !changed {
                    continue;
                }
                // a changed MAIN row whose OWNER is the young population moves (the
                // §4.2 copy law: exact dequant → quantize at the fine rung; the
                // shadow zeroes). A changed MATURE row's write WAS its population.
                let owned_young = born_this_tick.contains(&r) || r < y.mature.len() && !y.mature[r];
                if owned_young {
                    if let Some(yt) = y.tensors.as_mut() {
                        let mut deq = vec![0.0f32; t.cols];
                        t.dequant_row_into(r, &mut deq);
                        yt.slot(slot).quantize_row(r, &deq);
                    }
                    t.zero_row(r); // the shadow zeroes (the live matter moved)
                }
            }
        }
    }
    // wave H2 (D-VY-7): the maturation pass LAST (the burn may have crossed A_YOUNG).
    if let Some(y) = ys.as_mut() {
        y.materialize_aged(params, exec);
    }
    (births, pruned)
}

/// The pre-wave-G1 default-path entry: the exact historical name and signature; the
/// growth-constant bundle is the DEFAULT projection (TWARM/TCOOL/A_MIN/K_SPLIT/K_PRUNE —
/// bit-for-bit the old constants; the golden-discipline law). Every existing caller
/// (the train/VB/GPU drivers, the lib pins) stays byte-identical.
pub fn structural_tick(
    params: &mut Params,
    exec: &mut Exec,
    theta_split: f32,
    theta_prune: f32,
    t_now: u64,
    salt: u64,
    rng: &mut ChaCha8,
) -> (usize, usize) {
    let bounds = GrowthBounds::default();
    structural_tick_bounded(params, exec, theta_split, theta_prune, t_now, salt, rng, &bounds)
}

/// Wave H2 (§5.4/D-VY-7/D-VY-8): the young-matter-aware structural tick — the
/// §5.2/§5.3 structural tick WITH the young maturation + birth absorption. Draw
/// ORDER: the structural machinery consumes ITS chain positions first (the pre-wave
/// draw order is untouched — the young absorption's re-quantizations are draw-free)
/// and the maturation pass runs AFTER the machinery, so the writeback/structural RNG
/// streams stay byte-identical to the unarmed path on every fixture. Returns
/// (births, pruned) exactly like structural_tick.
pub fn structural_tick_young(
    params: &mut Params,
    ys: &mut crate::young::YoungState,
    exec: &mut Exec,
    theta_split: f32,
    theta_prune: f32,
    t_now: u64,
    salt: u64,
    rng: &mut ChaCha8,
) -> (usize, usize) {
    let bounds = GrowthBounds::default();
    structural_tick_inner(params, Some(ys), exec, theta_split, theta_prune, t_now, salt, rng, &bounds)
}

/// Wave H2 (§5.4/D-VY-9): the young-matter-aware structural tick with bounded growth
/// (the same shape as structural_tick_bounded + the maturation/birth pass).
pub fn structural_tick_bounded_young(
    params: &mut Params,
    ys: &mut crate::young::YoungState,
    exec: &mut Exec,
    theta_split: f32,
    theta_prune: f32,
    t_now: u64,
    salt: u64,
    rng: &mut ChaCha8,
    bounds: &GrowthBounds,
) -> (usize, usize) {
    structural_tick_inner(params, Some(ys), exec, theta_split, theta_prune, t_now, salt, rng, bounds)
}

/// §5.2 child construction: (1) copy rows + jitter; (2) exclusive 50/50 partition w/ bridge
/// 0.05; (3) outgoing columns → 0 (receive-only at birth); (4) state clone h_C := h_P; (5)
/// trackers; (6) scale recompute on first writeback (the §4.2 law, not inherited).
fn mitosis(params: &mut Params, exec: &mut Exec, parent: usize, child: usize, tcool: i64, salt: u64, rng: &mut ChaCha8) {
    // 1. copy incoming rows + biases from P
    params.w_hv.copy_row(child, parent);
    params.w_hh.copy_row(child, parent);
    params.w_ina.copy_row(child, parent);
    params.w_hha.copy_row(child, parent);
    params.b[child] = params.b[parent];
    // jitter: w ← w · e^{N(0,σ_m)} applied family-wise (per-scalar, deterministic draws)
    jitter_row(&mut params.w_hv, child, rng);
    jitter_row(&mut params.w_hh, child, rng);
    jitter_row(&mut params.w_ina, child, rng);
    jitter_row(&mut params.w_hha, child, rng);
    // 2. exclusive 50/50 partition of each incoming edge set (parity via splitmix32)
    partition_row(&mut params.w_hv, child, salt);
    partition_row(&mut params.w_hh, child, salt);
    partition_row(&mut params.w_ina, child, salt);
    partition_row(&mut params.w_hha, child, salt);
    // 3. outgoing columns → 0
    params.w_hh.zero_col(child);
    params.w_hha.zero_col(child);
    // 4. state clone
    exec.h[child] = exec.h[parent];
    // 5. trackers: age 0; BOTH cooldowns ← T_cool (§5.2 rule 5); D twins
    for f in 0..4 {
        exec.age[child * 4 + f] = 0;
    }
    exec.cooldown[child] = tcool as i32;
    // (parent's cooldown is set by the caller right after the birth — the same wave must not
    // re-select the parent, and it must not re-split every tick.)
    exec.d_act[child] = exec.d_act[parent];
    exec.d_gate[child] = exec.d_gate[parent];
    exec.mask_h[child] = true;
}

/// §5.3 synaptogenesis: the newborn's outgoing column gets +0.01 on the top-K_syn presyn
/// units maximizing s_j = |h_j|·(D_act,j + 1e−3), subject to s_max > θ_syn.
fn synaptogenesis(params: &mut Params, exec: &Exec, child: usize, rng: &mut ChaCha8) {
    let n = params.nh;
    let mut scores: Vec<(f32, usize)> = (0..n)
        .filter(|&j| exec.mask_h[j] && j != child)
        .map(|j| (exec.h[j].abs() * (exec.d_act[j] + 1e-3), j))
        .filter(|&(s, _)| s > THETA_SYN) // §5.3: subject to s_j > θ_syn — per-link θ filter
        .collect();
    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    if scores.is_empty() {
        return;
    }
    for &(_, j) in scores.iter().take(K_SYN) {
        // the child's outgoing edge into unit j lives in row j's column `child` (W_hh family)
        params.w_hh.writeback_scalar(j, child, W_SYN, rng, WritebackRule::SR);
    }
}

fn jitter_row(t: &mut WTensor, r: usize, rng: &mut ChaCha8) {
    let cols = t.cols;
    for j in 0..cols {
        // §5.2 rule 1: w ← w · e^{N(0,σ_m)} (multiplicative lognormal jitter, M-fix: the
        // earlier w·(1 + σ_m·z) was a first-order approximation, not the spec's exp law)
        let z = crate::u::next_normal(rng);
        let w = t.dequant(r, j) * (SIGMA_M * z).exp();
        t.writeback_scalar(r, j, w, rng, WritebackRule::SR);
    }
}

/// §5.2 rule 2: exclusive 50/50 partition of the child's incoming edge set; the non-owner
/// receives bridge 0.05·w (family-generic; deterministic in (child, j, salt)).
fn partition_row(t: &mut WTensor, child: usize, salt: u64) {
    let cols = t.cols;
    for j in 0..cols {
        let owner = crate::u::edge_parity(child, j, salt) & 1 == 1;
        if !owner {
            let w = t.dequant(child, j);
            t.writeback_scalar(child, j, BRIDGE * w, &mut ChaCha8::from_u64_seed(0), WritebackRule::SR);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// M-13 pin (§5.1 d_out law, all 256 registers): a non-target byte register with
    /// p = 0.9 moves TOWARD 0.9; the target register moves toward |p − 1|.
    #[test]
    fn d_out_all_registers_update_and_move_toward_p() {
        let mut d = vec![0.0f32; 256];
        let mut p = vec![0.001f32; 256];
        p[17] = 0.9; // non-target byte 17 (target = 5)
        update_d_out(&mut d, &p, 5);
        // EMA(γ=0.95) of a fresh register: d ← 0.95·0 + |0.9 − 0| = 0.9
        assert!((d[17] - 0.9).abs() < 1e-6, "non-target register must move toward p=0.9, got {}", d[17]);
        // target register: |p[5] − 1| = 0.999
        assert!((d[5] - 0.999).abs() < 1e-6, "target register must move toward |p−1|, got {}", d[5]);
        // all other registers: |0.001 − 0| = 0.001
        for (b, v) in d.iter().enumerate() {
            if b != 17 && b != 5 {
                assert!((v - 0.001).abs() < 1e-6, "register {b} must update, got {v}");
            }
        }
    }

    /// BLK-M pin (§3.2 softcap Jacobian): with the cap ON the readout gradient residual is
    /// resid ⊙ (1 − (z/C)²); with the cap OFF it is exactly resid. The extracted Jacobian
    /// helper is pinned against the analytic chain rule at capped values.
    #[test]
    fn softcap_jacobian_factor() {
        let c = SOFTCAP;
        for &s in [0.5f32, 8.0, 33.0, 60.0].iter() {
            let z = (s / c).tanh() * c; // capped logit
            let mut lz = vec![0.0f32; 4];
            lz[0] = z;
            let jac = softcap_jacobian(&lz, true);
            let u = s / c;
            let analytic = 1.0 - u.tanh() * u.tanh();
            assert!((jac[0] - analytic).abs() < 1e-6, "jac {} vs analytic {analytic}", jac[0]);
            assert!(jac[0] > 0.0 && jac[0] <= 1.0);
        }
        // cap-off pin: no Jacobian applied (factors exactly 1 for any logit)
        let lz = vec![60.0f32, -60.0, 0.5];
        assert!(softcap_jacobian(&lz, false).iter().all(|&j| j == 1.0));
        // large |z| ⇒ Jacobian ≈ 0 (saturation: training gradients fade at the cap)
        let lz = vec![SOFTCAP];
        assert!(softcap_jacobian(&lz, true)[0].abs() < 1e-5);
    }
}
