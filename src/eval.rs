use crate::model::DeepParams;

pub const DEEP_RMS_EPS: f32 = 1e-5;

pub fn rmsnorm(x: &[f32], g: &[u16], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n.max(1) as f32 + eps).sqrt();
    x.iter()
        .zip(g.iter())
        .map(|(&v, &gi)| v * inv * crate::u::f16_to_f32(gi))
        .collect()
}

// LAW (ssd conv step, item 2). Per ssd layer, per byte t (GLOBAL token
// indexing across the whole sequence):
//   1. x = rmsnorm(u)                               (unchanged)
//   2. x̃[j] = Σ_{r=0..3} w_conv[j][r]·x_{t-r}[j]    (causal depthwise conv,
//      k=4 on the normed x; tap r=0 is the current token)
//   3. the four x-consumers route through the conv: B = W_b·x̃, C = W_c·x̃,
//      X = W_x·x̃ + b, a_i = sigmoid(w_ssd_a_row_i·x̃ + b_ssd_a[i]).
//      Downstream consumers keep their X-PROJECTION semantics unchanged:
//      the state-update term B⊗X and the output y = Σ_i c_i·S'_i + d_skip⊗X
//      (with S' = a⊙S + B⊗X) multiply the conv-ROUTED X, not the raw conv
//      output. This resolution is forced by the identity-init equivalence
//      below (D⊙x̃ would differ from the pre-conv D⊙X at init) and keeps the
//      documented laws "y_t = Sᵀ·C + D⊙X_t" and "zero-W_c ⇒ y = D⊙X only"
//      true; the GPU wave's k_ssd_out must read the same conv-routed X
//      staging.
// RING LAW (state): the per-layer state row s is [S (p·n), ring (3·n)]: the
// ring holds (x_{t-3}, x_{t-2}, x_{t-1}) before token t; x_{t-r} with global
// index < 0 contributes 0.0 (automatic: the ring is zeros at sequence start
// and only grows by rolls). After token t the ring ROLLS — literally "drop
// oldest, append x_t": (r0, r1, r2) ← (r1, r2, x_t). The per-token roll here
// must match the GPU wave's per-CHUNK roll exactly (ring slot r of the next
// chunk's view = x[chunkBase-3+r] for chunkBase ≥ 3; older slots keep their
// previous content when chunkBase < 3; zero rows below global index 0) — same
// global-token semantics, different granularity.
// IDENTITY-INIT EQUIVALENCE: at init w_conv row j is exactly (1, 0, 0, 0)
// (fp16 codes of 1.0/0.0) and the ring is zeros, so x̃ = 1.0·x_t + 0 + 0 + 0 = x
// under this op order — the WHOLE model (states AND logits/y) is bit-equal to
// the pre-conv model at init (same f32 adds, same order).
pub fn ssd_block_step(
    blk: &crate::model::DeepLayer,
    u: &[f32],
    s: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n = u.len();
    let p = blk.w_ssd_b.rows;
    let pn = p * n;
    assert_eq!(s.len(), pn + 3 * n, "ssd state row is [S (p·n), ring (3·n)]");
    let x = rmsnorm(u, &blk.norm_g, DEEP_RMS_EPS);
    let ring = &s[pn..];
    // item-2 conv: x̃[j] = tap0·x_t[j] + tap1·ring[j] + tap2·ring[n+j]
    //            + tap3·ring[2n+j]   (source r: 0 → x_t, 1..3 → ring slot;
    // the below-global-0 zero rule is automatic — the ring holds zeros until
    // it has rolled a real x in)
    let mut xt = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = blk.w_conv.dequant(j, 0) * x[j];
        for r in 0..3usize {
            acc += blk.w_conv.dequant(j, r + 1) * ring[r * n + j];
        }
        xt[j] = acc;
    }
    let mut b_vec = vec![0.0f32; p];
    for i in 0..p {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_ssd_b.dequant(i, j) * xt[j];
        }
        b_vec[i] = acc;
    }
    let mut c_vec = vec![0.0f32; p];
    for i in 0..p {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_ssd_c.dequant(i, j) * xt[j];
        }
        c_vec[i] = acc;
    }
    let mut x_vec = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = crate::u::f16_to_f32(blk.b[j]);
        for i in 0..n {
            acc += blk.w_ssd_x.dequant(j, i) * xt[i];
        }
        x_vec[j] = acc;
    }
    // LAW (per-head gate, memo item 1). Head i's logit is
    // dot(w_ssd_a_row_i, x̃) + b_ssd_a[i]; the bias travels as one fp16 code
    // per head and is decoded with the crate's canonical host fp16 codec
    // (u::f16_to_f32) — the same number the WGSL R0 dequant arm produces from
    // the word read. Item 2 routes the gate through the conv: the row
    // consumes x̃, not x. On the GPU pack b_ssd_a is ALSO a trained R0 tensor
    // (slot 4, 1·p codes — Adam lanes included, so layout == param_count);
    // the GPU gate reads the dequantized w staging of those same codes, no
    // separate bias buffer.
    let mut a: Vec<f32> = vec![0.0f32; p];
    for i in 0..p {
        let mut logit = crate::u::f16_to_f32(blk.b_ssd_a[i]);
        for j in 0..n {
            logit += blk.w_ssd_a.dequant(i, j) * xt[j];
        }
        a[i] = crate::u::sigmoid(logit);
    }
    let mut s2 = vec![0.0f32; pn];
    for i in 0..p {
        let ai = a[i];
        let bi = b_vec[i];
        for j in 0..n {
            s2[i * n + j] = ai * s[i * n + j] + bi * x_vec[j];
        }
    }
    let mut y = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f32;
        for i in 0..p {
            acc += c_vec[i] * (a[i] * s[i * n + j] + b_vec[i] * x_vec[j]);
        }
        y[j] = acc + crate::u::f16_to_f32(blk.d_skip[j]) * x_vec[j];
    }
    // ring roll AFTER the y/state math: (r0, r1, r2) ← (r1, r2, x_t) —
    // literally "drop oldest, append x_t" (the normed x_t, not x̃).
    let mut ring_new = Vec::with_capacity(3 * n);
    ring_new.extend_from_slice(&ring[n..2 * n]);
    ring_new.extend_from_slice(&ring[2 * n..3 * n]);
    ring_new.extend_from_slice(&x);
    s2.extend_from_slice(&ring_new);
    (s2, y)
}

pub fn deep_zero_states(p: &DeepParams) -> Vec<Vec<f32>> {
    // LAW (ssd state row): ssd words = dstate·nh + 3·nh (S p·n plus the
    // 3·n conv ring; the ring's tail-zero start encodes the
    // below-global-0-x_{t-r}-is-zero rule at sequence start). Non-ssd: n.
    let words = if p.ssd {
        p.dstate * p.nh + 3 * p.nh
    } else {
        p.nh
    };
    vec![vec![0.0f32; words]; p.layers]
}

pub fn deep_forward(p: &DeepParams, states: &[Vec<f32>], x_t: u8) -> (Vec<Vec<f32>>, Vec<f32>) {
    let n = p.nh;
    let mut stream = vec![0.0f32; n];
    for i in 0..n {
        stream[i] = p.embed.dequant(i, x_t as usize);
    }
    let mut new_states = Vec::with_capacity(p.layers);
    for (l, blk) in p.blocks.iter().enumerate() {
        if p.ssd {
            let (s2, y) = ssd_block_step(blk, &stream, &states[l]);
            for i in 0..n {
                stream[i] += y[i];
            }
            new_states.push(s2);
            continue;
        }
        let normed = rmsnorm(&stream, &blk.norm_g, DEEP_RMS_EPS);
        let h_prev = &states[l];
        let mut cell = vec![0.0f32; n];
        for i in 0..n {
            let mut s = crate::u::f16_to_f32(blk.b[i]);
            let mut ga = s;
            for j in 0..n {
                s += blk.w_in_c.dequant(i, j) * normed[j];
                ga += blk.w_in_g.dequant(i, j) * normed[j];
            }
            if !p.scan {
                for (j, &hp) in h_prev.iter().enumerate().take(n) {
                    s += blk.w_rec_c.dequant(i, j) * hp;
                    ga += blk.w_rec_g.dequant(i, j) * hp;
                }
            }
            let cand = (crate::config::GAMMA_CAND * s).tanh();
            let gate = crate::u::sigmoid(ga);
            cell[i] = (1.0 - gate) * h_prev[i] + gate * cand;
        }
        for i in 0..n {
            stream[i] += cell[i];
        }
        new_states.push(cell);
    }
    let normed = rmsnorm(&stream, &p.out_norm_g, DEEP_RMS_EPS);
    let mut logits = vec![0.0f32; 256];
    for r in 0..256 {
        let mut s = crate::u::f16_to_f32(p.b_out[r]);
        for j in 0..n {
            s += p.w_out.dequant(r, j) * normed[j];
        }
        logits[r] = s;
    }
    (new_states, logits)
}

pub fn deep_next_state(p: &DeepParams, states: &[Vec<f32>], x_t: u8) -> Vec<Vec<f32>> {
    deep_forward(p, states, x_t).0
}

pub fn ce_from_logits(logits: &[f32], y: u8) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for &l in logits {
        mx = mx.max(l);
    }
    let mut z = 0.0f32;
    let e: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    for &v in &e {
        z += v;
    }
    -(e[y as usize] / z).max(f32::EPSILON).ln()
}

pub fn deep_eval_slice_tick(
    p: &DeepParams,
    held_out: &[u8],
    start: usize,
    weval: usize,
    states_in: &[Vec<f32>],
    h1: f64,
) -> (EvalTick, Vec<Vec<f32>>) {
    let burn = 1usize << 12;
    let end = (start + weval).min(held_out.len());
    let mut states = states_in.to_vec();
    let mut ce_sum = 0.0f64;
    let mut ce_n = 0usize;
    for k in start..end {
        let y = held_out.get(k + 1).copied().unwrap_or(held_out[k]);
        let (s2, logits) = deep_forward(p, &states, held_out[k]);
        let ce = ce_from_logits(&logits, y);
        states = s2;
        if k >= burn {
            ce_sum += ce as f64;
            ce_n += 1;
        }
    }
    let ce = if ce_n > 0 {
        (ce_sum / ce_n as f64) as f32
    } else {
        f32::NAN
    };
    (
        EvalTick {
            tick: 0,
            ce,
            delta1: ce - h1 as f32,
        },
        states,
    )
}

pub fn deep_heldout_protocol(
    p: &DeepParams,
    held_out: &[u8],
    eval_shift: u32,
    h1: f64,
) -> Vec<EvalTick> {
    let weval = 1usize << eval_shift;
    let mut states = deep_zero_states(p);
    let mut out = Vec::new();
    let mut tick = 0u64;
    let mut i = 0usize;
    while i < held_out.len() {
        let (t, s2) = deep_eval_slice_tick(p, held_out, i, weval, &states, h1);
        out.push(EvalTick { tick, ..t });
        states = s2;
        tick += 1;
        i += weval;
    }
    out
}

#[derive(Clone, Copy)]
pub struct EvalTick {
    pub tick: u64,
    pub ce: f32,
    pub delta1: f32,
}

/// LAW (per-head gate backward, memo item 1; item-2 conv routing). One-step
/// partials of `ssd_block_step` for ONE head row: dz_i = ssum_i ·
/// a_i·(1−a_i), where ssum_i = Σ_j dS[i,j]·S_t[i,j] (the scalar rowsum the
/// WGSL walk already carries per head), dW_a[i,j] += dz_i·x̃[j] (x̃ = the conv
/// output at token t — the fixture reads the ring out of the PRE-token state
/// row s_prev: ring = s_prev[p·n .. p·n+3·n] holds (x_{t-3}, x_{t-2},
/// x_{t-1}) and builds x̃ exactly like `ssd_block_step`; global-token zero
/// rule automatic via the roll law), d_b_ssd_a[i] += dz_i. The dW_a/dbias
/// contributions are returned as deltas (sum over the caller's steps/chunks
/// happens upstream, exactly like gwbc/staging in the WGSL lane map). Items
/// other than the gate (dS carry, dC/dB/dX/D) are unchanged by the gate/conv
/// routing: the a-row enters dS' only through the already-per-head state law.
#[allow(clippy::too_many_arguments)]
pub fn ssd_gate_backward_fixture(
    blk: &crate::model::DeepLayer,
    u: &[f32],
    s_prev: &[f32],
    ds: &[f32],
) -> (f32, Vec<f32>, f32) {
    let n = u.len();
    let x = rmsnorm(u, &blk.norm_g, DEEP_RMS_EPS);
    let x_t = conv_output(blk, &x, &s_prev[x.len()..]);
    let (s_t, _) = ssd_block_step(blk, u, s_prev);
    let mut ssum = 0.0f32;
    for j in 0..n {
        ssum += ds[j] * s_t[j];
    }
    let mut logit = crate::u::f16_to_f32(blk.b_ssd_a[0]);
    for j in 0..n {
        logit += blk.w_ssd_a.dequant(0, j) * x_t[j];
    }
    let a = crate::u::sigmoid(logit);
    let dz = ssum * a * (1.0 - a);
    let dwa_row = (0..n).map(|j| dz * x_t[j]).collect::<Vec<f32>>();
    (dz, dwa_row, dz)
}

/// The conv output (item 2) from one token's normed x and its pre-token ring:
/// x̃[j] = tap[j][0]·x[j] + tap[j][1]·ring[j] + tap[j][2]·ring[n+j] +
/// tap[j][3]·ring[2n+j]. Shared by `ssd_block_step` and the backward fixture
/// so the two can never drift.
fn conv_output(blk: &crate::model::DeepLayer, x: &[f32], ring: &[f32]) -> Vec<f32> {
    let n = x.len();
    let mut xt = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = blk.w_conv.dequant(j, 0) * x[j];
        for r in 0..3usize {
            acc += blk.w_conv.dequant(j, r + 1) * ring[r * n + j];
        }
        xt[j] = acc;
    }
    xt
}

/// LAW (conv weight gradient fixture, item 2). Pins `k_ssd_grad_wconv`: the
/// per-token, per-channel outer product of dX̃ at token t with the conv
/// INPUTS x_{t-r} (r = 0..3): grad_j[r] = dX̃_t[j]·x_{t-r}[j]. xs are the
/// conv inputs for global tokens t-3..t (index 0 = OLDEST; entries whose
/// global index < 0 may be zero-filled, matching the ring's zero rule);
/// dxs_t is dX̃ at token t. The caller sums grad over the tokens it walks
/// (descending t in the WGSL reverse-walk; host callers may accumulate in any
/// order — the pin is the per-token outer product itself).
pub fn ssd_conv_grad_fixture(
    blk: &crate::model::DeepLayer,
    xs: &[Vec<f32>],
    dxs_t: &[f32],
) -> Vec<Vec<f32>> {
    assert_eq!(xs.len(), 4, "xs must hold the four conv inputs for t-3..=t (oldest first)");
    let n = dxs_t.len();
    assert_eq!(blk.w_conv.rows, n, "w_conv taps are one 4-row per channel");
    assert_eq!(blk.w_conv.cols, 4, "k=4 taps");
    let mut grad = vec![vec![0.0f32; 4]; n];
    for j in 0..n {
        for r in 0..4usize {
            grad[j][r] = dxs_t[j] * xs[r][j];
        }
    }
    grad
}

/// LAW (conv input gradient fixture, item 2). Pins `k_ssd_bwd_conv`'s
/// per-token core: with dX̃ rows at GLOBAL tokens t..t+3 (index 0 = current
/// token t; rows beyond the sequence horizon are zero), the per-channel
/// backward convolution is dx[j] = Σ_{r=0..3} tap[j][r]·dxt[r][j]. No
/// accumulator-order caveat applies (one dot per channel); the transposed
/// tap orientation vs `ssd_conv_grad_fixture` is the conv-vs-convT law.
pub fn ssd_conv_bwd_fixture(blk: &crate::model::DeepLayer, dxt: &[Vec<f32>]) -> Vec<f32> {
    assert!(dxt.len() >= 1 && dxt.len() <= 4, "dxt: dX̃ rows at global t..t+3 (1..=4, current first)");
    let n = dxt[0].len();
    assert_eq!(blk.w_conv.rows, n, "w_conv taps are one 4-row per channel");
    let mut dx = vec![0.0f32; n];
    for r in 0..dxt.len() {
        for j in 0..n {
            dx[j] += blk.w_conv.dequant(j, r) * dxt[r][j];
        }
    }
    dx
}
