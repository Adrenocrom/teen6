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
    let mut ring_new = Vec::with_capacity(3 * n);
    ring_new.extend_from_slice(&ring[n..2 * n]);
    ring_new.extend_from_slice(&ring[2 * n..3 * n]);
    ring_new.extend_from_slice(&x);
    s2.extend_from_slice(&ring_new);
    (s2, y)
}

pub fn deep_zero_states(p: &DeepParams) -> Vec<Vec<f32>> {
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
