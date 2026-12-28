use crate::model::{DeepParams, Params};

pub const DEEP_RMS_EPS: f32 = 1e-5;

/// RMSNorm with an fp16 scale vector (more_depth.md idea 1: pre-RMSNorm).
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

/// One deep step: embedding -> L pre-RMSNorm residual minGRU blocks -> final
/// RMSNorm -> readout. Returns the new per-layer recurrent states and the
/// logits that predict the byte after `x_t`.
pub fn deep_forward(p: &DeepParams, states: &[Vec<f32>], x_t: u8) -> (Vec<Vec<f32>>, Vec<f32>) {
    let n = p.nh;
    let mut stream = vec![0.0f32; n];
    for i in 0..n {
        stream[i] = p.embed.dequant(i, x_t as usize);
    }
    let mut new_states = Vec::with_capacity(p.layers);
    for (l, blk) in p.blocks.iter().enumerate() {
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
            // Scan-compatible variant: candidate and gate are input-only, so
            // the recurrent matmuls are omitted (exact parallel prefix scan).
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

pub fn deep_forward_ce(p: &DeepParams, states: &[Vec<f32>], x_t: u8, x_t1: u8) -> f32 {
    let (_, logits) = deep_forward(p, states, x_t);
    ce_from_logits(&logits, x_t1)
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
    let mut states = vec![vec![0.0f32; p.nh]; p.layers];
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

pub fn forward_ce(params: &Params, h: &[f32], x_t: u8, x_t1: u8) -> f32 {
    let n = params.nh;
    let mut oh = vec![0.0f32; 256];
    onehot_of(x_t, &mut oh);
    let mut cand = vec![0.0f32; n];
    let mut gate = vec![0.0f32; n];
    let g2 = crate::config::GAMMA_CAND;
    for r in 0..n {
        let mut s = 0.0f32;
        let mut ga = 0.0f32;
        for j in 0..256 {
            let w = params.row_dequant(0, r, j);
            let wa = params.row_dequant(2, r, j);
            if oh[j] != 0.0 {
                s += w;
                ga += wa;
            }
        }
        for j in 0..n {
            s += params.row_dequant(1, r, j) * h[j];
            ga += params.row_dequant(3, r, j) * h[j];
        }
        cand[r] = (g2 * (s + crate::u::f16_to_f32(params.b[r]))).tanh();
        gate[r] = crate::u::sigmoid(ga + crate::u::f16_to_f32(params.b[r]));
    }
    let mut h_new = vec![0.0f32; n];
    for r in 0..n {
        h_new[r] = (1.0 - gate[r]) * h[r] + gate[r] * cand[r];
    }
    let mut logits = vec![0.0f32; 256];
    for r in 0..256 {
        logits[r] = crate::u::f16_to_f32(params.b_out[r]);
        let mut s = 0.0f32;
        for j in 0..n {
            s += params.w_out.dequant(r, j) * h_new[j];
        }
        logits[r] += s;
    }
    let mut mx = f32::NEG_INFINITY;
    for &l in &logits {
        mx = mx.max(l);
    }
    let mut z = 0.0f32;
    let e: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    for &v in &e {
        z += v;
    }
    -(e[x_t1 as usize] / z).max(f32::EPSILON).ln()
}

pub fn next_state(params: &Params, h: &[f32], x_t: u8) -> Vec<f32> {
    let n = params.nh;
    let mut oh = vec![0.0f32; 256];
    onehot_of(x_t, &mut oh);
    let mut h_new = vec![0.0f32; n];
    for r in 0..n {
        let mut s = crate::u::f16_to_f32(params.b[r]);
        let mut ga = crate::u::f16_to_f32(params.b[r]);
        for j in 0..256 {
            if oh[j] != 0.0 {
                s += params.row_dequant(0, r, j);
                ga += params.row_dequant(2, r, j);
            }
        }
        for j in 0..n {
            s += params.row_dequant(1, r, j) * h[j];
            ga += params.row_dequant(3, r, j) * h[j];
        }
        let cand = (crate::config::GAMMA_CAND * s).tanh();
        let gate = crate::u::sigmoid(ga);
        h_new[r] = (1.0 - gate) * h[r] + gate * cand;
    }
    h_new
}

fn onehot_of(x: u8, oh: &mut [f32]) {
    oh.iter_mut().for_each(|v| *v = 0.0);
    oh[x as usize] = 1.0;
}

pub fn eval_slice_tick(
    params: &Params,
    held_out: &[u8],
    start: usize,
    weval: usize,
    h_in: &[f32],
    h1: f64,
) -> (EvalTick, Vec<f32>) {
    let burn = 1usize << 12;
    let end = (start + weval).min(held_out.len());
    let mut h = h_in.to_vec();
    let mut ce_sum = 0.0f64;
    let mut ce_n = 0usize;
    for k in start..end {
        let ce = forward_ce(
            params,
            &h,
            held_out[k],
            held_out.get(k + 1).copied().unwrap_or(held_out[k]),
        );
        h = next_state(params, &h, held_out[k]);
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
        h,
    )
}

pub fn heldout_protocol(
    params: &Params,
    held_out: &[u8],
    eval_shift: u32,
    h1: f64,
) -> Vec<EvalTick> {
    let weval = 1usize << eval_shift;
    let mut h = vec![0.0f32; params.nh];
    let mut out = Vec::new();
    let mut tick = 0u64;
    let mut i = 0usize;
    while i < held_out.len() {
        let (t, h2) = eval_slice_tick(params, held_out, i, weval, &h, h1);
        out.push(EvalTick { tick, ..t });
        h = h2;
        tick += 1;
        i += weval;
    }
    out
}
