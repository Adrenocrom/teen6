//! §6.2 evaluation protocol: held-out eval (strictly read-only, snapshot/restore), scheduled
//! eval ticks (stride = window = W_eval = 2^k), burn-in 2^12, H₁/H₂ references, escape tracking.

use crate::model::{AdamMoments, Params, Exec};
use crate::u::ChaCha8;

/// Snapshot of everything eval must freeze (§6.2: "snapshots (h_t, all ADAM moments, m,
/// trackers), streams forward-only, restores bit-exactly").
pub struct Snapshot {
    h: Vec<f32>,
    h_q: Vec<u8>,
    adam_m: Vec<f32>,
    adam_v: Vec<f32>,
    m_freq: Vec<i32>,
    n_tokens: u64,
    d_act: Vec<f32>,
    d_gate: Vec<f32>,
    d_out: Vec<f32>,
    age: Vec<u32>,
    cooldown: Vec<i32>,
    ce_pos: usize,
    onehot_prev: i32,
    sr_state: [u32; 8],
    sr_counter: u64,
    sr_buf_pos: usize,
    ce_decay_ema: f32,
    // §3.4 V-B (additive): the delta-rule state rides the §6.2 snapshot (fp32 carrier + its
    // f16 codes + the posture bit). Empty/false in V-A — no behavioural change there.
    vb: bool,
    vb_s_state: Vec<f32>,
    vb_s_q: Vec<u16>,
}

pub fn snapshot(exec: &Exec, adam: &AdamMoments, params: &Params, rng: &mut ChaCha8) -> Snapshot {
    // params are NOT snapshotted: eval is forward-only and never touches Q-matter (read-only;
    // the writeback path is only reachable from engine_step's learning arms).
    Snapshot {
        h: exec.h.clone(),
        h_q: exec.h_q.clone(),
        adam_m: adam.m.clone(),
        adam_v: adam.v.clone(),
        m_freq: exec.m_freq.clone(),
        n_tokens: exec.n_tokens,
        d_act: exec.d_act.clone(),
        d_gate: exec.d_gate.clone(),
        d_out: exec.d_out.clone(),
        age: exec.age.clone(),
        cooldown: exec.cooldown.clone(),
        ce_pos: exec.ce_pos,
        onehot_prev: exec.onehot_prev,
        sr_state: rng.key_snapshot(),
        sr_counter: rng.counter(),
        sr_buf_pos: rng.buf_pos(),
        ce_decay_ema: exec.ce_decay_ema,
        vb: exec.vb,
        vb_s_state: exec.s_state.clone(),
        vb_s_q: exec.s_q.clone(),
    }
}

pub fn restore(exec: &mut Exec, adam: &mut AdamMoments, rng: &mut ChaCha8, s: Snapshot) {
    exec.h = s.h;
    exec.h_q = s.h_q;
    adam.m = s.adam_m;
    adam.v = s.adam_v;
    exec.m_freq = s.m_freq;
    exec.n_tokens = s.n_tokens;
    exec.d_act = s.d_act;
    exec.d_gate = s.d_gate;
    exec.d_out = s.d_out;
    exec.age = s.age;
    exec.cooldown = s.cooldown;
    exec.ce_pos = s.ce_pos;
    exec.ce_decay_ema = s.ce_decay_ema;
    exec.onehot_prev = s.onehot_prev;
    exec.vb = s.vb;
    exec.s_state = s.vb_s_state;
    exec.s_q = s.vb_s_q;
    rng.restore_from(s.sr_state, s.sr_counter, s.sr_buf_pos);
}

/// Eval window result (CE over the window after burn-in; state carried between ticks).
#[derive(Clone, Copy)]
pub struct EvalTick {
    pub tick: u64,        // processed training bytes / W_eval
    pub ce: f32,          // mean CE over the reported part of the tick
    pub delta1: f32,      // CE − H1 (§6.2 escape tracking)
}

/// One held-out eval tick: reads `weval` bytes from `held_out` forward-only (learning OFF),
/// with cold start at the first tick and 2^12-byte burn-in exclusion.
pub fn eval_tick(params: &Params, exec: &Exec, held_out: &[u8], h0: &[f32], tick: u64, eval_shift: u32, weval: usize, h1: f64) -> (EvalTick, Vec<f32>) {
    let mut ex_shadow = Exec::new(params.nh, eval_shift);
    ex_shadow.h = h0.to_vec();
    let burn = 1usize << 12; // 4 KiB context budget
    let mut ce_sum = 0.0f64;
    let mut ce_n = 0usize;
    let mut h_state = h0.to_vec();
    let _ = &mut ex_shadow;
    for (i, &b) in held_out.iter().take(weval).enumerate() {
        // deterministic eval walk (no RNG consumed: forward-only, no draws)
        let mut dummy = ChaCha8::from_u64_seed(0);
        let ce = forward_ce(params, &h_state, b, held_out.get(i + 1).copied().unwrap_or(b));
        let _ = &mut dummy;
        h_state = next_state(params, &h_state, b);
        if i >= burn {
            ce_sum += ce as f64;
            ce_n += 1;
        }
    }
    let ce = if ce_n > 0 { (ce_sum / ce_n as f64) as f32 } else { f32::NAN };
    (
        EvalTick { tick, ce, delta1: ce - h1 as f32 },
        h_state,
    )
}

/// Forward-only CE for one token given a state and params (no learning, no RNG).
pub fn forward_ce(params: &Params, h: &[f32], x_t: u8, x_t1: u8) -> f32 {
    let n = params.nh;
    let mut oh = vec![0.0f32; 256];
    onehot_of(x_t, &mut oh);
    let mut cand = vec![0.0f32; n];
    let mut gate = vec![0.0f32; n];
    let (g2, g3) = (crate::engine::GAMMA_CAND, crate::engine::GAMMA_CAND);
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
    // (g2/g3 keepalive)
    let _ = (g3, &mut gate);
    let mut mx = f32::NEG_INFINITY;
    for &l in &logits {
        mx = mx.max(l);
    }
    let mut z = 0.0f32;
    let e: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    for &v in &e {
        z += v;
    }
    -((e[x_t1 as usize] / z)).max(f32::EPSILON).ln()
}

/// Forward-only state transition (no learning; §6.1 bootstrap shares this walk).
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
        let cand = (crate::engine::GAMMA_CAND * s).tanh();
        let gate = crate::u::sigmoid(ga);
        h_new[r] = (1.0 - gate) * h[r] + gate * cand;
    }
    h_new
}

fn onehot_of(x: u8, oh: &mut [f32]) {
    oh.iter_mut().for_each(|v| *v = 0.0);
    oh[x as usize] = 1.0;
}

/// One §6.2 held-out slice walked forward-only with CARRIED state (the per-scheduled-tick
/// instrument used by the INTERLEAVED eval in train_stream, M-6/§6.2): the online stream
/// pauses, this slice walks (learning off, no RNG draws), the engine snapshots/restores
/// bit-exactly. Burn-in: the first 2^12 bytes of H are counted globally once.
/// Returns (tick with `tick` unset for the caller to stamp, carried post-slice state).
pub fn eval_slice_tick(params: &Params, held_out: &[u8], start: usize, weval: usize, h_in: &[f32], h1: f64) -> (EvalTick, Vec<f32>) {
    let burn = 1usize << 12; // 4 KiB context budget (global over H, once)
    let end = (start + weval).min(held_out.len());
    let mut h = h_in.to_vec();
    let mut ce_sum = 0.0f64;
    let mut ce_n = 0usize;
    for k in start..end {
        let ce = forward_ce(params, &h, held_out[k], held_out.get(k + 1).copied().unwrap_or(held_out[k]));
        h = next_state(params, &h, held_out[k]);
        if k >= burn {
            ce_sum += ce as f64;
            ce_n += 1;
        }
    }
    let ce = if ce_n > 0 { (ce_sum / ce_n as f64) as f32 } else { f32::NAN };
    (EvalTick { tick: 0, ce, delta1: ce - h1 as f32 }, h)
}

/// Full §6.2 held-out protocol, POST-HOC form (kept for the standalone `eval` verb and
/// fixtures that have no live online stream): walk the whole held-out tail once with state
/// carried, one reported tick per W_eval bytes; the §6.2 burn-in is the FIRST 2^12 bytes of
/// H (global, once — not per tick), excluded from every reported CE.
/// The TRAINING path does NOT use this: §3.5 step 9 (M-fix) interleaves `eval_slice_tick`
/// behind snapshot/restore at each scheduled tick instead.
pub fn heldout_protocol(params: &Params, held_out: &[u8], eval_shift: u32, h1: f64) -> Vec<EvalTick> {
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

/// Sustained-escape predicate (§6.2): 3 consecutive ticks with CE < H1 − 0.10.
pub fn sustained_escape(ticks: &[EvalTick], h1: f64) -> bool {
    sustained_escape_tick(ticks, h1).is_some()
}

/// Sustained escape returning the 0-based tick index that COMPLETES the first 3-run
/// (§6.4 P1: "within the first 2^21 training tokens" — the guard computes
/// (completing tick + 1) × W_eval ≤ 2^21 training tokens from this index; M-2).
pub fn sustained_escape_tick(ticks: &[EvalTick], h1: f64) -> Option<usize> {
    let margin = h1 - 0.10;
    let mut run = 0;
    for (i, t) in ticks.iter().enumerate() {
        if t.ce < margin as f32 {
            run += 1;
            if run >= 3 {
                return Some(i);
            }
        } else {
            run = 0;
        }
    }
    None
}
