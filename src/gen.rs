use std::collections::VecDeque;

use crate::model::DeepParams;
use crate::u::ChaCha8;

// NOTE: SOFTCAP is a host-only/test seam — `deep_generate(_warm)` apply it
// only when their caller passes `gen_softcap = true`, and both CLI gen paths
// (src/cli.rs, the warm and the cold call) pass `false`, deliberately with no
// CLI flag. Training's softcap (see the README's law 5) is a separate
// mechanism that already folds the same cap into its WGSL kernels.
const SOFTCAP: f32 = 30.0;

#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temp: Option<f32>,
    pub rep_penalty: Option<f32>,
    pub rep_window: usize,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temp: None,
            rep_penalty: None,
            rep_window: 64,
            top_p: None,
            min_p: None,
        }
    }
}

pub fn apply_repetition_penalty(logits: &mut [f32], history: &[u8], penalty: f32) {
    let mut seen = [false; 256];
    for &b in history {
        seen[b as usize] = true;
    }
    for (b, hit) in seen.iter().enumerate() {
        if !*hit {
            continue;
        }
        let l = logits[b];
        if l > 0.0 {
            logits[b] = l / penalty;
        } else if l < 0.0 {
            logits[b] = l * penalty;
        }
    }
}

pub struct Utf8Mask {
    pub n_cont: u8,
}

impl Utf8Mask {
    pub fn new() -> Self {
        Self { n_cont: 0 }
    }
    pub fn apply(&self, logits: &mut [f32]) {
        if self.n_cont > 0 {
            for (b, l) in logits.iter_mut().enumerate() {
                if !(0x80..=0xBF).contains(&b) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
    }
    pub fn advance(&mut self, byte: u8) -> u8 {
        if self.n_cont > 0 {
            self.n_cont -= 1;
        } else {
            self.n_cont = match byte {
                0xC2..=0xDF => 1,
                0xE0..=0xEF => 2,
                0xF0..=0xF4 => 3,
                _ => 0,
            };
        }
        self.n_cont
    }
}

pub fn deep_bootstrap(
    p: &DeepParams,
    prompt: &[u8],
    warm: Option<Vec<Vec<f32>>>,
    base: u64,
) -> (Vec<Vec<f32>>, Vec<f32>, crate::eval::PatchWalk) {
    let mut walk = crate::eval::patch_walk_new(p);
    let mut states = warm.unwrap_or_else(|| crate::eval::deep_zero_states(p));
    let mut logits = vec![0.0f32; 256];
    for (k, &b) in prompt.iter().enumerate() {
        let (s, l) = crate::eval::deep_forward_patch_pos(p, &states, b, base + k as u64, &mut walk);
        states = s;
        logits = l;
    }
    (states, logits, walk)
}

fn sample_logits(
    logits: &mut [f32],
    samp: &Sampling,
    gen_rng: &mut ChaCha8,
    mask: &Utf8Mask,
    history: &[u8],
) -> u8 {
    mask.apply(logits);
    if let Some(pen) = samp.rep_penalty {
        apply_repetition_penalty(logits, history, pen);
    }
    if let Some(t) = samp.temp {
        let inv = 1.0 / t;
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; 256];
        let mut z = 0.0f32;
        for (p, l) in probs.iter_mut().zip(logits.iter()) {
            let e = ((*l - mx) * inv).exp();
            *p = e;
            z += e;
        }
        for p in probs.iter_mut() {
            *p /= z;
        }
        if let Some(mp) = samp.min_p {
            if mp > 0.0 {
                let mprob = probs.iter().copied().fold(0.0f32, f32::max);
                let floor = mprob * mp;
                let mut kept = 0.0f32;
                for p in probs.iter_mut() {
                    if *p < floor {
                        *p = 0.0;
                    } else {
                        kept += *p;
                    }
                }
                if kept > 0.0 {
                    for p in probs.iter_mut() {
                        *p /= kept;
                    }
                }
            }
        }
        if let Some(tp) = samp.top_p {
            if tp < 1.0 {
                let mut order: Vec<usize> = (0..probs.len()).collect();
                order.sort_by(|&a, &b| {
                    probs[b]
                        .partial_cmp(&probs[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut acc = 0.0f32;
                let mut cut = probs.len(); // exclusive prefix length in `order`
                for (k, &b) in order.iter().enumerate() {
                    acc += probs[b];
                    if acc >= tp {
                        cut = k + 1;
                        break;
                    }
                }
                if cut < probs.len() {
                    let mut kept = 0.0f32;
                    for &b in order.iter().take(cut) {
                        kept += probs[b];
                    }
                    if kept > 0.0 {
                        for &b in order.iter().skip(cut) {
                            probs[b] = 0.0;
                        }
                        for p in probs.iter_mut() {
                            *p /= kept;
                        }
                    }
                }
            }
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

fn deep_generate_inner(
    p: &DeepParams,
    warm: Option<Vec<Vec<f32>>>,
    prompt: &[u8],
    n: usize,
    gen_softcap: bool,
    samp: Sampling,
    gen_seed: u64,
    base: u64,
) -> Vec<u8> {
    let (mut states, mut logits, mut walk) = deep_bootstrap(p, prompt, warm, base);
    let mut mask = Utf8Mask::new();
    for &b in prompt {
        mask.advance(b);
    }
    let start = prompt.len().saturating_sub(samp.rep_window);
    let mut history: VecDeque<u8> = prompt[start..].iter().copied().collect();
    let mut gen_rng = ChaCha8::from_u64_seed(gen_seed);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let mut sample_l = logits.clone();
        // gen_softcap is a host-only/test seam: the CLI never sets it (both
        // cli.rs gen paths pass `false`, no flag exists), so this branch only
        // fires for direct library/test callers.
        if gen_softcap {
            for l in sample_l.iter_mut() {
                *l = (*l / SOFTCAP).tanh() * SOFTCAP;
            }
        }
        let hist: &[u8] = history.make_contiguous();
        let b = sample_logits(&mut sample_l, &samp, &mut gen_rng, &mask, hist);
        out.push(b);
        mask.advance(b);
        let (s, l) = crate::eval::deep_forward_patch_pos(
            p,
            &states,
            b,
            base + prompt.len() as u64 + k as u64,
            &mut walk,
        );
        states = s;
        logits = l;
        history.push_back(b);
        if history.len() > samp.rep_window {
            history.pop_front();
        }
    }
    out
}

pub fn deep_generate(
    p: &DeepParams,
    prompt: &[u8],
    n: usize,
    gen_softcap: bool,
    samp: Sampling,
    gen_seed: u64,
) -> Vec<u8> {
    deep_generate_inner(p, None, prompt, n, gen_softcap, samp, gen_seed, 0)
}

pub fn deep_generate_warm(
    p: &DeepParams,
    warm_states: Vec<Vec<f32>>,
    prompt: &[u8],
    n: usize,
    gen_softcap: bool,
    samp: Sampling,
    gen_seed: u64,
    base: u64,
) -> Vec<u8> {
    deep_generate_inner(p, Some(warm_states), prompt, n, gen_softcap, samp, gen_seed, base)
}
