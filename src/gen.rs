//! §6.1 autoregressive generation: warm-state bootstrap, UTF-8 continuation bitmask (v5.1
//! convention carried verbatim), greedy default decode + optional temperature sampling
//! via the SEPARATE `--gen-seed` RNG (never the SR stream).

use crate::eval::next_state;
use crate::model::Params;
use crate::u::ChaCha8;

/// UTF-8 continuation mask (§6.1): n_cont from 0xC2..DF ⇒ 1; E0..EF ⇒ 2; F0..F4 ⇒ 3; while
/// n_cont > 0 only 0x80..0xBF logits survive (set to -inf); decrement per emitted continuation.
pub fn utf8_byte_mask(last_byte: u8) -> (u8, bool) {
    // returns (n_cont_after_emitting_this_byte, this_byte_must_be_continuation)
    let must_cont = (0x80..=0xBF).contains(&last_byte);
    let n_cont = match last_byte {
        0xC2..=0xDF => 1,
        0xE0..=0xEF => 2,
        0xF0..=0xF4 => 3,
        _ => 0,
    };
    (n_cont, must_cont)
}

/// Generation state machine: tracks the open multi-byte sequence (shape-only, v4 convention:
/// no overlong/range validation — pinned per teen5 skill; I7 discrepancy documented there).
pub struct Utf8Mask {
    pub n_cont: u8,
}

impl Utf8Mask {
    pub fn new() -> Self {
        Self { n_cont: 0 }
    }
    /// Mask logits of all bytes outside 0x80..0xBF to -inf when a sequence is open.
    pub fn apply(&self, logits: &mut [f32]) {
        if self.n_cont > 0 {
            for (b, l) in logits.iter_mut().enumerate() {
                if !(0x80..=0xBF).contains(&b) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
    }
    /// Feed the emitted byte; returns the pending-continuation count after it.
    pub fn advance(&mut self, byte: u8) -> u8 {
        if self.n_cont > 0 {
            // an emitted continuation byte closes one pending slot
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

/// Bootstrap the state from a prompt (learning off; m IS updated — harmless accounting —
/// but not during held-out eval, §6.1).
pub fn bootstrap(params: &Params, prompt: &[u8], warm_h: Option<Vec<f32>>) -> Vec<f32> {
    let mut h = warm_h.unwrap_or_else(|| vec![0.0f32; params.nh]); // (b) warm or (a) cold
    for &b in prompt {
        h = next_state(params, &h, b);
    }
    h
}

/// Sample the next byte: greedy argmax (default) or temperature sampling via `gen_rng`
/// (the `--gen-seed` chain; never the SR stream). Softcap applied only when `gen_softcap`.
pub fn sample_byte(params: &Params, h: &[f32], gen_softcap: bool, temp: Option<f32>, gen_rng: &mut ChaCha8, mask: &Utf8Mask) -> u8 {
    let n = params.nh;
    let mut logits = vec![0.0f32; 256];
    for r in 0..256 {
        let mut s = crate::u::f16_to_f32(params.b_out[r]);
        for j in 0..n {
            s += params.w_out.dequant(r, j) * h[j];
        }
        logits[r] = s;
    }
    if gen_softcap {
        for l in logits.iter_mut() {
            *l = (*l / crate::engine::SOFTCAP).tanh() * crate::engine::SOFTCAP; // argmax-invariant (tanh monotonic)
        }
    }
    mask.apply(&mut logits);
    if let Some(t) = temp {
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
        // draw from the fp32 softmax via the generation RNG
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
        // greedy argmax (bit-reproducible); ties -> lowest byte index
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

/// Generate `n` bytes autoregressively from `params` with prompt bootstrap + UTF-8 mask.
pub fn generate(params: &Params, prompt: &[u8], n: usize, gen_softcap: bool, temp: Option<f32>, gen_seed: u64) -> Vec<u8> {
    let mut h = bootstrap(params, prompt, None);
    let mut mask = Utf8Mask::new();
    for &b in prompt {
        mask.advance(b);
    }
    let mut gen_rng = ChaCha8::from_u64_seed(gen_seed);
    let mut out = Vec::with_capacity(n);
    let mut last = *prompt.last().unwrap_or(&0u8);
    for _ in 0..n {
        let b = sample_byte(params, &h, gen_softcap, temp, &mut gen_rng, &mask);
        out.push(b);
        mask.advance(b);
        h = next_state(params, &h, b);
        last = b;
    }
    let _ = last;
    out
}

/// Warm-session generation (§6.1 mode (b), wave G1): the prompt is streamed FROM a
/// restored state (the savefile's §A.2 [5] h_t + trackers) instead of from h_0 = 0.
/// The mask/decoding loop is the `generate` body verbatim with ONLY the bootstrap
/// replaced (warm_h := Some(loaded exec.h)) — the §6.1 "then the prompt prepended and
/// streamed the same way" law. Determinism law: same savefile + same prompt ⇒ the same
/// bytes (pinned).
pub fn generate_warm(params: &Params, warm_h: Vec<f32>, prompt: &[u8], n: usize, gen_softcap: bool, temp: Option<f32>, gen_seed: u64) -> Vec<u8> {
    let mut h = bootstrap(params, prompt, Some(warm_h));
    let mut mask = Utf8Mask::new();
    for &b in prompt {
        mask.advance(b);
    }
    let mut gen_rng = ChaCha8::from_u64_seed(gen_seed);
    let mut out = Vec::with_capacity(n);
    let mut last = *prompt.last().unwrap_or(&0u8);
    for _ in 0..n {
        let b = sample_byte(params, &h, gen_softcap, temp, &mut gen_rng, &mask);
        out.push(b);
        mask.advance(b);
        h = next_state(params, &h, b);
        last = b;
    }
    let _ = last;
    out
}
