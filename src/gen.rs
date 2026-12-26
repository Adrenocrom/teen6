use crate::eval::next_state;
use crate::model::Params;
use crate::u::ChaCha8;

const SOFTCAP: f32 = 30.0;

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

pub fn bootstrap(params: &Params, prompt: &[u8], warm_h: Option<Vec<f32>>) -> Vec<f32> {
    let mut h = warm_h.unwrap_or_else(|| vec![0.0f32; params.nh]);
    for &b in prompt {
        h = next_state(params, &h, b);
    }
    h
}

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
            *l = (*l / SOFTCAP).tanh() * SOFTCAP;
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

pub fn generate(params: &Params, prompt: &[u8], n: usize, gen_softcap: bool, temp: Option<f32>, gen_seed: u64) -> Vec<u8> {
    let mut h = bootstrap(params, prompt, None);
    let mut mask = Utf8Mask::new();
    for &b in prompt {
        mask.advance(b);
    }
    let mut gen_rng = ChaCha8::from_u64_seed(gen_seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let b = sample_byte(params, &h, gen_softcap, temp, &mut gen_rng, &mask);
        out.push(b);
        mask.advance(b);
        h = next_state(params, &h, b);
    }
    out
}

pub fn generate_warm(params: &Params, warm_h: Vec<f32>, prompt: &[u8], n: usize, gen_softcap: bool, temp: Option<f32>, gen_seed: u64) -> Vec<u8> {
    let mut h = bootstrap(params, prompt, Some(warm_h));
    let mut mask = Utf8Mask::new();
    for &b in prompt {
        mask.advance(b);
    }
    let mut gen_rng = ChaCha8::from_u64_seed(gen_seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let b = sample_byte(params, &h, gen_softcap, temp, &mut gen_rng, &mask);
        out.push(b);
        mask.advance(b);
        h = next_state(params, &h, b);
    }
    out
}
