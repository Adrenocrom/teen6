use crate::matter::{WTensor, Rung, VOCAB};
use crate::state_matter::{state_writeback, state_dequant, StateMatter};
use crate::u::{f16_to_f32, SplitMix64};

pub const NH_DEFAULT: usize = 512;
pub const SLAB_DEFAULT: usize = 64;
pub const WEVAL_DEFAULT_SHIFT: u32 = 14;

pub fn param_count(nh: usize) -> u64 {
    let n = nh as u64;
    3 * (256 * n) + 2 * n * n + n + 256
}

pub fn vram_table_bytes(nh: usize, slab: usize, rung: Rung, eval_shift: u32, vb: bool) -> u64 {
    let n = nh as u64;
    let p = param_count(nh);
    let b_per_param = match rung {
        Rung::R0 => 2u64,
        Rung::R1 => 1u64,
        Rung::R2 => 1u64,
    };
    let weights = p * b_per_param;
    let adam = 8 * p;
    let trackers = 17 * n + 2048 + 12 * n;
    let s = slab as u64;
    let up256 = (256 + s - 1) / s;
    let upn = (n + s - 1) / s;
    let alpha_w = 2 * (n * up256) + 2 * (n * upn) + 256 * upn;
    let ce = (1u64 << eval_shift) * 4;
    let instruments = 4 * n + n * upn + 8 + ce;
    let stream_side = 1024 + 8 + 4;
    let vb_state = if vb { n * n * 2 } else { 0 };
    weights + adam + trackers + alpha_w + instruments + stream_side + vb_state
}

pub fn p3_band_lo(computed: u64) -> u64 {
    (computed * 98) / 100
}

pub fn p3_band_hi(computed: u64) -> u64 {
    (computed * 102 + 99) / 100
}

pub struct AdamMoments {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamMoments {
    pub fn new(param_count: u64) -> Self {
        Self { m: vec![0.0; param_count as usize], v: vec![0.0; param_count as usize] }
    }
}

#[derive(Clone)]
pub struct Params {
    pub nh: usize,
    pub slab: usize,
    pub w_hv: WTensor,
    pub w_hh: WTensor,
    pub w_ina: WTensor,
    pub w_hha: WTensor,
    pub w_out: WTensor,
    pub b: Vec<u16>,
    pub b_out: Vec<u16>,
}

impl Params {
    pub fn new(nh: usize, slab: usize, rung: Rung, rng: &mut SplitMix64) -> Self {
        let w_hv = WTensor::new(nh, VOCAB, slab, rung);
        let w_ina = WTensor::new(nh, VOCAB, slab, rung);
        let mut b_out = vec![0u16; VOCAB];
        for b in b_out.iter_mut() {
            let mag = (crate::u::LN_1E3 + rng.next_f01() as f64 * (crate::u::LN_8 - crate::u::LN_1E3)).exp();
            let v = if rng.next_f32_unit() < 0.5 { -(mag as f32) } else { mag as f32 };
            *b = crate::matter::f16_code(v);
        }
        Self {
            nh,
            slab,
            w_hv,
            w_hh: WTensor::new(nh, nh, slab, rung),
            w_ina,
            w_hha: WTensor::new(nh, nh, slab, rung),
            w_out: WTensor::new(VOCAB, nh, slab, Rung::R0),
            b: vec![0u16; nh],
            b_out,
        }
    }

    pub fn seed_input_rows(&mut self, rng: &mut SplitMix64, sigma: f32) {
        let n = self.nh;
        let mut row = vec![0.0f32; VOCAB];
        for r in 0..n {
            for (j, w) in row.iter_mut().enumerate() {
                let _ = j;
                *w = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
            }
            self.w_hv.quantize_row(r, &row);
            self.w_ina.quantize_row(r, &row);
        }
    }

    pub fn dequant_bias(&self, codes: &[u16], out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(codes.iter()) {
            *o = f16_to_f32(*c);
        }
    }

    pub fn dequant_family_row(&self, slot: usize, r: usize, out: &mut [f32]) {
        self.family_main(slot).dequant_row_into(r, out);
    }

    pub fn row_dequant(&self, slot: usize, r: usize, j: usize) -> f32 {
        self.family_main(slot).dequant(r, j)
    }

    fn family_main(&self, slot: usize) -> &WTensor {
        match slot {
            0 => &self.w_hv,
            1 => &self.w_hh,
            2 => &self.w_ina,
            _ => &self.w_hha,
        }
    }
}

#[derive(Clone)]
pub struct Exec {
    pub h: Vec<f32>,
    pub h_q: Vec<u8>,
    pub state: StateMatter,
    pub onehot_prev: i32,
    pub m_freq: Vec<i32>,
    pub n_tokens: u64,
    pub sr_seed: u64,
    pub age: Vec<u32>,
    pub cooldown: Vec<i32>,
    pub d_act: Vec<f32>,
    pub d_gate: Vec<f32>,
    pub d_out: Vec<f32>,
    pub mask_h: Vec<bool>,
    pub ce_window: Vec<f32>,
    pub ce_pos: usize,
    pub eval_shift: u32,
    pub tick_count: u64,
    pub interrupts: u64,
    pub birth_limited_noops: u64,
    pub wb_writes: u64,
    pub wb_changes: u64,
    pub e_state_ema: f32,
    pub ce_decay_ema: f32,
    pub r_gate_tick: u64,
    pub weight_rung: Rung,
    pub vb: bool,
    pub s_state: Vec<f32>,
    pub s_q: Vec<u16>,
}

impl Exec {
    pub fn new(nh: usize, eval_shift: u32) -> Self {
        Self {
            h: vec![0.0; nh],
            h_q: Vec::new(),
            state: StateMatter::Fp32,
            onehot_prev: -1,
            m_freq: vec![0; 256],
            n_tokens: 0,
            sr_seed: 0x5EED6,
            age: vec![0; 4 * nh],
            cooldown: vec![0; nh],
            d_act: vec![0.0; nh],
            d_gate: vec![0.0; nh],
            d_out: vec![0.0; 256],
            mask_h: {
                let n_init = nh / 2;
                let mut mask_h = vec![false; nh];
                for m in mask_h.iter_mut().take(n_init) {
                    *m = true;
                }
                mask_h
            },
            ce_window: vec![f32::NAN; 1 << eval_shift],
            ce_pos: 0,
            eval_shift,
            tick_count: 0,
            interrupts: 0,
            birth_limited_noops: 0,
            wb_writes: 0,
            wb_changes: 0,
            e_state_ema: 0.0,
            ce_decay_ema: f32::NAN,
            r_gate_tick: 0,
            weight_rung: Rung::R0,
            vb: false,
            s_state: Vec::new(),
            s_q: Vec::new(),
        }
    }

    pub fn store_state(&mut self, rng: &mut crate::u::ChaCha8) -> f32 {
        match self.state {
            StateMatter::Fp32 => 0.0,
            _ => {
                let (bytes, rel) = state_writeback(&self.h, self.state, rng);
                self.h_q = bytes;
                rel
            }
        }
    }

    pub fn load_state(&mut self) {
        if self.state != StateMatter::Fp32 && self.h_q.len() == self.state_len() {
            let n = self.h.len();
            let mut h = vec![0.0f32; n];
            state_dequant(&self.h_q, n, self.state, &mut h);
            self.h = h;
        }
    }

    pub fn promote_state(&mut self) -> bool {
        match self.state {
            StateMatter::Fp32 => {
                self.state = StateMatter::Fp16Sr;
                self.h_q.clear();
                true
            }
            StateMatter::Fp16Sr => {
                self.state = StateMatter::Int8Sr;
                self.h_q.clear();
                true
            }
            StateMatter::Int8Sr => false,
        }
    }

    pub fn demote_state(&mut self) -> bool {
        match self.state {
            StateMatter::Int8Sr => {
                self.state = StateMatter::Fp16Sr;
                self.h_q.clear();
                self.e_state_ema = 0.0;
                true
            }
            StateMatter::Fp16Sr => {
                self.state = StateMatter::Fp32;
                self.h_q.clear();
                self.e_state_ema = 0.0;
                true
            }
            StateMatter::Fp32 => false,
        }
    }

    fn state_len(&self) -> usize {
        match self.state {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 2 * self.h.len(),
            StateMatter::Int8Sr => {
                let n = self.h.len();
                n + (n + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB
            }
        }
    }
}


