use crate::matter::{WTensor, Rung, VOCAB};
use crate::state_matter::StateMatter;
use crate::u::SplitMix64;

pub fn param_count(nh: usize) -> u64 {
    let n = nh as u64;
    3 * (256 * n) + 2 * n * n + n + 256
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
            for j in 0..VOCAB {
                row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
            }
            self.w_hv.quantize_row(r, &row);
            self.w_ina.quantize_row(r, &row);
        }
    }

    /// Fresh-run initialization for the CLI/driver path.
    ///
    /// R0 keeps the historical input-only σ=0.05 law byte-for-byte. The quantized
    /// rungs additionally seed the recurrent core: their e4m3 slab scales underflow
    /// to zero for Adam-sized fresh weights, so a zero-initialized recurrent slab can
    /// never ignite. R1 also needs a wider input σ because its scale is
    /// e4m3(max|w|/127), whose positive floor is max|w| > 127·2⁻¹⁰ ≈ 0.124.
    ///
    /// One anchor per recurrent slab is forced to ±σ. That makes every recurrent R1
    /// slab clear the e4m3 floor for every lawful `--slab` (including slab=1), while
    /// the remaining values keep the uniform distribution. `w_out` and `b` stay zero:
    /// once the seeded core produces a nonzero state, the readout gradient is nonzero
    /// and learns normally.
    pub fn seed_fresh(&mut self, rng: &mut SplitMix64) {
        let (sigma, seed_core) = match self.w_hv.rung {
            Rung::R0 => (0.05, false),
            Rung::R1 => (0.25, true),
            Rung::R2 => (0.05, true),
        };
        self.seed_input_rows(rng, sigma);
        if !seed_core {
            return;
        }

        let n = self.nh;
        let mut row = vec![0.0f32; n];
        for r in 0..n {
            for j in 0..n {
                row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
            }
            // Anchor each slab so R1's max|w|/127 scale cannot underflow, even
            // when the random draw for a tiny slab happened to land near zero.
            for s in 0..self.w_hh.nslab {
                let j = s * self.slab;
                row[j] = if rng.next_f32_unit() < 0.5 { -sigma } else { sigma };
            }
            self.w_hh.quantize_row(r, &row);

            for j in 0..n {
                row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
            }
            for s in 0..self.w_hha.nslab {
                let j = s * self.slab;
                row[j] = if rng.next_f32_unit() < 0.5 { -sigma } else { sigma };
            }
            self.w_hha.quantize_row(r, &row);
        }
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
    pub m_freq: Vec<i32>,
    pub n_tokens: u64,
    pub sr_seed: u64,
    pub age: Vec<u32>,
    pub cooldown: Vec<i32>,
    pub d_act: Vec<f32>,
    pub d_gate: Vec<f32>,
    pub d_out: Vec<f32>,
    pub mask_h: Vec<bool>,
    pub eval_shift: u32,
    pub interrupts: u64,
    pub birth_limited_noops: u64,
    pub wb_writes: u64,
    pub wb_changes: u64,
    pub e_state_ema: f32,
    pub ce_decay_ema: f32,
    pub r_gate_tick: u64,
}

impl Exec {
    pub fn new(nh: usize, eval_shift: u32) -> Self {
        Self {
            h: vec![0.0; nh],
            h_q: Vec::new(),
            state: StateMatter::Fp32,
            m_freq: vec![0; 256],
            n_tokens: 0,
            sr_seed: 0x5EED6,
            age: vec![0; 4 * nh],
            cooldown: vec![0; nh],
            d_act: vec![0.0; nh],
            d_gate: vec![0.0; nh],
            d_out: vec![0.0; 256],
            mask_h: vec![true; nh],
            eval_shift,
            interrupts: 0,
            birth_limited_noops: 0,
            wb_writes: 0,
            wb_changes: 0,
            e_state_ema: 0.0,
            ce_decay_ema: f32::NAN,
            r_gate_tick: 0,
        }
    }
}
