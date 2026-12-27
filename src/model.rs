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
    /// Number of minGRU blocks. 1 = the legacy single-layer model (the fields
    /// below); >= 2 = the deep pre-RMSNorm residual stack in `deep`.
    pub layers: usize,
    /// Mixed-rung law (more_depth.md idea 3): embedding, output head and norm
    /// parameters stay R0/fp16 while the large middle matrices run R1/int8.
    pub mixed_rungs: bool,
    /// The deep stack. `None` for the legacy one-layer model.
    pub deep: Option<DeepParams>,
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
            layers: 1,
            mixed_rungs: false,
            deep: None,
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

/// One pre-RMSNorm residual minGRU block of the deep stack (more_depth.md idea 1).
/// All four matrices are n×n: the block input is the previous block's residual
/// stream (an n-vector), so there is no byte-column special case here.
#[derive(Clone)]
pub struct DeepLayer {
    pub w_in_c: WTensor,
    pub w_in_g: WTensor,
    pub w_rec_c: WTensor,
    pub w_rec_g: WTensor,
    pub b: Vec<u16>,
    pub norm_g: Vec<u16>,
}

/// The deep model: byte embedding -> L pre-RMSNorm residual minGRU blocks ->
/// final RMSNorm -> output head. `embed` is the n×256 input embedding (R0 under
/// the mixed-rung law); `w_out` is the 256×n output head (always R0, like the
/// legacy readout).
#[derive(Clone)]
pub struct DeepParams {
    pub nh: usize,
    pub slab: usize,
    pub layers: usize,
    pub mixed_rungs: bool,
    pub embed: WTensor,
    pub blocks: Vec<DeepLayer>,
    pub out_norm_g: Vec<u16>,
    pub w_out: WTensor,
    pub b_out: Vec<u16>,
}

/// Exact parameter count of the deep stack:
/// embed 256n + L·(4n² + 2n) + out_norm n + w_out 256n + b_out 256.
pub fn deep_param_count(nh: usize, layers: usize) -> u64 {
    let n = nh as u128;
    let l = layers as u128;
    let pc = 256 * n + l * (4 * n * n + 2 * n) + n + 256 * n + 256;
    u64::try_from(pc).unwrap_or(u64::MAX)
}

fn seed_tensor_fresh(t: &mut WTensor, rng: &mut SplitMix64, sigma: f32, anchor: bool) {
    let mut row = vec![0.0f32; t.cols];
    for r in 0..t.rows {
        for j in 0..t.cols {
            row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
        }
        if anchor {
            // Same e4m3-underflow anchor law as Params::seed_fresh: one ±σ
            // anchor per slab keeps every R1 slab above the scale floor.
            for s in 0..t.nslab {
                let j = s * t.slab;
                row[j] = if rng.next_f32_unit() < 0.5 { -sigma } else { sigma };
            }
        }
        t.quantize_row(r, &row);
    }
}

fn seed_for_rung(rung: Rung) -> (f32, bool) {
    match rung {
        Rung::R0 => (0.05, false),
        Rung::R1 => (0.25, true),
        Rung::R2 => (0.05, true),
    }
}

impl DeepLayer {
    fn new(nh: usize, slab: usize, rung: Rung, rng: &mut SplitMix64) -> Self {
        let (sigma, anchor) = seed_for_rung(rung);
        let mut w_in_c = WTensor::new(nh, nh, slab, rung);
        let mut w_in_g = WTensor::new(nh, nh, slab, rung);
        let mut w_rec_c = WTensor::new(nh, nh, slab, rung);
        let mut w_rec_g = WTensor::new(nh, nh, slab, rung);
        seed_tensor_fresh(&mut w_in_c, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_in_g, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_rec_c, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_rec_g, rng, sigma, anchor);
        Self {
            w_in_c,
            w_in_g,
            w_rec_c,
            w_rec_g,
            b: vec![0u16; nh],
            norm_g: vec![crate::matter::f16_code(1.0); nh],
        }
    }
}

impl DeepParams {
    pub fn new(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        rng: &mut SplitMix64,
    ) -> Self {
        // Mixed rungs (more_depth.md idea 3): embedding + output head + norms in
        // R0/fp16, the large middle matrices in R1/int8. Without the flag every
        // matrix uses the requested matter rung (the output head stays R0, the
        // legacy readout law).
        let embed_rung = if mixed_rungs { Rung::R0 } else { rung };
        let mid_rung = if mixed_rungs { Rung::R1 } else { rung };
        let (embed_sigma, embed_anchor) = seed_for_rung(embed_rung);
        let mut embed = WTensor::new(nh, VOCAB, slab, embed_rung);
        seed_tensor_fresh(&mut embed, rng, embed_sigma, embed_anchor);
        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            blocks.push(DeepLayer::new(nh, slab, mid_rung, rng));
        }
        let mut b_out = vec![0u16; VOCAB];
        for b in b_out.iter_mut() {
            let mag = (crate::u::LN_1E3
                + rng.next_f01() as f64 * (crate::u::LN_8 - crate::u::LN_1E3))
                .exp();
            let v = if rng.next_f32_unit() < 0.5 { -(mag as f32) } else { mag as f32 };
            *b = crate::matter::f16_code(v);
        }
        Self {
            nh,
            slab,
            layers,
            mixed_rungs,
            embed,
            blocks,
            out_norm_g: vec![crate::matter::f16_code(1.0); nh],
            w_out: WTensor::new(VOCAB, nh, slab, Rung::R0),
            b_out,
        }
    }

    pub fn param_count(&self) -> u64 {
        deep_param_count(self.nh, self.layers)
    }
}

impl Params {
    /// Construct a deep model. The legacy tensor fields are zero-sized shells:
    /// the deep stack owns every parameter (savefile section 26).
    pub fn new_deep(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        rng: &mut SplitMix64,
    ) -> Self {
        let deep = DeepParams::new(nh, slab, layers, rung, mixed_rungs, rng);
        let dummy = |r: Rung| WTensor::new(0, 0, slab, r);
        Self {
            nh,
            slab,
            layers,
            mixed_rungs,
            deep: Some(deep),
            w_hv: dummy(rung),
            w_hh: dummy(rung),
            w_ina: dummy(rung),
            w_hha: dummy(rung),
            w_out: dummy(Rung::R0),
            b: Vec::new(),
            b_out: Vec::new(),
        }
    }

    /// The parameter count the optimizer/RNG window must cover.
    pub fn param_count(&self) -> u64 {
        match &self.deep {
            Some(d) => d.param_count(),
            None => param_count(self.nh),
        }
    }
}

#[derive(Clone)]
pub struct Exec {
    pub h: Vec<f32>,
    pub h_q: Vec<u8>,
    /// Per-layer recurrent states for the deep stack (empty for legacy).
    pub h_layers: Vec<Vec<f32>>,
    /// Per-layer quantized state payloads for the deep stack (empty for legacy
    /// or fp32 state).
    pub h_q_layers: Vec<Vec<u8>>,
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
            h_layers: Vec::new(),
            h_q_layers: Vec::new(),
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
