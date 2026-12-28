use crate::config::AdamFormat;
use crate::matter::{Rung, WTensor, VOCAB};
use crate::state_matter::StateMatter;
use crate::u::SplitMix64;

pub fn param_count(nh: usize) -> u64 {
    let n = nh as u64;
    3 * (256 * n) + 2 * n * n + n + 256
}

/// Block size (in parameters) of the optional 8-bit Adam moment encoding.
pub const ADAM_Q8_BLOCK: usize = 64;

/// Block-scaled 8-bit Adam moments. `m` is signed (two's-complement int8
/// codes), `v` is unsigned (u8 codes); each 64-parameter block carries one
/// f32 scale per moment. Padding codes in the final partial block are zero.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8AdamMoments {
    pub param_count: usize,
    pub block: usize,
    pub m_scales: Vec<f32>,
    pub v_scales: Vec<f32>,
    pub m_codes: Vec<u8>, // two's complement int8 bytes
    pub v_codes: Vec<u8>, // unsigned bytes
}

impl Q8AdamMoments {
    /// Zero-initialized q8 moments for `param_count` parameters (block 64).
    pub fn zeros(param_count: usize) -> Self {
        let nb = Self::nblocks(param_count);
        Self {
            param_count,
            block: ADAM_Q8_BLOCK,
            m_scales: vec![0.0; nb],
            v_scales: vec![0.0; nb],
            m_codes: vec![0; nb * ADAM_Q8_BLOCK],
            v_codes: vec![0; nb * ADAM_Q8_BLOCK],
        }
    }

    /// Number of 64-parameter blocks needed to cover `param_count`.
    pub fn nblocks(param_count: usize) -> usize {
        param_count.div_ceil(ADAM_Q8_BLOCK)
    }

    /// Dequantize to full fp32 `(m, v)` vectors of length `param_count`.
    pub fn dequantize(&self) -> (Vec<f32>, Vec<f32>) {
        let mut m = vec![0.0f32; self.param_count];
        let mut v = vec![0.0f32; self.param_count];
        let block = self.block.max(1);
        for i in 0..self.param_count {
            let b = i / block;
            let j = i % block;
            let ms = self.m_scales.get(b).copied().unwrap_or(0.0);
            let vs = self.v_scales.get(b).copied().unwrap_or(0.0);
            let mc = self.m_codes.get(b * block + j).copied().unwrap_or(0);
            let vc = self.v_codes.get(b * block + j).copied().unwrap_or(0);
            m[i] = (mc as i8) as f32 * ms;
            v[i] = vc as f32 * vs;
        }
        (m, v)
    }
}

pub struct AdamMoments {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// `Some` exactly when the moments live in the q8 representation; in that
    /// mode `m`/`v` are empty. `None` is the fp32 mode with full `m`/`v`.
    pub q8: Option<Q8AdamMoments>,
}

impl AdamMoments {
    pub fn new(param_count: u64) -> Self {
        Self {
            m: vec![0.0; param_count as usize],
            v: vec![0.0; param_count as usize],
            q8: None,
        }
    }

    /// Zero-initialized 8-bit Adam moments (empty fp32 vectors).
    pub fn new_q8(param_count: u64) -> Self {
        Self {
            m: Vec::new(),
            v: Vec::new(),
            q8: Some(Q8AdamMoments::zeros(param_count as usize)),
        }
    }

    pub fn format(&self) -> AdamFormat {
        match self.q8 {
            Some(_) => AdamFormat::Int8,
            None => AdamFormat::Fp32,
        }
    }

    /// Full fp32 `(m, v)` view of whichever representation is active.
    pub fn dequantize(&self) -> (Vec<f32>, Vec<f32>) {
        match &self.q8 {
            Some(q8) => q8.dequantize(),
            None => (self.m.clone(), self.v.clone()),
        }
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
            let mag = (crate::u::LN_1E3
                + rng.next_f01() as f64 * (crate::u::LN_8 - crate::u::LN_1E3))
                .exp();
            let v = if rng.next_f32_unit() < 0.5 {
                -(mag as f32)
            } else {
                mag as f32
            };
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
                row[j] = if rng.next_f32_unit() < 0.5 {
                    -sigma
                } else {
                    sigma
                };
            }
            self.w_hh.quantize_row(r, &row);

            for j in 0..n {
                row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
            }
            for s in 0..self.w_hha.nslab {
                let j = s * self.slab;
                row[j] = if rng.next_f32_unit() < 0.5 {
                    -sigma
                } else {
                    sigma
                };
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
    /// Scan-compatible architecture: candidate/gate are input-only and the
    /// recurrent matrices are zero-sized dummies. Exact parallel prefix scan
    /// is possible only for this variant.
    pub scan: bool,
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

/// Exact parameter count of the scan-compatible deep stack (input-only
/// candidate/gate): embed 256n + L·(2n² + 2n) + out_norm n + w_out 256n +
/// b_out 256. The recurrent matrices are omitted entirely.
pub fn deep_param_count_scan(nh: usize, layers: usize) -> u64 {
    let n = nh as u128;
    let l = layers as u128;
    let pc = 256 * n + l * (2 * n * n + 2 * n) + n + 256 * n + 256;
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
                row[j] = if rng.next_f32_unit() < 0.5 {
                    -sigma
                } else {
                    sigma
                };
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
    fn new(nh: usize, slab: usize, rung: Rung, scan: bool, rng: &mut SplitMix64) -> Self {
        let (sigma, anchor) = seed_for_rung(rung);
        let mut w_in_c = WTensor::new(nh, nh, slab, rung);
        let mut w_in_g = WTensor::new(nh, nh, slab, rung);
        seed_tensor_fresh(&mut w_in_c, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_in_g, rng, sigma, anchor);
        // Scan mode omits the recurrent matrices entirely: zero-sized dummies
        // keep the struct shape while contributing no parameters/RNG draws.
        let (w_rec_c, w_rec_g) = if scan {
            (
                WTensor::new(0, 0, slab, rung),
                WTensor::new(0, 0, slab, rung),
            )
        } else {
            let mut w_rec_c = WTensor::new(nh, nh, slab, rung);
            let mut w_rec_g = WTensor::new(nh, nh, slab, rung);
            seed_tensor_fresh(&mut w_rec_c, rng, sigma, anchor);
            seed_tensor_fresh(&mut w_rec_g, rng, sigma, anchor);
            (w_rec_c, w_rec_g)
        };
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
        Self::new_ex(nh, slab, layers, rung, mixed_rungs, false, rng)
    }

    /// Extended constructor: `scan=true` builds the input-only candidate/gate
    /// variant (recurrent matrices are zero-sized dummies). `scan=false` is
    /// byte-for-byte the historical `DeepParams::new` construction.
    pub fn new_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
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
            blocks.push(DeepLayer::new(nh, slab, mid_rung, scan, rng));
        }
        let mut b_out = vec![0u16; VOCAB];
        for b in b_out.iter_mut() {
            let mag =
                (crate::u::LN_1E3 + rng.next_f01() * (crate::u::LN_8 - crate::u::LN_1E3)).exp();
            let v = if rng.next_f32_unit() < 0.5 {
                -(mag as f32)
            } else {
                mag as f32
            };
            *b = crate::matter::f16_code(v);
        }
        Self {
            nh,
            slab,
            layers,
            mixed_rungs,
            scan,
            embed,
            blocks,
            out_norm_g: vec![crate::matter::f16_code(1.0); nh],
            w_out: WTensor::new(VOCAB, nh, slab, Rung::R0),
            b_out,
        }
    }

    pub fn param_count(&self) -> u64 {
        if self.scan {
            deep_param_count_scan(self.nh, self.layers)
        } else {
            deep_param_count(self.nh, self.layers)
        }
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
        Self::new_deep_ex(nh, slab, layers, rung, mixed_rungs, false, rng)
    }

    /// Extended deep constructor. `scan=true` selects the input-only
    /// candidate/gate architecture; `scan=false` is the historical recurrent
    /// minGRU (identical to `new_deep`).
    pub fn new_deep_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        rng: &mut SplitMix64,
    ) -> Self {
        let deep = DeepParams::new_ex(nh, slab, layers, rung, mixed_rungs, scan, rng);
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
