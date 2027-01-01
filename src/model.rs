use crate::config::AdamFormat;
use crate::matter::{Rung, WTensor, VOCAB};
use crate::state_matter::StateMatter;
use crate::u::SplitMix64;

pub const ADAM_Q8_BLOCK: usize = 64;

pub const SSD_DSTATE_MIN: usize = 1;
pub const SSD_DSTATE_MAX: usize = 256;
pub const SSD_DSTATE_DEFAULT: usize = 16;

// LAW (ssd multi-scale decay init, memo item 1). The per-head decay gate's
// deterministic init is a log-ladder over dt: dt_i = DT_MIN *
// (DT_MAX/DT_MIN)^(i/max(p-1,1)) for i = 0..p-1, and the per-head bias is the
// logit of exp(-dt_i): b_ssd_a[i] = ln(exp(-dt_i) / (1 - exp(-dt_i))) so that
// with an EXACT-ZERO w_ssd_a row the gate fires a_i = sigmoid(b_ssd_a[i]) =
// exp(-dt_i) at init (S4D-log: some heads track fast, others remember long).
// The biases are stored as fp16 codes (crate::matter::f16_code), so the init
// gate holds only up to fp16 quantization of the two edge logits (~7.6 and
// ~-0.0136; both are exactly representable in fp16 range). Pure helpers, no
// RNG: the ladder never consumes a seed-stream draw.
pub const SSD_DT_MIN: f64 = 0.0005;
pub const SSD_DT_MAX: f64 = 0.7;

/// The log-spaced dt ladder: dt_i spans SSD_DT_MIN..=SSD_DT_MAX log-uniformly
/// over i = 0..p-1 (dt_0 = SSD_DT_MIN, dt_{p-1} = SSD_DT_MAX; p == 1 collapses
/// to SSD_DT_MIN via the max(p-1,1) clamp).
pub fn ssd_dt_ladder(p: usize) -> Vec<f64> {
    let p = p.max(1);
    let denom = (p - 1).max(1);
    (0..p)
        .map(|i| SSD_DT_MIN * (SSD_DT_MAX / SSD_DT_MIN).powf(i as f64 / denom as f64))
        .collect()
}

/// The gate bias for one ladder rung: the logit of exp(-dt) — sigmoid(bias) =
/// exp(-dt) exactly (host f64; stored as fp16 later, see the ssd_init_dstate
/// pin). Monotone in dt.
pub fn ssd_gate_bias(dt: f64) -> f32 {
    let dd = (-dt).exp();
    (dd / (1.0 - dd)) .ln() as f32
}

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

    pub fn nblocks(param_count: usize) -> usize {
        param_count.div_ceil(ADAM_Q8_BLOCK)
    }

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
    pub layers: usize,
    pub mixed_rungs: bool,
    pub deep: DeepParams,
}

#[derive(Clone)]
pub struct DeepLayer {
    pub w_in_c: WTensor,
    pub w_in_g: WTensor,
    pub w_rec_c: WTensor,
    pub w_rec_g: WTensor,
    pub b: Vec<u16>,
    pub norm_g: Vec<u16>,
    pub w_ssd_b: WTensor,
    pub w_ssd_c: WTensor,
    pub w_ssd_x: WTensor,
    pub w_ssd_a: WTensor,
    pub d_skip: Vec<u16>,
    /// Per-head gate bias (fp16 codes; p = dstate entries on ssd layers,
    /// empty on recurrent/scan): b_ssd_a[i] = logit of exp(-dt_i) at init.
    pub b_ssd_a: Vec<u16>,
    /// Causal depthwise k=4 conv taps (item 2): n×4, ALWAYS Rung::R0 — fp16
    /// codes are exact at 1.0/0.0 while i8/trit rungs derive per-slab alphas
    /// from the data and cannot represent the identity (1,0,0,0) exactly
    /// (same always-R0 rule as w_out). ssd-only; empty 0×0 placeholders off
    /// the ssd spine. Identity-init taps, zero seed-stream draws.
    pub w_conv: WTensor,
}

#[derive(Clone)]
pub struct DeepParams {
    pub nh: usize,
    pub slab: usize,
    pub layers: usize,
    pub mixed_rungs: bool,
    pub scan: bool,
    pub ssd: bool,
    pub dstate: usize,
    pub embed: WTensor,
    pub blocks: Vec<DeepLayer>,
    pub out_norm_g: Vec<u16>,
    pub w_out: WTensor,
    pub b_out: Vec<u16>,
}

pub fn deep_param_count(nh: usize, layers: usize) -> u64 {
    let n = nh as u128;
    let l = layers as u128;
    let pc = 256 * n + l * (4 * n * n + 2 * n) + n + 256 * n + 256;
    u64::try_from(pc).unwrap_or(u64::MAX)
}

pub fn deep_param_count_scan(nh: usize, layers: usize) -> u64 {
    let n = nh as u128;
    let l = layers as u128;
    let pc = 256 * n + l * (2 * n * n + 2 * n) + n + 256 * n + 256;
    u64::try_from(pc).unwrap_or(u64::MAX)
}

pub fn deep_param_count_ssd(nh: usize, layers: usize, p: usize) -> u64 {
    let n = nh as u128;
    let l = layers as u128;
    let p = p as u128;
    // LAW (ssd parameter count). Per layer: w_ssd_x n² + w_ssd_b p·n +
    // w_ssd_c p·n + w_ssd_a p·n (p rows, one per dstate head — the per-head
    // gate) + b_ssd_a p + b n + norm_g n + d_skip n + w_conv 4·n (the item-2
    // causal depthwise k=4 conv: n rows of 4 taps, always R0) =
    // n² + 3·n·p + 7·n + p.
    // Shared: embed 256·n + out_norm_g n + w_out 256·n + b_out 256.
    // P_ssd = L·(n² + 3·n·p + 7·n + p) + 513·n + 256. (+L·4n for w_conv on
    // top of the item-1 formula L·(n² + 3np + 3n + p); the item-1 step was
    // +L·(n·(p−1) + p) vs the old scalar-gate spine 4·L·n.)
    // The scalar-gate layout of the pre-2027-01-02 spine (w_ssd_a 1×n, no
    // b_ssd_a) is a DIFFERENT formula: old section-28 payloads fail the new
    // clen law by construction — that is the memo-item-1 format break.
    // This w_conv term is the memo-item-2 format break ON TOP of it: an old
    // (item-1-era) s28 payload now ALSO fails the state-payload length law
    // (state words grew from p·n to p·n + 3·n; the S/h read fires
    // SaveError::StatePayload before the parse ends) and its per-layer tensor
    // stream is one tensor short (SaveError::Truncated/Range at the w_conv
    // read). No new spine identifier: old s26/s27 files are untouched.
    // GPU law (2027-01-01 slot-4 fix): the layout's Adam lane universe EQUALS
    // this law — the per-head bias is a REAL packed R0 tensor (slot 4, 1·p
    // codes like d_skip), so its +p lanes are counted; the resume sidecar
    // (sized from P_ssd) and the pack layout now agree exactly (previously a
    // 0-word placeholder dropped L·p lanes → "moments 9456·9456 != 9464").
    let per_layer = (n.checked_mul(n))
        .and_then(|v| v.checked_add(3usize as u128 * p.checked_mul(n)?))
        .and_then(|v| v.checked_add(4usize as u128 * n))
        .and_then(|v| v.checked_add(3 * n))
        .and_then(|v| v.checked_add(p));
    let pc = per_layer
        .and_then(|pl| l.checked_mul(pl))
        .and_then(|v| v.checked_add(256 * n))
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_add(256 * n))
        .and_then(|v| v.checked_add(256));
    match pc {
        Some(v) => u64::try_from(v).unwrap_or(u64::MAX),
        None => u64::MAX,
    }
}

fn seed_tensor_fresh(t: &mut WTensor, rng: &mut SplitMix64, sigma: f32, anchor: bool) {
    let mut row = vec![0.0f32; t.cols];
    for r in 0..t.rows {
        for j in 0..t.cols {
            row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
        }
        if anchor {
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
            w_ssd_b: WTensor::new(0, 0, slab, rung),
            w_ssd_c: WTensor::new(0, 0, slab, rung),
            w_ssd_x: WTensor::new(0, 0, slab, rung),
            w_ssd_a: WTensor::new(0, 0, slab, rung),
            d_skip: Vec::new(),
            b_ssd_a: Vec::new(),
            w_conv: WTensor::new(0, 0, slab, rung),
        }
    }

    fn new_ssd(nh: usize, slab: usize, p: usize, rung: Rung, rng: &mut SplitMix64) -> Self {
        let (sigma, anchor) = seed_for_rung(rung);
        let mut w_ssd_b = WTensor::new(p, nh, slab, rung);
        let mut w_ssd_c = WTensor::new(p, nh, slab, rung);
        let mut w_ssd_x = WTensor::new(nh, nh, slab, rung);
        // LAW (per-head gate). w_ssd_a is p×n: one row per dstate head. Rows
        // are seeded EXACT ZERO (every dequant 0.0) instead of sigma noise, so
        // at init logit_i = b_ssd_a[i] exactly and a_i = exp(-dt_i) up to the
        // fp16 quantization of the bias. NOTE on the draw stream: the old
        // 1×n w_ssd_a consumed n seed-stream draws here; seeding zeros
        // consumes none, so the draw order for the tensors seeded AFTER this
        // layer (l+1..L-1 ssd layers, then b_out) SHIFTS vs the scalar-gate
        // spine. That is the documented deterministic-init trade-off: old
        // section-28 savefiles are rejected by the new clen law anyway (see
        // deep_param_count_ssd); fresh runs are reproducible (same seed → same
        // model), only cross-version files are affected.
        let w_ssd_a = WTensor::new(p, nh, slab, rung);
        seed_tensor_fresh(&mut w_ssd_b, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_ssd_c, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_ssd_x, rng, sigma, anchor);
        // w_ssd_a stays zero: no seed_tensor_fresh draw for it.
        let mut ladder = ssd_dt_ladder(p);
        let b_ssd_a: Vec<u16> = ladder
            .iter()
            .map(|&dt| crate::matter::f16_code(ssd_gate_bias(dt)))
            .collect();
        ladder.clear();
        // LAW (conv tap init, item 2). w_conv is n×4 and ALWAYS Rung::R0
        // (fp16 codes are exact at 1.0/0.0; i8/trit rungs would break the
        // identity — same always-R0 rule as w_out). The identity
        // initialization quantizes row j = [1, 0, 0, 0] DIRECTLY
        // (t.quantize_row), consuming NO seed-stream draws — unlike the
        // w_ssd_a zero-rows shift above (which was forced by the row count),
        // the draw order of every tensor seeded after it is UNCHANGED vs the
        // pre-conv spine. At init the whole model is therefore bit-equal to
        // the pre-conv model: x̃ ≡ x (single live tap = 1.0 exactly, ring
        // zeros) under the same arithmetic op order as ssd_block_step.
        let mut w_conv = WTensor::new(nh, 4, slab, Rung::R0);
        for j in 0..nh {
            w_conv.quantize_row(j, &[1.0, 0.0, 0.0, 0.0]);
        }
        Self {
            w_in_c: WTensor::new(0, 0, slab, rung),
            w_in_g: WTensor::new(0, 0, slab, rung),
            w_rec_c: WTensor::new(0, 0, slab, rung),
            w_rec_g: WTensor::new(0, 0, slab, rung),
            b: vec![0u16; nh],
            norm_g: vec![crate::matter::f16_code(1.0); nh],
            w_ssd_b,
            w_ssd_c,
            w_ssd_x,
            w_ssd_a,
            d_skip: vec![crate::matter::f16_code(1.0); nh],
            b_ssd_a,
            w_conv,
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

    pub fn new_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        rng: &mut SplitMix64,
    ) -> Self {
        Self::new_ssd_ex(nh, slab, layers, rung, mixed_rungs, scan, false, SSD_DSTATE_DEFAULT, rng)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_ssd_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        ssd: bool,
        dstate: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        debug_assert!(!(scan && ssd), "the scan and ssd spines are exclusive");
        debug_assert!(
            !ssd || (crate::model::SSD_DSTATE_MIN..=crate::model::SSD_DSTATE_MAX)
                .contains(&dstate),
            "ssd dstate is outside the lawful 1..=256 range (S-9); a p=0 ssd model would save a file no loader may accept"
        );
        let embed_rung = if mixed_rungs { Rung::R0 } else { rung };
        let mid_rung = if mixed_rungs { Rung::R1 } else { rung };
        let (embed_sigma, embed_anchor) = seed_for_rung(embed_rung);
        let mut embed = WTensor::new(nh, VOCAB, slab, embed_rung);
        seed_tensor_fresh(&mut embed, rng, embed_sigma, embed_anchor);
        let mut blocks = Vec::with_capacity(layers);
        for _ in 0..layers {
            if ssd {
                blocks.push(DeepLayer::new_ssd(nh, slab, dstate, mid_rung, rng));
            } else {
                blocks.push(DeepLayer::new(nh, slab, mid_rung, scan, rng));
            }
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
            ssd,
            dstate: if ssd { dstate } else { 0 },
            embed,
            blocks,
            out_norm_g: vec![crate::matter::f16_code(1.0); nh],
            w_out: WTensor::new(VOCAB, nh, slab, Rung::R0),
            b_out,
        }
    }

    pub fn param_count(&self) -> u64 {
        if self.ssd {
            deep_param_count_ssd(self.nh, self.layers, self.dstate)
        } else if self.scan {
            deep_param_count_scan(self.nh, self.layers)
        } else {
            deep_param_count(self.nh, self.layers)
        }
    }
}

impl Params {
    pub fn new_deep_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        rng: &mut SplitMix64,
    ) -> Self {
        Self::new_deep_ssd_ex(
            nh,
            slab,
            layers,
            rung,
            mixed_rungs,
            scan,
            false,
            SSD_DSTATE_DEFAULT,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_deep_ssd_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        ssd: bool,
        dstate: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        Self {
            nh,
            slab,
            layers,
            mixed_rungs,
            deep: DeepParams::new_ssd_ex(
                nh,
                slab,
                layers,
                rung,
                mixed_rungs,
                scan,
                ssd,
                dstate,
                rng,
            ),
        }
    }

    pub fn param_count(&self) -> u64 {
        self.deep.param_count()
    }
}

#[derive(Clone)]
pub struct Exec {
    pub state: StateMatter,
    pub h_layers: Vec<Vec<f32>>,
    pub h_q_layers: Vec<Vec<u8>>,
    pub n_tokens: u64,
    pub sr_seed: u64,
    pub eval_shift: u32,
    pub e_state_ema: f32,
    pub wb_writes: u64,
    pub wb_changes: u64,
}

impl Exec {
    pub fn new(_nh: usize, eval_shift: u32) -> Self {
        Self {
            state: StateMatter::Fp32,
            h_layers: Vec::new(),
            h_q_layers: Vec::new(),
            n_tokens: 0,
            sr_seed: 0x5EED6,
            eval_shift,
            e_state_ema: 0.0,
            wb_writes: 0,
            wb_changes: 0,
        }
    }
}
