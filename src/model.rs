use crate::config::AdamFormat;
use crate::matter::{Rung, WTensor, VOCAB};
use crate::state_matter::StateMatter;
use crate::u::SplitMix64;

pub const ADAM_Q8_BLOCK: usize = 64;

/// Lawful `--dstate` range for the ssd spine (p = d_state).
pub const SSD_DSTATE_MIN: usize = 1;
pub const SSD_DSTATE_MAX: usize = 256;
/// Default `--dstate` when the flag is absent.
pub const SSD_DSTATE_DEFAULT: usize = 16;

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

/// One pre-RMSNorm residual block. Exactly one spine owns the block matrices:
///
/// - recurrent (section 26): `w_in_c`/`w_in_g`/`w_rec_c`/`w_rec_g` are n×n,
///   the ssd tensors are 0×0 dummies and `d_skip` is empty.
/// - scan (section 27): `w_in_c`/`w_in_g` are n×n, the recurrent matrices and
///   the ssd tensors are 0×0 dummies, `d_skip` is empty.
/// - ssd (section 28): `w_ssd_b` (p×n), `w_ssd_c` (p×n), `w_ssd_x` (n×n) and
///   `w_ssd_a` (1×n) are live, `d_skip` has n fp16 codes, and the four
///   minGRU matrices are 0×0 dummies.
///
/// `b` (value bias) and `norm_g` are shared by all three spines.
#[derive(Clone)]
pub struct DeepLayer {
    pub w_in_c: WTensor,
    pub w_in_g: WTensor,
    pub w_rec_c: WTensor,
    pub w_rec_g: WTensor,
    pub b: Vec<u16>,
    pub norm_g: Vec<u16>,
    // ssd spine (section 28)
    pub w_ssd_b: WTensor,
    pub w_ssd_c: WTensor,
    pub w_ssd_x: WTensor,
    pub w_ssd_a: WTensor,
    /// SSD skip vector D in R^n, fp16 codes (init 1.0). Empty off the ssd
    /// spine.
    pub d_skip: Vec<u16>,
}

#[derive(Clone)]
pub struct DeepParams {
    pub nh: usize,
    pub slab: usize,
    pub layers: usize,
    pub mixed_rungs: bool,
    pub scan: bool,
    /// ssd spine flag (savefile section 28); mutually exclusive with `scan`.
    pub ssd: bool,
    /// d_state p recorded in section 28 (0 off the ssd spine).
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

/// P_ssd(n,L,p) = L·n² + 2·L·n·p + 4·L·n + 513·n + 256
///
/// Derivation (pinned by tests/laws.rs against the actual tensor
/// composition):
/// - embed: 256·n
/// - per layer: W_x n² + W_b p·n + W_c p·n + w_a n + b n + d_skip n +
///   norm_g n = n² + 2·p·n + 4·n
/// - out_norm: n
/// - head: 256·n + 256
///
/// so P_ssd = 256n + L·(n² + 2pn + 4n) + n + 256n + 256
///          = L·n² + 2·L·n·p + 4·L·n + 513·n + 256.
///
/// Total over absurd shapes: every product is checked, so the formula
/// saturates at u64::MAX instead of panicking.
pub fn deep_param_count_ssd(nh: usize, layers: usize, p: usize) -> u64 {
    let n = nh as u128;
    let l = layers as u128;
    let p = p as u128;
    let per_layer = (n.checked_mul(n))
        .and_then(|v| v.checked_add(2usize as u128 * p.checked_mul(n)?))
        .and_then(|v| v.checked_add(4 * n));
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
        }
    }

    /// ssd spine block: the four minGRU matrices are 0×0 dummies, the ssd
    /// tensors are live (W_b/W_c p×n, W_x n×n, w_a 1×n), `b` is the value
    /// bias (0 codes), `norm_g` the pre-norm scale (1.0 codes) and `d_skip`
    /// the skip vector (1.0 codes).
    fn new_ssd(nh: usize, slab: usize, p: usize, rung: Rung, rng: &mut SplitMix64) -> Self {
        let (sigma, anchor) = seed_for_rung(rung);
        let mut w_ssd_b = WTensor::new(p, nh, slab, rung);
        let mut w_ssd_c = WTensor::new(p, nh, slab, rung);
        let mut w_ssd_x = WTensor::new(nh, nh, slab, rung);
        let mut w_ssd_a = WTensor::new(1, nh, slab, rung);
        seed_tensor_fresh(&mut w_ssd_b, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_ssd_c, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_ssd_x, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_ssd_a, rng, sigma, anchor);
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

    /// Full constructor: exactly one of `scan`/`ssd` selects the spine
    /// (`ssd` wins the debug_assert when both are set — the CLI rejects the
    /// combination with exit 1 before reaching here).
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
