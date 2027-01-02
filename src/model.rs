use crate::config::AdamFormat;
use crate::matter::{Rung, WTensor, VOCAB};
use crate::state_matter::StateMatter;
use crate::u::SplitMix64;

pub const ADAM_Q8_BLOCK: usize = 64;

pub const SSD_DSTATE_MIN: usize = 1;
pub const SSD_DSTATE_MAX: usize = 256;
pub const SSD_DSTATE_DEFAULT: usize = 16;

pub const SWA_EVERY_MIN: usize = 1;
pub const SWA_EVERY_MAX: usize = 16;
pub const SWA_WINDOW_MIN: usize = 16;
pub const SWA_WINDOW_MAX: usize = 1024;
pub const SWA_WINDOW_DEFAULT: usize = 256;

// LAW (patch predicate + q, memo item 4): a PATCHED layer sits at every
// position l with (patch_every != 0) && (1 <= l) && (l <= layers − 2) — the
// byte stem (l = 0) and the byte decoder (l = L−1) stay byte-rate. patch q is
// n/4 FLOOR (odd n is refused by the pregate so the floor never bites a
// lawful build; the floor keeps the math total anyway).
pub const PATCH_EVERY_MIN: usize = 1;
pub const PATCH_EVERY_MAX: usize = 64;

/// The POSITIONAL core of the patched-layer law: patched ⟺ patch is on
/// (patch_every ≠ 0) && 1 ≤ l ≤ L−2 (the byte stem l = 0 and the byte
/// decoder l = L−1 stay byte-rate). The layered constructor walks positions
/// and the built-model predicate wraps it (adding the ssd-spine guard).
pub fn is_patched_pos(patch_every: usize, l: usize, layers: usize) -> bool {
    patch_every != 0 && l >= 1 && l + 2 <= layers
}

pub fn deep_is_patched_layer(d: &DeepParams, l: usize) -> bool {
    d.ssd && is_patched_pos(d.patch_every, l, d.layers)
}

/// The patch-token width: q = n/4 (floor). Pregate refuses odd n with patch
/// on, so a lawful build hits the exact quarter.
pub fn deep_patch_q(n: usize) -> usize {
    n / 4
}

// LAW (SWA interleave predicate, memo item 3): an SWA layer sits at every
// position l with (swa_every != 0) && (l % N == N − 1); N = 1 → every layer.
pub fn deep_is_swa_layer(d: &DeepParams, l: usize) -> bool {
    d.swa_every != 0 && l % d.swa_every == d.swa_every - 1
}

/// Pinned geometry function (swa-2): (d, h_kv, h_q). No CLI knobs beyond
/// `--swa-every`/`--swa-window`; the odd-n case is refused by the pregate
/// (exit 1) so d is always even here.
pub fn swa_geom(n: usize) -> (usize, usize, usize) {
    if n % 64 == 0 {
        (64, crate::model::swa_hkv_for(n / 64), n / 64)
    } else if n > 64 {
        // n even, n > 64 (n = 66, 68, …): single full-width head.
        (n, 1, 1)
    } else {
        // n < 64 (n = 8, 16, 32, 48, …): single full-width head.
        // n == 64 is covered by the first arm (64 % 64 == 0 → d = 64,
        // h_q = 1 — same tuple the branch order produces).
        (n, 1, 1)
    }
}

/// GQA key/value head count: 2 when the query-head count reaches 4, else 1
/// (integer group ratio m = h_q/h_kv is guaranteed by the arms above).
fn swa_hkv_for(h_q: usize) -> usize {
    if h_q >= 4 { 2 } else { 1 }
}

/// Geometrically derived (W, h_kv, d, h_q) of an SWA build (W = 0 when swa is
/// off — every SWA region size and the θ ladder collapse with it).
pub fn swa_geom_full(d: &DeepParams) -> (usize, usize, usize, usize) {
    let n = d.nh;
    let (dd, h_kv, h_q) = swa_geom(n);
    (d.swa_window, h_kv, dd, h_q)
}

/// The RoPE θ ladder (swa-3): θ_i = f32((10000f64).powf(−2i/d)) for
/// i ∈ 0..d/2 — computed on the HOST (f64 powf, one f32 cast) and uploaded
/// bit-exact; NO kernel ever calls pow.
pub fn swa_theta_ladder(n: usize) -> Vec<f32> {
    let d = swa_geom(n).0;
    (0..d / 2)
        .map(|i| (10000f64).powf(-(2.0 * i as f64) / (d as f64)) as f32)
        .collect()
}

/// Per-layer state words (swa-9): ssd layers p·n + 3·n, SWA layers
/// 2·W·h_kv·d (K̂ ring + V ring, no cursor), non-ssd spines n.
pub fn deep_layer_state_words(d: &DeepParams, l: usize, swa_every: usize) -> usize {
    if !d.ssd {
        return d.nh;
    }
    if is_swa(swa_every, l) {
        let (w, h_kv, dd, _h_q) = swa_geom_full(d);
        2 * w * h_kv * dd
    } else {
        d.dstate * d.nh + 3 * d.nh
    }
}

/// Per-layer state word BASE (Σ_{l' < l} row(l')) — the mixed-stack offset
/// law every GPU/host state toucher uses.
pub fn deep_layer_state_base(d: &DeepParams, l: usize, swa_every: usize) -> usize {
    let mut base = 0usize;
    for l2 in 0..l.min(d.layers) {
        base += deep_layer_state_words(d, l2, swa_every);
    }
    base
}

/// The exact total (Σ_l row(l)) — the rng cap, the k_zero bound, the buffer
/// sizing law.
pub fn deep_total_state_words(d: &DeepParams, swa_every: usize) -> usize {
    (0..d.layers)
        .map(|l| deep_layer_state_words(d, l, swa_every))
        .sum()
}

fn is_swa(swa_every: usize, l: usize) -> bool {
    swa_every != 0 && l % swa_every == swa_every - 1
}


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
    /// item-3 (SWA): the block-diagonal query projection (n×d, one d-wide
    /// row block per query head), ALWAYS Rung::R0 and SEEDED (rung sigma/
    /// anchor — the zero-init variant was the readout-lock anti-pattern:
    /// every swa gradient vanished identically). 0×0 placeholders off-swa
    /// and on non-SWA layers of a mixed stack.
    pub w_swa_q: WTensor,
    /// item-3 (SWA): the key projection (h_kv·d × n), rotated at staging
    /// (phased K̂); ALWAYS R0, seeded, 0×0 placeholder off-swa.
    pub w_swa_k: WTensor,
    /// item-3 (SWA): the value projection (h_kv·d × n, unrotated); ALWAYS
    /// R0, seeded, 0×0 placeholder off-swa.
    pub w_swa_v: WTensor,
    /// item-3 (SWA): the output projection (n×n, full — heads mix into the
    /// residual); ALWAYS R0, seeded, 0×0 placeholder off-swa.
    pub w_swa_o: WTensor,
    /// item-4 (patch): the W_patch core (n×q, q = n/4); ALWAYS R0 and SEEDED
    /// (the zero-init variant is the readout-lock anti-pattern documented at
    /// the swa wave). Rides the ssd slot map's slot 9 (the swa/patch slots
    /// 9..12 are exclusive by the --patch-every/--swa-every mutual exclusion).
    /// 0×0 placeholders off-patch and on non-patched layers of a patch build.
    pub w_patch: WTensor,
    /// item-4 (patch): the seam-out gather matrix D (n×2n real); ALWAYS R0,
    /// SEEDED, slot 10. 0×0 placeholder off-patch.
    pub patch_d: WTensor,
    /// item-4 (patch): the seam-out mixer W_d (n×n); ALWAYS R0, SEEDED,
    /// slot 11. 0×0 placeholder off-patch.
    pub patch_w_d: WTensor,
    /// item-4 (patch): the seam-out bias d_0 (1×n fp16 codes, ZERO-init, NO
    /// seed-stream draws); slot 12. Empty (0×0) placeholder off-patch.
    pub patch_d0: Vec<u16>,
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
    /// item-3 (SWA): interleave period (0 = off; 1..=16 when on, section 28
    /// records it; presence turns SWA on — the master switch).
    pub swa_every: usize,
    /// item-3 (SWA): window W (16..=1024 when on; lawful only with every!=0).
    pub swa_window: usize,
    /// item-4 (patch): pooled patch-token period P (0 = off; 1..=64 when on;
    /// section 28 records it; presence of --patch-every turns it on; ssd-only).
    pub patch_every: usize,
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
    // LAW (delegate): the swa-off signature stays working ≡ S = 0.
    deep_param_count_ssd_sw(nh, layers, p, 0, 0)
}

/// The item-3 (SWA hybrid) two-term parameter law (the wave C format break):
///   P = (L − S)·(n² + 3·n·p + 7·n + p) + S·(n² + n·d + 2·n·h_kv·d + 2n)
///       + 513·n + 256,
/// S = L/N (floor; 0 when swa off — collapses to the item-2 law exactly).
/// SWA per layer: w_swa_q n·d (block-diagonal) + w_swa_k h_kv·d·n +
/// w_swa_v h_kv·d·n + w_swa_o n² + the carried b n (honest lanes; the SWA
/// rmsnorm's norm_g n is already in the shared 513·n term via the n that
/// every layer carries) + 2n. All four SWA tensors are ALWAYS R0 and SEEDED
/// (rung sigma/anchor draws from the shared SplitMix64 stream — the former
/// zero-init made every swa gradient identically zero, the readout-lock
/// anti-pattern; the seeded block also shifts the draw stream for swa-having
/// builds, so the draw identities below are per-build, not cross-build). FORMAT BREAK: the section-28 header grew two u64 words
/// (swa_every, swa_window); old 5-word header payloads misparse and fail
/// cleanly with SaveError (exit 3) — retrain required, no new section id.
///
/// item-4 (patch): the swa-arg signature keeps working as the FULL law with
/// patch_every = 0 (the delegate law, identical to the old ssd_sw law verbatim
/// when patch off). P_patch = P_ssd + (L−2)·((13·n²)/4 + n) when patch on:
/// per patched layer W_patch n·(n/4) + D n·2n + W_d n·n + d_0 n lanes
/// = n²/4 + 2n² + n² + n (n even ⇒ n² = 4·(n²/4), so the total is
/// (13·n²)/4 + n exactly). patch and swa are MUTUALLY EXCLUSIVE (L0/L9) — a
/// both-nonzero argument is unreachable through the CLI (the pregate refuses
/// before this math); the formula here stays TOTAL by returning the swa law.
pub fn deep_param_count_ssd_sw(nh: usize, layers: usize, p: usize, swa_every: usize, swa_window: usize) -> u64 {
    deep_patch_param_count_ssd(nh, layers, p, swa_every, swa_window, 0)
}

/// The item-4 (patch) FULL ssd parameter law (the single source of truth the
/// savefile, the pregate and the pack layout all derive from). patch_every 0
/// collapses to the swa law VERBATIM (the opt-in no-draw/no-lane law); patch
/// on adds the L5 term over the swa-off law (patch and swa never co-fire).
/// u128 checked math throughout (saturates to u64::MAX).
pub fn deep_patch_param_count_ssd(
    nh: usize,
    layers: usize,
    p: usize,
    swa_every: usize,
    swa_window: usize,
    patch_every: usize,
) -> u64 {
    let n = nh as u128;
    let l = layers as u128;
    let p = p as u128;
    if patch_every != 0 {
        // item-4: the patch-on term. PATCHED layers are the interior slots
        // 1..=L−2 (the byte stem l=0 and byte decoder l=L−1 are UNCHANGED ssd
        // layers); the pregate/constructor refuse L < 3 with patch on, so
        // the saturation guard covers hostile arithmetic only: the add is
        // (L−2)·((13n²)/4 + n) with n even (q = n/4 exact).
        let n2 = n.checked_mul(n);
        let per_patched = n2
            .and_then(|n2| n2.checked_mul(13))
            .and_then(|c| c.checked_div(4))
            .and_then(|c| c.checked_add(n));
        let pc = per_patched
            .and_then(|pp| (l.checked_sub(2)?).checked_mul(pp))
            .and_then(|add| add.checked_add(base_patch_law(n as u128, layers as u128, p)));
        return match pc {
            Some(v) => u64::try_from(v).unwrap_or(u64::MAX),
            None => u64::MAX,
        };
    }
    if swa_every == 0 || swa_window == 0 {
        // off: today's law verbatim.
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
        return match pc {
            Some(v) => u64::try_from(v).unwrap_or(u64::MAX),
            None => u64::MAX,
        };
    }
    let s = l / (swa_every as u128);
    let (dd, h_kv, _h_q) = swa_geom(nh);
    let d = dd as u128;
    let nssd = l - s;
    let per_ssd = (n.checked_mul(n))
        .and_then(|v| v.checked_add(3usize as u128 * p.checked_mul(n)?))
        .and_then(|v| v.checked_add(4usize as u128 * n))
        .and_then(|v| v.checked_add(3 * n))
        .and_then(|v| v.checked_add(p));
    // SWA per layer: n² (W_o) + n·d (W_q block-diag) + 2·n·h_kv·d (W_k + W_v)
    // + 2n (carried b n + norm_g n).
    let per_swa = (n.checked_mul(n))
        .and_then(|v| v.checked_add(n * d))
        .and_then(|v| v.checked_add((h_kv as u128) * d * n * 2))
        .and_then(|v| v.checked_add(2 * n));
    let pc = per_ssd
        .and_then(|ss| nssd.checked_mul(ss))
        .and_then(|v| s.checked_mul(per_swa?).map(|sw| v + sw))
        .and_then(|v| v.checked_add(256 * n))
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_add(256 * n))
        .and_then(|v| v.checked_add(256));
    match pc {
        Some(v) => u64::try_from(v).unwrap_or(u64::MAX),
        None => u64::MAX,
    }
}

/// The base (swa-off, patch-off) ssd law as a u128 — the additive tail the
/// patch term rides (shared arithmetic, never re-derived twice: the off-branch
/// above and the swa branch below both go through the original chain verbatim;
/// this helper exists only for the patch add).
fn base_patch_law(n: u128, l: u128, p: u128) -> u128 {
    let per_layer = n * n
        + 3 * p * n
        + 4 * n
        + 3 * n
        + p;
    l * per_layer + 256 * n + n + 256 * n + 256
}

/// The single source of truth for the SWA K/V head count derivation used by
/// the param law and the engine geometry (swa-2: h_kv = 2 if h_q ≥ 4 else 1).
pub fn swa_hkv_of(n: usize) -> usize {
    let h_q = swa_geom(n).2;
    if h_q >= 4 { 2 } else { 1 }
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
            // item-3 (SWA): off-swa placeholder 0×0 tensors (zero lanes).
            w_swa_q: WTensor::new(0, 0, slab, rung),
            w_swa_k: WTensor::new(0, 0, slab, rung),
            w_swa_v: WTensor::new(0, 0, slab, rung),
            w_swa_o: WTensor::new(0, 0, slab, rung),
            // item-4 (patch): off-patch placeholder 0×0 tensors (zero lanes,
            // zero draws — the opt-in law).
            w_patch: WTensor::new(0, 0, slab, rung),
            patch_d: WTensor::new(0, 0, slab, rung),
            patch_w_d: WTensor::new(0, 0, slab, rung),
            patch_d0: Vec::new(),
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
        // item-3 (SWA placeholder rows, wave C): the ssd layers of a mixed
        // stack carry 0×0 ssd-tensor placeholders INTO THE SWA SLOTS (and
        // real b/norm_g); the SWA layers themselves build the SEEDED 4-tensor
        // block (seed_tensor_fresh — see new_swa) with 0×0 placeholders
        // in the ssd slots. new_swa_ex dispatches by the predicate.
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
            // 0×0 SWA placeholders on ssd layers (slots 9..12 of the pack
            // layout get the 0×0 tensors there).
            w_swa_q: WTensor::new(0, 0, slab, rung),
            w_swa_k: WTensor::new(0, 0, slab, rung),
            w_swa_v: WTensor::new(0, 0, slab, rung),
            w_swa_o: WTensor::new(0, 0, slab, rung),
            // item-4 (patch): 0×0 patch placeholders on the byte stem /
            // byte decoder / swa-off ssd layers (zero lanes, zero draws).
            w_patch: WTensor::new(0, 0, slab, rung),
            patch_d: WTensor::new(0, 0, slab, rung),
            patch_w_d: WTensor::new(0, 0, slab, rung),
            patch_d0: Vec::new(),
        }
    }

    /// item-3 (wave C, FIXED): the SWA layer constructor. The w_swa_* readout
    /// tensors are SEEDED (seed_tensor_fresh, rung-appropriate sigma/anchor —
    /// see seed_for_rung) instead of the zero-init readout-lock anti-pattern:
    /// at zero weights A = K̂ = Q̂ = dA = 0 ⇒ EVERY swa gradient (dWo = Σ
    /// dY·Aᵀ, dWv = Σ dV·x, dWq ∝ K̂, dWk ∝ Q̂) is identically zero and the
    /// swa layers never learn. The tensors stay Rung::R0 (the always-R0 pack/
    /// savefile law is about the CODEC, not the values) and keep drawing from
    /// the shared SplitMix64 stream. Draw-order change (documented
    /// init-trade-off, the w_ssd_a zero-rows precedent): the four per-swa-block
    /// seed draws now happen BEFORE b_out draws. The draw counts are pinned
    /// by tests/laws.rs's `patch_seeded_init_draw_law_and_patch_off_stream_
    /// bit_identity` (the SWA twin arms): one seeded swa block = 1024 draws
    /// at swa_geom(16), and the whole-build identity off − swa = 640·GOLDEN.
    fn new_swa(nh: usize, slab: usize, rung: Rung, rng: &mut SplitMix64) -> Self {
        let (dd, h_kv, _h_q) = swa_geom(nh);
        let (sigma, anchor) = seed_for_rung(rung);
        let mut w_swa_q = WTensor::new(nh, dd, slab, Rung::R0);
        let mut w_swa_k = WTensor::new(h_kv * dd, nh, slab, Rung::R0);
        let mut w_swa_v = WTensor::new(h_kv * dd, nh, slab, Rung::R0);
        let mut w_swa_o = WTensor::new(nh, nh, slab, Rung::R0);
        seed_tensor_fresh(&mut w_swa_q, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_swa_k, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_swa_v, rng, sigma, anchor);
        seed_tensor_fresh(&mut w_swa_o, rng, sigma, anchor);
        Self {
            w_in_c: WTensor::new(0, 0, slab, rung),
            w_in_g: WTensor::new(0, 0, slab, rung),
            w_rec_c: WTensor::new(0, 0, slab, rung),
            w_rec_g: WTensor::new(0, 0, slab, rung),
            b: vec![0u16; nh],
            norm_g: vec![crate::matter::f16_code(1.0); nh],
            w_ssd_b: WTensor::new(0, 0, slab, rung),
            w_ssd_c: WTensor::new(0, 0, slab, rung),
            w_ssd_x: WTensor::new(0, 0, slab, rung),
            w_ssd_a: WTensor::new(0, 0, slab, rung),
            d_skip: Vec::new(),
            b_ssd_a: Vec::new(),
            // w_conv is 0×0 on swa layers (the conv is dropped there).
            w_conv: WTensor::new(0, 0, slab, rung),
            w_swa_q,
            w_swa_k,
            w_swa_v,
            w_swa_o,
            // item-4 (patch): swa and patch are exclusive builds (L0) — swa
            // layers carry 0×0 patch placeholders (zero lanes, zero draws).
            w_patch: WTensor::new(0, 0, slab, rung),
            patch_d: WTensor::new(0, 0, slab, rung),
            patch_w_d: WTensor::new(0, 0, slab, rung),
            patch_d0: Vec::new(),
        }
    }

    /// item-4 (patch): the PATCHED ssd layer constructor (interior layers
    /// 1..=L−2 of a patch-on build; dispatched by the predicate — patch and
    /// swa never co-fire, so the slots 9..12 decision is per-build singular).
    /// The FULL byte-rate ssd tensor set builds VERBATIM via new_ssd, then the
    /// L5/L6 patch block replaces the 0×0 patch placeholders in the EXACT
    /// draw order W_patch → D → W_d (all SEEDED via seed_tensor_fresh with the
    /// rung's sigma/anchor — the readout-lock lesson) and d_0 ZERO fp16 codes
    /// (NO draws):
    ///   W_patch n×q (q = n/4) — the residual patch core (L3: h = x + W_patch·x),
    ///   D      n×2n — the seam-out gather (L2: x̂ = D·in + d_0),
    ///   W_d    n×n — the seam-out mixer (L2: z = W_d·x̂),
    ///   d_0    1×n — ZERO-init (no draws; the L5 slot law).
    /// The seeded triple rides slots 9..12 of the stride-13 ssd pack map (L5
    /// slot map law) and its lanes ARE the L5 param-law addition — the lane
    /// universe equals the param law. These draws come AFTER new_ssd's
    /// (w_ssd_b/c/x seeding) and BEFORE b_out's (the constructor chain seeds
    /// b_out last); a patch-OFF build never enters this fn, so a patch-off
    /// build draws EXACTLY the pre-item-4 stream (the L6 opt-in law).
    fn new_patched_ssd(nh: usize, slab: usize, p: usize, rung: Rung, rng: &mut SplitMix64) -> Self {
        let mut blk = Self::new_ssd(nh, slab, p, rung, rng);
        let (sigma, anchor) = seed_for_rung(rung);
        let q = deep_patch_q(nh);
        let mut w_patch = WTensor::new(nh, q, slab, Rung::R0);
        seed_tensor_fresh(&mut w_patch, rng, sigma, anchor);
        let mut patch_d = WTensor::new(nh, 2 * nh, slab, Rung::R0);
        seed_tensor_fresh(&mut patch_d, rng, sigma, anchor);
        let mut patch_w_d = WTensor::new(nh, nh, slab, Rung::R0);
        seed_tensor_fresh(&mut patch_w_d, rng, sigma, anchor);
        let patch_d0 = vec![0u16; nh];
        blk.w_patch = w_patch;
        blk.patch_d = patch_d;
        blk.patch_w_d = patch_w_d;
        blk.patch_d0 = patch_d0;
        blk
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
        Self::new_swa_ex(nh, slab, layers, rung, mixed_rungs, scan, ssd, dstate, 0, 0, rng)
    }

    /// item-3 (wave C): the full constructor with the SWA switches. The
    /// constructor validation mirrors the dstate debug_assert (the CLI
    /// pregate refuses unlawfully; the constructor debug-asserts).
    #[allow(clippy::too_many_arguments)]
    pub fn new_swa_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        ssd: bool,
        dstate: usize,
        swa_every: usize,
        swa_window: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        // item-4 (patch): the old swa signature delegates with patch OFF —
        // the swa-era callers keep their exact behavior.
        Self::new_patch_ex(
            nh,
            slab,
            layers,
            rung,
            mixed_rungs,
            scan,
            ssd,
            dstate,
            swa_every,
            swa_window,
            0,
            rng,
        )
    }

    /// item-4 (patch): the FULL constructor with all three switches. The
    /// constructor validation mirrors the dstate/swa debug_asserts (the CLI
    /// pregate refuses unlawfully; the constructor debug-asserts).
    #[allow(clippy::too_many_arguments)]
    pub fn new_patch_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        ssd: bool,
        dstate: usize,
        swa_every: usize,
        swa_window: usize,
        patch_every: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        debug_assert!(!(scan && ssd), "the scan and ssd spines are exclusive");
        debug_assert!(
            !ssd || (crate::model::SSD_DSTATE_MIN..=crate::model::SSD_DSTATE_MAX)
                .contains(&dstate),
            "ssd dstate is outside the lawful 1..=256 range (S-9); a p=0 ssd model would save a file no loader may accept"
        );
        // item-3 (wave C): NORMALIZE BEFORE VALIDATION (the swa-off collapse —
        // the window only rides an ON interleave, mirroring the
        // dstate-off-spine store below). The pairing + range laws validate the
        // NORMALIZED spine, so callers carrying the DEFAULT window alongside
        // swa_every 0 (the plain `--ssd` path hands (0, 256)) produce the
        // lawful (0, 0) spine without tripping the pairing assert. A genuinely
        // unlawful ssd input — (every ≠ 0, window 0), e.g. a tampered resume —
        // normalizes to itself and still fires.
        let swa_every_eff = if ssd { swa_every } else { 0 };
        let swa_window_eff = if ssd && swa_every != 0 { swa_window } else { 0 };
        debug_assert!(
            !((swa_every_eff != 0) != (swa_window_eff != 0)),
            "the SWA pairing law (swa_every != 0) XOR (swa_window != 0) is violated: both or neither must be set"
        );
        debug_assert!(
            swa_every_eff == 0
                || (crate::model::SWA_EVERY_MIN..=crate::model::SWA_EVERY_MAX)
                    .contains(&swa_every_eff),
            "swa_every outside 1..=16"
        );
        debug_assert!(
            swa_window_eff == 0
                || (crate::model::SWA_WINDOW_MIN..=crate::model::SWA_WINDOW_MAX)
                    .contains(&swa_window_eff),
            "swa_window outside 16..=1024"
        );
        // item-4 (patch): the same normalize-before-validate pattern. Off-ssd
        // collapses to 0; lawful ssd-patch requires L ≥ 3, even n ≥ 4, and
        // patch/swa mutual exclusion (both flags re-rate layers — L0/L9).
        let patch_eff = if ssd { patch_every } else { 0 };
        debug_assert!(
            patch_eff == 0
                || (crate::model::PATCH_EVERY_MIN..=crate::model::PATCH_EVERY_MAX)
                    .contains(&patch_eff),
            "patch_every outside 1..=64"
        );
        debug_assert!(
            patch_eff == 0 || layers >= 3,
            "patch needs layers ≥ 3 (byte stem 0, patched 1..=L−2, byte decoder L−1)"
        );
        debug_assert!(
            patch_eff == 0 || (nh % 2 == 0 && nh >= 4),
            "patch needs even n ≥ 4 (q = n/4 has no lawful odd n)"
        );
        debug_assert!(
            !(patch_eff != 0 && swa_every_eff != 0),
            "patch and swa are mutually exclusive (both re-rate layers; L9)"
        );
        let embed_rung = if mixed_rungs { Rung::R0 } else { rung };
        let mid_rung = if mixed_rungs { Rung::R1 } else { rung };
        let (embed_sigma, embed_anchor) = seed_for_rung(embed_rung);
        let mut embed = WTensor::new(nh, VOCAB, slab, embed_rung);
        seed_tensor_fresh(&mut embed, rng, embed_sigma, embed_anchor);
        let mut blocks = Vec::with_capacity(layers);
        for l in 0..layers {
            if ssd {
                if is_patched_pos(patch_eff, l, layers) {
                    blocks.push(DeepLayer::new_patched_ssd(nh, slab, dstate, mid_rung, rng));
                } else if is_swa(swa_every, l) {
                    blocks.push(DeepLayer::new_swa(nh, slab, mid_rung, rng));
                } else {
                    blocks.push(DeepLayer::new_ssd(nh, slab, dstate, mid_rung, rng));
                }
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
            // the store IS the normalized pair (the single source of truth:
            // the same `swa_every_eff` / `swa_window_eff` the asserts
            // validated above).
            swa_every: swa_every_eff,
            swa_window: swa_window_eff,
            // item-4 (patch): the store IS the normalized patch switch —
            // off-ssd collapses to 0 (the swa precedent).
            patch_every: patch_eff,
            embed,
            blocks,
            out_norm_g: vec![crate::matter::f16_code(1.0); nh],
            w_out: WTensor::new(VOCAB, nh, slab, Rung::R0),
            b_out,
        }
    }

    pub fn param_count(&self) -> u64 {
        if self.ssd {
            crate::model::deep_patch_param_count_ssd(
                self.nh,
                self.layers,
                self.dstate,
                self.swa_every,
                self.swa_window,
                self.patch_every,
            )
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
        Self::new_deep_swa_ex(nh, slab, layers, rung, mixed_rungs, scan, ssd, dstate, 0, 0, rng)
    }

    /// item-3 (wave C): the full Params constructor threading the SWA
    /// switches through to DeepParams::new_swa_ex.
    #[allow(clippy::too_many_arguments)]
    pub fn new_deep_swa_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        ssd: bool,
        dstate: usize,
        swa_every: usize,
        swa_window: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        // item-4 (patch): the old swa signature delegates with patch OFF.
        Self::new_deep_patch_ex(
            nh,
            slab,
            layers,
            rung,
            mixed_rungs,
            scan,
            ssd,
            dstate,
            swa_every,
            swa_window,
            0,
            rng,
        )
    }

    /// item-4 (patch): the FULL Params constructor threading all three
    /// switches through to DeepParams::new_patch_ex.
    #[allow(clippy::too_many_arguments)]
    pub fn new_deep_patch_ex(
        nh: usize,
        slab: usize,
        layers: usize,
        rung: Rung,
        mixed_rungs: bool,
        scan: bool,
        ssd: bool,
        dstate: usize,
        swa_every: usize,
        swa_window: usize,
        patch_every: usize,
        rng: &mut SplitMix64,
    ) -> Self {
        Self {
            nh,
            slab,
            layers,
            mixed_rungs,
            deep: DeepParams::new_patch_ex(
                nh,
                slab,
                layers,
                rung,
                mixed_rungs,
                scan,
                ssd,
                dstate,
                swa_every,
                swa_window,
                patch_every,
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
