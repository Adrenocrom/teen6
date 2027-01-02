pub const GAMMA_CAND: f32 = 2.0 / 3.0;
pub const ADAM_B1: f32 = 0.9;
pub const ADAM_B2: f32 = 0.999;
pub const CE_DECAY: f32 = 0.995;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MatterRung {
    R0,
    R1,
    R2,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateRung {
    Fp32,
    Fp16,
    Int8,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AdamFormat {
    Fp32,
    Int8,
}

#[derive(Clone)]
pub struct TrainCfg {
    pub source: String,
    pub max_tokens: u64,
    pub heldout_frac: f64,
    pub hidden: usize,
    pub slab: u32,
    pub eta_core: f64,
    pub eta_out_factor: f64,
    pub seed: u64,
    pub matter_rung: MatterRung,
    pub state_rung: StateRung,
    pub save: Option<String>,
    pub save_every: Option<u64>,
    pub keep_snapshots: usize,
    pub resume: Option<String>,
    pub budget: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct DeepOptions {
    pub layers: usize,
    pub chunk: usize,
    pub mixed_rungs: bool,
    pub adam_state: AdamFormat,
    pub scan: bool,
    pub ssd: bool,
    pub dstate: usize,
    pub dstate_set: bool,
    /// item-3 (SWA): interleave period (0 = off; presence of --swa-every is
    /// the master switch; 1..=16).
    pub swa_every: usize,
    /// item-3 (SWA): unified causal window (default 256; lawful only with
    /// swa_every != 0; 16..=1024).
    pub swa_window: usize,
    /// item-4 (patch): pooled patch-token period P (0 = off; value-required
    /// flag --patch-every, presence turns patch on; 1..=64; ssd-only).
    pub patch_every: usize,
    /// item-4 (patch): whether --patch-every was explicitly given (the
    /// dstate_set pattern; the 0-value refusal needs value-required, not the
    /// default).
    pub patch_every_set: bool,
}

impl Default for DeepOptions {
    fn default() -> Self {
        Self {
            layers: 1,
            chunk: 1,
            mixed_rungs: false,
            adam_state: AdamFormat::Fp32,
            scan: false,
            ssd: false,
            dstate: 16,
            dstate_set: false,
            swa_every: 0,
            swa_window: 256,
            patch_every: 0,
            patch_every_set: false,
        }
    }
}

#[derive(Clone)]
pub struct TrainReport {
    pub tokens: u64,
    pub ce_window: f64,
    pub wall_secs: f64,
    pub tok_per_sec: f64,
    pub h1: Option<f64>,
    pub h2: Option<f64>,
    pub pct: f64,
    pub eta_secs: f64,
}
