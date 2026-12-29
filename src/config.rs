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
    /// SSD/Mamba-2 spine (savefile section 28). Mutually exclusive with
    /// `scan` and with the default recurrent spine; exactly one of the three
    /// spines owns the block matrices.
    pub ssd: bool,
    /// d_state `p` for the ssd spine (default 16, lawful range 1..=256).
    /// Ignored off the ssd spine.
    pub dstate: usize,
    /// `--dstate` was passed explicitly (the CLI refuses the flag off the
    /// ssd spine; library callers constructing the struct directly are
    /// trusted, so this defaults false).
    pub dstate_set: bool,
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
