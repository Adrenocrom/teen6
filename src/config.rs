use crate::matter::VOCAB;

pub const GAMMA_CAND: f32 = 2.0 / 3.0;
pub const ADAM_B1: f32 = 0.9;
pub const ADAM_B2: f32 = 0.999;
pub const CE_DECAY: f32 = 0.995;
pub const CORE_LEN: fn(usize) -> usize = |n| 2 * n * VOCAB + 2 * n * n + n;
pub const OUT_LEN: fn(usize) -> usize = |n| n * VOCAB + VOCAB;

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
    /// F-15 KEEP-LAST-K: how many `{base}.snap{tokens}` snapshot artifacts the driver
    /// keeps after each successful snapshot write — when the existing snap files
    /// EXCEED this count, the OLDEST (by numeric suffix; unparseable ties count as
    /// oldest) are deleted. `1` keeps only the newest snapshot; the final `--save`
    /// artifact is NEVER pruned (it has no `.snap` suffix). Default 2 (the previous
    /// behavior kept every snapshot forever — a real multi-day run would otherwise
    /// litter the disk with hundreds of GB of stale checkpoints).
    pub keep_snapshots: usize,
    /// W6 RESUME: path of the savefile to resume; the sidecar is PATH + ".opt"
    /// (loaded automatically). On resume the ON-FILE (nh, slab, rung, state, exec,
    /// adam) REPLACE the CLI construction flags — mismatches are integrity failures
    /// (TrainFail::Load → exit 3) — and `--max-tokens` means ADDITIONAL tokens.
    pub resume: Option<String>,
    /// W6 BUDGET (F-A2): total token budget B for the F-A1 LR schedule; 0 = schedule
    /// OFF on a fresh run (bit-identical constant-eta behavior). On resume with
    /// --budget absent — or explicitly 0, which is indistinguishable from absent —
    /// the stored sidecar budget is used (m.10: the Option-typed fix is cataloged
    /// in ideas.md).
    pub budget: u64,
    pub prompt_b: Option<String>,
    pub prompt_text: Option<String>,
    pub gen_temp: Option<f64>,
    pub gen_seed: Option<u64>,
}

#[derive(Clone)]
pub struct TrainReport {
    pub tokens: u64,
    pub ce_window: f64,
    pub wall_secs: f64,
    pub tok_per_sec: f64,
    pub h1: Option<f64>,
    pub h2: Option<f64>,
    // PROGRESS-LINE law (A, additive): the run's final progress fraction (100.0 when the
    // driver completed its budget) and terminal ETA in seconds (0.0 at completion — the
    // same units progress_line renders; NaN would mean "never finishes", impossible at
    // the end gate).
    pub pct: f64,
    pub eta_secs: f64,
}
