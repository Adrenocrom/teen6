use crate::matter::VOCAB;
use crate::model::Params;

pub const TEVO: u64 = 128;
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
}

pub fn struct_tick_log_line(tick_no: u64, births: u64, prunes: u64, noop_pool: u64, cum_noops: u64) -> String {
    format!("tick={tick_no} births={births} prunes={prunes} noop_pool={noop_pool} cum_noops={cum_noops}")
}

pub fn w_out_l1(params: &Params) -> f32 {
    params.w_out.dequant_all().iter().map(|x| x.abs()).sum()
}
