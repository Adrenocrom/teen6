//! Training loop driver (§3.5 numbered loop). Streams a corpus byte-by-byte, runs the
//! structural gate every T_evo tokens (step 8) and the INTERLEAVED held-out eval protocol
//! every W_eval bytes (step 9, §6.2: pause → snapshot → forward-only slice → restore;
//! paused bytes never counted in online CE); runs the §4.4 R_gate scheduler per scheduled
//! tick (BLK-9); maintains the §6.4 P2 stuck instrumentation (changed-code ratio over the
//! writeback sweep) and the ‖W_out‖₁ P1 instrument (M-2).

use crate::engine::{structural_tick, structural_tick_bounded, structural_tick_young, structural_tick_bounded_young, GrowthBounds, TEVO, TWARM};
use crate::eval::{EvalTick, sustained_escape, sustained_escape_tick};
use crate::matter::WritebackRule;
use crate::matter::Rung;
use crate::model::{AdamMoments, Exec, Params, vram_table_bytes, param_count};
use crate::state_matter::StateMatter;
use crate::u::{ChaCha8, SplitMix64};
use crate::vbytes::{h1_unigram, h2_bigram};
/// Re-export (wave G2): the GPU / V-B train routes consume the un-measured §6.5 block
/// through the same import list they already carry (honest-unavailable rows only).
pub use crate::cost::cost_rows_unmeasured;

// ---------------------------------------------------------------------------
// WAVE G2 D-REGISTRY (src/cost.rs is the home; the in-code registry style):
//
// - **D-G2b (the §3.5 wall seam):** §6.5's "wall-time/byte: measured median + p95 over
//   eval ticks … this row is a measurement, never a prediction" needs a clock INSIDE
//   the driver. The seam is ADDITIVE: two std::time::Instant reads at the entry/exit of
//   the existing step loop; the §3.5/§6.2/§4.7 gates consume NOTHING new — the
//   flagless no-CPU-clock-default path is bit-identical by the instant reads'
//   non-participation in the engine chain (pinned: cli_knobs.rs's pre-wave-G1
//   reference rows + the D-G2b report-shape law). The measured row is NOT bit-golden
//   (law 7): plausibility-pinned only.
// - **D-G2a (P1 L1 at-escape-tick):** the audit's remaining "P1 L1 measures end-of-run"
//   note. §6.4 P1 gates "instrumented ‖W_out‖₁ > 1e−2 BY THAT TICK (zero-init must
//   have moved)" — BY the escape tick, not at the end-of-run. The §6.2 wording
//   ("instrumented ‖W_out‖₁ > 1e−2 by that tick") makes the escape-tick L1 the gate-relevant
//   read; the END-of-run value stays (the pre-G2 report row, the audit's end-of-run
//   disclosure) and the NEW at-escape-tick read is recorded when the FIRST sustained
//   escape completes (sustained_escape_tick's completing index; the exact moment the
//   P1 guard stamps escape_at). Rows print BOTH, and the wout_l1_at_ticks vector
//   already carries the per-tick series (the at-escape-tick value is its element at
//   the completing index, exact by construction; the dedicated scalar carries it even
//   when the escape completes after the last pushed row (the D-note: the last row is
//   the end-of-run read, not the escape-tick read — never conflated)).
// - **D-G2c (bytes/param storage + data):** src/cost.rs's rows; the §6.5 data sense's
//   denominators are MEASURED here (the streamed token count; the end-of-run ACTIVE
//   parameter count — the mask-active unit count × the per-unit parameter count).
// - **D-G2d (MFLOPs/byte):** src/cost.rs's table-carrying law (the d=512 anchors
//   2.0972 / 12.06 are spec-pinned constants; per-instance rows scale by the §3.6
//   footnote's shape factors — never re-derived ad hoc).
// - **D-G2e (cost-row reporting):** the TrainReport carries the additive cost fields
//   (`cost_rows`, `cost_measured`); the CLI prints the §6.5 COST block after the
//   VRAM row. Every pre-G2 report consumer (the CLI's 15-row block) is UNTOUCHED:
//   the cost block is additive, riding the existing print order, so the wave-G1
//   pins hold (the rows appear AFTER "VRAM computed …", the pin's last row).
// - **D-G2f (measured-VRAM-peak unavailability):** the P3 (iii) arm's measured peak
//   does not exist on this harness (§A.3: the wgpu buffer-usage query is "not exposed
//   today — it is not a P3 VRAM peak" (GPU_PORT_CONTRACT); no process-metric reader
//   exists) → `p3_backbone` prints (iii) NOT-DECIDABLE with the unavailability reason
//   and the FULL-law pass is false — never a computed-row substitution (law 7).
// ---------------------------------------------------------------------------

/// Run configuration (§7 config #1; every field maps to an Annex A.1 CLI knob).
#[derive(Clone)]
pub struct TrainCfg {
    pub nh: usize,
    pub slab: usize,
    pub rung: Rung,
    pub eta_core: f32,
    pub eta_out_factor: f32,
    pub eval_shift: u32,          // k: W_eval = 2^k bytes per scheduled tick
    pub rule: WritebackRule,      // --writeback sr|rn (P2 A/B only)
    pub softcap: bool,            // --softcap (default on)
    pub seed: u64,                // --seed (default 0x5EED6)
    pub gen_seed: u64,
    pub theta_split: f32,         // --struct-theta (calibrated only; interim 0.05)
    pub theta_prune: f32,         // interim 0.01
    pub max_tokens: u64,
    pub salt: u64,                // structural-hash salt (drawn from the seed chain)
    /// §4.4 R_gate mode: auto = scheduler ON (spec law §1.5-D1/§4.4 mandatory);
    /// false = forced pre-gate fp32 posture (diagnostics only, logged).
    pub state_rung_auto: bool,
    /// Manual state-rung override (CLI --state-rung fp32|fp16|int8; logged CLI priority §A.1).
    pub state_rung_override: Option<StateMatter>,
    /// G-T13 (batched GPU train stream): the per-token sync mode of the GPU train loop.
    /// 0 = the legacy per-token `engine_step_gpu` path (ONE submit + 6 readbacks per
    /// token, semantics untouched); 1 = the DEFERRED path (per-step submit, no per-step
    /// readbacks — readbacks amortized at the batch boundary); N ≥ 2 = BATCHED (N tokens
    /// per submit with boundary clamping, TEVO/eval-window/target — no batch may span a
    /// boundary). Default 16 for the GPU train route; the CPU route ignores it (the CPU
    /// loop has no per-token sync). CPU-route semantics are gpu_batch-INDEPENDENT.
    pub gpu_batch: usize,
    /// §3.4 V-B (additive): route the training stream through the RWKV-7 delta-rule
    /// variant (`crate::vb::train_stream_vb`) instead of the V-A `train_stream`. Default
    /// false (V-A spine); set by the CLI `--variant vb` knob (CPU path only).
    pub variant_vb: bool,
    /// Annex C learning-track config (spec Annex C, lines 1521–1627; src/annexc.rs):
    /// the opt-in per-session track knobs. Defaults = ALL OFF — with this field at the
    /// default, train_stream is byte-for-byte the pre-Annex-C behaviour (bit-identity
    /// law; pinned by tests/annexc_tracks.rs's golden pin).
    pub track_eprop: bool,          // --track-eprop (C.1 core credit assignment)
    pub track_force: bool,          // --track-force (C.2 readout optimizer replace)
    pub track_decoll: bool,         // --track-decoll (C.3 local fixed random readout)
    pub force_dt: u32,              // --force-dt N (C.2 update interval; default 1)
    pub track_decoll_adamax: bool,  // --track-decoll-adamax (C.3 readout AdaMax, D-A13)
    /// §5.5 (wave D, additive, defaulted): the calibrated-θ outcome when a calibration is
    /// in effect. Default None = the INTERIM constants regime (θ_split 0.05 / θ_prune 0.01,
    /// the byte-identical pre-wave-D behaviour; the interim default row is logged ONE
    /// line per run at t_warm when quiet == false, D-log). With Some, cfg.theta_* are
    /// consumed as calibrated (the gate consumes them UNCHANGED — the wiring reuses the
    /// existing cfg.theta_* fields; no engine signature changed).
    pub calibrated_theta: Option<crate::calib::Calibration>,
    /// §A.1 (wave E, additive, defaulted): true exactly when the CLI passed
    /// `--force-rung R0|R1|R2` (the §4.7 matter-ladder manual override). cfg.rung then
    /// carries the FORCED START rung — the field Params::new consumes at run start.
    /// Default false = every pre-wave-E caller byte-identical (cfg.rung keeps its
    /// constructor/§7-default R0; the field exists only so the train verb can route the
    /// §4.7 interrupt log + the GPU/V-B route refusals; build_cfg is its ONLY writer).
    pub force_rung: bool,
    // ------------------------------------------------------------------ wave G1 (§7
    // knob table completion; EVERY field defaulted to the historical hard-coded value
    // so the no-flag run is bit-identical — the golden-discipline law):
    /// §7 preset row: Some("first"|"mid"|"max") when `--config` re-derived the topology
    /// bundle (never the LR pair — the §7 preset-governance law; D-G1).
    pub config_preset: Option<&'static str>,
    /// §7 knob row (`--matter-run R0`): the §7 START-rung knob. The row's own law:
    /// "R0 (R1/R2 only via §4.7 gates; --force-rung is the override)". At R0 this restates
    /// the default; R1/R2 are the §4.7 GATE drivers (= the wave-G ladder item) — the CLI
    /// REFUSES them (D-G3) rather than silently starting a rung the gates never earned.
    pub matter_run_named: bool,
    /// §5.4 (`--young-matter`, default off): age-differentiated matter maturity. The
    /// consumed law is gated on the GLOBAL weight rung being ≥ R1 (the §5.4 sentence);
    /// the shipped ladder is R0-only (D-rgate-weights; the §4.7 gate driver is wave G) —
    /// so the flag is ACCEPTED (recorded here), validated, and disclosed as VACUOUS at
    /// the §7 default rung (§5.4's own "stated so nobody enables it at R0 expecting an
    /// effect"). The per-unit rung lookup in the dequant paths is the wave-G ladder
    /// driver item (D-G4 honesty).
    pub young_matter: bool,
    /// §5.2 trigger 1 (`--warmup`, default 65,536 = TWARM; the §7 row "Warmup / cooldown
    /// / age | 65536 / 51200 / 25600"). Token-denominated per the §5 constants table
    /// ("t_warm = 2^16 tokens"); D-G2.
    pub warmup: u64,
    /// §5.2 rule 5 (`--cooldown-tokens`, default 51,200 = TCOOL): BOTH twin cooldowns.
    pub cooldown_tokens: i64,
    /// §5.2 conjunct (3) / §5.3 A_prune (`--age-min`, default 25,600 = A_MIN; D-G2:
    /// the §5/§7 denomination is Tokens — the burn cadence stays per structural tick).
    pub age_min: u32,
    /// §5.2 births-per-tick budget (`--k-split`, default 8 = K_SPLIT).
    pub k_split: usize,
    /// §5.3 prunes-per-tick budget (`--k-prune`, default 8 = K_PRUNE).
    pub k_prune: usize,
    /// §7 persistence row (`--save-every N`, default OFF): snapshot cadence in streamed
    /// TOKENS (D-G5 interpretation: the row words "--save-every N" with no unit; the
    /// §3.5 driver counts tokens, so N is the token interval; 0 = off).
    pub save_every: u64,
    /// §A.1 (`--reset-rates`, default off): a §4.7 interrupt-set event on the TRAIN path —
    /// the optimizer timers re-derive from the CLI values and the event is logged (§A.1
    /// "--reset-rates-style overrides re-derive the affected timers from the CLI values
    /// and log the event"). Consumed: Adam m,v ← 0 (the fp32 moments restart; D-G6).
    pub reset_rates: bool,
    /// §A.1 (`--reset-trackers`, default off): the §5 trackers (age, cooldown, D_act,
    /// D_gate, m) are zeroed at the interrupt point + the counters reset to the CLI
    /// values; the §4.7 interrupt line is logged (D-G6: an in-loop interrupt event).
    pub reset_trackers: bool,
    /// §4.5 (`--freq-lr`, default OFF): the §7 row "Zipf LR shaping | --freq-lr
    /// (optional, §4.5, off)". When on, the engine's per-token core-input rate is the
    /// §4.5-quoted law η_b = η / √(f_b + 0.01) with f_b = m[b]/n (D-G8).
    pub freq_lr: bool,
    /// §6.4 P5 (wave I, D-P5-1: the fixed-size arm's DRIVER seam; defaulted true =
    /// the pre-wave-I byte-stream behaviour): when false, the driver skips the §3.5
    /// step-8 structural-tick block ENTIRELY — no mitosis, no pruning, no
    /// synaptogenesis, no tracker burn, no per-tick run-log rows, no counters: a plain
    /// §3.1–3.3 online-trained model at fixed N. The ONLY writer is the p5-compare
    /// research harness (arm F); every existing train caller keeps the default true.
    ///
    /// NOTE: this flag is deliberately NOT a CLI knob (the §A.1 flag-governance audit
    /// keeps it out of every verb vocabulary — a caller who wants the harness uses the
    /// p5-compare verb; a caller who wants structural events simply never touches this).
    pub structural_enabled: bool,
    /// §6.4 P5 (wave I, D-P5-1: the fixed-size arm's N_init = N_max law; defaulted
    /// false = the pre-wave-I D-mask-init half-capacity law). When true, the driver's
    /// Exec init mask becomes ALL-ACTIVE (N_init = N_max — the fixed-size arm runs the
    /// FULL geometry from token 0; no growth headroom exists by construction). The
    /// write is DRAW-FREE and observably only-mask-shaped: the training step never
    /// reads mask_h (the forward pass is mask-blind — the wave-A law), and the ONLY
    /// mask consumers are the §5 structural gates which the same arm disables via
    /// structural_enabled = false. The ONLY writer is the p5-compare harness (arm F).
    pub fixed_n_init: bool,
    /// §6.4/§6.5 wave K (D-K-4: the train-route sampling cadence; defaulted FALSE =
    /// the pre-wave-K behaviour, byte-identical): when true, the driver arms the
    /// out-of-band VramProbe (D-K-1's gate must ALSO hold) and takes the registered,
    /// zero-touch cadence samples — baseline BEFORE any step, at every scheduled
    /// structural/eval tick boundary the loop already crosses, and at the end. No
    /// engine chain consumes anything from the probe (bit-identity by
    /// non-participation; the STEP-0 D-K-5 latch pins it). The report carries the
    /// measured DELTA PEAK as TrainReport.vram_peak_delta (opt-in only).
    pub optin_vram_sample: bool,
}

/// D-D1 (§5.5 C_cal, calibration-walk disclosure): the spec names C_cal only as a
/// "calibration corpus ... of 2^20 tokens" without naming its stream. The implemented
/// reading is the CLOSEST literal one: `--calibrate` streams the caller's `--source`
/// (the CLI's train source) and the engine driver replays the first min(2^20, len−1)
/// tokens of exactly that stream; `--calibrate-source PATH` exists for a dedicated
/// corpus (the §5.5-silent gap, disclosed here because the spec is silent on (a)).

impl Default for TrainCfg {
    fn default() -> Self {
        TrainCfg {
            nh: 512,
            slab: 64,
            rung: Rung::R0,
            eta_core: 1e-4,
            eta_out_factor: 100.0,
            eval_shift: 14,
            rule: WritebackRule::SR,
            softcap: true,
            seed: 0x5EED6, // §6.2 default
            gen_seed: 0,
            theta_split: 0.05, // §5.2 interim
            theta_prune: 0.01, // §5.3 interim
            max_tokens: 1 << 18,
            salt: 0x600D_CAFE,
            state_rung_auto: true,       // §4.4 R_gate default-ON (spec law)
            state_rung_override: None,   // CLI --state-rung auto default
            gpu_batch: 16,               // G-T13: the GPU train route's batch mode (CPU route ignores it)
            variant_vb: false,           // §3.4 V-B: the V-A spine is the default variant
            track_eprop: false,          // Annex C: tracks default OFF (bit-identity law)
            track_force: false,          // Annex C.2: readout replaces are opt-in
            track_decoll: false,         // Annex C.3: local readout is opt-in
            force_dt: 1,                 // Annex C.2: Δt = 1 token default
            track_decoll_adamax: false,  // Annex C.3: optimizer substitution is opt-in
            calibrated_theta: None,      // §5.5 (wave D): interim regime default (no echo)
            force_rung: false,           // §A.1 (wave E): no --force-rung on the CLI = default
            config_preset: None,         // §7 (wave G1): no --config preset on the CLI
            matter_run_named: false,     // §7 (wave G1): no --matter-run on the CLI
            young_matter: false,         // §5.4 (wave G1): off (vacuous at the R0 default rung)
            warmup: 65_536,              // §5.2 t_warm = 2^16 (the §7 row default; hard-coded TWARM pre-G1)
            cooldown_tokens: 51_200,     // §5 T_cool (the §7 row default; hard-coded TCOOL pre-G1)
            age_min: 25_600,             // §5 A_min = A_prune (the §7 row default; hard-coded A_MIN pre-G1)
            k_split: 8,                  // §5.2 K_split (the §7 row default; hard-coded K_SPLIT pre-G1)
            k_prune: 8,                  // §5.3 K_prune (the §7 row default; hard-coded K_PRUNE pre-G1)
            save_every: 0,               // §7 (wave G1): no periodic snapshots by default
            reset_rates: false,          // §A.1 (wave G1): no rate-reset interrupt by default
            reset_trackers: false,       // §A.1 (wave G1): no tracker-reset interrupt by default
            freq_lr: false,              // §4.5 (wave G1): the Zipf shaping is OFF by default
            structural_enabled: true,    // §6.4 P5 (wave I, D-P5-1): the shipped structural law (arm-F seam defaulted ON)
            fixed_n_init: false,         // §6.4 P5 (wave I, D-P5-1): the D-mask-init half-capacity law (arm-F seam defaulted OFF)
            optin_vram_sample: false,    // §6.5 (wave K, D-K-5): the measured-VRAM session is OPT-IN (the default path is byte-identical)
        }
    }
}

/// TrainReport: everything a run publishes (§6.4 gate inputs + P3 cost rows).
#[derive(Clone)]
pub struct TrainReport {
    pub online_ce_mean: f32,
    /// §2.2 decaying-window instrument (decay 0.995) at end of stream (canonical last-window row).
    pub online_ce_last_window: f32,
    pub eval_ticks: Vec<EvalTick>,
    pub h1: f64,
    pub h2: f64,
    pub births: u64,
    pub prunes: u64,
    pub vram_computed: u64,
    /// §6.4 P2 metric (BLK-10): mean ONLINE CE over the FINAL 4 scheduled eval ticks —
    /// the live-stream decaying-window value at each tick boundary. NaN-free fallback:
    /// the full-stream mean when the run has no completed tick.
    pub online_ce_final: f32,
    /// BLK-10 trace: the online-CE-at-eval-ticks series (the running §2.2 window value of
    /// the live stream at each scheduled tick boundary; consumed by the P2 predicate).
    pub online_ce_at_ticks: Vec<f32>,
    pub escaped_sustained: bool,
    /// M-2: the completing training-token boundary of the FIRST sustained escape
    /// (None = no escape inside this run); the P1 caller applies the 2^21 budget guard.
    pub escape_at: Option<u64>,
    /// ‖W_out‖₁ at end of run (§6.4 P1 instrument; zero-init must have moved).
    pub w_out_l1: f32,
    /// M-2 trace: ‖W_out‖₁ of the live params at each scheduled tick boundary (eval rows).
    pub wout_l1_at_ticks: Vec<f32>,
    /// §6.4 P2 (M-2): changed-code fraction over the writeback sweep (the streaming
    /// stuck-synapse fraction; < 1 % under SR is the P2 SR-arm expectation).
    pub stuck_frac: f64,
    pub writes: u64,
    pub changes: u64,
    /// §5.2 birth-cap honesty counter (logged no-ops at an exhausted pool).
    pub birth_limited_noops: u64,
    /// Final state-matter posture (§4.4 R_gate outcome; the P3 rung-reached row).
    pub state_matter: StateMatter,
    /// G-T13 (additive, the three-way pin's CE accessor): the GPU route's per-token
    /// CE sequence as f32 BIT-WORDS (the replay callback's CEs; the same CEs the
    /// legacy route returns per step). EMPTY on the CPU route. (f32 bits, because
    /// the pin asserts bit-exactness — f32::to_bits equality.)
    pub gpu_ce_series: Vec<u32>,
    /// D5 (§5.2): ONE run-log line per structural tick ("tick=N births=.. prunes=..
    /// noop_pool=.. cum_noops=.."), appended EVERY structural tick (persisted with the
    /// runlog digest; the stdout aggregate stays end-of-run).
    pub struct_run_log: Vec<String>,
    /// G-T13 (additive, the clamping pin's accessor): the batched GPU route's
    /// per-batch lengths ((the first token + 1, the clamped row count)); EMPTY on the
    /// legacy (gpu_batch == 0) route and the CPU route. The design's "assert via a
    /// batch-length log … additive field is fine, document".
    pub gpu_batch_len_log: Vec<(u64, usize)>,
    /// §5.5 (wave D, additive): the calibration provenance the run consumed —
    /// Some(calib) = the calibrated-θ regime (echo/reproduce); None = the INTERIM
    /// default (the pre-wave-D regime). Mirrors cfg.calibrated_theta.
    pub calibrated_theta: Option<crate::calib::Calibration>,
    /// §7 persistence row (wave G1, D-G5): the number of --save-every snapshots the run
    /// emitted (0 on every default-path run — the pre-G1 byte law).
    pub save_every_snapshots: u64,
    // -------------------------------------------------------------------- wave G2
    /// D-G2a: ‖W_out‖₁ AT the escape tick (the FIRST sustained escape's completing
    /// tick boundary; the §6.4 P1 "by that tick" instrument). None = no escape, or
    /// escape recorded before the at-tick read existed. Distinct from `w_out_l1`
    /// (the END-of-run read — the audit's "end-of-run" disclosure, which STAYS).
    pub w_out_l1_at_escape: Option<f32>,
    /// D-G2a: the escape-tick L1's provenance row naming WHICH read is which (the
    /// audit's D-note obligation).
    pub w_out_l1_rows: Vec<String>,
    /// D-G2b: the measured wall seconds of the streaming loop (std::time::Instant;
    /// the §6.5 wall-time/byte row's payload on the CPU driver; None on the
    /// GPU/V-B routes whose drivers carry no wall seam — the honest un-measured row).
    pub cost_measured: Option<crate::cost::CostMeasured>,
    /// D-G2e: the §6.5 COST block (the spec's row set, printed by the CLI; the same
    /// rows live in the train report so the lib pins can assert them).
    pub cost_rows: Vec<(String, String)>,
    // -------------------------------------------------------------------- wave H1
    /// §4.7 (wave H1): the weight-matter rung at end of run (the ladder's outcome —
    /// the state rung's report analogue; D-VH-1: the four matrix families).
    pub ladder_rung: Rung,
    /// §4.7 (wave H1): the ladder window counter at end of run (the D-VH-3 coupling
    /// input; 0 on runs whose window an interrupt/reset cleared).
    pub ladder_w_gate_tick: u64,
    /// §4.7 (wave H1): the count of ladder EVENTS this run (promotions + mandatory
    /// reverts + G-CE restarts; blocked/refusal lines are logged without counting).
    pub ladder_events: u64,
    /// §4.3/D-VH-4 (wave H1): the stuck-synapse fraction over the LAST scheduled-eval
    /// window (the writeback-sweep deltas of the most recent interval; 0.0 when the run
    /// completed no tick; NaN-never: routes without the ladder driver report 0.0).
    pub stuck_frac_last_window: f64,
    // -------------------------------------------------------------------- wave H2
    /// §5.4 (wave H2): the run's `--young-matter` posture at end of run (false on
    /// every default-path run — the flag-off 17-row report remains untouched; the
    /// field is additive and never printed by the CLI outside an armed run's block).
    pub young_matter_armed_end: bool,
    /// §5.4 (wave H2): the young-unit count at end of run (0 when unarmed — the
    /// vacuous law; the arm/maturation/disarm line set logs the mid-run shape).
    pub young_matter_units_end: usize,
    /// §5.4 (wave H2/D-VY-2): the A_young the run consumed (the registered constant —
    /// the honest echo of the [NEW-default] constant's value; 0 when unarmed).
    pub young_matter_a_young: u32,
    // -------------------------------------------------------------------- wave K
    /// D-K-2/D-K-4: the run's measured-VRAM DELTA PEAK (the out-of-band fdinfo
    /// sampler's max-over-t of resident(t) − resident(t₀), where t₀ = the baseline
    /// BEFORE the driver's first GPU-side touch; the CPU route never touches a GPU
    /// device, so its probe samples only the baseline + the end — the measured
    /// delta is then honestly 0/absent per D-K-1's zero-law). None = the session
    /// was not enabled (the DEFAULT path: the knob/flag absent — the D-K-5
    /// byte-identity law; the additive row printing stays the CLI's opt-in arm).
    pub vram_peak_delta: Option<u64>,
}

/// Logit-space L1 of W_out (§6.4 P1 instrument; ‖W_out‖₁ over dequantized values).
pub fn w_out_l1(params: &Params) -> f32 {
    params.w_out.dequant_all().iter().map(|x| x.abs()).sum()
}

/// D5 (§5.2 law, spec §5 constants table: "counters (births, prunes, fire-limited no-ops)
/// are logged every tick and persisted"): the ONE compact run-log line format, one line
/// per structural tick (persisted; stdout keeps the end-of-run aggregate).
pub fn struct_tick_log_line(tick_no: u64, births: u64, prunes: u64, noop_pool: u64, cum_noops: u64) -> String {
    format!("tick={tick_no} births={births} prunes={prunes} noop_pool={noop_pool} cum_noops={cum_noops}")
}

/// Wave-D D-log: the interim-regime θ source row (the default path's ONE per-run line,
/// emitted at the structural tick that crosses t_warm — the §5.5 calibrated protocol is
/// pending for this run; the numbers are the §5 constants table's interim constants).
pub fn calib_interim_log_line() -> String {
    format!("theta_source=interim (§5.5 calibrated protocol pending; θ_split=0.05 θ_prune=0.01)")
}

/// §3.5 driver, SINGLE PASS (deterministic whole run). The returned Params/Exec are the
/// live end-of-run objects: `--save` persists THIS pass (M-10; the old --save re-ran the
/// whole training a second time).
pub fn train_stream(
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
) -> (TrainReport, Params, Exec) {
    train_stream_collect_calib(cfg, corpus, held_out, quiet, None)
}

/// The wave-D driver's REAL signature (the calibration collector seam). Identical to
/// `train_stream` except the optional per-structural-tick §5.5 collector (D-D1/D-D2)
/// which receives (tick token boundary, Exec ref) AFTER the machinery burn. The None
/// arm produces the byte-identical pre-wave-D stream (the default-path law).
pub fn train_stream_collect_calib(
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
    calib_collect: Option<&mut dyn FnMut(u64, &Exec)>,
) -> (TrainReport, Params, Exec) {
    // The driver's real seam (wave-D signature) + the wave-G1 snapshot callback seam:
    // a caller without a periodic saver (every existing caller) passes None, and the
    // loop is byte-identical (D-G5).
    train_stream_g(
        cfg,
        corpus,
        held_out,
        quiet,
        calib_collect,
        None,
        None,
    )
}

/// The full driver (wave G1): the D-G5 §7-row snapshot callback + the §A.1 warm-resume
/// splice (D-G10). The snapshot cadence is cfg.save_every STREAMED TOKENS of the
/// session (D-G5: the token interval; clamped to ≥ T_evo). `resume` carries the LOADED
/// (params, exec, EvalMeta) of a train
/// --load savefile; with None (every pre-G1 caller) the construction chain is
/// BIT-IDENTICAL to the historical default. When Some, weights/scales/trackers/eval
/// state (+ the persisted SR seed, the §2.2 t and tick counters) come from the FILE and
/// Adam moments start fresh (m,v ← 0; §A.2/§4.6 — the documented first-window boost),
/// per the §A.1 --load law verbatim.
#[allow(clippy::too_many_lines)]
pub fn train_stream_g(
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
    mut calib_collect: Option<&mut dyn FnMut(u64, &Exec)>,
    mut snapshot_every: Option<&mut dyn FnMut(u64, &Params, &Exec, &AdamMoments, &mut ChaCha8)>,
    resume: Option<(Params, Exec, crate::savefile::EvalMeta)>,
) -> (TrainReport, Params, Exec) {
    let save_every = &mut snapshot_every;
    let mut sm = SplitMix64::new(cfg.seed);
    let mut params = Params::new(cfg.nh, cfg.slab, cfg.rung, &mut sm);
    params.seed_input_rows(&mut sm, 0.05); // [NEW-default] small seeded input rows (D-init)
    let n_params = param_count(cfg.nh);
    let mut adam = AdamMoments::new(n_params);
    let mut exec = Exec::new(cfg.nh, cfg.eval_shift);
    // wave I (§6.4/D-P5-1): the fixed-size arm's N_init = N_max law — the mask init is
    // ALL-ACTIVE when the harness says so (DRAW-FREE; the forward pass is mask-blind —
    // the D-mask-init wave-A law — and the only mask consumers are the §5 structural
    // gates this same arm disables). Default false: every existing caller keeps the
    // half-capacity init bit-for-bit.
    if cfg.fixed_n_init {
        exec.mask_h.iter_mut().for_each(|m| *m = true);
    }
    // wave H1 (§4.7): the ladder's rung is the run's START rung (the §7 "rung at t=0"
    // law: the CLI --force-rung overrides it, the §4.7 gates climb it mid-run; the
    // ladder state otherwise rests at its defaults).
    exec.weight_rung = cfg.rung;
    // wave H2 (§5.4/D-VY-1): the CLI's arming law — with cfg.young_matter the run ARMS
    // at rung ≥ R1 (validate_young_matter refuses exit 1 at R0, so a train
    // --young-matter run reaching the driver is always ≥ R1; this driver-side guard
    // keeps the honest refusal at the lib surface too). At the §7 default R0 (and any
    // unarmed flag-off run) params.young stays None — the pre-wave layout, byte-law.
    if cfg.young_matter {
        if matches!(cfg.rung, Rung::R0) {
            eprintln!("--young-matter: refused — the §5.4 law consumes the flag only when the global weight rung ≥ R1 (§5.4: at the default R0 configuration \"the exception is vacuous — there is no finer rung\")");
            std::process::exit(1);
        }
        let (young, _count) = crate::young::YoungState::arm(&params, &exec, quiet);
        params.young = Some(young); // (YoungState::arm logged its arm line when !quiet)
    }
    if let Some(m) = cfg.state_rung_override {
        if m != StateMatter::Fp32 {
            // §4.7: a matter-ladder manual override is a logged unscheduled G-weight interrupt.
            eprintln!("--state-rung: matter-ladder manual override (logged §4.7 G-weight interrupt; gate timers reset)");
            exec.state = m;
            exec.r_gate_tick = 0;
            exec.w_gate_tick = 0; // §4.7 (wave H1, D-VH-10): the shared interrupt set resets BOTH gate timers
        }
    }
    // ---- §A.1 (wave G1, D-G10): the resume splice. With resume = None this block is an
    // empty pass (the default bit-identity law). With a loaded file: params/exec REPLACE
    // the fresh init; the Adam moments stay fresh (m,v ← 0 is the §A.2 law AND the
    // §A.1 "--load never resets t ... unless --reset-rates ... ask otherwise" clause);
    // --reset-trackers re-derives the §5 trackers AT THE LOAD POINT (D-G6). The timeline
    // continues from the file: base_t = the loaded n_tokens (§A.1 "--load never resets
    // t; SR seed and tick counters come from the file") — the structural gate's cadence,
    // t_now and the Adam step index are GLOBAL-timeline quantities (the §5/D-C2 law the
    // damage bench's resumed walks already obey); the eval carve cadence is per-session
    // (the CLI's --source carve is a fresh §6.2 H; D-G10 note). An explicit --eval-every
    // re-shapes the loaded ring (CLI priority: the explicit flag beats the savefile).
    let mut base_t: u64 = 0;
    let mut trackers_reset_applied = false;
    if let Some(lp) = resume {
        // §A.1 shape law (D-G10): the CLI validates the geometry BEFORE the splice (see
        // cmd_train's --load gate); here the guard is the driver's own invariant.
        assert_eq!(lp.0.nh, cfg.nh, "train --load: the savefile's nh must match the run's --hidden (the §A.1 shape law, enforced at the CLI; the driver's invariant)");
        exec = lp.1;
        params = lp.0;
        // wave H1 (§4.7/D-VH-9): the resumed ladder state. The RUNG is derivable from the
        // savefile (the §A.2 [1] rung the loaded Params carry — the loader already set
        // exec.weight_rung from it); the realized bit + the window count ride the
        // OPTIONAL WLAD tail (absent on default-path saves → the resumed window restarts
        // conservatively). The carried references (if any) came from the tail; a tail
        // with its ref bits clear leaves them None (the resumed window re-arms per D-VH-7).
        exec.weight_rung = params.w_hv.rung;
        if exec.weight_rung == Rung::R0 {
            exec.w_ref_realized = false; // the bottom rung: realized is impossible (loader guard)
        }
        if cfg.reset_trackers {
            for a in exec.age.iter_mut() {
                *a = 0;
            }
            for c in exec.cooldown.iter_mut() {
                *c = 0;
            }
            for d in exec.d_act.iter_mut() {
                *d = 0.0;
            }
            for d in exec.d_gate.iter_mut() {
                *d = 0.0;
            }
            for m in exec.m_freq.iter_mut() {
                *m = 0;
            }
            trackers_reset_applied = true;
            if !quiet {
                eprintln!("--reset-trackers: the §5 trackers + m re-derived at the load point (age/cooldown/D_act/D_gate/m ← 0; the §5.2 birth/prune counters are persisted run-log truth and are NOT cleared; logged §4.7 G-weight interrupt; gate timers reset)");
            }
            exec.r_gate_tick = 0;
            exec.w_gate_tick = 0; // §4.7 (wave H1, D-VH-10): the shared interrupt set resets BOTH gate timers
            exec.interrupts += 1;
        }
        if cfg.reset_rates && !quiet {
            // the §A.2 load law IS the rate reset (m,v are not persisted ⇒ fresh ≤ 0);
            // the §A.1 clause's "otherwise" arm is satisfied BY CONSTRUCTION on every
            // load — logged for the knob's own honesty (D-G6).
            eprintln!("--reset-rates: the optimizer timers are re-derived at the load point (Adam m, v ← 0 — the §A.2 not-persisted law; logged §4.7 G-weight interrupt; gate timers reset)");
        }
        if cfg.reset_rates || cfg.reset_trackers {
            exec.r_gate_tick = 0;
            exec.w_gate_tick = 0; // §4.7 (wave H1, D-VH-10): the shared interrupt set resets BOTH gate timers
        }
        if cfg.eval_shift != exec.eval_shift {
            // an explicit --eval-every beats the loaded engine's [7] shift: re-shape the
            // CE ring (the M-12 law's CLI side; the fresh session's ring starts empty).
            exec.ce_window = vec![f32::NAN; 1usize << cfg.eval_shift];
            exec.eval_shift = cfg.eval_shift;
            exec.ce_pos = 0;
        }
        base_t = exec.n_tokens;
    }
    let h1 = h1_unigram(held_out);
    let h2 = h2_bigram(held_out);

    let step_rng = &mut ChaCha8::from_u64_seed(cfg.seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let struct_salt = sm.next();

    // ---- Annex C track construction (spec Annex C lines 1521–1627; D-A15 session
    // scoping): the per-session TrackCtx exists ONLY when a track flag is on. With all
    // flags off, `track` stays None and every engine call is the untouched §3.5 path
    // (bit-identity law; the golden pin guards this).
    let mut track: Option<crate::annexc::TrackCtx> = if cfg.track_eprop && cfg.track_decoll {
        // unreachable through the CLI (mutual exclusion is a CLI law, exit 1); a direct
        // caller violating the interplay law aborts the session loudly (D-A14).
        panic!("train_stream: --track-eprop and --track-decoll are mutually exclusive (Annex C interplay law)");
    } else if cfg.track_eprop {
        Some(crate::annexc::TrackCtx::eprop_new(cfg.nh, cfg.seed))
    } else if cfg.track_decoll {
        Some(crate::annexc::TrackCtx::decoll_new(cfg.nh, cfg.seed))
    } else {
        None
    };
    if let Some(t) = track.as_mut() {
        if cfg.track_force {
            // C.2 compose: RLS rows mirror the dequantized W_out at track start (D-A7).
            let w_out_deq = params.w_out.dequant_all();
            *t = crate::annexc::TrackCtx::with_force(
                std::mem::replace(t, crate::annexc::TrackCtx::none()),
                &w_out_deq,
                cfg.nh,
                cfg.force_dt,
            );
            if !quiet {
                // THE SPEC-CITED HONESTY NOTE (Annex C.2, mandatory; D-A14): FORCE on a
                // softmax-categorical LM is an untested design; softmax + CE remain the
                // loss surface / metric everywhere.
                eprintln!(
                    "track-force honesty note: FORCE-trained W_out rows on the softmax-categorical LM are an untested design; softmax + CE remain the loss/metric (spec Annex C.2)"
                );
            }
        }
        if cfg.track_decoll_adamax {
            *t = crate::annexc::TrackCtx::with_adamax(std::mem::replace(
                t,
                crate::annexc::TrackCtx::none(),
            ));
        }
    } else if cfg.track_force {
        // FORCE-only (no core track): compose onto an empty ctx (the readout replace is
        // the sole active arm).
        let w_out_deq = params.w_out.dequant_all();
        track = Some(crate::annexc::TrackCtx::with_force(
            crate::annexc::TrackCtx::none(),
            &w_out_deq,
            cfg.nh,
            cfg.force_dt,
        ));
        if !quiet {
            eprintln!(
                "track-force honesty note: FORCE-trained W_out rows on the softmax-categorical LM are an untested design; softmax + CE remain the loss/metric (spec Annex C.2)"
            );
        }
    }
    let track_ref: Option<&mut crate::annexc::TrackCtx> = track.as_mut();
    let _ = track_ref;

    let train_len = corpus.len().saturating_sub(1);
    let mut online_sum = 0.0f64;
    let mut online_n: u64 = 0;
    let mut births_t = 0u64;
    let mut prunes_t = 0u64;
    // D-G5 (§7): the periodic-snapshot counter (0 on every default-path run)
    let mut save_every_count: u64 = 0;
    // D5 (§5.2): the per-structural-tick run log (ONE compact counter line per tick).
    let mut struct_run_log: Vec<String> = Vec::new();
    // D-G6 (§A.1): the load-point reset interrupt's persisted record (the §A.2 [9]
    // run-log digest carries it like every structural event; pushed BEFORE the loop).
    if trackers_reset_applied {
        struct_run_log.push("reset_trackers interrupt: age/cooldown/D_act/D_gate/m ← 0 (§A.1 CLI-priority re-derivation at the load point; the §5.2 counters are persisted truth and NOT cleared; logged §4.7 G-weight interrupt)".to_string());
    }
    let rgate_active = cfg.state_rung_auto && cfg.state_rung_override.is_none();
    let target = train_len.min(cfg.max_tokens as usize);
    // ---- wave G1 (§7/D-G2): the CLI-derived growth-constant bundle. When NO §7 growth
    // knob was passed the bundle is field-for-field the historical constants (the
    // structural_tick default wrapper would be identical, but the single bounded call
    // keeps one code path); with a knob, the CLI value rides it (the §A.1 CLI-priority
    // law; the warmup/age/cooldown denominations are TOKENS per the §5 table).
    let bounds = GrowthBounds {
        warmup: if cfg.warmup == crate::engine::TWARM { crate::engine::TWARM } else { cfg.warmup },
        tcool: if cfg.cooldown_tokens == crate::engine::TCOOL { crate::engine::TCOOL } else { cfg.cooldown_tokens },
        age_min: if cfg.age_min == crate::engine::A_MIN { crate::engine::A_MIN } else { cfg.age_min },
        k_split: cfg.k_split,
        k_prune: cfg.k_prune,
    };
    let bounds_eq_default = bounds.warmup == TWARM
        && bounds.tcool == crate::engine::TCOOL
        && bounds.age_min == crate::engine::A_MIN
        && bounds.k_split == crate::engine::K_SPLIT
        && bounds.k_prune == crate::engine::K_PRUNE;
    // §A.1 CLI-priority law: the warmup override re-derives the affected trigger and is
    // logged exactly where it first matters (the t ≥ t_warm conjunct's opening tick).
    let mut warmup_override_logged = false;
    // wave-D D-log: the θ-source run-log row fires EXACTLY ONCE per run at the
    // structural tick that crosses t_warm (tick_no == TWARM/TEVO; the §5.5 structural
    // gate's warmup-conjunct boundary — the regime the θ pair governs).
    let mut theta_source_logged = false;

    // BLK-10: online CE of the LIVE stream at each scheduled eval-tick boundary (the
    // §2.2 decaying-window instrument read at the boundary; paused bytes uncounted).
    let mut online_at_ticks: Vec<f32> = Vec::new();
    // last-1024 arithmetic mean (the printed convenience row; smoke parity)
    let mut online_last: Vec<f32> = Vec::with_capacity(1024);
    // M-6: INTERLEAVED held-out eval state (cold start §6.2; carried between ticks)
    let weval = 1usize << cfg.eval_shift;
    let mut held_state: Vec<f32> = vec![0.0f32; cfg.nh];
    let mut held_cursor: usize = 0;
    let mut eval_ticks: Vec<EvalTick> = Vec::new();
    let mut held_ce_prev: Option<f64> = None;
    // R_gate (§4.4/§4.7, BLK-9): driver-side G-CE reference (pre-transition held-out CE)
    let mut g_ce_ref: Option<f64> = None;
    // ---- §4.7 (wave H1): the weight-matter ladder driver state. The ladder's refs ride
    // Exec (w_gce_ref/w_r0_ref — see D-VH-5/7); the driver carries only the per-window
    // stuck instrumentation's rolling point (D-VH-4: the writeback counters' value at
    // the PREVIOUS scheduled tick) and the block-line dedup (once per continuous stretch).
    let mut prev_wb_writes: u64 = exec.wb_writes;
    let mut prev_wb_changes: u64 = exec.wb_changes;
    let mut last_stuck_window: f64 = 0.0;
    let mut ladder_block_logged = false;
    let mut ladder_events: u64 = 0;
    // the ladder's writeback-rule conjunct (D-VH-11): the SR-verified arm
    let rule_is_sr = cfg.rule == WritebackRule::SR;
    // P1 instrument (M-2): escape must land within the first 2^21 training tokens
    let mut escape_at: Option<u64> = None; // completing training-token boundary
    let mut wout_l1_at_ticks: Vec<f32> = Vec::new();
    let mut last_wout_l1 = 0.0f32;
    // wave G2 (D-G2a): the AT-ESCAPE-TICK L1 read + its provenance rows (the audit's
    // "which row is which" obligation; the END-of-run read stays in w_out_l1).
    let mut w_out_l1_at_escape: Option<f32> = None;
    let mut w_out_l1_rows: Vec<String> = Vec::new();
    // ---- wave G2 (D-G2b): the §6.5 wall seam. Two Instant reads around the step loop;
    // the engine chain consumes nothing from these (bit-identity by non-participation);
    // the measured rows are plausibility-pinned (law 7: not bit-golden).
    let wall_start = std::time::Instant::now();

    // ---- wave K (D-K-4): the out-of-band VRAM sampler. Its cadence rides ONLY the
    // boundaries the loop already crosses (baseline before token 0, each scheduled
    // eval/structural tick boundary, end). With cfg.optin_vram_sample = false the
    // probe stays DISARMED and every call here is an empty pass — the D-K-5
    // byte-identity law (the CPU route holds no GPU device; the measured delta on
    // this route is honestly absent per D-K-1's zero-law, which the report's
    // vram_peak_delta = None echoes outside the opt-in).
    let vram_probe = crate::vram_probe::VramProbe::arm();
    let vram_probe_active = cfg.optin_vram_sample && vram_probe.armed;
    if vram_probe_active {
        let _ = vram_probe.baseline();
    }

    for t in 0..target {
        let x_t = corpus[t];
        let x_t1 = corpus[t + 1];
        // Annex C (per-session tracks): with a track armed the per-token step is
        // engine_step_impl(Some(track)) — same §3.5 cadence and instruments, only the
        // gradient computation changes (spec §3.5 step 4 scoping). The flag-off path
        // stays the exact engine_step wrapper (None), byte-for-byte old behaviour.
        // (wave G1, D-G10: the Adam step index is the GLOBAL timeline base_t + t + 1;
        // a fresh session's base_t = 0 keeps the historical values bit-for-bit.)
        let ce = match track.as_mut() {
            Some(tc) => crate::engine::engine_step_impl(
                &mut params, &mut exec, &mut adam, cfg.rule, cfg.softcap,
                cfg.eta_core, cfg.eta_out_factor, x_t, x_t1, base_t + t as u64 + 1, step_rng,
                Some(tc), cfg.freq_lr,
            ),
            None => crate::engine::engine_step_impl(
                &mut params, &mut exec, &mut adam, cfg.rule, cfg.softcap,
                cfg.eta_core, cfg.eta_out_factor, x_t, x_t1, base_t + t as u64 + 1, step_rng,
                None, cfg.freq_lr,
            ),
        };
        online_sum += ce as f64;
        online_n += 1;
        if online_last.len() == 1024 {
            online_last.remove(0);
        }
        online_last.push(ce);

        // ---- §3.5 step 8: structural gate every T_evo tokens (the GLOBAL timeline
        // D-G10: the resume's base_t continues the tick clock; a fresh session's ticks
        // fire at t+1 ≡ 0 (mod T_evo) as before). Wave I (D-P5-1): the §6.4 P5
        // fixed-size arm's DRIVER seam — with cfg.structural_enabled = false the block
        // is skipped ENTIRELY (no events, no burn, no rows, no counters: the plain §3.1–
        // §3.3 fixed-N walk; the ONLY writer is src/p5.rs's arm F). The DEFAULT (true)
        // is byte-identical to the pre-wave-I driver.
        if cfg.structural_enabled && (t + 1) % TEVO as usize == 0 {
            let noops_before = exec.birth_limited_noops;
            let t_now = base_t + (t as u64) + 1;
            let (b, p_) = if bounds_eq_default {
                // wave H2 (§5.4/D-VY-8): the young-aware tick drives the armed state
                // (a None stays the pre-wave call, byte-identical)
                let mut young_taken = params.young.take();
                match young_taken.as_mut() {
                    Some(ys) => {
                        let (bb, pp) = structural_tick_young(&mut params, ys, &mut exec, cfg.theta_split, cfg.theta_prune, t_now, struct_salt, step_rng);
                        params.young = young_taken;
                        (bb, pp)
                    }
                    None => {
                        let r = structural_tick(&mut params, &mut exec, cfg.theta_split, cfg.theta_prune, t_now, struct_salt, step_rng);
                        params.young = young_taken;
                        r
                    }
                }
            } else {
                let mut young_taken = params.young.take();
                match young_taken.as_mut() {
                    Some(ys) => {
                        let (bb, pp) = structural_tick_bounded_young(&mut params, ys, &mut exec, cfg.theta_split, cfg.theta_prune, t_now, struct_salt, step_rng, &bounds);
                        params.young = young_taken;
                        (bb, pp)
                    }
                    None => {
                        let r = structural_tick_bounded(&mut params, &mut exec, cfg.theta_split, cfg.theta_prune, t_now, struct_salt, step_rng, &bounds);
                        params.young = young_taken;
                        r
                    }
                }
            };
            // ---- §A.1 (D-G6, wave G1): the reset-knob events were applied AT THE LOAD
            // POINT (the resume splice; §A.1's "--load never resets t ... unless
            // --reset-rates/--reset-trackers ask otherwise" — the CLI refuses the reset
            // class on a cold run, so no cold-path reset exists).
            // §4.7: births/prunes AND a qualifying logged no-op are unscheduled G-weight
            // interrupts — the R_gate window restarts (§4.4). (wave H1, D-VH-10: the
            // shared interrupt set resets BOTH gate timers.)
            if b > 0 || p_ > 0 || exec.birth_limited_noops > noops_before {
                exec.interrupts += 1;
                exec.r_gate_tick = 0;
                exec.w_gate_tick = 0;
            }
            births_t += b as u64;
            prunes_t += p_ as u64;
            // ---- wave H2 (D-VY-7): the maturation run-log row (ONE line per
            // structural tick THAT MIGRATED units; the young state's last_migrated
            // is the per-tick count). Quiet-mode aware like the H1 ladder lines.
            if let Some(ys) = &params.young {
                if ys.armed && ys.last_migrated > 0 {
                    let mline = format!(
                        "young-matter maturation: units={} (the §4.2 law: the young rows dequantize and re-quantize at the global rung with FRESH per-(row, slab) scales — §5.2 rule 6's law; young remaining {})",
                        ys.last_migrated,
                        ys.young_count()
                    );
                    struct_run_log.push(mline.clone());
                    if !quiet {
                        eprintln!("{mline}");
                    }
                }
            }
            // D5 (§5.2): EVERY structural tick is logged to the run log (persisted;
            // noop_pool = this tick's fire-limited no-ops, cum_noops = the cumulative
            // persisted counter). The stdout aggregate stays end-of-run (law > spam).
            // The tick number is the GLOBAL-timeline tick (base_t/TEVO + the session's
            // own count; a fresh run keeps the historical form).
            let tick_no = (base_t + (t as u64) + 1) / TEVO;
            let noop_pool = exec.birth_limited_noops - noops_before;
            struct_run_log.push(struct_tick_log_line(
                tick_no,
                b as u64,
                p_ as u64,
                noop_pool,
                exec.birth_limited_noops,
            ));
            // ---- wave G1 (§7/§A.1, D-G2): the --warmup override is logged AT the warmup
            // conjunct's opening boundary (the t ≥ t_warm tick), exactly the way the θ
            // rows fire at their t_warm moment — the re-derived trigger's first arm.
            let warm_boundary = bounds.warmup.next_multiple_of(TEVO);
            if t_now >= warm_boundary && bounds.warmup != TWARM && !warmup_override_logged {
                warmup_override_logged = true;
                struct_run_log.push(format!(
                    "warmup_override=t{} (the §5.2 trigger-1 t_warm re-derived from the CLI; the t_warm conjunct OPENS at this token; logged §4.7 G-weight interrupt)",
                    warm_boundary
                ));
                exec.interrupts += 1;
                exec.r_gate_tick = 0;
                exec.w_gate_tick = 0;
            }
            // ---- wave D (§5.5): the per-run θ-source row exactly once, at the structural
            // tick that crosses t_warm (tick 512; t = 2^16; the GLOBAL timeline across a
            // resume, D-G10) — the moment the structural
            // gate's warmup conjunct OPENS (the regime the θ pair governs from here on).
            if t_now >= TWARM && !theta_source_logged {
                theta_source_logged = true;
                match &cfg.calibrated_theta {
                    Some(calib) => {
                        // the calibrated-θ regime (§5.5): degenerate flag + fallback provenance
                        struct_run_log.push(format!(
                            "theta_source=calibrated (θ_split={:.6} θ_prune={:.6}; degenerate={}; p99.9={:.6} p1.0={:.6})",
                            calib.theta_split, calib.theta_prune, calib.degenerate, calib.p999, calib.p1
                        ));
                    }
                    None => {
                        // the interim-regime default (byte-law: NOTHING else changes);
                        // "interim" is the logged source row (§5.5 protocol pending).
                        struct_run_log.push(calib_interim_log_line());
                    }
                }
            }
            // §5.5 calibration collector seam (wave D, D-D1/D-D2): the calibration driver
            // reads the per-tick D statistic AFTER this tick's machinery (tracker burn
            // included); with the collector absent the seam compiles away (no behavior
            // change — the default-path bit-identity law).
            if let Some(cb) = calib_collect.as_mut() {
                cb((t + 1) as u64, &exec);
            }
            // ---- §7 persistence row (wave G1, D-G5): the --save-every N snapshot cadence.
            // N = the token interval (D-G5 interpretation); the caller supplies the
            // saver (the crate's snapshot = the existing TEENV600 machinery); with the
            // option absent the callback is None and the loop is untouched (the
            // default-path law). An N < 2^7 (sub-tick) cadence is clamped to the
            // structural cadence (the snapshot rides the per-tick boundary; documented).
            if let Some(cb) = save_every.as_mut() {
                let every = cfg.save_every.max(TEVO);
                if ((t + 1) as u64) % every == 0 {
                    cb((t + 1) as u64, &params, &exec, &adam, step_rng);
                    save_every_count += 1;
                }
            }
        }

        // ---- §3.5 step 9 (M-6): scheduled held-out eval, INTERLEAVED — pause the stream,
        // snapshot, walk ONE W_eval slice of H forward-only, restore bit-exactly (M-11
        // draw-order law); the online CE never sees the paused bytes. H is finite: once the
        // cursor reaches the end of H there is nothing left to evaluate (the boundary is
        // not a tick; the post-hoc-walk behaviour of the old code) — skip cleanly.
        if (t + 1) % weval == 0 && held_cursor < held_out.len() {
            let boundary_tokens = (t + 1) as u64;
            let snap = crate::eval::snapshot(&exec, &adam, &params, step_rng);
            let (et, held_after) =
                crate::eval::eval_slice_tick(&params, held_out, held_cursor, weval, &held_state, h1);
            eval_ticks.push(EvalTick { tick: boundary_tokens / (weval as u64), ..et });
            held_state = held_after;
            held_cursor += weval;
            // BLK-10 boundary record (the running §2.2 window of the live stream)
            online_at_ticks.push(exec.ce_decay_ema);
            // restore the online world exactly (before any scheduler side effect)
            crate::eval::restore(&mut exec, &mut adam, step_rng, snap);
            // ---- §4.4 R_gate scheduler (BLK-9), one consultation per scheduled tick
            // (wave H1, D-VH-2: the state gate consults FIRST — its promotion precondition
            // reads the ladder's window state as it stood after the previous boundary's
            // update; the ladder's own consult updates the counters AFTER).
            if rgate_active {
                let wstable = crate::ladder::ladder_weight_stable(&exec);
                let (_ev, new_ref) = crate::r_gate::r_gate_tick(&mut exec, et.ce as f64, held_ce_prev, g_ce_ref, quiet, wstable);
                g_ce_ref = new_ref;
            }
            // ---- §4.7 (wave H1, D-VH-2): the weight-matter ladder driver, one consult
            // per scheduled eval tick (the §4.7 transitions + the §4.4 coupling input).
            // (a) the last-window stuck measurement (D-VH-4): this boundary interval's
            // writeback-sweep deltas (the counters are monotone online-only — eval-pause
            // bytes consume no writebacks, so the interval is purely streamed work).
            {
                let (dw, dc) = (exec.wb_writes - prev_wb_writes, exec.wb_changes - prev_wb_changes);
                last_stuck_window = if dw > 0 { dc as f64 / dw as f64 } else { 0.0 };
                prev_wb_writes = exec.wb_writes;
                prev_wb_changes = exec.wb_changes;
                // (b) the ladder's reference arming (D-VH-5/D-VH-7): the R0-ablation
                // reference at every R0 tick; the candidacy reference at the window's
                // first tick (None ⇒ the run's/resume's first boundary).
                if exec.weight_rung == Rung::R0 {
                    exec.w_r0_ref = Some(et.ce as f64);
                }
                if exec.w_gce_ref.is_none() {
                    exec.w_gce_ref = Some(et.ce as f64);
                }
                // (c) the consult (the state gate already ran — D-VH-2).
                let (wev, wlog) = crate::ladder::ladder_tick(
                    &mut exec, &mut params, et.ce as f64, held_ce_prev,
                    rule_is_sr, last_stuck_window, quiet,
                );
                if !matches!(wev, crate::ladder::WeightGateEvent::WNone) {
                    ladder_events += 1;
                }
                let ladder_is_block =
                    matches!(wev, crate::ladder::WeightGateEvent::WNone) && !wlog.is_empty();
                if !(ladder_is_block && ladder_block_logged) {
                    for line in wlog.iter() {
                        struct_run_log.push(line.clone());
                        if !quiet {
                            eprintln!("{line}");
                        }
                    }
                }
                ladder_block_logged = ladder_is_block;
                // ---- wave H2 (§5.4/D-VY-1/D-VY-8): the ladder-transition young hooks.
                // (a) the flag-on ENTRY into R1+ (a gate-driven promotion; a
                //     --force-rung start armed at construction): the young tensors are
                //     allocated at the (rung − 1) rung and seeded from the trackers.
                // (b) the revert TO R0: the exception is VACUOUS — the young rows merge
                //     into the unified R0 (bit-exact) and the state DISARMS.
                if cfg.young_matter {
                    match exec.weight_rung {
                        Rung::R1 | Rung::R2 => {
                            if params.young.is_none() {
                                let (young, _count) = crate::young::YoungState::arm(&params, &exec, quiet);
                                params.young = Some(young);
                                let line = format!(
                                    "young-matter: armed at the §4.7 promotion (global rung {:?}; A_young = {} tokens [NEW-default])",
                                    exec.weight_rung, crate::young::A_YOUNG
                                );
                                struct_run_log.push(line.clone());
                                if !quiet {
                                    eprintln!("{line}");
                                }
                            }
                        }
                        Rung::R0 => {
                            if let Some(mut ys) = params.young.take() {
                                ys.merge_into_main_and_disarm(&mut params);
                                let line = "young-matter: DISARMED at the §4.7 revert to R0 (the §5.4 exception is vacuous at R0 — the young rows merged into the unified FP16 matter; the flag-off layout restored)".to_string();
                                struct_run_log.push(line.clone());
                                if !quiet {
                                    eprintln!("{line}");
                                }
                            }
                        }
                    }
                }
            }
            held_ce_prev = Some(et.ce as f64);
            // P1 window guard (M-2): the FIRST sustained escape must complete within 2^21
            if escape_at.is_none() {
                if let Some(ix) = sustained_escape_tick(&eval_ticks, h1) {
                    escape_at = Some((ix as u64 + 1) * (weval as u64));
                    // ---- wave G2 (D-G2a): the AT-ESCAPE-TICK ‖W_out‖₁ read (the §6.4
                    // P1 "by that tick" instrument). The completing index ix is the
                    // escape tick; the CURRENT params' L1 (the live instrument at THIS
                    // tick boundary, before any later training can move it) is the
                    // gate-relevant read. wout_l1_at_ticks[ix] is the SAME read when
                    // the escape completed AT a push point (it did — escape detection
                    // rides the tick block right after the push); the scalar is
                    // recorded here to pin the read's provenance explicitly so the
                    // two rows (at-escape vs end-of-run) can never be conflated.
                    let l1_at_escape = w_out_l1(&params);
                    w_out_l1_at_escape = Some(l1_at_escape);
                    w_out_l1_rows.push(format!(
                        "P1 L1 at-escape-tick (tick {ix}): {l1_at_escape:.6} (the §6.4 '…> 1e-2 BY THAT TICK' instrument; D-G2a)"
                    ));
                }
            }
            let l1 = w_out_l1(&params);
            wout_l1_at_ticks.push(l1);
            last_wout_l1 = l1;
            // ---- wave K (D-K-4): the registered tick-boundary sample (AFTER the eval
            // pause/restore + the scheduler consults have fully restored the online
            // world; pure file IO on the main thread; DISARMED on the default path —
            // VramProbe::sample returns None and nothing else happens).
            if vram_probe_active {
                let _ = vram_probe.sample();
            }
        }
    }
    let _ = (TEVO,); // (T_evo used via structural_tick cadence; import parity pin)
    // ---- wave K (D-K-4): the END-of-run sample (the delta peak's final candidate).
    if vram_probe_active {
        let _ = vram_probe.sample();
    }
    // ---- wave G2 (D-G2b): wall stop + the measured §6.5 rows.
    let wall_seconds = wall_start.elapsed().as_secs_f64();
    // wave G2 (D-G2c): the END-of-run ACTIVE parameter count (the bytes/param-data
    // denominator; measured, not estimated):
    // active_units × per-unit params + the always-live readout bias (256).
    // Per-unit params = 3·(256·n) + 2·n² + n (the unit-countless share of
    // param_count = … + 256 rides the readout bias, alive for every mask state —
    // the §6.5 'active parameters at end of run' sense).
    let active_units = exec.mask_h.iter().filter(|&&m| m).count() as u64;
    let per_unit = 3 * (256 * cfg.nh as u64) + 2 * (cfg.nh as u64 * cfg.nh as u64) + cfg.nh as u64;
    let active_params = active_units * per_unit + 256;
    let measured = crate::cost::CostMeasured {
        wall_seconds,
        tokens: target as u64,
        savefile_bytes: 0, // the §A.2 savefile write is the CLI's measurement (D-G2b)
        active_params,
    };
    let (cost_rows_print, cost_data) =
        crate::cost::cost_rows(cfg.nh, cfg.rung, cfg.slab, cfg.eval_shift, Some(&measured));

    let vram = vram_table_bytes(cfg.nh, cfg.slab, cfg.rung, cfg.eval_shift, false);
    let escaped = sustained_escape(&eval_ticks, h1);
    let mean = (online_sum / online_n.max(1) as f64) as f32;
    let last_window_mean = if online_last.is_empty() {
        mean
    } else {
        (online_last.iter().sum::<f32>() / online_last.len() as f32) as f32
    };
    // BLK-10: mean online CE over the FINAL 4 scheduled eval ticks; a run without any
    // completed tick cannot produce the boundary series and reports the stream mean
    // (documented fallback).
    let online_ce_final = if online_at_ticks.is_empty() {
        mean
    } else {
        let n = online_at_ticks.len().min(4);
        online_at_ticks[online_at_ticks.len() - n..].iter().sum::<f32>() / n as f32
    };
    let stuck_frac = if exec.wb_writes > 0 {
        exec.wb_changes as f64 / exec.wb_writes as f64
    } else {
        0.0
    };
    if !quiet {
        eprintln!(
            "train: tokens={target} online CE={mean:.6} last-window={last_window_mean:.6} H1={h1:.6} H2={h2:.6} births={births_t} prunes={prunes_t} noops={} state={:?} e_state={:.5} ||W_out||1={:.4} stuck-fraction={stuck_frac:.6}",
            exec.birth_limited_noops, exec.state, exec.e_state_ema, last_wout_l1,
        );
    }
    let rep = TrainReport {
        online_ce_mean: mean,
        online_ce_last_window: last_window_mean,
        eval_ticks,
        h1,
        h2,
        births: births_t,
        prunes: prunes_t,
        vram_computed: vram,
        online_ce_final,
        online_ce_at_ticks: online_at_ticks,
        escaped_sustained: escaped,
        escape_at,
        w_out_l1: last_wout_l1,
        wout_l1_at_ticks,
        stuck_frac,
        writes: exec.wb_writes,
        changes: exec.wb_changes,
        birth_limited_noops: exec.birth_limited_noops,
        state_matter: exec.state,
        struct_run_log,
        gpu_ce_series: Vec::new(), // the CPU route: its CEs live in the online series (no G13 accessor needed)
        gpu_batch_len_log: Vec::new(), // the CPU route: no GPU batches (G-T13 law)
        calibrated_theta: cfg.calibrated_theta.clone(), // §5.5 (wave D): the θ-source provenance
        save_every_snapshots: save_every_count,
        // ---- wave G2 (D-G2a): the two L1 rows distinguished (the audit's D-note).
        w_out_l1_at_escape,
        w_out_l1_rows,
        // ---- wave H1 (§4.7/D-VH-4): the ladder's outcome + the last-window instrument.
        ladder_rung: exec.weight_rung,
        ladder_w_gate_tick: exec.w_gate_tick,
        ladder_events,
        stuck_frac_last_window: last_stuck_window,
        // ---- wave H2 (§5.4): the young-matter posture echo (additive; flag-off 0/false).
        young_matter_armed_end: params.young.as_ref().map_or(false, |y| y.armed),
        young_matter_units_end: params.young.as_ref().map_or(0, |y| y.young_count()),
        young_matter_a_young: if params.young.as_ref().map_or(false, |y| y.armed) { crate::young::A_YOUNG } else { 0 },
        // ---- wave G2 (D-G2b/D-G2e): the §6.5 measured + computed cost rows.
        cost_measured: Some(measured),
        cost_rows: cost_rows_print,
        // ---- wave K (D-K-2/D-K-4): the measured-VRAM delta peak (the opt-in arm;
        // None = the session was not enabled — never a fake 0 on the default path).
        vram_peak_delta: if vram_probe_active { vram_probe.peak() } else { None },
    };
    let _ = cost_data; // the CLI rebuilds the block after the --save byte measurement
    (rep, params, exec)
}

/// P1 gate input (M-2): did the sustained escape complete within the first 2^21 training
/// tokens AND is ‖W_out‖₁ > 1e−2 BY THAT TICK (the §6.4 P1 law's "by that tick" arm;
/// D-G2a: `at_escape` is the AT-ESCAPE-TICK instrument read — the end-of-run `w_out_l1`
/// is NOT the gate-legal substitute; with `at_escape` absent (an older report or a run
/// without the escape) the guard falls back to the end-of-run read for
/// backwards-compatibility and discloses which read decided via the report's
/// `w_out_l1_rows` provenance).
pub fn p1_within_budget(escape_at: Option<u64>, w_out_l1: f32, at_escape: Option<f32>) -> bool {
    // THE "BY THAT TICK" READ (D-G2a): the at-escape-tick L1 when present; the
    // end-of-run fallback keeps pre-G2 callers working (they had no escape-tick read).
    let gate_l1 = at_escape.unwrap_or(w_out_l1);
    match escape_at {
        Some(at) => at <= (1u64 << 21) && gate_l1 > 1e-2,
        None => false,
    }
}

/// P2 A/B (§6.4 P2): two runs differing ONLY in the writeback rule (identical seeds).
/// Returns the BLK-10 metric pair: mean ONLINE CE over the final 4 eval ticks, plus the
/// measured (stuck_sr, writes, changed_sr, changed_rn) streaming instrumentation of the SR
/// and RN arms (the REAL probes; the arms are two independent TRAIN runs).
pub struct P2Result {
    pub online_sr: f32,
    pub online_rn: f32,
    /// BLK-10 series (the full online-CE-at-ticks vectors) for gate debugging/transparency.
    pub online_series_sr: Vec<f32>,
    pub online_series_rn: Vec<f32>,
    pub stuck_frac_sr: f64,
    pub stuck_frac_rn: f64,
    pub writes_sr: u64,
    pub writes_rn: u64,
    pub changes_sr: u64,
    pub changes_rn: u64,
}

pub fn p2_ab(cfg: &TrainCfg, corpus: &[u8], held_out: &[u8]) -> P2Result {
    let mut cfg_sr = cfg.clone();
    cfg_sr.rule = WritebackRule::SR;
    let (rep_sr, _p, _e) = train_stream(&cfg_sr, corpus, held_out, true);
    let mut cfg_rn = cfg.clone();
    cfg_rn.rule = WritebackRule::RN;
    let (rep_rn, _p2, _e2) = train_stream(&cfg_rn, corpus, held_out, true);
    P2Result {
        online_sr: rep_sr.online_ce_final,
        online_rn: rep_rn.online_ce_final,
        online_series_sr: rep_sr.online_ce_at_ticks,
        online_series_rn: rep_rn.online_ce_at_ticks,
        stuck_frac_sr: rep_sr.stuck_frac,
        stuck_frac_rn: rep_rn.stuck_frac,
        writes_sr: rep_sr.writes,
        writes_rn: rep_rn.writes,
        changes_sr: rep_sr.changes,
        changes_rn: rep_rn.changes,
    }
}

/// §2.2 online instrument one-step (decay 0.995; the canonical CE-window law). Kept as the
/// ONE instrument definition (used by tests); engine_step maintains the live copy.
pub fn ce_window_decay(prev: f32, new_ce: f32) -> f32 {
    if prev.is_nan() {
        new_ce
    } else {
        crate::engine::CE_DECAY * prev + (1.0 - crate::engine::CE_DECAY) * new_ce
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::Rung;
    use crate::vbytes::periodic_fixture;

    /// §2.2 instrument: the decay-0.995 CE window one-step (canonical online instrument).
    #[test]
    fn ce_window_decay_law() {
        assert_eq!(ce_window_decay(f32::NAN, 2.0), 2.0);
        assert!((ce_window_decay(4.0, 0.0) - 0.995 * 4.0).abs() < 6e-7);
    }

    /// BLK-1 pin: the engine must (a) fire mitosis exactly when all 6 conjuncts hold, and
    /// (b) set BOTH cooldowns to T_cool on every birth. (The structural tick's own tracker
    /// burn applies afterwards, so the observable post-tick value is T_cool − 1 — the pin
    /// is that the parent is locked out for a full cooldown, not that it re-splits.)
    #[test]
    fn mitosis_parent_and_child_cooldowns_tcool() {
        let mut sm = SplitMix64::new(0xB13);
        let mut params = Params::new(8, 2, Rung::R0, &mut sm);
        let mut exec = Exec::new(8, 10);
        let mut rng = ChaCha8::from_u64_seed(5);
        // parent: active, cooled-down 0, old enough (age ≥ A_MIN), dissonant; ONE free slot
        exec.mask_h[2] = false; // the free capacity (conjunct 6) — the future child
        exec.cooldown[1] = 0;
        exec.age[1 * 4] = crate::engine::A_MIN; // age_act family slot
        exec.d_act[1] = 0.5; // > θ_split (interim 0.05)
        // warmup satisfied: t_now = TWARM
        let (births, _prunes) =
            crate::engine::structural_tick(&mut params, &mut exec, 0.05, 0.01, crate::engine::TWARM, 7, &mut rng);
        assert_eq!(births, 1, "one qualifying parent must birth one child");
        // rule 5: BOTH the parent and the child received T_cool (observed post-burn; the
        // burn decrement of the same tick is included, so the value is TCOOL − 1)
        let t = crate::engine::TCOOL as i32 - 1; // set-then-burn within the same tick
        assert_eq!(exec.cooldown[1], t, "parent must receive T_cool (BLK-1b)");
        // the child is the ONLY slot that began the wave free (index 2)
        assert!(exec.mask_h[2], "the freed slot is the born child");
        assert_eq!(exec.cooldown[2], t, "child must receive T_cool");
        assert_eq!(exec.age[2 * 4], 1, "child age 0 at birth + this tick's tracker burn (≪ A_MIN)");
        // and the parent can NOT re-split next tick (the old defect)
        let (b2, _) =
            crate::engine::structural_tick(&mut params, &mut exec, 0.05, 0.01, crate::engine::TWARM, 7, &mut rng);
        assert_eq!(b2, 0, "parent on cooldown must not re-split at the next tick");
    }

    /// BLK-1 pin: with the pool exhausted, a qualifying gate is a LOGGED no-op with a
    /// persisted counter — never a silent empty loop.
    #[test]
    fn mitosis_pool_exhausted_is_logged_noop() {
        let mut sm = SplitMix64::new(0xB14);
        let mut params = Params::new(4, 2, Rung::R0, &mut sm);
        let mut exec = Exec::new(4, 10);
        let mut rng = ChaCha8::from_u64_seed(6);
        // ALL units active + qualified, pool empty (no free slot anywhere)
        for c in 0..4 {
            exec.mask_h[c] = true;
            exec.cooldown[c] = 0;
            exec.age[c * 4] = crate::engine::A_MIN;
            exec.d_act[c] = 0.5;
        }
        let before = exec.birth_limited_noops;
        let (births, _) =
            crate::engine::structural_tick(&mut params, &mut exec, 0.05, 0.01, crate::engine::TWARM, 7, &mut rng);
        assert_eq!(births, 0, "no capacity: zero births");
        assert_eq!(exec.birth_limited_noops, before + 1, "counter must increment (logged no-op)");
    }

    /// Wave-A pin (a) — the §5.2/§7 INIT LAW ("First instance: N_init = 256 of N_max = 512
    /// … half-capacity initialization convention scaled to each instance"): Exec::new
    /// activates EXACTLY the first N_max/2 units, leaving N_max/2 free §5.2 mitosis
    /// headroom slots (false = free). D-mask-init: for odd N_h the N_init = N_max/2 law
    /// floors (integer division) — the shipped interpretation is documented in
    /// src/model.rs Exec::new and this pin asserts it (nh = 11 ⇒ 5 active).
    #[test]
    fn init_law_half_capacity_n_init_is_n_max_over_2() {
        // config #1 geometry: 256/512 per the §7 knob table.
        let exec = Exec::new(512, 10);
        let n_active = exec.mask_h.iter().filter(|&&m| m).count();
        assert_eq!(exec.mask_h.len(), 512, "the mask spans the FULL N_max geometry (free slots included)");
        assert_eq!(n_active, 256, "config #1: N_init = 256 of N_max = 512 (§7)");
        for (i, &m) in exec.mask_h.iter().enumerate() {
            assert_eq!(m, i < 256, "free slots are the units ABOVE N_init (first 256 active)");
        }
        assert!(exec.mask_h[..256].iter().all(|&m| m), "the active prefix N_init = 256");
        assert!(exec.mask_h[256..].iter().all(|&m| !m), "the headroom suffix N_max − N_init = 256");
        // scaled instance + the odd-N_h D-mask-init floor
        for (nh, expect) in [(10usize, 5usize), (11, 5), (16, 8), (64, 32), (8192, 4096)] {
            let e = Exec::new(nh, 10);
            assert_eq!(e.mask_h.iter().filter(|&&m| m).count(), expect, "N_init == N_max/2 floor at nh={nh}");
            assert_eq!(e.mask_h.len(), nh, "mask length == N_max at nh={nh}");
            assert!(e.mask_h[..expect].iter().all(|&m| m) && e.mask_h[expect..].iter().all(|&m| !m),
                "prefix-active/suffix-free layout at nh={nh}");
        }
    }

    /// Wave-A pin (b) — the §5.2 birth-cap honesty law on a REAL RUN: growth headroom
    /// N_max − N_active is exactly the free-slot pool, and a plain real (CLI/driver)
    /// run MUST be able to spend it — the pre-wave-A all-true init made every real-run
    /// mitosis a logged no-op (N_init = N_max; task.md gap #1).
    ///
    /// FIXTURE HONESTY (D-mask-init): the engine's REAL cadence is age +1 per structural
    /// tick (every T_evo = 128 tokens; the tracker burn in engine::structural_tick) with
    /// A_MIN = 25,600 ⇒ the age conjunct legitimately opens at structural tick ≥ 25,601
    /// (~3.28M tokens) — far beyond any suite budget. The pin therefore runs the REAL
    /// crate train loop (fresh Params/Exec/Adam via Exec::new; NOTHING hand-edited:
    /// no mask_h write, no d_act write anywhere in this test) through t_warm and to
    /// structural tick #2 (the run's own age/cooldown/d_act tracker state drives every
    /// conjunct from tick #2 on; the run is exactly what a driver executes, only the
    /// 128-token learning stretches between structural events are elided — the sole
    /// disclosed compression, without which the scenario needs ~3.28M tokens/minutes
    /// of CPU; age itself is NEVER touched by hand). θ_split stays the shipped
    /// interim 0.05; no hand-forced d_act: every birth condition is the live engine's.
    #[test]
    fn real_run_mitosis_no_hand_edited_mask_half_capacity_birth() {
        use crate::engine::{engine_step, structural_tick, A_MIN, TEVO, TWARM};
        let nh = 12usize; // N_init = 6 active, 6 free pool slots (the §5.2 headroom)
        let cfg = TrainCfg {
            nh,
            slab: 4,
            rung: Rung::R0,
            eval_shift: 7,
            max_tokens: 64, // the real prefix: ONE structural tick, below t_warm (no event)
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = periodic_fixture(4096, b"abcabx");
        let held = periodic_fixture(2048, b"abc");
        let (rep, mut params, mut exec) = train_stream(&cfg, &corpus, &held, true);
        // The REAL-run prefix: no structural event fired below t_warm, so the Exec's
        // mask is UNTOUCHED by any structural machinery — the init law's N_init = 6.
        let n_init = nh / 2;
        assert_eq!(rep.births, 0, "the prefix real run is below t_warm: no event may fire");
        assert_eq!(rep.birth_limited_noops, 0);
        assert_eq!(rep.prunes, 0, "warm+age conjuncts keep §5.3 silent on a fresh model too");
        assert_eq!(exec.mask_h.iter().filter(|&&m| m).count(), n_init, "the REAL run carries the init law into streaming: N_init = N_max/2");

        // ---- continue the SAME real run past t_warm (the §5.2 warmup conjunct) with
        // NO tracker edits; the run's own d_act/cooldown/age state + the free pool
        // decide every subsequent structural event.
        let mut sm = SplitMix64::new(cfg.seed);
        let mut adam = AdamMoments::new(param_count(nh));
        let step_rng = &mut ChaCha8::from_u64_seed(cfg.seed ^ 0x5A5A_5A5A_5A5A_5A5A);
        let struct_salt = sm.next();
        let mut online: Vec<f32> = Vec::new();

        // 1) the learning stretch from the prefix's end to t_warm at the TRUE 128-token
        //    cadence (the driver's own structural-tick loop: 512 pre-warm no-op events,
        //    each burning the trackers per the §5.1 per-tick law).
        for t in 64..TWARM as usize {
            let ce = engine_step(
                &mut params, &mut exec, &mut adam, cfg.rule, cfg.softcap,
                cfg.eta_core, cfg.eta_out_factor, corpus[t % corpus.len()],
                corpus[(t + 1) % corpus.len()], (t as u64) + 1, step_rng,
            );
            online.push(ce);
            if (t + 1) % TEVO as usize == 0 {
                let noops_before = exec.birth_limited_noops;
                let (b, p_) = structural_tick(&mut params, &mut exec, cfg.theta_split, cfg.theta_prune, (t + 1) as u64, struct_salt, step_rng);
                if b > 0 || p_ > 0 || exec.birth_limited_noops > noops_before {
                    exec.interrupts += 1;
                    exec.r_gate_tick = 0;
                }
            }
        }
        // 2) the FIRST structural tick past t_warm (the 564th overall): every conjunct except
        //    age must hold on some unit (d_act ≫ θ_split on this fixture) — the event
        //    is a no-op on the (2)-(5) conjuncts' age arm, burning the trackers once.
        //    From here the cadence compresses to PER-EVENT (the disclosed elision):
        let mut births = 0u64;
        for t in TWARM as usize..TWARM as usize + TEVO as usize {
            let ce = engine_step(
                &mut params, &mut exec, &mut adam, cfg.rule, cfg.softcap,
                cfg.eta_core, cfg.eta_out_factor, corpus[t % corpus.len()],
                corpus[(t + 1) % corpus.len()], (t as u64) + 1, step_rng,
            );
            online.push(ce);
            if (t + 1) % TEVO as usize == 0 {
                let noops_before = exec.birth_limited_noops;
                let (b, p_) = structural_tick(&mut params, &mut exec, cfg.theta_split, cfg.theta_prune, (t + 1) as u64, struct_salt, step_rng);
                if b > 0 || p_ > 0 || exec.birth_limited_noops > noops_before {
                    exec.interrupts += 1;
                    exec.r_gate_tick = 0;
                }
                births += b as u64;
                assert_eq!(p_, 0, "age conjunct (A_MIN per-TICK burn) keeps §5.3 silent this early");
                assert_eq!(
                    exec.birth_limited_noops - noops_before,
                    0,
                    "free pool (N_max − N_init = {n_init} slots): the §5.2 gate cannot be birth-limited"
                );
                break;
            }
        }
        // 3) then per-event age burns (ONE per structural event — the engine's own §5.1
        //    tracker-burn cadence, which D-struct-burn restored to fire on EVERY warm
        //    event): the run's eldest unit crosses A_MIN at ≈ the 25,601st structural
        //    event and §5.2 fires with zero hand edits.
        let mut tick = (TWARM as u64 / TEVO as u64) + 1; // overall tick counter (events, incl. t < t_warm ones)
        let mut cooldown_age = 0u64;
        for _ in 0..A_MIN as u64 + 2 {
            tick += 1;
            let noops_before = exec.birth_limited_noops;
            let (b, p_) = structural_tick(&mut params, &mut exec, cfg.theta_split, cfg.theta_prune, tick * TEVO, struct_salt, step_rng);
            if b > 0 || p_ > 0 || exec.birth_limited_noops > noops_before {
                exec.interrupts += 1;
                exec.r_gate_tick = 0;
            }
            births += b as u64;
            cooldown_age += 1;
            assert_eq!(p_, 0, "§5.3 must stay silent while the dissonance conjunct holds");
            assert!(
                exec.birth_limited_noops == noops_before,
                "the half-capacity pool must have headroom for every wave (N_init = {n_init} of 12)"
            );
            if b > 0 {
                break; // THE REAL-RUN BIRTH: nobody set age/cooldown/mask/d_act by hand
            }
            if cooldown_age > A_MIN as u64 + 2 {
                panic!("no birth within the age horizon: the headroom law did not restore §5.2 growth (D-mask-init: real-cadence horizon is A_MIN ticks; see the doc comment)");
            }
            assert_eq!(
                exec.mask_h.iter().filter(|&&m| m).count(),
                n_init,
                "before the maturity event the mask holds at N_init (no structural writer)"
            );
        }
        // NON-VACUITY + the birth's §5.2 law shape:
        assert!(births >= 1, "the real-run mitosis had to fire on a plain stream (N_init = {n_init} active of {nh})");
        let final_active = exec.mask_h.iter().filter(|&&m| m).count();
        assert_eq!(final_active, n_init + births as usize, "every birth consumed exactly its free slot (post-wave headroom = N_max − N_active, exactly)");
        // rule 5: BOTH cooldowns engaged (parent + child; the burn decrements by 1 here):
        // exactly 2 × births units carry T_cool − 1 after the event (this fixture's wave
        // birthed every free slot at once — six qualified parents, six births — which is
        // the §5.2 "exactly one full mitosis wave" shape at the small fixture).
        assert_eq!(
            exec.cooldown.iter().filter(|&&c| c == (crate::engine::TCOOL - 1) as i32).count() as u64,
            2 * births,
            "parent AND child of EVERY birth carry T_cool (post-burn T_cool − 1)"
        );
        // child posture: the born child (a mask-initialized FREE slot, now active) received
        // the state clone + T_cool and its age burns with this event (started 0; never
        // hand-set). The parent's rows were jittered/partitioned by the mitosis machinery.
        let born_child = (0..nh).find(|&c| c >= n_init && exec.mask_h[c] && exec.cooldown[c] == (crate::engine::TCOOL - 1) as i32);
        assert!(born_child.is_some(), "a birth initialized a free headroom slot (the §5.2 child posture)");
        assert!(exec.age[born_child.unwrap() * 4] >= 1, "the born child's own age burn ran (started 0)");
        // and the (unlearned-horizon) online instrument still works on the continued stream
        assert!(!online.is_empty() && online.iter().all(|c| c.is_finite()), "online CE stays finite through the whole real-run continuation");
    }

    /// BLK-2 — §6.4 P0 law: two independent train runs (fresh Params/Exec/Adam instances,
    /// identically reseeded) through the crate's TRAIN path produce bit-identical
    /// (a) eval-tick CE values, (b) H1, H2 references, (c) machine-summed online-at-tick
    /// tables. The reference inputs (H1/H2) are recomputed from the same held-out bytes.
    /// (Note: held-out must exceed the 2^12 global burn-in + ≥1 window, or every tick is
    /// burn-in-masked NaN and the pin is vacuous.)
    #[test]
    fn p0_two_independent_runs_bit_identical() {
        let corpus = periodic_fixture(8192, b"abcabx");
        let held = periodic_fixture(8192, b"abc"); // 8 KiB total: ticks past burn-in 4 KiB
        let cfg = TrainCfg {
            nh: 24,
            slab: 8,
            rung: Rung::R0,
            eval_shift: 9,
            max_tokens: 6144, // 12 ticks of 512 B; cursor reaches 6144 > burn-in 4096
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let (r1, _, _) = train_stream(&cfg, &corpus, &held, true);
        let (r2, _, _) = train_stream(&cfg, &corpus, &held, true);
        // eval tick CE values bit-identical
        assert_eq!(r1.eval_ticks.len(), r2.eval_ticks.len());
        for (a, b) in r1.eval_ticks.iter().zip(r2.eval_ticks.iter()) {
            assert_eq!(a.ce.to_bits(), b.ce.to_bits(), "eval tick CE bits");
        }
        // H1, H2 references identical (recomputed, then compared)
        let h1 = crate::vbytes::h1_unigram(&held);
        let h2 = crate::vbytes::h2_bigram(&held);
        assert_eq!(h1.to_bits(), r1.h1.to_bits());
        assert_eq!(h2.to_bits(), r1.h2.to_bits());
        // machine-summed tables (online-at-ticks)
        assert_eq!(r1.online_ce_at_ticks.len(), r2.online_ce_at_ticks.len());
        let sum_bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(sum_bits(&r1.online_ce_at_ticks), sum_bits(&r2.online_ce_at_ticks));
        // and the P0 gate row agrees
        let row = crate::gates::p0_diagnostics(
            &r1.eval_ticks.iter().map(|t| t.ce).collect::<Vec<f32>>(),
            &r2.eval_ticks.iter().map(|t| t.ce).collect::<Vec<f32>>(),
            h1,
            h2,
        );
        assert!(row.pass);
        // D1 (BLK-4) divergence detector, NaN-aware: compare NaN-ness FIRST and bit-compare
        // only when BOTH arms are non-NaN — a both-arms-NaN pair is the SAME observation
        // (a guaranteed §6.2 burn-in pair), a one-NaN-one-not pair is divergence. (The old
        // form counted NaN==NaN as "diverged", firing on every burn-in pair — a tautology.)
        let tick_same = |a: f32, b: f32| -> bool {
            match (a.is_nan(), b.is_nan()) {
                (true, true) => true,
                (true, false) | (false, true) => false,
                (false, false) => a.to_bits() == b.to_bits(),
            }
        };
        // nonvacuity, strengthened to BOTH arms: the fixture must produce post-burn-in
        // (non-NaN) ticks in each arm, or only NaN-ness mismatches could ever be detected.
        let nonvacuous = r1
            .eval_ticks
            .iter()
            .zip(r2.eval_ticks.iter())
            .any(|(a, b)| !a.ce.is_nan() && !b.ce.is_nan());
        assert!(nonvacuous, "P0 probe fixture must produce non-NaN ticks in BOTH arms (burn-in exceeded)");
        // the comparator can FAIL, and for a REAL reason: a different seed flows through the
        // SplitMix64 init AND the ChaCha8 step chain, so at least one post-burn-in tick's
        // CE must differ AT THE BIT LEVEL between arm 1 and the different-seed arm 3.
        let cfg2 = TrainCfg { seed: cfg.seed + 1, ..cfg.clone() };
        let (r3, _, _) = train_stream(&cfg2, &corpus, &held, true);
        let diverged = r1
            .eval_ticks
            .iter()
            .zip(r3.eval_ticks.iter())
            .any(|(a, b)| !tick_same(a.ce, b.ce));
        let bit_diverged_nonnan = r1
            .eval_ticks
            .iter()
            .zip(r3.eval_ticks.iter())
            .any(|(a, b)| !a.ce.is_nan() && !b.ce.is_nan() && a.ce.to_bits() != b.ce.to_bits());
        assert!(
            bit_diverged_nonnan && diverged,
            "different seeds must produce a bit-level CE divergence on a non-NaN tick (P0 can fail)"
        );
        // airtightness: the comparator is NOT NaN-only-driven — on the same-seed arms a
        // non-NaN pair with EQUAL bits must exist (the comparator's (false,false) arm decides
        // "same" through bit equality at least once), and the same-seed tables must be
        // "same" under the NaN-aware comparator (not accidentally NaN-everywhere).
        let bits_equal_nonnan = r1
            .eval_ticks
            .iter()
            .zip(r2.eval_ticks.iter())
            .any(|(a, b)| !a.ce.is_nan() && !b.ce.is_nan() && a.ce.to_bits() == b.ce.to_bits());
        assert!(
            bits_equal_nonnan,
            "comparator must decide at least one pair via bit equality (not NaN-only)"
        );
        assert!(
            r1.eval_ticks.iter().zip(r2.eval_ticks.iter()).all(|(a, b)| tick_same(a.ce, b.ce)),
            "same-seed arms must be 'same' under the NaN-aware comparator"
        );
    }

    /// BLK-3/BLK-10 — §6.4 P2 law: SR vs RN over the final-4-tick online metric + measured
    /// stuck fractions; the gate predicate uses the BLK-10 series (can pass or fail).
    /// (held-out sized > burn-in + window, see the P0 note.)
    #[test]
    fn p2_predicate_on_real_probe() {
        let cfg = TrainCfg {
            nh: 24,
            slab: 8,
            rung: Rung::R0,
            eval_shift: 9,
            max_tokens: 2048,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = periodic_fixture(4096, b"abcabx");
        let held = periodic_fixture(8192, b"abc");
        let res = p2_ab(&cfg, &corpus, &held);
        // the probes are real: SR arm's stuck fraction must be measurable
        assert!(res.writes_sr > 0 && res.writes_rn > 0, "both arms must write matter");
        assert!(res.stuck_frac_sr.is_finite() && res.stuck_frac_rn.is_finite());
        let row = crate::gates::p2_sr_vs_rn(res.online_sr, res.online_rn, res.stuck_frac_sr, res.stuck_frac_rn);
        // the metric series must be the boundary series (BLK-10): non-NaN
        assert!(!row.detail.is_empty());
        // the P2 row must be recomputable from the boundary series directly
        let last4 = |v: &[f32]| -> f32 {
            let n = v.len().min(4);
            v[v.len() - n..].iter().sum::<f32>() / n.max(1) as f32
        };
        assert_eq!(last4(&res.online_series_sr.to_vec()).to_bits(), res.online_sr.to_bits());
    }

    /// BLK-9 pin: the R_gate revert path — a synthetic ē_state spike lowers the rung by one.
    /// (wave H1 note: `weight_stable = true` keeps the pre-wave promotion semantics on the
    /// pins that predate the §4.4 coupling — the coupling's own pins live below.)
    #[test]
    fn r_gate_revert_on_estate_spike() {
        let mut exec = Exec::new(8, 10);
        exec.state = crate::state_matter::StateMatter::Fp16Sr;
        exec.e_state_ema = 0.06; // > §4.4's 0.05 budget (synthetic spike)
        let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 1.0, None, None, true, true);
        assert_eq!(ev, crate::r_gate::RGateEvent::RevertEState);
        assert_eq!(exec.state, crate::state_matter::StateMatter::Fp32, "one rung down");
        assert_eq!(exec.r_gate_tick, 0);
    }

    /// BLK-9 pin: 16 clean scheduled ticks at stable weights promote EXACTLY one rung.
    /// (wave H1: the pinned promotion path now carries `weight_stable = true` — the
    /// pre-coupling semantics the pre-wave suite pinned; the COUPLING's own pins —
    /// blocked/satisfied arms at the state gate — live in the wave-H1 block below.)
    #[test]
    fn r_gate_promote_after_window() {
        let mut exec = Exec::new(8, 10);
        // G-CE reference = 1.0; in-window prevs stay ≤ 1.02 (within the +2 % budget)
        let r0: f64 = 1.0;
        for i in 0..16 {
            let prev = 1.0 + 0.01; // +1 %: inside the G-CE budget, but nonzero for realism
            let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 1.01, Some(prev), Some(r0), true, true);
            if i < 15 {
                assert_eq!(ev, crate::r_gate::RGateEvent::None);
            } else {
                assert_eq!(ev, crate::r_gate::RGateEvent::Promote);
            }
        }
        assert_eq!(exec.state, crate::state_matter::StateMatter::Fp16Sr);
        // an interrupt resets the window: 15 more ticks must NOT promote again
        exec.r_gate_tick = 0;
        for _i in 0..15 {
            crate::r_gate::r_gate_tick(&mut exec, 1.01, Some(1.01), Some(r0 * 2.0), true, true);
        }
        assert_eq!(exec.r_gate_tick, 15);
        // a G-CE breach (prev > ref × 1.02) restarts the window
        let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 3.0, Some(3.0), Some(r0), true, true);
        assert_eq!(ev, crate::r_gate::RGateEvent::GCERestart);
        assert_eq!(exec.r_gate_tick, 0);
    }

    /// BLK-10 pin: the report carries the online-CE-at-ticks series and the final-4 mean.
    /// (held-out sized > burn-in + window, see the P0 note.)
    #[test]
    fn train_report_carries_online_ce_at_ticks() {
        let cfg = TrainCfg {
            nh: 24,
            slab: 8,
            rung: Rung::R0,
            eval_shift: 9,
            max_tokens: 2048,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = periodic_fixture(4096, b"abcabx");
        let held = periodic_fixture(8192, b"abc");
        let (rep, _, _) = train_stream(&cfg, &corpus, &held, true);
        assert_eq!(rep.online_ce_at_ticks.len(), rep.eval_ticks.len());
        assert_eq!(rep.wout_l1_at_ticks.len(), rep.eval_ticks.len());
        let n = rep.online_ce_at_ticks.len().min(4);
        let expect: f32 =
            rep.online_ce_at_ticks[rep.online_ce_at_ticks.len() - n..].iter().sum::<f32>() / n as f32;
        assert_eq!(expect.to_bits(), rep.online_ce_final.to_bits());
    }

    /// D5 (§5.2) pin: EVERY structural tick appends ONE compact counter line to the run
    /// log (two structural ticks → two lines; the cum counter is cumulative and matches
    /// the persisted aggregate). The demo run is far below t_warm, so its §5.2 counters
    /// are 0; the nonzero encoding is pinned via struct_tick_log_line directly.
    #[test]
    fn struct_run_log_two_ticks_cumulative() {
        let cfg = TrainCfg {
            nh: 8,
            slab: 2,
            eval_shift: 12,
            max_tokens: 256, // exactly two T_evo = 128-token structural ticks
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = periodic_fixture(1024, b"ab");
        let held = periodic_fixture(4096, b"a");
        let (rep, _, _) = train_stream(&cfg, &corpus, &held, true);
        assert_eq!(rep.struct_run_log.len(), 2, "two structural ticks → two run-log lines");
        assert_eq!(rep.struct_run_log[0], "tick=1 births=0 prunes=0 noop_pool=0 cum_noops=0");
        assert_eq!(rep.struct_run_log[1], "tick=2 births=0 prunes=0 noop_pool=0 cum_noops=0");
        let cum = |l: &str| -> u64 { l.split("cum_noops=").nth(1).unwrap_or("0").parse().unwrap_or(0) };
        assert!(cum(&rep.struct_run_log[1]) >= cum(&rep.struct_run_log[0]), "counter cumulative");
        assert_eq!(
            cum(&rep.struct_run_log[1]),
            rep.birth_limited_noops,
            "the log's final cum equals the run's persisted aggregate counter"
        );
        assert_eq!(
            struct_tick_log_line(3, 2, 1, 1, 5),
            "tick=3 births=2 prunes=1 noop_pool=1 cum_noops=5"
        );
    }

    // =====================================================================
    // WAVE H1 (§4.7): the weight-matter ladder driver pins (the D-VH registry
    // lives in src/ladder.rs; the module-level law pins live there, these are
    // the DRIVER-level pins: wiring, the shared reset sites, the report echo).
    // =====================================================================

    /// The ladder drives at every scheduled eval tick: the counters accrue together
    /// with the state gate's (D-VH-2/D-VH-10 shape), the golden-profile-shaped small
    /// run shows ZERO ladder events (a sub-16-tick run cannot reach a gate; the
    /// STEP-0 savefile-hash pin in tests/cli_ladder.rs closes the byte proof), and
    /// the report carries the ladder's outcome fields (additive wave-H1 shape).
    #[test]
    fn ladder_driver_wiring_counts_ticks_and_reports_fields() {
        let cfg = TrainCfg {
            nh: 12,
            slab: 4,
            eval_shift: 7,
            max_tokens: 1024, // 8 scheduled eval ticks of 128 B (8 < 16: no gate)
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = periodic_fixture(4096, b"abcabx");
        let held = periodic_fixture(2048, b"abc");
        let (rep, params, e) = train_stream(&cfg, &corpus, &held, true);
        // the run had exactly 8 eval ticks and no interrupts: the two windows count
        // the SAME ticks (D-VH-2/D-VH-10 shape; the state gate's auto arm is off here)
        assert_eq!(rep.eval_ticks.len(), 8);
        assert_eq!(e.w_gate_tick, 8, "the ladder's window accrued 8 in-run ticks");
        assert_eq!(e.weight_rung, Rung::R0, "no ladder event on a sub-16-tick run");
        assert!(!e.w_ref_realized);
        assert!(e.w_gce_ref.is_some(), "the candidacy reference armed at the first tick (D-VH-7)");
        assert!(e.w_r0_ref.is_some(), "the R0-ablation reference armed (D-VH-5)");
        assert_eq!(params.w_hv.rung, Rung::R0, "the matter stayed at R0");
        assert_eq!(params.w_out.rung, Rung::R0, "the readout untouched (D-VH-1)");
        // the report echo (additive fields; the pre-wave rows are untouched)
        assert_eq!(rep.ladder_rung, Rung::R0);
        assert_eq!(rep.ladder_w_gate_tick, 8);
        assert_eq!(rep.ladder_events, 0, "blocks/reports of a counting window are not events");
        assert!(
            !rep.struct_run_log.iter().any(|l| l.contains("weight ladder")),
            "no ladder line fired on a gate-less run (the STEP-0 byte law)"
        );
        // the D-VH-4 instrument: the last window's stuck fraction measured from the
        // sweep deltas — a finite measured ratio in [0, 1] (this run has 8 windows, so
        // the last window is ONE interval of the run's writeback sweep, not the
        // cumulative 9.4%-class value; the exactness of the measurement itself is
        // pinned at the module level by the driven ladder arms).
        assert!(rep.stuck_frac_last_window.is_finite() && rep.stuck_frac_last_window > 0.0
            && rep.stuck_frac_last_window <= 1.0,
            "the last-window stuck measurement is a real measured ratio: {}", rep.stuck_frac_last_window);
    }

    /// The D-VH-4 streaming measurement's EXACTNESS law: at a run with exactly ONE
    /// scheduled tick the interval == the whole run's sweep, so the last-window value
    /// equals the run-level stuck_frac bit-for-bit (both ratios over the same
    /// writes/changes integers).
    #[test]
    fn stuck_frac_last_window_equals_run_level_on_a_single_window() {
        let cfg = TrainCfg {
            nh: 8,
            slab: 2,
            eval_shift: 9,    // W_eval = 512 B: ONE boundary inside 512 tokens
            max_tokens: 512,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = periodic_fixture(4096, b"abcabx");
        let held = periodic_fixture(4096, b"abc");
        let (rep, _p, _e) = train_stream(&cfg, &corpus, &held, true);
        assert_eq!(rep.eval_ticks.len(), 1, "exactly one scheduled tick (held-out bounded)");
        assert!(rep.writes > 0, "the sweep is real (the deltas are over live counters)");
        assert_eq!(rep.stuck_frac_last_window.to_bits(), rep.stuck_frac.to_bits(),
            "one window = the whole run's sweep: the measured last-window ratio == the run-level ratio (bit-exact)");
    }

    /// D-VH-10: the W counter resets at EXACTLY the sites the r_gate counter resets.
    /// Driven at the driver's own interrupt arms: (a) the --state-rung manual override
    /// (both zeroed pre-loop), (b) the resume-point --reset-trackers reset, (c) the
    /// resume-point --reset-rates arm, (d) a structural fire (mitosis at a forced-open
    /// gate) zeroes both. Each arm hand-seeds nonzero counters and asserts the ZERO.
    #[test]
    fn ladder_counter_resets_at_every_shared_interrupt_site() {
        // (a) the --state-rung manual override pre-loop (the interrupt is the override)
        {
            // the driver's override arm: a cold run with the override + ZERO streamed
            // tokens (the loop body never runs) — the counters the driver reset are the
            // site's law, asserted on the returned exec.
            let cfg = TrainCfg {
                nh: 8,
                slab: 2,
                eval_shift: 20, // no eval boundaries: the counters survive the run
                max_tokens: 0,  // zero tokens: the loop body never runs
                state_rung_auto: false,
                state_rung_override: Some(StateMatter::Fp16Sr),
                ..TrainCfg::default()
            };
            let corpus = periodic_fixture(4096, b"ab");
            let (_rep, _p, e2) = train_stream(&cfg, &corpus, &[], true);
            assert_eq!(e2.r_gate_tick, 0, "the --state-rung override reset the state window");
            assert_eq!(e2.w_gate_tick, 0, "the --state-rung override reset the WEIGHT window too (D-VH-10)");
            assert_eq!(e2.state, StateMatter::Fp16Sr, "the override's own law (the posture applied)");
        }
        // (b) the resume-point --reset-trackers reset (hand-seeded counters on the load)
        {
            let mut sm = SplitMix64::new(0x11);
            let mut params = Params::new(8, 2, Rung::R0, &mut sm);
            params.seed_input_rows(&mut sm, 0.05);
            let mut e = Exec::new(8, 10);
            e.w_gate_tick = 9;
            e.r_gate_tick = 9;
            let meta = crate::savefile::EvalMeta { heldout_start: 0, eval_shift: 20, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
            let corpus = periodic_fixture(4096, b"ab");
            let cfg = TrainCfg {
                nh: 8, slab: 2, eval_shift: 20, max_tokens: 0, state_rung_auto: false,
                reset_trackers: true,
                ..TrainCfg::default()
            };
            let (_rep, _p, e2) = train_stream_g(&cfg, &corpus, &[], true, None, None,
                Some((params, e, meta)));
            assert_eq!(e2.r_gate_tick, 0, "--reset-trackers: the load-point reset (the state window)");
            assert_eq!(e2.w_gate_tick, 0, "--reset-trackers: the load-point reset (the WEIGHT window, D-VH-10)");
            assert_eq!(e2.interrupts, 1, "the logged interrupt");
        }
        // (c) the resume-point --reset-rates arm (the same shared law)
        {
            let mut sm = SplitMix64::new(0x12);
            let mut params = Params::new(8, 2, Rung::R0, &mut sm);
            params.seed_input_rows(&mut sm, 0.05);
            let mut e = Exec::new(8, 10);
            e.w_gate_tick = 3;
            e.r_gate_tick = 4;
            let meta = crate::savefile::EvalMeta { heldout_start: 0, eval_shift: 20, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
            let corpus = periodic_fixture(4096, b"ab");
            let cfg = TrainCfg {
                nh: 8, slab: 2, eval_shift: 20, max_tokens: 0, state_rung_auto: false,
                reset_rates: true,
                ..TrainCfg::default()
            };
            let (_rep, _p, e2) = train_stream_g(&cfg, &corpus, &[], true, None, None,
                Some((params, e, meta)));
            assert_eq!((e2.r_gate_tick, e2.w_gate_tick), (0, 0), "--reset-rates: the load-point interrupt resets BOTH timers");
        }
        // (d) a structural fire: an open growth gate births at the SECOND tick — both
        // counters land ZERO (the event's reset is the last write).
        {
            let cfg = TrainCfg {
                nh: 8,
                slab: 2,
                eval_shift: 20,
                max_tokens: 256, // TWO structural ticks (128, 256): tick 1 fires the warmup-override
                state_rung_auto: false, // interrupt; tick 2 fires a REAL mitosis (age ≥ 1 post-burn)
                warmup: 128,     // the override's boundary = 128 (the §A.1 re-derivation row)
                age_min: 1,
                theta_split: -1.0, // every active unit qualifies (the mitosis fires at tick 2)
                ..TrainCfg::default()
            };
            let corpus = periodic_fixture(4096, b"abcdefg");
            let (rep, _p, e) = train_stream(&cfg, &corpus, &[], true);
            assert!(rep.births >= 1, "tick 2 fired a real §5.2 mitosis (age re-burned ≥ 1, θ trivially open): {:?}",
                rep.struct_run_log);
            assert!(rep.struct_run_log.iter().any(|l| l.starts_with("warmup_override=t128")),
                "the warmup-override interrupt fired at tick 1");
            assert_eq!((e.r_gate_tick, e.w_gate_tick), (0, 0),
                "the structural tick's interrupts (the fire + the warmup override) reset BOTH gate timers");
        }
    }

    /// The §4.7/D-VH-8 CLI-priority law, lib-side: a forced-R1 START run (no in-run R0
    /// ablation reference) keeps its rung and REFUSES the R1→R2 climb loudly at the
    /// first completed window (once per continuous stretch); the run completes
    /// lawfully (the refusal is a log line, never a crash/exit).
    #[test]
    fn forced_r1_start_refuses_r1_to_r2_climb_in_run() {
        let cfg = TrainCfg {
            rung: Rung::R1, // --force-rung R1's effect on the start rung (cfg.rung)
            force_rung: true,
            nh: 8,
            slab: 4,
            eval_shift: 5,    // 32 B/tick: 20 ticks inside 700 tokens (the window completes)
            max_tokens: 700,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let corpus = periodic_fixture(2048, b"abcabx");
        let held = periodic_fixture(2048, b"abc");
        let (rep, params, e) = train_stream(&cfg, &corpus, &held, true);
        assert_eq!(e.weight_rung, Rung::R1, "the forced START rung stands (no climb without the R0 reference)");
        assert_eq!(params.w_hv.rung, Rung::R1);
        assert_eq!(params.w_hv.rung, Rung::R1, "TWn unreachable: the climb was refused");
        assert!(rep.ladder_events == 0, "the refusal is a log line, not an event");
        assert!(
            rep.struct_run_log.iter().any(|l| l.contains("R1→R2 REFUSED") && l.contains("R0 ablation reference; not decidable in-run")),
            "the D-VH-5 loud refusal in the run log: {:?}",
            rep.struct_run_log.iter().filter(|l| l.contains("REFUSED")).collect::<Vec<_>>()
        );
        // the dedup law: the refusal logged ONCE per continuous stretch (20 ticks would
        // re-hit the refusal at every completed window — the log carries exactly one).
        assert_eq!(
            rep.struct_run_log.iter().filter(|l| l.contains("R1→R2 REFUSED")).count(),
            1,
            "the once-per-stretch dedup (the driver's block-line law)"
        );
        // the run's report shows the R1 ladder posture
        assert_eq!(rep.ladder_rung, Rung::R1);
    }

    /// The D-VH-9 savefile compat law, driven through the REAL resume path: a realized
    /// R1 savefile (section [6]'s WLAD tail: window + realized + both references as
    /// exact f64 bits) resumes AT R1 with the tail's state — and the R1→R2 climb is
    /// REFUSED for the resumed run when the persisted R0 reference is None (the honest
    /// not-decidable-in-run semantics; D-VH-5/9). The default-path (pre-wave) saves
    /// carry no tail: a resumed no-event engine restarts the window conservatively.
    #[test]
    fn savefile_ladder_state_roundtrip_and_warm_resume_continuation() {
        use crate::u::f16_to_f32;
        // ---- the realized R1 savefile: params at R1 + exec realized (w=7, refs armed)
        let mut sm = SplitMix64::new(0x51EED9);
        let mut params = Params::new(8, 2, Rung::R1, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
        let mut exec = Exec::new(8, 10);
        exec.weight_rung = Rung::R1;
        exec.w_ref_realized = true;
        exec.w_gate_tick = 7;
        exec.w_gce_ref = Some(1.25);
        exec.w_r0_ref = Some(0.75);
        let meta = crate::savefile::EvalMeta { heldout_start: 0, eval_shift: 10, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
        let bytes = crate::savefile::save(&params, &exec, &meta, &AdamMoments::new(param_count(8)));
        let (p2, e2, _m2) = crate::savefile::load(&bytes).expect("the realized R1 file loads");
        // the ladder state rounded through the WLAD tail (D-VH-9's exact f64 bits)
        assert_eq!((p2.w_hv.rung, e2.weight_rung), (Rung::R1, Rung::R1));
        assert!(e2.w_ref_realized, "the realized bit rode the tail");
        assert_eq!(e2.w_gate_tick, 7, "the window count rode the tail");
        assert_eq!(e2.w_gce_ref, Some(1.25), "the carried G-CE reference, exact bits");
        assert_eq!(e2.w_r0_ref, Some(0.75), "the carried R0-ablation reference, exact bits");
        // the DEFAULT-path byte law (D-VH-9): a no-event save has NO tail — populating
        // the un-realized ladder state changes NO bytes (the pre-wave layout for any
        // run that never promoted).
        let mut sm2 = SplitMix64::new(0x51EEDA);
        let mut params2 = Params::new(8, 2, Rung::R0, &mut sm2);
        params2.seed_input_rows(&mut sm2, 0.05);
        let mut exec_plain = Exec::new(8, 10);
        exec_plain.w_gate_tick = 9;
        exec_plain.w_gce_ref = Some(2.5);
        exec_plain.w_r0_ref = Some(0.5);
        let bytes_plain = crate::savefile::save(&params2, &exec_plain, &meta, &AdamMoments::new(param_count(8)));
        // bytes_plain vs bytes_default: byte-identical
        let exec_default = Exec::new(8, 10);
        let bytes_default = crate::savefile::save(&params2, &exec_default, &meta, &AdamMoments::new(param_count(8)));
        assert_eq!(bytes_plain, bytes_default,
            "an un-realized run's savefile bytes are the pre-wave layout (the D-VH-9 compat law; the STEP-0 hash pin closes it end-to-end)");
        // a rung-mismatched tail (realized + R0) loads with the realized bit cleared
        // (the loader guard: realized is impossible at the bottom rung)
        let mut exec_bad = exec_plain.clone();
        exec_bad.w_ref_realized = true;
        exec_bad.weight_rung = Rung::R0;
        let bytes_bad = crate::savefile::save(&params2, &exec_bad, &meta, &AdamMoments::new(param_count(8)));
        let (_p3, e3, _m3) = crate::savefile::load(&bytes_bad).expect("the R0 tail file loads");
        assert!(!e3.w_ref_realized, "the loader guard: realized is impossible at R0");
        // ---- the warm resume CONTINUES the ladder state (the driver splice)
        let corpus = periodic_fixture(2048, b"abc");
        let cfg = TrainCfg {
            nh: 8,
            slab: 2,
            eval_shift: 10,
            max_tokens: 128,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let (rep, _p4, e4) = train_stream_g(&cfg, &corpus, &[], true, None, None,
            Some((p2, e2, meta)));
        assert_eq!(e4.weight_rung, Rung::R1, "the resumed run stands at the savefile's rung");
        assert!(e4.w_ref_realized, "the realized posture carried through the resume");
        // the ladder state CONTINUED: the persisted count 7 + the resumed run's own
        // eval ticks (128 tokens at W_eval 1024 → no new tick here; the count stays 7)
        assert_eq!(e4.w_gate_tick, 7, "the persisted window count survived the resume");
        // the persisted CARRIED references rode the tail into the resumed run (exact bits)
        assert_eq!(e4.w_gce_ref, Some(1.25), "the persisted G-CE reference");
        assert_eq!(e4.w_r0_ref, Some(0.75), "the persisted R0-ablation reference");
        assert_eq!(rep.ladder_rung, Rung::R1, "the report's ladder outcome = the resumed rung");
        let _ = f16_to_f32(0);
    }

    /// The §4.4 G-weight/state coupling (pin 8, D-VH-3): the state gate's promotion is
    /// BLOCKED by an unsatisfied weight window (the window stays, the posture stays
    /// fp32); with the window satisfied the promotion fires exactly as pre-wave. The
    /// module pins in ladder.rs hold the read's shape; this pin drives the REAL
    /// r_gate_tick arm.
    #[test]
    fn state_gate_coupling_blocks_promotion_until_weight_window_satisfied() {
        // ---- the blocked arm: 16 clean state-ticks but weights NOT stable yet
        let mut exec = Exec::new(8, 10);
        exec.w_gate_tick = 3; // a fresh (e.g. just-promoted-or-forced) weight rung: unstable
        for i in 0..16 {
            let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 1.01, Some(1.01), Some(1.0), true, false);
            if i < 15 {
                assert_eq!(ev, crate::r_gate::RGateEvent::None);
                assert_eq!(exec.state, crate::state_matter::StateMatter::Fp32, "the posture stayed pre-gate");
            }
        }
        assert_eq!(exec.r_gate_tick, 16);
        assert_eq!(exec.state, crate::state_matter::StateMatter::Fp32,
            "the §4.4 G-weight conjunct UNsatisfied: the state rung may NOT leave the pre-gate posture");
        assert_eq!(exec.r_gate_tick, 16, "the state window is NOT reset by the blocked arm (D-VH-3)");
        // the window keeps counting + re-evaluates at every completion moment: once the
        // weights satisfy the coupling the promotion fires at the next boundary
        let (ev, ref_armed) = crate::r_gate::r_gate_tick(&mut exec, 1.01, Some(1.01), Some(1.0), true, true);
        assert_eq!(ev, crate::r_gate::RGateEvent::Promote, "the promotion fired when the weights stabilized");
        assert_eq!(exec.state, crate::state_matter::StateMatter::Fp16Sr, "one rung up");
        assert_eq!(ref_armed, Some(1.01), "the new posture's reference armed at the promotion tick");
        assert_eq!(exec.r_gate_tick, 0, "the promotion's own law (the state window resets)");
        // ---- the top-rung reading (D-VH-3): the ladder at R2 is stable from tick 0
        let mut e2 = Exec::new(8, 10);
        e2.weight_rung = Rung::R2;
        assert!(crate::ladder::ladder_weight_stable(&e2), "R2 reads stable");
        e2.weight_rung = Rung::R1;
        e2.w_gate_tick = 0;
        assert!(!crate::ladder::ladder_weight_stable(&e2), "a fresh R1 (forced start) waits for its window");
    }

    /// BLK-9's r_gate revert is unaffected by the wave-H1 signature extension (the
    /// ē_state arm precedes the weight gating in the consult — §4.4's own mandatory arm).
    #[test]
    fn r_gate_revert_arm_precedes_the_weight_gating() {
        let mut exec = Exec::new(8, 10);
        exec.state = crate::state_matter::StateMatter::Fp16Sr;
        exec.e_state_ema = 0.06;
        // weight_stable = FALSE here still fires the revert:
        let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 1.0, None, None, true, false);
        assert_eq!(ev, crate::r_gate::RGateEvent::RevertEState);
        assert_eq!(exec.state, crate::state_matter::StateMatter::Fp32, "the mandatory ē_state revert fired (not blocked by the weight coupling)");
    }
}
