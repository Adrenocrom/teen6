//! Training loop driver (§3.5 numbered loop). Streams a corpus byte-by-byte, runs the
//! structural gate every T_evo tokens (step 8) and the INTERLEAVED held-out eval protocol
//! every W_eval bytes (step 9, §6.2: pause → snapshot → forward-only slice → restore;
//! paused bytes never counted in online CE); runs the §4.4 R_gate scheduler per scheduled
//! tick (BLK-9); maintains the §6.4 P2 stuck instrumentation (changed-code ratio over the
//! writeback sweep) and the ‖W_out‖₁ P1 instrument (M-2).

use crate::engine::{structural_tick, TEVO};
use crate::eval::{EvalTick, sustained_escape, sustained_escape_tick};
use crate::matter::WritebackRule;
use crate::matter::Rung;
use crate::model::{AdamMoments, Exec, Params, vram_table_bytes, param_count};
use crate::state_matter::StateMatter;
use crate::u::{ChaCha8, SplitMix64};
use crate::vbytes::{h1_unigram, h2_bigram};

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
}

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

/// §3.5 driver, SINGLE PASS (deterministic whole run). The returned Params/Exec are the
/// live end-of-run objects: `--save` persists THIS pass (M-10; the old --save re-ran the
/// whole training a second time).
pub fn train_stream(
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
) -> (TrainReport, Params, Exec) {
    let mut sm = SplitMix64::new(cfg.seed);
    let mut params = Params::new(cfg.nh, cfg.slab, cfg.rung, &mut sm);
    params.seed_input_rows(&mut sm, 0.05); // [NEW-default] small seeded input rows (D-init)
    let n_params = param_count(cfg.nh);
    let mut adam = AdamMoments::new(n_params);
    let mut exec = Exec::new(cfg.nh, cfg.eval_shift);
    if let Some(m) = cfg.state_rung_override {
        if m != StateMatter::Fp32 {
            // §4.7: a matter-ladder manual override is a logged unscheduled G-weight interrupt.
            eprintln!("--state-rung: matter-ladder manual override (logged §4.7 G-weight interrupt; gate timers reset)");
            exec.state = m;
            exec.r_gate_tick = 0;
        }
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
    // D5 (§5.2): the per-structural-tick run log (ONE compact counter line per tick).
    let mut struct_run_log: Vec<String> = Vec::new();
    let rgate_active = cfg.state_rung_auto && cfg.state_rung_override.is_none();
    let target = train_len.min(cfg.max_tokens as usize);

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
    // P1 instrument (M-2): escape must land within the first 2^21 training tokens
    let mut escape_at: Option<u64> = None; // completing training-token boundary
    let mut wout_l1_at_ticks: Vec<f32> = Vec::new();
    let mut last_wout_l1 = 0.0f32;

    for t in 0..target {
        let x_t = corpus[t];
        let x_t1 = corpus[t + 1];
        // Annex C (per-session tracks): with a track armed the per-token step is
        // engine_step_impl(Some(track)) — same §3.5 cadence and instruments, only the
        // gradient computation changes (spec §3.5 step 4 scoping). The flag-off path
        // stays the exact engine_step wrapper (None), byte-for-byte old behaviour.
        let ce = match track.as_mut() {
            Some(tc) => crate::engine::engine_step_impl(
                &mut params, &mut exec, &mut adam, cfg.rule, cfg.softcap,
                cfg.eta_core, cfg.eta_out_factor, x_t, x_t1, (t + 1) as u64, step_rng,
                Some(tc),
            ),
            None => crate::engine::engine_step(
                &mut params, &mut exec, &mut adam, cfg.rule, cfg.softcap,
                cfg.eta_core, cfg.eta_out_factor, x_t, x_t1, (t + 1) as u64, step_rng,
            ),
        };
        online_sum += ce as f64;
        online_n += 1;
        if online_last.len() == 1024 {
            online_last.remove(0);
        }
        online_last.push(ce);

        // ---- §3.5 step 8: structural gate every T_evo tokens
        if (t + 1) % TEVO as usize == 0 {
            let noops_before = exec.birth_limited_noops;
            let (b, p_) = structural_tick(&mut params, &mut exec, cfg.theta_split, cfg.theta_prune, (t + 1) as u64, struct_salt, step_rng);
            // §4.7: births/prunes AND a qualifying logged no-op are unscheduled G-weight
            // interrupts — the R_gate window restarts (§4.4).
            if b > 0 || p_ > 0 || exec.birth_limited_noops > noops_before {
                exec.interrupts += 1;
                exec.r_gate_tick = 0;
            }
            births_t += b as u64;
            prunes_t += p_ as u64;
            // D5 (§5.2): EVERY structural tick is logged to the run log (persisted;
            // noop_pool = this tick's fire-limited no-ops, cum_noops = the cumulative
            // persisted counter). The stdout aggregate stays end-of-run (law > spam).
            let tick_no = ((t + 1) as u64) / TEVO;
            let noop_pool = exec.birth_limited_noops - noops_before;
            struct_run_log.push(struct_tick_log_line(
                tick_no,
                b as u64,
                p_ as u64,
                noop_pool,
                exec.birth_limited_noops,
            ));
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
            if rgate_active {
                let (_ev, new_ref) =
                    crate::r_gate::r_gate_tick(&mut exec, et.ce as f64, held_ce_prev, g_ce_ref, quiet);
                g_ce_ref = new_ref;
            }
            held_ce_prev = Some(et.ce as f64);
            // P1 window guard (M-2): the FIRST sustained escape must complete within 2^21
            if escape_at.is_none() {
                if let Some(ix) = sustained_escape_tick(&eval_ticks, h1) {
                    escape_at = Some((ix as u64 + 1) * (weval as u64));
                }
            }
            let l1 = w_out_l1(&params);
            wout_l1_at_ticks.push(l1);
            last_wout_l1 = l1;
        }
    }
    let _ = (TEVO,); // (T_evo used via structural_tick cadence; import parity pin)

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
    };
    (rep, params, exec)
}

/// P1 gate input (M-2): did the sustained escape complete within the first 2^21 training
/// tokens AND is ‖W_out‖₁ > 1e−2 by that tick? `escape_at` = completing boundary in
/// training tokens (None = no escape in this run).
pub fn p1_within_budget(escape_at: Option<u64>, w_out_l1: f32) -> bool {
    match escape_at {
        Some(at) => at <= (1u64 << 21) && w_out_l1 > 1e-2,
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

        // 1) the learning stretch from the prefix's end to t_warm (TWO structural
        //    ticks pass t < t_warm: the first two no-op lines the driver logs).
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
        // 2) structural tick #1 past t_warm (tick #513 overall): every conjunct except
        //    age must hold on some unit — d_act lives on a RANDOM fixture (h chases
        //    changing candidates each token; §5.2's "conflict" signature).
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
        // 3) then per-event age burns (ONE per structural event — the engine's own cadence):
        //    at event #25,602 the REAL run's eldest unit crosses A_MIN and §5.2 fires.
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
        assert_eq!(final_active, n_init + births as usize, "the birth consumed ONE free slot (headroom = N_max − N_active, exactly)");
        // rule 5: BOTH cooldowns engaged (parent + child; the burn decrements by 1 here)
        assert_eq!(exec.cooldown.iter().filter(|&&c| c == (crate::engine::TCOOL - 1) as i32).count(), 2,
            "parent AND child carry T_cool after the birth (post-burn T_cool − 1)");
        // child posture: the zero/A-matter posture (rows zeroed at birth rule 2/3 + bridge)
        if let Some((parent, child)) = (0..nh).find_map(|c| (exec.cooldown[c] == (crate::engine::TCOOL - 1) as i32 && c >= n_init).then_some((0usize, c))) {
            assert!(exec.age[child * 4] >= 1, "the child's age burns with this event (started 0)");
            assert!(exec.age[parent * 4] >= 1);
            let _ = parent;
        }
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
    #[test]
    fn r_gate_revert_on_estate_spike() {
        let mut exec = Exec::new(8, 10);
        exec.state = crate::state_matter::StateMatter::Fp16Sr;
        exec.e_state_ema = 0.06; // > §4.4's 0.05 budget (synthetic spike)
        let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 1.0, None, None, true);
        assert_eq!(ev, crate::r_gate::RGateEvent::RevertEState);
        assert_eq!(exec.state, crate::state_matter::StateMatter::Fp32, "one rung down");
        assert_eq!(exec.r_gate_tick, 0);
    }

    /// BLK-9 pin: 16 clean scheduled ticks at stable weights promote EXACTLY one rung.
    #[test]
    fn r_gate_promote_after_window() {
        let mut exec = Exec::new(8, 10);
        // G-CE reference = 1.0; in-window prevs stay ≤ 1.02 (within the +2 % budget)
        let r0: f64 = 1.0;
        for i in 0..16 {
            let prev = 1.0 + 0.01; // +1 %: inside the G-CE budget, but nonzero for realism
            let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 1.01, Some(prev), Some(r0), true);
            if i < 15 {
                assert_eq!(ev, crate::r_gate::RGateEvent::None);
            } else {
                assert_eq!(ev, crate::r_gate::RGateEvent::Promote);
            }
        }
        assert_eq!(exec.state, crate::state_matter::StateMatter::Fp16Sr);
        // an interrupt resets the window: 15 more ticks must NOT promote again
        exec.r_gate_tick = 0;
        for i in 0..15 {
            crate::r_gate::r_gate_tick(&mut exec, 1.01, Some(1.01), Some(r0 * 2.0), true);
        }
        assert_eq!(exec.r_gate_tick, 15);
        // a G-CE breach (prev > ref × 1.02) restarts the window
        let (ev, _) = crate::r_gate::r_gate_tick(&mut exec, 3.0, Some(3.0), Some(r0), true);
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
}
