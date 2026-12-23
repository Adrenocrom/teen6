//! §6.3 damage/repair harness (4 damage classes; spike + τ_rec with learning on vs off) and
//! the replay-warehouse F(d) forgetting curve (§6.3), with the §6.4 P4 rows (i)/(ii) next to
//! the shipped P4-H comparator.
//!
//! WAVE C (task.md; spec anchors §6.3 + §6.4): the benchmark now trains ON ITS OWN STREAM with
//! the crate's real trainer (`train_stream` — the plain V-A spine; `crate::vb::train_stream_vb`
//! and the GPU stream are NOT the V-A path), snapshots the trained (params, exec) and REUSES a
//! clone per (class, p, learning_on) event, so all 32 events start from the identical trained
//! point. The pre-wave-C bench built a FRESH UNTRAINED Params/Exec/AdamMoments per event and
//! discarded the train stream (`let _ = train_stream_bytes;`) — audited task.md gap 6:
//! spike/τ_rec characterized a random-init model, violating §6.3's dedicated-run law.
//!
//! Wave-C interpretation registry (D-C notes; the src/annexc.rs registry style):
//! - D-C1 (bench budget): §6.3 names NO token budget of its own; the bench trains on the
//!   caller's stream for min(stream_len − 1, cfg.max_tokens) tokens — the §3.5/§7 configured
//!   TrainCfg.max_tokens knob the trainer itself obeys. Deterministic; disclosed.
//! - D-C2 (snapshot + Adam): the bench snapshots the trainer's (params, exec) — the returned
//!   live end-of-run objects — and clones them per event. Adam m,v are not reachable through
//!   the trainer's return (src/train.rs must stay untouched — wave-A file), so the arms ride
//!   the §A.2 load semantics: m ← 0, v ← 0 at the trained point with the step index
//!   CONTINUING (t = T+1 …; the t9 "first-window loss boost" is the crate's own documented
//!   load artifact). The pre-window walk warms the moments once per arm; every event on an
//!   arm starts from that identical state.
//! - D-C3 (pre-damage CE): §6.3 names no pre-window length; the bench adopts the spike
//!   window's own 256 tokens walked IN-ARM immediately before the event (the same
//!   measurement walk the spike/τ use — apples-to-apples by construction). The post-event
//!   walk CONTINUES the measurement stream (the spike = the 256 tokens AFTER the event,
//!   §6.3 verbatim; the pre-wave-C code re-walked the stream from its start instead).
//! - D-C4 (τ window): the recovery window is W_eval = 2^eval_shift tokens (§6.3 "window CE …
//!   half-window resolution of W_eval"; the §2.2 rolling instrument), truncating to the
//!   walked prefix on fixtures shorter than W_eval (bounded by the stream — disclosed);
//!   horizon = 2^17 tokens; a capped event reports tau_rec = None (= the cap, which the P4
//!   mean aggregation counts AT the cap — D-C9). Recovery is evaluated after the 256-token
//!   spike window (the pre-wave-C convention kept: tokens-until-recovery counts tokens past
//!   the spike window).
//! - D-C5 (RNG wires): every walk draw consumes the crate's §4.3 ChaCha8, seeded from pure
//!   functions of cfg.seed (SplitMix64 chains; SEED_* constants below): a SHARED pre-window
//!   key (identical per arm across events — all events measure from the identical trained +
//!   pre-walk point), a fixed-order per-event chain (the class × p × arm loop order), and
//!   per-replay-walk keys (seg, distance, arm). The shipped shared-event-stream RNG is
//!   replaced by this per-event law; the walk's step indices continue the mid-stream
//!   timeline (D-C2). Measurement walks are bounded by stream_len − 1 (the train_stream
//!   online-CE convention; the old last-byte-predicts-itself fallback is gone).
//! - D-C6 (replay cadence): the bench trains WITHOUT its own scheduled eval ticks (the
//!   dedicated §6.3 benchmark run; empty held-out ⇒ no §6.2 pauses, no R_gate arm), so the
//!   64 × 1,024-byte replay warehouse is filled AFTER the trained pass with the §6.3 cadence
//!   REPLICATED on the trained byte window: sampler j fires at the 16th-scheduled-eval-tick
//!   mark m_j = j·16·W_eval tokens; the seeded SplitMix64 (cfg.seed ^ SEED_XOR_REPLAY) draws
//!   the segment start uniformly over the already-streamed past [0, m_j − 1024]. Marks need
//!   a cadence ≥ 1,024 bytes (W_eval = 2^k with k ≥ 2); the 64-segment law holds when the
//!   trained stream affords ≥ 64 marks — with the crate's default budget (2^18 tokens) and
//!   W_eval = 2^14 that is ONE mark (CLI note in cmd_damage; a smaller --eval-every k or a
//!   longer stream fills the store further).
//! - D-C7 (F protocol): orig = the d=0 replay walk (the segment walked from the trained
//!   snapshot; the same measurement function as every replay row) ⇒ F(0) = 0.0 bit-exactly
//!   by construction (the §6.3 ladder starts at 2^15; row 0 is the disclosed reference row).
//!   The d-token continuation is the TRAINED stream's own bytes after the segment, re-walked
//!   POST-HOC from the trained end state (the crate exposes no mid-stream state checkpoint
//!   without touching the §3.5 driver; src/train.rs stays untouched — wave-A file).
//!   Continuation budget = min(d, trained remainder, 2^17) — the 2^17 is §6.3's own horizon
//!   constant, reused as the bench's continuation cap (bounded bench budget, disclosed);
//!   distances beyond the budget collapse onto the final walked state (bit-identical
//!   measurement reuse); the single ascending pass carries a state checkpoint at each
//!   reachable ladder distance. Each replay measure walk carries fresh (m,v) and a
//!   probe-local 1-based step axis (an isolated online stream: §A.2 m,v ← 0 law + the
//!   re-injection probe framing; no state shared between probes).
//! - D-C8 (arms): "Replays run twice" (§6.3): the protocol runs learning-on AND learning-off.
//!   The store's orig_ce rows carry the learning-ON arm's d=0 CE (the primary arm) — the
//!   shipped `ReplayStore::forgetting_curve` wire runs F(d) = CE_replay − CE_orig against
//!   them; the OFF arm uses the same expression against its own d=0 row.
//! - D-C9 (P4 aggregation): P4-H's mean τ_rec and P4 (ii)'s ratio count capped events AT the
//!   §6.3 cap (2^17) — the shipped p4_h DROPPED capped rows, biasing the mean toward faster
//!   recoveries (a preregistration leak); the §6.3 τ definition is definite at the horizon.
//!   `p4_report` fixes the P4 arms' rule axis to SR (the base bench = the (i) probe AND the
//!   (ii) fp32-matter control AND P4-H's SR arm) vs RN — `--writeback rn` remains a P2-only
//!   CLI arm (§A.1) — and realizes the (ii) "quantized-matter+SR" arm as the §4.4 STATE rung
//!   (FP16+SR posture via state_rung_override; the weight rung stays at the caller's cfg —
//!   the weight-R_gate axis is the task.md gap-2 defect, outside wave C scope).
//! - D-C10 (real-model law): the trained exec may carry grown mask/tracker state; damage
//!   applies against the REAL structural state (§2.2 quirks (b) R0-low-byte-odd and (d)
//!   kill-most-used-zeroes-only-W_hv are SPEC LAW — confirmed, never "fixed" here).

use crate::engine::engine_step;
use crate::gates::{
    damage_class_apply, DamageClass, GateRow, ReplayStore, REPLAY_D_LADDER, REPLAY_SEG_BYTES,
    REPLAY_SEGS,
};
use crate::matter::WritebackRule;
use crate::model::{AdamMoments, Exec, Params, param_count};
use crate::train::{TrainCfg, train_stream};
use crate::u::{ChaCha8, SplitMix64};

/// §6.3 verbatim constants.
pub const SPIKE_TOKENS: usize = 256; // "mean CE over the 256 tokens after the event"
pub const HORIZON_TOKENS: usize = 1usize << 17; // "a capped horizon 2^17 tokens"
pub const RECOVERY_MARGIN: f32 = 0.05; // "window CE ≤ pre-damage CE + 0.05 nats"
/// D-C7: the replay continuation cap — §6.3's own horizon constant reused as the bench's
/// continuation budget (the ladder's real reach is bounded by the stream regardless).
pub const REPLAY_CONT_TOKENS: usize = HORIZON_TOKENS;

// D-C5 seed-derivation keys (XOR'd into cfg.seed; the per-driver XOR-key precedent:
// train.rs 0x5A5A…, annexc.rs 0xACC_C1, gates.rs 0xD4A0).
const SEED_XOR_PRE: u64 = 0xD4B0_2222; // the shared pre-window walk key (identical per event)
const SEED_XOR_EVENTS: u64 = 0xD4C0_3333; // the fixed-order per-event walk chain
const SEED_XOR_REPLAY: u64 = 0x5EED_51E9; // the replay-segment sampler + walk keys
const SEED_KIND_SEG_ON: u64 = 0x5EED_A001; // replay measure walks (learning on)
const SEED_KIND_SEG_OFF: u64 = 0x5EED_A002; // replay measure walks (learning off)
const SEED_KIND_CONT_ON: u64 = 0x5EED_A003; // continuation walks (learning on)
const SEED_KIND_CONT_OFF: u64 = 0x5EED_A004; // continuation walks (learning off)

#[inline]
fn walk_seed(base: u64, kind: u64, seg: usize, slot: usize) -> u64 {
    // Pure function of (cfg.seed, role, segment, ladder slot) — deterministic wiring, D-C5.
    let mut sm = SplitMix64::new(base ^ kind);
    sm.next()
        ^ (seg as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(13)
        ^ ((slot as u64) | 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

/// The bench's trained-token count — the §3.5 driver's own target law
/// (train_stream: target = min(len − 1, cfg.max_tokens)).
#[inline]
fn trained_tokens(cfg: &TrainCfg, stream: &[u8]) -> u64 {
    (stream.len().saturating_sub(1)).min(cfg.max_tokens as usize) as u64
}

/// The ONE §6.3 measurement step (D-C3/D-C7: the same function the pre-window, the spike,
/// the τ window and every replay row use): the online-CE walk with learning = `on` — the
/// engine's §3.5 step on the on arm; the learning-OFF arm is the §6.3 "state-only
/// adaptation" (forward CE + state advance; params and trackers frozen).
#[inline]
fn step_event(
    params: &mut Params,
    exec: &mut Exec,
    adam: &mut AdamMoments,
    cfg: &TrainCfg,
    on: bool,
    x_t: u8,
    x_t1: u8,
    step_index: u64,
    rng: &mut ChaCha8,
) -> f32 {
    if on {
        engine_step(
            params, exec, adam, cfg.rule, cfg.softcap, cfg.eta_core, cfg.eta_out_factor,
            x_t, x_t1, step_index, rng,
        )
    } else {
        let ce = crate::eval::forward_ce(params, &exec.h, x_t, x_t1);
        let h = crate::eval::next_state(params, &exec.h, x_t);
        exec.h = h; // state-only adaptation (§6.3 learning-off arm); the matter carriers stay put
        ce
    }
}

/// §6.3 pre-damage CE (D-C3): the in-arm mean CE over the 256 tokens BEFORE the damage
/// event — the spike window's own length, walked by the ONE measurement law.
#[allow(clippy::needless_pass_by_ref_mut)] // adam is written on the learning-on arm
fn pre_window_ce(
    cfg: &TrainCfg,
    params: &mut Params,
    exec: &mut Exec,
    adam: &mut AdamMoments,
    on: bool,
    stream: &[u8],
    t0: u64,
    rng: &mut ChaCha8,
) -> f32 {
    let n = stream.len().saturating_sub(1).min(SPIKE_TOKENS);
    if n == 0 {
        return f32::NAN;
    }
    let mut sum = 0.0f64;
    for k in 0..n {
        sum += step_event(params, exec, adam, cfg, on, stream[k], stream[k + 1], t0 + (k as u64) + 1, rng) as f64;
    }
    (sum / n as f64) as f32
}

/// The arms' post-pre-window snapshots (D-C2/D-C3): all events on an arm damage THIS state,
/// so every event starts from the identical trained + pre-walk point.
struct PreArm {
    pre: f32,
    params: Params,
    exec: Exec,
    adam: AdamMoments,
}

fn pre_arm_snapshot(
    cfg: &TrainCfg,
    params0: &Params,
    exec0: &Exec,
    on: bool,
    stream: &[u8],
    t_target: u64,
) -> PreArm {
    let mut params = params0.clone();
    let mut exec = exec0.clone();
    // D-C2: the §A.2 load posture — m,v ← 0 at the trained point; the pre-window walk warms
    // them (the step index continues; the t9 first-window boost is the documented artifact).
    let mut adam = AdamMoments::new(param_count(cfg.nh));
    let mut rng = ChaCha8::from_u64_seed(cfg.seed ^ SEED_XOR_PRE);
    let pre = pre_window_ce(cfg, &mut params, &mut exec, &mut adam, on, stream, t_target, &mut rng);
    PreArm { pre, params, exec, adam }
}

#[derive(Clone)]
pub struct DamageResult {
    pub class: DamageClass,
    pub p_pct: u32,
    pub spike: f32,
    pub tau_rec: Option<u64>, // None = the §6.3 cap (2^17) reached without recovery (D-C4)
    pub learning_on: bool,
    pub pre_ce: f32, // wave C (D-C3): the arm's pre-damage CE (the pre-window mean)
}

/// One damage event + measurement window (learning on/off; pre-damage CE supplied).
///
/// Wave-C contract notes: `stream` is the POST-EVENT measurement slice — the §6.3 spike is
/// this slice's first 256 tokens ("the 256 tokens after the event", D-C3), recovery runs
/// beyond. A direct caller that wants the standalone pre-wave-C behaviour passes its whole
/// stream with step0 = 0. `step0` = the §3.5 global step index of the walk's first token
/// (Adam's t continues the mid-stream timeline, D-C2/D-C5). The walk rng is the caller's
/// freshly seeded §4.3 ChaCha8 (D-C5).
#[allow(clippy::too_many_lines)]
pub fn damage_repair_once(
    cfg: &TrainCfg,
    params: &mut Params,
    exec: &mut Exec,
    adam: &mut AdamMoments,
    class: DamageClass,
    p_pct: u32,
    salt: u64,
    stream: &[u8],
    pre_ce: f32,
    learning_on: bool,
    step0: u64,
    rng: &mut ChaCha8,
) -> DamageResult {
    damage_class_apply(params, exec, class, p_pct, salt); // §2.2 quirks (b)/(d) are spec law
    // D-C4: the recovery window = W_eval = 2^eval_shift (horizon-capped); the walk is bounded
    // by the stream (D-C4/D-C5: the old last-byte fallback replaced by the len−1 bound).
    let wlen = (1usize << cfg.eval_shift).min(HORIZON_TOKENS).max(1);
    let n_max = stream.len().saturating_sub(1).min(SPIKE_TOKENS + HORIZON_TOKENS);
    let mut spike_sum = 0.0f64;
    let mut window = vec![0.0f32; wlen]; // the §2.2-style rolling window (fixed ring, D-C4)
    let mut filled = 0usize;
    let mut rpos = 0usize;
    let mut win_sum = 0.0f64;
    let mut tau: Option<u64> = None;
    for k in 0..n_max {
        let ce = step_event(
            params, exec, adam, cfg, learning_on, stream[k], stream[k + 1],
            step0 + (k as u64) + 1, rng,
        ) as f64;
        if k < SPIKE_TOKENS {
            spike_sum += ce;
        }
        // rolling W_eval window; the eviction/summation order is the determinism law (f64
        // machinery, oldest → newest); early recovery windows carry spike bytes until
        // eviction (the rolling §2.2 instrument read, D-C4).
        let v = ce as f32;
        if filled < wlen {
            win_sum += v as f64;
            window[filled] = v;
            filled += 1;
        } else {
            win_sum -= window[rpos] as f64;
            win_sum += v as f64;
            window[rpos] = v;
            rpos = (rpos + 1) % wlen;
        }
        if tau.is_none() && k >= SPIKE_TOKENS && filled > 0 {
            let mean = (win_sum / filled as f64) as f32;
            if mean <= pre_ce + RECOVERY_MARGIN {
                tau = Some((k - SPIKE_TOKENS) as u64); // recovery tokens past the spike window
            }
        }
    }
    let spike = if n_max == 0 {
        f32::NAN
    } else {
        (spike_sum / (SPIKE_TOKENS.min(n_max)) as f64) as f32
    };
    DamageResult {
        class,
        p_pct,
        spike,
        tau_rec: tau,
        learning_on,
        pre_ce,
    }
}

/// Full §6.3 benchmark over the TRAINED-BY-THIS-RUN model (wave C: task.md gap 6 fix).
/// The bench trains ONCE on `train_stream_bytes` with the real trainer (D-C1), snapshots the
/// trained point and REUSES a clone per (class, p, learning_on) event (D-C2); the damage /
/// recovery events walk `seed_stream`'s post-event slice (the CLI convention: train = the
/// caller's corpus cut, measure = the seed stream). Seeded damage positions ride the §6.2
/// seed chain (the shipped salt law: the shared salt makes the p-ladder graded/nested).
pub fn damage_benchmark(cfg: &TrainCfg, train_stream_bytes: &[u8], seed_stream: &[u8]) -> Vec<DamageResult> {
    let (_rep, trained_params, trained_exec) = train_stream(cfg, train_stream_bytes, &[], true);
    let t_target = trained_tokens(cfg, train_stream_bytes);
    // D-C3: one pre-window walk per arm; all events damage the identical post-pre point.
    let pre_on = pre_arm_snapshot(cfg, &trained_params, &trained_exec, true, seed_stream, t_target);
    let pre_off = pre_arm_snapshot(cfg, &trained_params, &trained_exec, false, seed_stream, t_target);
    let mut out = Vec::new();
    let mut ev_sm = SplitMix64::new(cfg.seed ^ SEED_XOR_EVENTS); // D-C5: fixed-order chain
    for class in [DamageClass::ZeroUnits, DamageClass::RandomSynapse, DamageClass::StateReset, DamageClass::KillTopSyn] {
        for &p in [5u32, 10, 25, 50].iter() {
            for &on in [true, false].iter() {
                let arm = if on { &pre_on } else { &pre_off };
                let ev_seed = ev_sm.next();
                let mut params = arm.params.clone();
                let mut exec = arm.exec.clone();
                // D-C2: AdamMoments has no Clone derive (model.rs untouched) — manual copy.
                let mut adam = AdamMoments { m: arm.adam.m.clone(), v: arm.adam.v.clone() };
                // D-C5: per-event fresh seeded ChaCha8 (bit-identical reruns; self-contained).
                let mut rng = ChaCha8::from_u64_seed(ev_seed);
                let ev_stream = &seed_stream[SPIKE_TOKENS.min(seed_stream.len().saturating_sub(1))..];
                let r = damage_repair_once(
                    cfg, &mut params, &mut exec, &mut adam, class, p, cfg.seed, ev_stream,
                    arm.pre, on, t_target + SPIKE_TOKENS as u64, &mut rng,
                );
                out.push(r);
            }
        }
    }
    out
}

/// P4-H comparator (§6.4): mean τ_rec under SR vs RN, learning on, code-randomization class.
/// Wave C fix (task.md gap 6): the arms run the TRAINED bench (the pre-wave-C arms
/// characterized a random-init model); the mean counts capped events AT the §6.3 cap
/// (D-C9 — the shipped arm dropped capped rows, biasing the mean toward fast recoveries).
/// An empty arm falls back to NaN, which fails the ≤ predicate loudly (the shipped INFINITY
/// fallback let a fully-capped SR arm read as a guaranteed vacuous pass on `Inf ≤ Inf`).
pub fn p4_h(cfg: &TrainCfg, seed_stream: &[u8]) -> (f64, f64) {
    let mut taus = (Vec::new(), Vec::new());
    for (rule, t) in [(WritebackRule::SR, &mut taus.0), (WritebackRule::RN, &mut taus.1)] {
        let c2 = TrainCfg { rule, ..cfg.clone() };
        let res = damage_benchmark(&c2, seed_stream, seed_stream);
        for r in res.iter().filter(|r| r.class == DamageClass::RandomSynapse && r.learning_on) {
            t.push(r.tau_rec.unwrap_or(HORIZON_TOKENS as u64) as f64);
        }
    }
    (mean_tau_slice(&taus.0), mean_tau_slice(&taus.1))
}

#[inline]
fn mean_tau_slice(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// §6.4 P4 row runner (wave C): the three trained benches behind the (i)/(ii)/(iii) rows.
/// Each arm is a full §6.3 trained bench (the §6.4 paired A/B law: the arms differ ONLY in
/// the axis under test and retrain per run — D-C9 documents the axis readings).
pub fn p4_report(
    cfg: &TrainCfg,
    train_stream_bytes: &[u8],
    seed_stream: &[u8],
) -> (GateRow, GateRow, GateRow) {
    let mut cfg0 = cfg.clone();
    cfg0.rule = WritebackRule::SR; // D-C9: P4's base/control/SR arm fixes the rule axis
    let base = damage_benchmark(&cfg0, train_stream_bytes, seed_stream);
    let mut cfg_q = cfg0.clone();
    // D-C9: the (ii) "quantized-matter+SR" arm rides the §4.4 state rung (FP16+SR posture).
    cfg_q.state_rung_override = Some(crate::state_matter::StateMatter::Fp16Sr);
    cfg_q.state_rung_auto = false;
    let quant = damage_benchmark(&cfg_q, train_stream_bytes, seed_stream);
    let mut cfg_rn = cfg.clone();
    cfg_rn.rule = WritebackRule::RN; // P4-H's paired arm
    let rn_arm = damage_benchmark(&cfg_rn, train_stream_bytes, seed_stream);
    let mean_on = |res: &Vec<DamageResult>| -> f64 {
        let v: Vec<f64> = res
            .iter()
            .filter(|r| r.class == DamageClass::RandomSynapse && r.learning_on)
            .map(|r| r.tau_rec.unwrap_or(HORIZON_TOKENS as u64) as f64)
            .collect();
        mean_tau_slice(&v) // capped events count at the §6.3 cap (D-C9)
    };
    let sr_mean = mean_on(&base);
    let rn_mean = mean_on(&rn_arm);
    (crate::gates::p4_i(&base), crate::gates::p4_ii(&quant, &base), crate::gates::p4_hypothesis_h(sr_mean, rn_mean))
}

pub struct ReplayResult {
    pub store: ReplayStore,
    /// mean d=0 (orig) segment CE — the learning-ON arm (the store's orig_ce law, D-C8).
    pub orig_mean: f32,
    pub orig_mean_off: f32,
    /// per-distance mean F(d) per arm; index 0 = the d=0 row (bit-zero by construction, D-C7;
    /// then the §6.3 ladder 2^15 … 2^21). None = no measured segment at that distance.
    pub f_on: Vec<Option<f32>>,
    pub f_off: Vec<Option<f32>>,
    /// measured (finite) segment count per distance row (truncation disclosure, D-C7).
    pub populated: Vec<usize>,
    /// F(0) == +0.0 observed bit-exactly (the D-C7 reference-row law).
    pub f0_zero: bool,
}

/// The §6.3 replay F(d) driver over a TRAINED byte window. `stream` must be the byte range
/// the trainer consumed (= the whole caller's stream when cfg.max_tokens exceeds it):
/// sampler marks need stream_len ≥ 1,024 and the 64-segment law needs ≥ 66 · cadence bytes.
pub fn sample_replay_store(stream: &[u8], eval_shift: u32, seed: u64, max_segs: usize) -> ReplayStore {
    // D-C6: a pure (stream, seed) function — cadence-replicated, wired from cfg.seed.
    let cadence = ReplayStore::sample_cadence_tokens(eval_shift);
    let mut store = ReplayStore::new();
    let mut sm = SplitMix64::new(seed ^ SEED_XOR_REPLAY);
    store.fill_from_past(stream, cadence, &mut sm, max_segs);
    store
}

/// Full §6.3 replay driver (CLI surface): the trained point + the 64-segment warehouse +
/// both §6.3 replay arms + the F(d) curve. See `replay_curve_impl` for the protocol.
pub fn replay_curve(cfg: &TrainCfg, train_stream_bytes: &[u8]) -> ReplayResult {
    replay_curve_impl(cfg, train_stream_bytes, REPLAY_SEGS, REPLAY_D_LADDER.len())
}

/// The F(d) protocol core (D-C6/D-C7/D-C8): one trained pass; then, per segment and per arm
/// (learning on/off), ONE ascending continuation walk with a measurement checkpoint at each
/// reachable §6.3 ladder distance, plus the d=0 (orig) measurement at the trained point.
/// `max_segs`/`d_depth` bound the protocol for cheap pins (full law = the defaults).
#[allow(clippy::too_many_lines)]
fn replay_curve_impl(cfg: &TrainCfg, train_stream_bytes: &[u8], max_segs: usize, d_depth: usize) -> ReplayResult {
    // ---- the trained §6.3 point: the bench's real trainer, once (D-C1; no eval pauses).
    let (_rep, trained_params, trained_exec) = train_stream(cfg, train_stream_bytes, &[], true);
    let t_target = trained_tokens(cfg, train_stream_bytes) as usize;
    let past = &train_stream_bytes[..(t_target + 1).min(train_stream_bytes.len())]; // streamed bytes [0..=T]
    let mut store = sample_replay_store(past, cfg.eval_shift, cfg.seed, max_segs);
    let n_segs = store.segs.len();
    let n_dist = REPLAY_D_LADDER.len();
    let walk_ladder = d_depth.min(n_dist);

    // Per-segment, per-arm, per-distance measured CEs; row 0 = the d=0/orig walk (D-C7).
    let mut ce_on = vec![vec![f32::NAN; n_dist + 1]; n_segs];
    let mut ce_off = vec![vec![f32::NAN; n_dist + 1]; n_segs];
    for (s, seg) in store.segs.iter().enumerate() {
        let seg_end = store.first_token[s] as usize + REPLAY_SEG_BYTES;
        // D-C7: the continuation budget after the segment inside the trained window.
        let d_avail = t_target.saturating_sub(seg_end);
        let d_max = d_avail.min(REPLAY_CONT_TOKENS);
        for (on, ce_rows) in [(true, &mut ce_on), (false, &mut ce_off)] {
            // d = 0: the segment at the trained snapshot — THE orig row (D-C7/D-C8).
            ce_rows[s][0] = seg_measure(
                cfg, &trained_params, &trained_exec, seg, on,
                walk_seed(cfg.seed, if on { SEED_KIND_SEG_ON } else { SEED_KIND_SEG_OFF }, s, 0),
            );
            if walk_ladder == 0 {
                continue;
            }
            if d_max == 0 {
                // No continuation is representable in this stream: every distance reduces to
                // the trained-point measurement — F ≡ 0 rows, bit-identical reuse (D-C7).
                for l in 0..walk_ladder {
                    ce_rows[s][l + 1] = ce_rows[s][0];
                }
                continue;
            }
            let any_collapsed = (0..walk_ladder).any(|l| REPLAY_D_LADDER[l] as usize > d_max);
            let last_real = REPLAY_D_LADDER[..walk_ladder]
                .iter()
                .copied()
                .filter(|&d| d as usize <= d_max)
                .max()
                .unwrap_or(0) as usize;
            // D-C7: the walk walks to the deepest REACHABLE checkpoint — the largest real
            // ladder distance, or the capped budget when a collapsed row follows it. With NO
            // reachable ladder distance (last_real == 0) the continuation has no checkpoint
            // to place and no collapsed-tail budget to fill: the walk is skipped entirely and
            // the collapsed rows measure at the UN-contininued trained point (state-reuse of
            // the freshly cloned snapshot; the probe carries its own per-slot seeded draws —
            // the F value of a collapsed row is therefore probe-jitter-only ≈ 0, disclosed).
            let d_stop = if last_real > 0 {
                if any_collapsed { d_max } else { last_real }
            } else {
                0
            };
            let mut params = trained_params.clone();
            let mut exec = trained_exec.clone();
            // D-C7: fresh (m,v) + probe-local step axis per replay pass (isolated probe law).
            let mut adam = AdamMoments::new(param_count(cfg.nh));
            let mut prng = ChaCha8::from_u64_seed(walk_seed(
                cfg.seed,
                if on { SEED_KIND_CONT_ON } else { SEED_KIND_CONT_OFF },
                s,
                0,
            ));
            let mut next_l = 0usize;
            if d_stop > 0 {
                for i in 0..d_stop {
                    // the continuation walk's own step CE is discarded; the walk exists to
                    // ADVANCE the state (with learning on/off per arm) to the ladder points.
                    let _ = step_event(
                        &mut params, &mut exec, &mut adam, cfg, on,
                        past[seg_end + i], past[seg_end + i + 1], (i + 1) as u64, &mut prng,
                    );
                    if next_l < walk_ladder && (i + 1) == REPLAY_D_LADDER[next_l] as usize {
                        ce_rows[s][next_l + 1] = seg_measure(
                            cfg, &params, &exec, seg, on,
                            walk_seed(cfg.seed, if on { SEED_KIND_SEG_ON } else { SEED_KIND_SEG_OFF }, s, next_l + 1),
                        );
                        next_l += 1;
                    }
                }
            }
            if next_l < walk_ladder {
                // The collapsed tail: every distance beyond the walked budget shares the final
                // walked state — ONE measurement, bit-identical reuse (D-C7 disclosure).
                let c = seg_measure(
                    cfg, &params, &exec, seg, on,
                    walk_seed(cfg.seed, if on { SEED_KIND_SEG_ON } else { SEED_KIND_SEG_OFF }, s, next_l + 1),
                );
                for l in next_l..walk_ladder {
                    ce_rows[s][l + 1] = c;
                }
            }
        }
    }

    // ---- the store's orig_ce law (D-C8): the learning-ON arm's d=0 CE, then the shipped
    // `forgetting_curve` wire runs F(d) = CE_replay − CE_orig against these rows.
    store.orig_ce = (0..n_segs).map(|s| ce_on[s][0]).collect();
    let orig_rows: Vec<f32> = store.orig_ce.clone();
    let orig_mean = mean_finite(&orig_rows);
    let orig_rows_off: Vec<f32> = (0..n_segs).map(|s| ce_off[s][0]).collect();
    let orig_mean_off = mean_finite(&orig_rows_off);

    let f_rows_on: Vec<Vec<f32>> = (0..=n_dist)
        .map(|d| store.forgetting_curve((0..n_segs).map(|s| ce_on[s][d]).collect()))
        .collect();
    let f_rows_off: Vec<Vec<f32>> = (0..=n_dist)
        .map(|d| (0..n_segs).map(|s| ce_off[s][d] - ce_off[s][0]).collect::<Vec<f32>>())
        .collect();
    let summarize = |rows: &[Vec<f32>]| -> (Vec<Option<f32>>, Vec<usize>) {
        let mut f = Vec::with_capacity(n_dist + 1);
        let mut pop = Vec::with_capacity(n_dist + 1);
        for row in rows.iter() {
            let fin: Vec<f64> = row.iter().filter(|v| v.is_finite()).map(|v| *v as f64).collect();
            let n = fin.len();
            f.push(if n > 0 { Some((fin.iter().sum::<f64>() as f32) / n as f32) } else { None });
            pop.push(n);
        }
        (f, pop)
    };
    let (f_on, populated) = summarize(&f_rows_on);
    let (f_off, populated_off) = summarize(&f_rows_off);
    let _ = populated_off; // both arms share the identical walk budget (D-C7); one disclosure row
    let f0_zero = matches!(f_on.first(), Some(Some(v)) if v.to_bits() == 0u32);
    ReplayResult {
        store,
        orig_mean,
        orig_mean_off,
        f_on,
        f_off,
        populated,
        f0_zero,
    }
}

/// The replay measurement = the ONE §6.3 measurement law walked over the segment's 1,024
/// bytes from the given (params, exec) snapshot (the walk clones its inputs; the caller's
/// state is untouched). Learning-on probes apply the §3.5 step (D-C7: fresh moments,
/// probe-local steps — an isolated online stream).
fn seg_measure(cfg: &TrainCfg, params: &Params, exec: &Exec, seg: &[u8], on: bool, seed: u64) -> f32 {
    let mut p = params.clone();
    let mut e = exec.clone();
    let mut a = AdamMoments::new(param_count(cfg.nh));
    let mut rng = ChaCha8::from_u64_seed(seed);
    let n = seg.len().saturating_sub(1);
    if n == 0 {
        return f32::NAN;
    }
    let mut sum = 0.0f64;
    for k in 0..n {
        sum += step_event(&mut p, &mut e, &mut a, cfg, on, seg[k], seg[k + 1], (k + 1) as u64, &mut rng) as f64;
    }
    (sum / n as f64) as f32
}

#[inline]
fn mean_finite(v: &[f32]) -> f32 {
    let fin: Vec<f64> = v.iter().filter(|x| x.is_finite()).map(|x| *x as f64).collect();
    if fin.is_empty() {
        f32::NAN
    } else {
        (fin.iter().sum::<f64>() as f32) / fin.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::Rung;
    use crate::vbytes::periodic_fixture;

    /// Wave-C pin (1) — trained-point sanity: the bench's pre-damage CE at the trained point
    /// must be materially BELOW the SAME measurement on a fresh random-init model (learning
    /// demonstrably happened; the pre-wave-C bench characterized a random-init model).
    #[test]
    fn damage_bench_trained_point_beats_fresh_random_init() {
        let cfg = TrainCfg {
            nh: 12,
            slab: 4,
            rung: Rung::R0,
            eval_shift: 7,
            max_tokens: 4096,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let train = periodic_fixture(8192, b"abcabx");
        let meas = periodic_fixture(1024, b"abcabx"); // a never-trained fresh slice (fixture law)
        let res = damage_benchmark(&cfg, &train, &meas);
        assert_eq!(res.len(), 32, "4 classes × 4 p × 2 arms");
        // D-C2/D-C3's identical-point law: all on-arm pre CEs bit-equal (off arm likewise),
        // and every pre CE finite.
        assert!(res.iter().all(|r| r.pre_ce.is_finite()), "pre CEs finite");
        assert!(res.iter().all(|r| r.spike.is_finite()), "spikes finite on this fixture");
        let on_pre = res.iter().find(|r| r.learning_on).expect("on arm present").pre_ce;
        for r in res.iter().filter(|r| r.learning_on) {
            assert_eq!(r.pre_ce.to_bits(), on_pre.to_bits(), "on-arm pre CEs bit-equal across events");
        }
        let off_pre = res.iter().find(|r| !r.learning_on).expect("off arm present").pre_ce;
        for r in res.iter().filter(|r| !r.learning_on) {
            assert_eq!(r.pre_ce.to_bits(), off_pre.to_bits(), "off-arm pre CEs bit-equal across events");
        }
        // the trainer's exact init law replicated (train_stream's order, same seed):
        let mut sm = SplitMix64::new(cfg.seed);
        let mut fresh_params = Params::new(cfg.nh, cfg.slab, cfg.rung, &mut sm);
        fresh_params.seed_input_rows(&mut sm, 0.05);
        let mut fresh_exec = Exec::new(cfg.nh, cfg.eval_shift);
        let mut fresh_adam = AdamMoments::new(param_count(cfg.nh));
        let mut fresh_rng = ChaCha8::from_u64_seed(cfg.seed ^ SEED_XOR_PRE);
        let fresh_pre =
            pre_window_ce(&cfg, &mut fresh_params, &mut fresh_exec, &mut fresh_adam, true, &meas, 0, &mut fresh_rng);
        assert!(fresh_pre.is_finite(), "fresh measurement finite");
        assert!(
            on_pre < fresh_pre,
            "trained-point CE {on_pre} must beat the fresh random-init CE {fresh_pre} (learning demonstrably happened)"
        );
        // measured-evidence row (deterministic: fixed fixture + fixed seed; the smoke_train
        // target/smoke_stdout.txt precedent — permanent evidence file, not a temp instrument)
        let ev = std::path::Path::new("target").join("wave_c_damage_evidence.txt");
        let _ = std::fs::write(&ev, format!("[wave-C damage] trained-point pre CE = {on_pre:.6} nats < fresh random-init CE = {fresh_pre:.6} nats (256-token pre-window, nh=12, max_tokens=4096)\n"));
    }

    /// Wave-C pin (2) — determinism: `damage_benchmark` twice with the same cfg is bit-identical
    /// (P0-style: f32::to_bits on every numeric field; the trained pass included).
    #[test]
    fn damage_benchmark_is_bit_identical_on_rerun() {
        let cfg = TrainCfg {
            nh: 4,
            slab: 2,
            rung: Rung::R0,
            eval_shift: 7,
            max_tokens: 1024,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let train = periodic_fixture(2048, b"abcdxyz");
        let meas = periodic_fixture(512, b"abcdxyz");
        let a = damage_benchmark(&cfg, &train, &meas);
        let b = damage_benchmark(&cfg, &train, &meas);
        assert_eq!(a.len(), 32);
        assert_eq!(b.len(), 32);
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!((x.class, x.p_pct, x.learning_on), (y.class, y.p_pct, y.learning_on));
            assert_eq!(x.spike.to_bits(), y.spike.to_bits(), "spike bits");
            assert_eq!(x.pre_ce.to_bits(), y.pre_ce.to_bits(), "pre bits");
            assert_eq!(x.tau_rec, y.tau_rec, "tau");
        }
    }

    /// Wave-C pin (3a) — the ReplayStore law (§6.3): 64 segments of exactly 1,024 contiguous
    /// bytes sampled at the 16-scheduled-eval-tick cadence (16 × W_eval bytes), seeded
    /// reproducibly. The FILL is pure (stream, seed)-deterministic and cheap; the measured
    /// trained-point protocol (orig CE finite, F(0) bit law) rides part B on a bounded store.
    #[test]
    fn replay_store_law_64x1024_seeded_reproducible_orig_finite_f0_zero() {
        let eval_shift = 6u32; // W_eval = 64 B; cadence = 16 × 64 = 1,024 tokens
        let stream_len = 65_538usize; // ≥ 64·cadence + 1: the 64-segment law's reach
        let stream = periodic_fixture(stream_len, b"abcdefgh");
        // part A — the fill law (NO training; the sampler is a pure stream/seed function):
        let s1 = sample_replay_store(&stream, eval_shift, 0xBEEF_0001, REPLAY_SEGS);
        let s2 = sample_replay_store(&stream, eval_shift, 0xBEEF_0001, REPLAY_SEGS);
        assert_eq!(s1.segs.len(), 64, "the 64-segment law on a stream affording 64 marks");
        assert_eq!(s1.orig_ce.len(), 64);
        for (a, b) in s1.segs.iter().zip(s2.segs.iter()) {
            assert_eq!(a, b, "seeded fill reproducibility");
        }
        for (a, b) in s1.first_token.iter().zip(s2.first_token.iter()) {
            assert_eq!(a, b, "seeded positions reproducible");
        }
        for seg in s1.segs.iter() {
            assert_eq!(seg.len(), 1024, "1,024 contiguous bytes per segment");
        }
        // cadence geometry: segment j was sampled at mark m_j = j·cadence from the past
        for (j, &ft) in s1.first_token.iter().enumerate() {
            let cadence = ReplayStore::sample_cadence_tokens(eval_shift);
            let m = (j as u64 + 1) * cadence;
            assert!(ft + 1024 <= m, "segment j lies inside its already-streamed past window");
        }
        let s3 = sample_replay_store(&stream, eval_shift, 0xBEEF_0002, REPLAY_SEGS);
        assert!(s3.segs != s1.segs, "a different seed changes the warehouse (seeded, not fixed)");
        // part B — the MEASURED trained-point protocol at a bounded store (d0 rows only):
        let cfg = TrainCfg {
            nh: 4,
            slab: 2,
            rung: Rung::R0,
            eval_shift: 2,
            max_tokens: u64::MAX,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let stream_b = periodic_fixture(4_100, b"abcdefgh");
        let rr = replay_curve_impl(&cfg, &stream_b, 16, 0);
        assert_eq!(rr.store.segs.len(), 16);
        for seg in rr.store.segs.iter() {
            assert_eq!(seg.len(), 1024);
        }
        assert!(
            rr.store.orig_ce.iter().all(|c| c.is_finite()),
            "orig CE finite at the trained point (measured, not the 0.0 skeleton)"
        );
        assert!(rr.orig_mean.is_finite());
        assert_eq!(rr.f_on.len(), 8, "row 0 + the 7 ladder distances");
        assert!(rr.f_on.iter().skip(1).all(|f| f.is_none()), "d_depth 0: no ladder rows measured");
        assert_eq!(rr.populated[0], 16);
        let f0 = rr.f_on[0].expect("d0 row measured");
        assert_eq!(f0.to_bits(), 0u32, "F(0) == +0.0 bit (D-C7: the d=0 replay IS the orig walk)");
        assert!(rr.f0_zero, "f0_zero flag");
    }

    /// Wave-C pin (3b) — the F(d) ladder law: populated, finite, and genuinely walked where the
    /// stream affords it (2^15 reachable); truncation collapse disclosed (D-C7).
    #[test]
    fn replay_f_ladder_populated_finite_real_2pow15_reach() {
        let eval_shift = 10u32; // cadence = 16 × 1024 = 16,384
        let stream = periodic_fixture(50_176, b"abcde"); // T = 50,175 ≥ 2^15 + seg reach
        let cfg = TrainCfg {
            nh: 4,
            slab: 2,
            rung: Rung::R0,
            eval_shift,
            max_tokens: u64::MAX,
            state_rung_auto: false,
            seed: 0xBEEF_0002,
            ..TrainCfg::default()
        };
        let rr = replay_curve_impl(&cfg, &stream, 1, REPLAY_D_LADDER.len());
        assert_eq!(rr.store.segs.len(), 1);
        let seg_end = rr.store.first_token[0] as usize + 1024;
        let d_avail = 50175usize.saturating_sub(seg_end);
        assert!(d_avail >= REPLAY_D_LADDER[0] as usize, "the 2^15 continuation is genuinely reachable");
        assert!(rr.orig_mean.is_finite() && rr.orig_mean_off.is_finite());
        assert!(
            rr.f_on.iter().filter_map(|f| *f).all(|v| v.is_finite()),
            "F(d) on-arm rows finite"
        );
        assert!(
            rr.f_off.iter().filter_map(|f| *f).all(|v| v.is_finite()),
            "F(d) off-arm rows finite"
        );
        assert_eq!(rr.f_on[0].expect("d0"), 0.0, "F(0) row");
        assert!(rr.f_on[1].is_some() && rr.populated[1] == 1, "the 2^15 row genuinely measured");
        // the §6.3 ladder beyond the stream collapses onto the capped measurement (D-C7):
        assert!(rr.populated.iter().skip(1).all(|&n| n == 1), "collapsed distances remain measured (disclosed reuse)");
        // measured-evidence row (deterministic: fixed fixture + fixed seed; the smoke_train
        // target/… precedent — permanent evidence file, not a temp instrument)
        let fmt = |rows: &Vec<Option<f32>>| {
            rows.iter()
                .map(|f| match f {
                    Some(v) => format!("{v:+.6}"),
                    None => "n/a".to_string(),
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        let ev = std::path::Path::new("target").join("wave_c_replay_evidence.txt");
        let _ = std::fs::write(
            &ev,
            format!(
                "[wave-C replay] segs={} orig_mean(learn-on)={:.6} nats orig_mean(learn-off)={:.6} nats\nF learn-on [d0,2^15,2^16,2^17,2^18,2^19,2^20,2^21] = [{}]\nF learn-off = [{}] (fixture: 50,176 B 'abcde' periodic, eval_shift=10, nh=4; distances beyond the stream collapse onto the capped measurement, D-C7)",
                rr.store.segs.len(),
                rr.orig_mean,
                rr.orig_mean_off,
                fmt(&rr.f_on),
                fmt(&rr.f_off)
            ),
        );
    }

    /// Wave-C pin (4) — the F(d) driver is bit-identical on rerun (P0-style determinism),
    /// shapes exact, on a cheap fixture.
    #[test]
    fn replay_curve_is_bit_identical_on_rerun() {
        let eval_shift = 6u32;
        let stream = periodic_fixture(4_608, b"abcxyz");
        let cfg = TrainCfg {
            nh: 4,
            slab: 2,
            rung: Rung::R0,
            eval_shift,
            max_tokens: u64::MAX,
            state_rung_auto: false,
            seed: 0xBEEF_0003,
            ..TrainCfg::default()
        };
        let a = replay_curve_impl(&cfg, &stream, 2, REPLAY_D_LADDER.len());
        let b = replay_curve_impl(&cfg, &stream, 2, REPLAY_D_LADDER.len());
        assert_eq!(a.store.segs, b.store.segs, "segs bit-identical");
        for (x, y) in a.store.orig_ce.iter().zip(b.store.orig_ce.iter()) {
            assert_eq!(x.to_bits(), y.to_bits(), "orig CE bits");
        }
        for (fa, fb) in a.f_on.iter().zip(b.f_on.iter()) {
            match (fa, fb) {
                (Some(x), Some(y)) => assert_eq!(x.to_bits(), y.to_bits(), "F on-arm bits"),
                (None, None) => {}
                _ => panic!("F table shape drifted"),
            }
        }
        for (fa, fb) in a.f_off.iter().zip(b.f_off.iter()) {
            match (fa, fb) {
                (Some(x), Some(y)) => assert_eq!(x.to_bits(), y.to_bits(), "F off-arm bits"),
                (None, None) => {}
                _ => panic!("F table shape drifted"),
            }
        }
        assert_eq!(a.f0_zero, b.f0_zero, "F(0) law stable");
    }

    /// Wave-C pin (5) — the §6.4 P4 predicates as literal logic: p4 (i) (all 4 classes ≤ 2^17,
    /// learning on, p = 25 %; capped ⇒ NOT recovered; other p rows ignored) and p4 (ii)
    /// (quant ≤ 1.10× control for ≥ 3 of 4 classes; capped counts at the §6.3 cap, D-C9).
    /// NOTE: no pass/fail direction on REAL data is pinned — §6.4 pins the predicate, the
    /// fixture decides its truth (a tripping gate is a report: §6.4 gate discipline).
    #[test]
    fn p4_i_and_p4_ii_follow_the_section_6_4_predicates() {
        let horizon = HORIZON_TOKENS as u64;
        let mk = |class: DamageClass, tau: Option<u64>| DamageResult {
            class,
            p_pct: 25,
            spike: 1.0,
            tau_rec: tau,
            learning_on: true,
            pre_ce: 1.0,
        };
        let classes = [DamageClass::ZeroUnits, DamageClass::RandomSynapse, DamageClass::StateReset, DamageClass::KillTopSyn];
        let ok4: Vec<DamageResult> = classes.iter().map(|&c| mk(c, Some(horizon))).collect();
        assert!(crate::gates::p4_i(&ok4).pass, "recovery AT the cap counts as within 2^17 (inclusive reading)");
        let mut capped = ok4.clone();
        capped[2].tau_rec = None; // a capped (unrecovered) event must fail the (i) predicate
        assert!(!crate::gates::p4_i(&capped).pass, "capped = NOT recovered within 2^17");
        let mut wrong_p = ok4.clone();
        wrong_p[0].p_pct = 5; // the predicate reads the p = 25 % learning-on events only
        assert!(!crate::gates::p4_i(&wrong_p).pass, "missing p=25% row ⇒ fail (not silently skipped)");
        let mut off_arm = ok4.clone();
        off_arm[3].learning_on = false;
        assert!(!crate::gates::p4_i(&off_arm).pass, "learning-off rows ignored ⇒ missing p=25% on-row ⇒ fail");
        // (ii): the 1.10× ratio over ≥ 3 of 4 classes (boundary inclusive, f64 law):
        let quant_fast: Vec<DamageResult> = classes.iter().map(|&c| mk(c, Some(100))).collect();
        let ctrl_mixed: Vec<DamageResult> = classes
            .iter()
            .enumerate()
            .map(|(i, &c)| mk(c, if i < 2 { Some(100) } else { Some(1_000) }))
            .collect();
        assert!(crate::gates::p4_ii(&quant_fast, &ctrl_mixed).pass, "4/4 within 1.10× ⇒ pass");
        let quant_slow: Vec<DamageResult> = classes
            .iter()
            .enumerate()
            .map(|(i, &c)| mk(c, if i < 2 { Some(1_000) } else { Some(100) }))
            .collect();
        let ctrl_fast: Vec<DamageResult> = classes.iter().map(|&c| mk(c, Some(100))).collect();
        let row = crate::gates::p4_ii(&quant_slow, &ctrl_fast);
        assert!(!row.pass, "2/4 within 1.10× ⇒ fail (the threshold is ≥ 3)");
        let mut boundary = quant_fast.clone();
        boundary[0].tau_rec = Some(110); // exactly 1.10× of the 100-token control
        assert!(crate::gates::p4_ii(&boundary, &ctrl_fast).pass, "1.10× boundary is inclusive");
        // capped arms count at the §6.3 cap in the ratio (D-C9):
        let mut quant_capped = quant_fast.clone();
        quant_capped[0].tau_rec = None; // → 2^17 as the value
        let mut ctrl_capped = quant_fast.clone();
        ctrl_capped[0].tau_rec = None; // ratio 1.0 ⇒ within
        assert!(crate::gates::p4_ii(&quant_capped, &ctrl_capped).pass, "capped vs capped = ratio 1 (cap law)");
        // a capped-quant vs recovered(fast)-control CLASS is not within; 2 such classes ⇒ fail,
        // 1 ⇒ the 3/4 majority still passes (the majority boundary law):
        let mut two_capped = quant_fast.clone();
        two_capped[0].tau_rec = None;
        two_capped[1].tau_rec = None;
        assert!(!crate::gates::p4_ii(&two_capped, &quant_fast).pass, "2/4 capped-vs-recovered (ratio ≫ 1) ⇒ fail");
        let mut one_capped = quant_fast.clone();
        one_capped[0].tau_rec = None;
        assert!(crate::gates::p4_ii(&one_capped, &quant_fast).pass, "1/4 failing class ⇒ 3/4 majority still passes");
    }

    /// Wave-C pin (6) — the §6.4 P4 runner + the fixed P4-H comparator on a real small
    /// fixture: the three rows are deterministic well-formed reports (finite detail, stable
    /// pass bits) and p4_h returns finite, deterministic means (never-empty with the cap law).
    #[test]
    fn p4_report_rows_wellformed_and_deterministic() {
        let cfg = TrainCfg {
            nh: 4,
            slab: 2,
            rung: Rung::R0,
            eval_shift: 7,
            max_tokens: 512,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let train = periodic_fixture(2048, b"abcdxyz");
        let held = periodic_fixture(512, b"abc");
        let (ra, rb, rh) = p4_report(&cfg, &train, &held);
        let (ra2, rb2, rh2) = p4_report(&cfg, &train, &held);
        for (x, y, name) in [(ra, ra2, "P4-i"), (rb, rb2, "P4-ii"), (rh, rh2, "P4-H")] {
            assert_eq!(x.pass, y.pass, "{name} row determinism (pass bit)");
            assert_eq!(x.detail, y.detail, "{name} row determinism (detail)");
            assert!(!x.detail.is_empty(), "{name} detail present");
            assert!(x.gate == crate::gates::Gate::P4, "{name} row on the P4 gate");
        }
        let (sr, rn) = p4_h(&cfg, &held);
        assert!(sr.is_finite() && rn.is_finite(), "p4_h means finite (cap law: the arms are never empty)");
        let (sr2, rn2) = p4_h(&cfg, &held);
        assert_eq!(sr.to_bits(), sr2.to_bits(), "P4-H SR mean bit-identical");
        assert_eq!(rn.to_bits(), rn2.to_bits(), "P4-H RN mean bit-identical");
        // measured-evidence row (deterministic: fixed fixture + fixed seed; the smoke_train
        // target/smoke_stdout.txt precedent — permanent evidence file, not a temp instrument)
        let ev = std::path::Path::new("target").join("wave_c_p4_evidence.txt");
        let _ = std::fs::write(
            &ev,
            format!(
                "[wave-C P4] trained-bench means (learning on, code-randomization): SR τ_rec = {sr:.3} tokens ≤ RN τ_rec = {rn:.3} tokens (P4-H pass = {pass}, nh=4, max_tokens=512)\n",
                pass = crate::gates::p4_hypothesis_h(sr, rn).pass
            ),
        );
    }
}
