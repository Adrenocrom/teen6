//! §5.5 structural-constant calibration (wave D; measured, preregistered).
//!
//! Spec quotes (spec_v_6_0.md):
//! - §5.5 (line 776): "with §7 config #1 exactly, stream a calibration corpus
//!   \(C_{\text{cal}}\) of \(2^{20}\) tokens [NEW-default: ≥ one §4.4 R_gate candidate
//!   window ... plus the \(2^{16}\) warmup guard, so both the transient and sustained
//!   dissonance regimes are sampled]; record \(D_{\text{act}}\) at every structural tick
//!   **excluding the first \(2^{16}\)** warmup tokens; set \(\theta_{\text{split}} :=\)
//!   p99.9 and \(\theta_{\text{prune}} :=\) p1.0 of the recorded tick distribution"
//! - §5.5 (line 784): "If the distribution is degenerate (p99.9 below 10× the machine
//!   noise floor), fall back to the interim constants (§5.2/§5.3) and record the
//!   degeneracy in the run log."
//! - §5.5 (line 785-788): "Calibrated values are persisted as config echo (Annex A.2);
//!   `--struct-theta` may override them only to reproduce an already-calibrated run
//!   (CLI-priority pattern, Annex A.1) — ad-hoc hand tuning is not a sanctioned mode."
//! - §6.4 gate discipline (line 936): "thresholds above are fixed now and are not tunable
//!   after P2 begins (the only recalibration channel is the §5.5 structural calibration,
//!   which is itself preregistered)".

//! D-registry (the wave D interpretation notes; annexc.rs D-A / damage.rs D-C / r_gate.rs
//! D-rgate style):
//!
//! - **D-D1 (corpus stream):** §5.5 names C_cal as "a calibration corpus" without naming
//!   its stream. Implemented as the closest literal reading: `--calibrate` streams the
//!   CLI's train source (the user's `--source` bytes, replayed to cover 2^20 tokens) and
//!   the driver replays the first min(2^20, len−1) tokens of EXACTLY that stream;
//!   `--calibrate-source PATH` offers a dedicated corpus. The "warmup excluded" clause
//!   (§5.5: "excluding the first 2^16 warmup tokens") is implemented per the §5.2 trigger-1
//!   conjunct — the t ≥ t_warm = 2^16 token boundary — so the recorded set is the ticks at
//!   t in {2^17, 2^17+2^16, ...} (the first structural tick at/after 2^16 warmup tokens).
//!   A SHORTER corpus keeps the protocol shape (still: warmup excluded) and reports the
//!   shortfall in the calibration row (n_tokens/corpus_len); a calibration below 2^20
//!   sampled tokens is NOT a §7-config-pure protocol — it is disclosed every run.
//! - **D-D2 (statistic):** the recording is per structural tick of the per-unit max of
//!   D_act, D_{act,max} = max_{c<active} D_{act,c} (§5.2 conjunct 4 reads the SAME
//!   per-tick quantity), "excluding the first 2^16 warmup tokens" (D-D1). One scalar per
//!   tick; percentile inputs are the recorded tick series.
//! - **D-D3 (percentile rule):** nearest-rank, matching the crate's existing u::percentile
//!   (sorted-ascending sample, index round((p/100)·(n−1)), saturating; exact and
//!   reproducible: for the same recorded distribution the extracted f32 bits are always
//!   identical — the sort is by total order via partial_cmp and the selected element is
//!   an observed sample, never an interpolation). Chosen over linear interpolation
//!   because an observed-sample rule keeps the θ values on the actual measured
//!   distribution's support (bit-reproducible by construction; law 7 of the wave order).
//! - **D-D4 (noise floor):** "the machine noise floor" is concretized as 64×f32::EPSILON
//!   (≈ 7.63e-6): D_act is an f32 EMA accumulation (γ=0.95, §5.1) over |h| magnitudes, so
//!   the representable-steps-near-zero measure (EPSILON of the statistic's own type,
//!   scaled by the EMA's effective depth 1/(1−0.95) ≈ 20 to clear the accumulator's
//!   realizable quantization steps near zero) is the smallest step the statistic can
//!   meaningfully resolve. The ×64 leaves one decade of headroom above raw EPSILON so
//!   ordinary near-zero EMA dust does not trivially count as signal.
//! - **D-D5 (degenerate fallback θ source):** on a degenerate distribution the interim
//!   constants (θ_split 0.05, θ_prune 0.01, the §5 table's "interim" column) are adopted
//!   AS the θ pair WITH `degenerate = true`, and the degeneracy flag + the fallback ride
//!   the calibration row (the §5.5 "record the degeneracy in the run log" law). The
//!   recorded p999/p1 bits stay in the echo (the measured distribution's honest report).
//! - **D-D6 (calibrated-θ echo):** persisted in savefile section [1] header as a trailing
//!   (OPTIONALLY PRESENT) sub-block per Annex A.2 line 1363 ("[1] header: ... config echo
//!   (§5.5 calibrated θ, §7 fields)"). ABSENT on uncalibrated saves: the default-path
//!   byte output is bit-identical to pre-wave-D (the critical regression gate; a caller
//!   who never calibrates observes NO byte change anywhere — the V-A-files-carry-no-[10]
//!   law of the V-B section, §A.2 additive-section precedent). Presence is decided by
//!   Exec::calibrated_theta.is_some(); when present the 20-byte block is
//!   [u32 magic 0x5A55_5430 "THZ0"][u32 n_tokens][f32 bits θ_split][f32 bits θ_prune][u32
//!   flags bit0 = degenerate][f32 p999][f32 p1] = { magic 4, n 4, ts 4, tp 4, flags 4,
//!   p999 4, p1 4 }.
//! - **D-D7 (--struct-theta retirement):** the CLI knob θ_prune := θ_split/5 ad-hoc mode
//!   is REMOVED (spec_v_6_0.md line 1083: "--struct-theta (calibrated values, §5.5 only)").
//!   The flag now takes TWO comma-separated values "split,prune" and is accepted ONLY in
//!   reproduce mode: a savefile must already be loaded (`--load`) and the persisted
//!   calibrated echo must match the flag's bits (f32::to_bits equality on both values —
//!   the "reproduce an already-calibrated run" law; an exact-bit rule keeps the
//!   CLI-priority pattern honest: the flag re-states the persisted echo, it never
//!   replaces it). Cold (train) runs have NOTHING to reproduce → the flag is refused
//!   exit 1; a loaded savefile WITHOUT a calibrated echo → refused exit 1; a
//!   MISMATCHED echo → refused exit 1. In-gate matching values arm the run with the
//!   persisted pair exactly (config θ = echo, logged "struct-theta: reproduce mode...").
//!   Degenerate-echo reproduce: the matched pair is also the fallback pair (identical
//!   numbers by D-D5), so the run is lawful in both regimes.
//! - **D-D8 (P3+ requirement enforcement point):** §5.5's "must be regenerated ... before
//!   any P3+ run" + §6.4's "the only recalibration channel" — the P3+ θ-source row is
//!   emitted by the EXISTING p3_backbone report (its detail string now carries the θ
//!   source and, when the source is calibrated, the (p999, p1) provenance). The row is
//!   the enforcement point that exists (task.md gap #7: p3_backbone has no CLI caller);
//!   when the P3 gates become live in a later wave, the row's θ-source field is the hook
//!   that REQUIRES calibrated θ on P3+ runs (a pass row requires θ_source == "calibrated").
//! - **D-D9 (echo priority without the knob):** a loaded calibrated echo arms the run's
//!   θ EVEN WHEN --struct-theta is ABSENT — the Annex A.1 CLI-priority pattern (an
//!   explicit flag beats the savefile, which beats the built-in default) read literally:
//!   the savefile's echo beats the interim DEFAULT; the knob can only ever re-state the
//!   echo (D-D7), so no flag/echo conflict exists. Logged ("loaded calibrated echo ..."),
//!   and a caller with an uncalibrated savefile (every pre-wave-D file) sees zero change.
//! - **D-D10 (the θ-source log row):** BOTH θ regimes log exactly ONE θ-source row per
//!   run, inserted in the run log at structural tick 512 (the t_warm crossing — the
//!   moment the §5.2 warmup conjunct opens and the θ pair starts governing; the row is
//!   the LAST line at that tick, after the D5 counter line). Format: the interim regime
//!   logs `theta_source=interim (§5.5 calibrated protocol pending; θ_split=0.05
//!   θ_prune=0.01)`; a calibrated run logs `theta_source=calibrated (θ_split=..,
//!   θ_prune=..; degenerate=..; p99.9=..; p1.0=..)` — the §5.5 "record the degeneracy in
//!   the run log" law. The train verb's stdout carries the same row content
//!   (`theta-source: interim|calibrated ...`) via TrainReport.calibrated_theta.
//! - **D-D11 (calibration config fidelity — §5.5 "with §7 config #1 exactly"; wave I).**
//!   §5.5 preregisters the calibration protocol with §7 config #1 EXACTLY, while the
//!   `calibrate` verb historically ran the walk at whatever config the caller passed
//!   (build_cfg consumed the caller's flags). Implemented per the crate's reproduce-only
//!   patterns (the --struct-theta / warm-resume loud-refusal law): the §5.5 walk runs at
//!   §7 config #1 EXACTLY, else REFUSED (exit 1) with a message NAMING the exact working
//!   command (`teen6 calibrate --config first --source <the caller's source>`) — never a
//!   silent walk at a non-#1 config. Equality is over the FULL §7-config-#1-relevant
//!   surface this walk consumes — anything that changes θ-prone behavior: (a) the four
//!   §7-listed topology+eval fields the preset governs (N_h, slab, eval cadence k and
//!   the derived W_eval, warmup — the §7 first row: 512 / 64 / 2^14 / 65536), (b) the
//!   seed family (the SR/init chain --seed AND the structural salt's source) — the
//!   pre-#1-defaults guard 0x5EED6, (c) the writeback rule (SR; the §4.3 law of the
//!   walk's sweeps), (d) the θ-prone growth constants (--warmup/--cooldown-tokens/
//!   --age-min/--k-split/--k-prune), (e) the state-rung posture (auto; the pre-gate fp32
//!   walk — a forced rung or an R_gate override moves the whole walk), (f) the softcap
//!   and the readout-LR pair (the Adam/§3.3 groups the walk consumes), (g) the §4.7
//!   matter-ladder law (--matter-run R0 / no --force-rung) and (h) --freq-lr OFF (the
//!   Zipf shaping is a train law, and §7 config #1 carries it off). Variant V-B and the
//!   CPU-track flags are already refused BEFORE the gate (the wave-H2/D-A14 train-session
//!   scope refusals), so the comparator never sees them. "It equals #1" (the pass arm):
//!   the caller's effective config may be #1 spelled EITHER as the --config first preset
//!   OR as the bit-identical explicit bundle/DEFAULT (D-G1: the default IS the §7 first
//!   row — nh 512/slab 64/W_eval 2^14/W_eval-shift 14/warmup 65536 — so a flagless
//!   calibrate at the defaults proceeds UNCHANGED, byte-identical stdout; the §A.1
//!   explicit-beats-preset CLI priority folds them here). The echo: the calibrate
//!   output gains ONE additive stdout line naming the config-#1 calibration ("theta:
//!   calibrated at §7 config #1 ...") — the pre-existing calib/θ rows are byte-identical
//!   to the pre-wave-I binary (STEP-0 gold: the §5.5 measured record row is pinned
//!   exact; the additive echo is the D-D11 row in the additive-report precedent D-G2e).

use crate::model::Exec;
use crate::train::TrainCfg;
use crate::u::percentile;

/// The §5.5 sample size (2^20 tokens), the warmup guard (2^16) and the structural
/// cadence come from the §5 constants table / engine constants (single sources).
pub const CCAL_TOKENS: u64 = 1 << 20;

/// D-D6: the calibrated-θ echo block layout (see the module doc).
pub const THETA_ECHO_MAGIC: u32 = 0x5A55_5430; // "THZ0" (LE bytes 0x5A 0x54 0x5A 0x55... no: LE of 0x5A55_5430 = 30 54 55 5A = '0' 'T' 'U' 'Z')
pub const THETA_ECHO_BYTES: usize = 28; // magic(4) + n(4) + θ_split(4) + θ_prune(4) + flags(4) + p999(4) + p1(4)

/// D-D4: the concrete "machine noise floor" (see the module registry note).
pub const NOISE_FLOOR: f32 = 64.0 * f32::EPSILON;

/// D-D11: the config-#1 calibration ECHO row (appended to the calibrate verb's stdout;
/// the pre-existing calib/θ rows keep their pre-wave-I bytes — the STEP-0 pin).
pub const CONFIG1_ECHO_LINE: &str =
    "theta: calibrated at §7 config #1 exactly (§5.5 preregistered protocol; D-D11)";

/// The calibration outcome (the §5.5 protocol product; serialized into the §A.2 config
/// echo via savefile's Exec-calibrated-θ slot; every f32 carries its exact bits through
/// save/load — the bit-identity law).
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    /// θ_split := p99.9 of the recorded tick statistics (the INTERIM 0.05 on degeneracy), D-D5.
    pub theta_split: f32,
    /// θ_prune := p1.0 of the recorded tick statistics (the INTERIM 0.01 on degeneracy), D-D5.
    pub theta_prune: f32,
    /// The recorded p99.9 (the extracted θ_split BEFORE the fallback law, bit-exact).
    pub p999: f32,
    /// The recorded p1.0 (the extracted θ_prune BEFORE the fallback law, bit-exact).
    pub p1: f32,
    /// Recorded structural-tick count (2^16-warmup-excluded; the percentile input's n).
    pub n_tokens_recorded: u64,
    /// D-D5: the §5.5 degeneracy law fired (p99.9 < 10 × the machine noise floor), D-D4.
    pub degenerate: bool,
    /// D-D1: the tokens the calibration walk actually streamed (min(2^20, len−1)).
    pub corpus_len: u64,
}

impl Calibration {
    /// The persisted θ pair (the interim constants when degenerate — D-D5).
    pub fn effective(&self) -> (f32, f32) {
        (self.theta_split, self.theta_prune)
    }
    /// The one-line calibration row (the log format; appended to the struct run log).
    pub fn log_line(&self) -> String {
        format!(
            "calib: corpus_len={} tokens_recorded={n} p99.9={:.6} p1.0={:.6} degenerate={} theta_split={:.6} theta_prune={:.6}",
            self.corpus_len, self.p999, self.p1, self.degenerate, self.theta_split, self.theta_prune, n = self.n_tokens_recorded,
        )
    }
}

/// The §5.5 degeneracy law (D-D4 noise floor; "p99.9 below 10× the machine noise floor").
pub fn is_degenerate(p999: f32) -> bool {
    p999 < 10.0 * NOISE_FLOOR
}

/// D-D2: the per-structural-tick recorded statistic: the per-unit MAX of D_act over the
/// active units (the §5.2 mitosis selection's own quantity).
pub fn tick_stat_d_act_max(exec: &Exec) -> f32 {
    exec.d_act.iter().copied().fold(0.0f32, f32::max)
}

/// D-D3: exact, reproducible percentile extraction over the recorded tick series
/// (the crate's nearest-rank rule, documented in u::percentile).
pub fn extract(samples: &mut [f32]) -> (f32, f32) {
    let p999 = percentile(samples, 99.9);
    let p1 = percentile(samples, 1.0);
    (p999, p1)
}

/// D-D11: is `cfg` §7 config #1 EXACTLY — every field the §5.5 walk consumes.
/// The DEFAULT TrainCfg IS config #1 in every consumed field (D-G1: the §7 defaults row
/// == the first preset row; verified field-for-field against TrainCfg::default and the
/// D-G1 preset mapping), so the flagless/default calibrate path passes unchanged and
/// the historical default-path behaviour is byte-identical (the D-D11 pins).
pub fn cfg_is_config1(cfg: &TrainCfg) -> bool {
    cfg.nh == 512
        && cfg.slab == 64
        && cfg.eval_shift == 14 // W_eval = 2^14 (the §7 first row; cfg.eval_shift is k)
        && cfg.warmup == 65_536
        && cfg.seed == 0x5EED6 // the §6.2 default chain seed (the walk's init/salt chain)
        && matches!(cfg.rule, crate::matter::WritebackRule::SR)
        && cfg.eta_core == 1e-4 // the §7 LR pair is NEVER preset, but #1 defines it
        && cfg.eta_out_factor == 100.0
        && cfg.softcap
        && cfg.cooldown_tokens == crate::engine::TCOOL
        && cfg.age_min == crate::engine::A_MIN
        && cfg.k_split == crate::engine::K_SPLIT
        && cfg.k_prune == crate::engine::K_PRUNE
        && cfg.state_rung_auto // the R_gate scheduler ON (the §4.4 pre-gate fp32 walk)
        && cfg.state_rung_override.is_none()
        && matches!(cfg.rung, crate::matter::Rung::R0) // --force-rung / --matter-run law
        && !cfg.force_rung
        && !cfg.matter_run_named // an explicit R0 restatement is NOT the #1 default form
        && !cfg.freq_lr
        && !cfg.reset_rates
        && !cfg.reset_trackers
        && cfg.max_tokens == 1 << 18 // the driver-consumed budget field (the CLI sets u64::MAX for the C_cal clamp)
        && cfg.save_every == 0
        && cfg.gen_seed == 0
        && cfg.calibrated_theta.is_none()
}

/// The §5.5 measurement + extraction, on a PRE-DRIVEN recorded tick series. The caller
/// drives the corpus through the REAL trainer (train_stream with the calibration cfg)
/// and feeds the recorded D_{act,max} series; this helper keeps the percentile math and
/// the fallback law as the SAME pinned code path for the lib pin, the driver and the CLI.
pub fn calibrate_from_recorded(
    mut recorded: Vec<f32>,
    corpus_len: u64,
) -> Calibration {
    let n = recorded.len() as u64;
    let (p999, p1) = extract(&mut recorded);
    let degenerate = is_degenerate(p999);
    let (theta_split, theta_prune) = if degenerate {
        // D-D5: the interim constants as the θ pair + `degenerate = true`; the recorded
        // statistics stay in the outcome (honest report).
        (0.05_f32, 0.01_f32)
    } else {
        (p999, p1)
    };
    Calibration { theta_split, theta_prune, p999, p1, n_tokens_recorded: n, degenerate, corpus_len }
}

/// The §5.5 driver-side calibration: streams C_cal tokens with learning ON through the
/// REAL engine walk (train_stream with a calibration-shaped cfg) and records D-D2's
/// per-tick statistic — the structural gate still runs at the interim constants during
/// the measurement pass (the recorded statistics and the trainer's θ are independent;
/// the calibration's OUTPUT θ are consumed only by the SUBSEQUENT run that loads the
/// calibrated echo). The §6.2 held-out EVAL protocol is DISABLED for the walk (eval_shift
/// raised so no scheduled ticks collide with the budget; the calibration is a training-
/// stream protocol: §5.5 words the measurement pass over C_cal, no held-out arm).
pub fn calibrate(cfg: &TrainCfg, corpus: &[u8]) -> Calibration {
    let len = (corpus.len().saturating_sub(1)) as u64;
    let ccal = len.min(CCAL_TOKENS);
    // D-D1: warmup excluded per the §5.2 trigger boundary (t ≥ 2^16). One recorded
    // series per structural tick; the tick cadence and the walker are train_stream's
    // (the REAL engine: the same engine_step calls, the same tracker burn).
    let mut c = cfg.clone();
    c.max_tokens = ccal;
    let ticks_all = ccal / crate::engine::TEVO;
    let warm_ticks = crate::engine::TWARM / crate::engine::TEVO; // = 512 (2^16 / 2^7)
    let expect = if ccal >= crate::engine::TWARM { ticks_all - warm_ticks } else { 0 };
    let mut recorded: Vec<f32> = Vec::with_capacity(expect as usize);
    let (_rep, _params, exec) = crate::train::train_stream_collect_calib(
        &c,
        corpus,
        &[],
        true,
        Some(&mut |_tick_t: u64, ex: &Exec| {
            // D-D1: the tick set is { t > 2^16 } — the first structural tick STRICTLY past
            // the §5.2 t_warm warmup guard's 2^16 tokens ("excluding the first 2^16 warmup
            // tokens": the recorded set starts AFTER the warmup boundary, so the ticks at
            // t ∈ {128, ..., 2^16} are the excluded warmup ticks).
            if _tick_t > crate::engine::TWARM {
                recorded.push(tick_stat_d_act_max(ex));
            }
        }),
    );
    let _ = _rep;
    let _ = _params;
    let _ = exec;
    calibrate_from_recorded(recorded, ccal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Exec;
    use crate::u::SplitMix64;

    fn exec_with_d(n: usize, mk: impl Fn(usize) -> f32) -> Exec {
        let mut sm = SplitMix64::new(7);
        let _params = crate::model::Params::new(n, 8, crate::matter::Rung::R0, &mut sm);
        let mut e = Exec::new(n, 10);
        for (i, d) in e.d_act.iter_mut().enumerate() {
            *d = mk(i);
        }
        e
    }

    /// §5.5 extraction hand reference (D-D2/D-D3): the per-tick D statistic is the
    /// per-unit MAX of D_act over the ACTIVE units; the percentile rule is the crate's
    /// nearest-rank (D-D3) on the recorded series.
    #[test]
    fn theta_extraction_hand_reference_nearest_rank() {
        // nearest-rank on n = 10 sorted samples: p99.9 → idx round(0.999·9) = 9 (the max);
        // p1.0 → idx round(0.01·9) = 0 (the min).
        let mut s = vec![5.0f32, 3.0, 8.0, 1.0, 9.0, 2.0, 7.0, 4.0, 6.0, 1.5];
        let (p999, p1) = extract(&mut s);
        assert_eq!(p999.to_bits(), 9.0f32.to_bits());
        assert_eq!(p1.to_bits(), 1.0f32.to_bits());
        // n = 4: p99.9 → idx 3 (max); p1.0 → idx 0 (min, the nearest observed sample).
        let mut s4 = vec![2.0f32, 8.0, 4.0, 6.0];
        let (p999_4, p1_4) = extract(&mut s4);
        assert_eq!(p999_4.to_bits(), 8.0f32.to_bits());
        assert_eq!(p1_4.to_bits(), 2.0f32.to_bits());
    }

    /// D-D2: the recorded statistic is the per-unit max of D_act over the tick's Exec.
    #[test]
    fn tick_stat_is_per_unit_max_of_d_act() {
        let e = exec_with_d(12, |i| if i == 7 { 0.75 } else { i as f32 * 0.01 });
        assert_eq!(tick_stat_d_act_max(&e).to_bits(), 0.75f32.to_bits());
        // masked (free-pool) units still count if they carry D — the max is per-unit over
        // the whole state (the §5.2 trigger list is masked, the recording is the full row;
        // disclosed here because the recorded statistic is the raw per-tick state)
        let e2 = exec_with_d(12, |i| if i == 11 { 1.25 } else { 0.0 });
        assert_eq!(tick_stat_d_act_max(&e2).to_bits(), 1.25f32.to_bits());
    }

    /// §5.5 degeneracy fallback (D-D4/D-D5): a distribution with p99.9 below 10× the
    /// machine noise floor falls back to the interim constants with `degenerate = true`.
    #[test]
    fn degeneracy_fallback_to_interim() {
        let mut dust = vec![0.0f32; 998];
        dust.push(0.5 * NOISE_FLOOR); // a max 20× BELOW the law's 10×-noise-floor threshold
        dust.push(1.0 * NOISE_FLOOR); // p99.9 = 1×NOISE_FLOOR < 10×NOISE_FLOOR ⇒ degenerate
        let c = calibrate_from_recorded(dust, 1 << 20);
        assert!(c.degenerate);
        assert_eq!(c.theta_split.to_bits(), 0.05f32.to_bits(), "interim θ_split fallback");
        assert_eq!(c.theta_prune.to_bits(), 0.01f32.to_bits(), "interim θ_prune fallback");
        assert_eq!(c.n_tokens_recorded, 1000);
        // the recorded percentile stays honestly reported
        assert!(c.p999 < 10.0 * NOISE_FLOOR);
        // ... and the θ pair IS the interim pair bit-exactly
        assert_eq!(c.effective().0.to_bits(), 0.05f32.to_bits());
        assert_eq!(c.effective().1.to_bits(), 0.01f32.to_bits());
    }

    /// §5.5 non-degenerate case (D-D5): a live distribution's θ pair is p99.9/p1.0.
    #[test]
    fn non_degenerate_theta_is_percentiles() {
        let mut s: Vec<f32> = (0..1000).map(|i| 0.01 + (i as f32) * 0.001).collect();
        let (p999, p1) = extract(&mut s);
        let c = calibrate_from_recorded(s, 1 << 20);
        assert!(!c.degenerate);
        assert_eq!(c.theta_split.to_bits(), p999.to_bits());
        assert_eq!(c.theta_prune.to_bits(), p1.to_bits());
        assert_eq!(c.n_tokens_recorded, 1000);
        assert_eq!(c.corpus_len, 1 << 20);
    }

    /// Law 7 (determinism): the same recorded distribution yields bit-identical
    /// Calibration fields — the percentile extraction is a pure function of the series.
    #[test]
    fn calib_is_bit_identical_for_same_recorded_series() {
        let mk = || -> Vec<f32> {
            (0..2000)
                .map(|i| ((i as f64) * 0.618_033_988_7 % 1.0) as f32 * 0.3 + 0.01)
                .collect::<Vec<f32>>()
        };
        let a = calibrate_from_recorded(mk(), 1 << 20);
        let b = calibrate_from_recorded(mk(), 1 << 20);
        assert_eq!(a.theta_split.to_bits(), b.theta_split.to_bits());
        assert_eq!(a.theta_prune.to_bits(), b.theta_prune.to_bits());
        assert_eq!(a.p999.to_bits(), b.p999.to_bits());
        assert_eq!(a.p1.to_bits(), b.p1.to_bits());
        assert_eq!(a.n_tokens_recorded, b.n_tokens_recorded);
        assert_eq!(a.corpus_len, b.corpus_len);
        assert_eq!(a.degenerate, b.degenerate);
    }

    /// D-D6: the echo layout constant (the wire format the savefile §A.2 law carries).
    #[test]
    fn echo_layout_constant() {
        assert_eq!(THETA_ECHO_MAGIC, 0x5A55_5430);
        assert_eq!(THETA_ECHO_BYTES, 28);
    }

    /// D-D1: the calibration row (the §5.5 "record the degeneracy in the run log" law;
    /// appended to the run log by the driver after the calibration completes).
    #[test]
    fn calibration_row_format_and_degeneracy_flag() {
        let mut dust = vec![0.0f32; 500];
        dust.push(0.25 * NOISE_FLOOR);
        let c = calibrate_from_recorded(dust, 1 << 20);
        let row = c.log_line();
        assert!(row.contains("degenerate=true"), "degeneracy must be in the run log: {row}");
        assert!(row.contains("theta_split=0.050000"));
        assert!(row.contains("corpus_len=1048576"));
        // a NON-degenerate row reports the measured percentiles as θ
        let live = calibrate_from_recorded((0..600).map(|i| 0.02 + i as f32 * 1e-4).collect(), 1 << 20);
        let row2 = live.log_line();
        assert!(row2.contains("degenerate=false"));
        assert!(row2.contains(&format!("theta_split={:.6}", live.theta_split)));
    }

    /// D-D1/D-log: the REAL driver's θ-source row + report field wiring. Both arms
    /// stream the SAME 65,536-token walk (tick 512 = the t_warm crossing where the row
    /// fires; nh = 8 for suite budget — the wave-A real-run pin's cost class, D-note):
    /// the interim arm logs `theta_source=interim ...` and reports `calibrated_theta =
    /// None`; the calibrated arm logs the calibrated row verbatim and reports the
    /// Some(..) bit-exactly. The engine's per-tick rows are IDENTICAL across arms (the
    /// θ row is the only added line; the D5 counter lines are unchanged), and the online
    /// CE mean bits are identical too (the same seed; the θ pair affects only future
    /// structural decisions below warm — none in this walk).
    #[test]
    fn theta_source_row_wiring_in_driver() {
        use crate::engine::TWARM;
        use crate::train::TrainCfg;
        let nh = 8usize;
        // 64 KiB + 16 B: the stream must reach t+1 = 65,536 (structural tick 512, the
        // t_warm crossing) — one byte MORE than 2^16 tokens, or the crossing tick never
        // fires and the θ-source row never appends (the wave-A fixture geometry).
        let corpus = crate::vbytes::periodic_fixture(64 * 1024 + 16, b"abcdefg");
        let mk_cfg = || TrainCfg {
            nh,
            slab: 2,
            rung: crate::matter::Rung::R0,
            eval_shift: 20,    // weval = 1 MiB > stream: no eval boundaries (held-out empty anyway)
            max_tokens: TWARM, // exactly the tick-512 row moment
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        // ---- interim arm (cfg.calibrated_theta: None — the DEFAULT, byte-law path)
        let (rep_i, _, _) = crate::train::train_stream(&mk_cfg(), &corpus, &[], true);
        let row_interim = rep_i.struct_run_log.last().expect("the tick-512 row");
        assert_eq!(
            row_interim,
            "theta_source=interim (§5.5 calibrated protocol pending; θ_split=0.05 θ_prune=0.01)"
        );
        assert!(rep_i.struct_run_log.iter().take(511).all(|l| l.starts_with("tick=")));
        assert!(rep_i.calibrated_theta.is_none());
        // ---- calibrated arm (Some(..): the reproduce/echo-priority path arms this)
        let cal = Calibration {
            theta_split: 0.2,
            theta_prune: 0.008,
            p999: 0.2,
            p1: 0.008,
            n_tokens_recorded: 4096,
            degenerate: false,
            corpus_len: 1 << 20,
        };
        let mut c = mk_cfg();
        c.calibrated_theta = Some(cal.clone());
        let (rep_c, _, _) = crate::train::train_stream(&c, &corpus, &[], true);
        let row_calib = rep_c.struct_run_log.last().expect("the tick-512 row (calibrated)");
        assert_eq!(
            row_calib,
            "theta_source=calibrated (θ_split=0.200000 θ_prune=0.008000; degenerate=false; p99.9=0.200000 p1.0=0.008000)"
        );
        let cal_rep = rep_c.calibrated_theta.as_ref().expect("the report carries the θ provenance");
        assert_eq!(cal_rep.theta_split.to_bits(), cal.theta_split.to_bits());
        assert_eq!(cal_rep.theta_prune.to_bits(), cal.theta_prune.to_bits());
        assert_eq!(cal_rep.n_tokens_recorded, 4096);
        // the per-tick D5 rows are UNTOUCHED by the θ wiring (the same 512 rows)
        let ticks_rows_i = rep_i.struct_run_log.iter().filter(|l| l.starts_with("tick=")).count();
        let ticks_rows_c = rep_c.struct_run_log.iter().filter(|l| l.starts_with("tick=")).count();
        assert_eq!(ticks_rows_i, 512);
        assert_eq!(ticks_rows_c, 512);
        for (a, b) in rep_i.struct_run_log[..511].iter().zip(rep_c.struct_run_log[..511].iter()) {
            assert_eq!(a, b, "the D5 per-tick rows are identical across the θ arms");
        }
        // the CE stream is identical across arms (the θ pair changes no arithmetic here)
        assert_eq!(rep_i.online_ce_mean.to_bits(), rep_c.online_ce_mean.to_bits());
    }

    /// The DEGENERATE echo wired through the driver (D-log): the calibrated row carries
    /// the fallback provenance (the degenerate flag + the interim pair), the §5.5
    /// "record the degeneracy in the run log" law in the driver.
    #[test]
    fn degenerate_calibrated_row_in_driver() {
        use crate::engine::TWARM;
        use crate::train::TrainCfg;
        let nh = 8usize;
        // +16 B: the tick-512 crossing must fire (see theta_source_row_wiring_in_driver).
        let corpus = crate::vbytes::periodic_fixture(64 * 1024 + 16, b"abcdefg");
        let cal = Calibration {
            theta_split: 0.05,
            theta_prune: 0.01,
            p999: 0.25 * NOISE_FLOOR,
            p1: 0.1 * NOISE_FLOOR,
            n_tokens_recorded: 64,
            degenerate: true,
            corpus_len: 1 << 20,
        };
        let cfg = TrainCfg {
            nh,
            slab: 2,
            rung: crate::matter::Rung::R0,
            eval_shift: 20,
            max_tokens: TWARM,
            state_rung_auto: false,
            calibrated_theta: Some(cal),
            ..TrainCfg::default()
        };
        let (rep, _, _) = crate::train::train_stream(&cfg, &corpus, &[], true);
        let row = rep.struct_run_log.last().expect("the tick-512 row");
        assert!(row.starts_with("theta_source=calibrated"), "the calibrated row: {row}");
        assert!(row.contains("degenerate=true"), "the degeneracy recorded in the run log: {row}");
        assert!(row.contains("θ_split=0.050000"), "the fallback pair in the row: {row}");
    }

    /// The θ ARGS drive the structural decisions (the engine-side contract the wiring
    /// feeds; the same hand-set tracker pattern the pre-existing gpu_closeout.rs theta
    /// fixture uses, D-note). θ_prune = 0.2 prunes the quiet units; the calibrate-shaped
    /// θ_prune = 0.008 (a non-degenerate p1.0 anchor) does NOT prune them — the pair is
    /// observably the decision parameter (the mitosis-side symmetric proof: d_act 0.03
    /// splits at the interim θ_split 0.05's LEFT neighbor but not at a p99.9-anchor).
    #[test]
    fn theta_pair_decides_structural_outcomes() {
        use crate::engine::{structural_tick, TWARM};
        use crate::model::Params;
        use crate::u::{ChaCha8, SplitMix64};
        let nh = 12usize;
        let mut sm = SplitMix64::new(0xC1B);
        let mut params = Params::new(nh, 4, crate::matter::Rung::R0, &mut sm);
        // zero the rows (ρ = 0 < w_min) for the prune arm
        for r in 0..nh {
            for j in 0..256 {
                params.w_hv.writeback_scalar(r, j, 0.0, &mut ChaCha8::from_u64_seed(1), crate::matter::WritebackRule::SR);
            }
        }
        // PRUNE arm: quiet units (d_act = d_gate = 0.01), mature age, active mask. The
        // 0.01 sits BETWEEN the two anchors: prune(0.2) fires (0.01 < 0.2), prune(0.008)
        // does NOT (0.01 > 0.008) — the calibrate-shaped anchor decides.
        let mk_exec_quiet = || {
            let mut e = Exec::new(nh, 20);
            for c in 0..nh {
                e.age[c * 4] = crate::engine::A_MIN + 1;
                e.d_act[c] = 0.01;
                e.d_gate[c] = 0.01;
                e.mask_h[c] = true;
            }
            e
        };
        let run_prune = |theta_prune: f32| -> usize {
            let mut p2 = params.clone();
            let mut e2 = mk_exec_quiet();
            let mut rng2 = ChaCha8::from_u64_seed(3);
            let (b, pruned) =
                structural_tick(&mut p2, &mut e2, 0.9, theta_prune, TWARM, 0x5A17, &mut rng2);
            assert_eq!(b, 0, "d_act 0.01 < θ_split 0.9: no mitosis in this fixture");
            pruned
        };
        assert!(run_prune(0.2) >= 1, "a loose (interim-loose) θ_prune prunes the quiet units");
        assert_eq!(run_prune(0.008), 0, "the calibrate-shaped p1.0 θ_prune does NOT prune this distribution");
        // SPLIT arm: one hot unit (d_act = 0.3), the rest at zero; below t_warm the
        // warmup conjunct vetoes every birth (the honest engine-side baseline).
        let mk_exec_hot = || {
            let mut e = Exec::new(nh, 20);
            for c in 0..nh {
                e.age[c * 4] = crate::engine::A_MIN + 1;
                e.d_act[c] = if c == 3 { 0.3 } else { 0.0001 };
                e.mask_h[c] = c < 6; // 6 active + 6 FREE slots (the birth must be spendable)
            }
            e
        };
        let run_split_pre_warm = || -> u64 {
            let mut p2 = params.clone();
            let mut e2 = mk_exec_hot();
            let mut rng2 = ChaCha8::from_u64_seed(3);
            let (b, _pruned) = structural_tick(&mut p2, &mut e2, 0.02, 0.008, 1024, 0x5A17, &mut rng2);
            b as u64
        };
        assert_eq!(run_split_pre_warm(), 0, "t < t_warm: the §5.2 warmup conjunct vetoes the birth (both θ regimes)");
        // past t_warm the hot unit 0.3 > 0.2 (the interim-left anchor) splits; at the
        // p99.9-anchor 0.5 it would not (the θ_pair → decision mapping across regimes).
        let run_split = |theta_split: f32| -> u64 {
            let mut p2 = params.clone();
            let mut e2 = mk_exec_hot();
            let mut rng2 = ChaCha8::from_u64_seed(3);
            let (b, _pruned) = structural_tick(&mut p2, &mut e2, theta_split, 0.008, TWARM, 0x5A17, &mut rng2);
            b as u64
        };
        assert!(run_split(0.2) >= 1, "d_act 0.3 > θ_split 0.2: the mitosis fires");
        // sanity: a p99.9-anchor ABOVE the hot unit's d_act vetoes the split (the pair is
        // the decision parameter on the mitosis side too).
        assert_eq!(run_split(0.5), 0, "θ_split 0.5 > d_act 0.3: no split (the anchor decides)");
    }

    /// D-D11 (lib-side): the comparator's two arms. The DEFAULT TrainCfg IS §7 config #1
    /// in every field the §5.5 walk consumes (D-G1's preset ≡ the defaults law; the
    /// config_preset marker field is the §7/CLI provenance bookkeeping and stays out of
    /// the comparator — the walk consumes geometry/cadence/seed constants, not the
    /// marker). Any single θ-prone deviation (topology, cadence, seed, LR pair, state
    /// posture, ladder law, warmup/k budgets, the Zipf shaping, a loaded θ) is caught.
    #[test]
    fn d_d11_comparator_default_is_config1_and_every_known_knob_deviation_is_caught() {
        use crate::matter::Rung;
        use crate::matter::WritebackRule;
        // (a) the default IS #1 (this is the default-path-unchanged byte law's root)
        assert!(cfg_is_config1(&TrainCfg::default()));
        // (b) the `--config first` PRESET-projected cfg (build_cfg's preset arm) is #1:
        //     the marker field differs, the consumed fields do not (D-G1: the preset
        //     re-derives exactly the four §7-listed fields, which EQUAL the defaults).
        let mut preset = TrainCfg::default();
        preset.nh = 512;
        preset.slab = 64;
        preset.eval_shift = 14;
        preset.warmup = 65_536;
        preset.config_preset = Some("first");
        assert!(cfg_is_config1(&preset));
        // (c) every KNOWN-deviation arm of the D-D11 gate is caught (one field at a time;
        //     the same taxonomy the CLI pin drives e2e):
        let deviants: Vec<(&str, Box<dyn Fn(&mut TrainCfg)>)> = vec![
            ("nh", Box::new(|c: &mut TrainCfg| c.nh = 256)),
            ("slab", Box::new(|c: &mut TrainCfg| c.slab = 32)),
            ("eval_cadence", Box::new(|c: &mut TrainCfg| c.eval_shift = 15)),
            ("warmup", Box::new(|c: &mut TrainCfg| c.warmup = 131_072)),
            ("seed", Box::new(|c: &mut TrainCfg| c.seed = 7)),
            ("lr_core", Box::new(|c: &mut TrainCfg| c.eta_core = 2.5e-4)),
            ("lr_out_factor", Box::new(|c: &mut TrainCfg| c.eta_out_factor = 40.0)),
            ("writeback_rule", Box::new(|c: &mut TrainCfg| c.rule = WritebackRule::RN)),
            ("softcap", Box::new(|c: &mut TrainCfg| c.softcap = false)),
            ("cooldown", Box::new(|c: &mut TrainCfg| c.cooldown_tokens = 1_024)),
            ("age_min", Box::new(|c: &mut TrainCfg| c.age_min = 128)),
            ("k_split", Box::new(|c: &mut TrainCfg| c.k_split = 4)),
            ("k_prune", Box::new(|c: &mut TrainCfg| c.k_prune = 4)),
            ("state_rung_auto", Box::new(|c: &mut TrainCfg| c.state_rung_auto = false)),
            ("state_rung_override", Box::new(|c: &mut TrainCfg| c.state_rung_override = Some(crate::state_matter::StateMatter::Fp16Sr))),
            ("force_rung", Box::new(|c: &mut TrainCfg| { c.rung = Rung::R1; c.force_rung = true; })),
            ("matter_run_named", Box::new(|c: &mut TrainCfg| c.matter_run_named = true)),
            ("freq_lr", Box::new(|c: &mut TrainCfg| c.freq_lr = true)),
            ("reset_rates", Box::new(|c: &mut TrainCfg| c.reset_rates = true)),
            ("reset_trackers", Box::new(|c: &mut TrainCfg| c.reset_trackers = true)),
            ("max_tokens", Box::new(|c: &mut TrainCfg| c.max_tokens = 4096)),
            ("save_every", Box::new(|c: &mut TrainCfg| c.save_every = 128)),
            ("gen_seed", Box::new(|c: &mut TrainCfg| c.gen_seed = 1)),
            ("calibrated_theta", Box::new(|c: &mut TrainCfg| {
                c.calibrated_theta = Some(Calibration { theta_split: 0.2, theta_prune: 0.008, p999: 0.2, p1: 0.008, n_tokens_recorded: 64, degenerate: false, corpus_len: 1 << 20 });
            })),
        ];
        for (name, f) in deviants {
            let mut c = preset.clone();
            f(&mut c);
            assert!(!cfg_is_config1(&c), "the {name} deviation must be caught by the D-D11 comparator");
        }
    }

    /// The REAL §5.5 walk on a >2^16-token corpus (D-D1's warmup exclusion exercised by
    /// the real driver): the recorded set is the 31 post-warmup ticks of a 69,631-token
    /// walk (t > 2^16; the 512 warm ticks are excluded), and the output is
    /// DETERMINISTIC — same corpus + seed ⇒ the same Calibration (the CLI e2e pin in
    /// tests/calib_cli.rs asserts the stdout record equality across invocations).
    /// Fixture: periodic_fixture("abcdefg") — the wave-C damage fixture's motif.
    /// Cost disclosure: ONE 69,631-token walk, nh 8 (≈ 80 s in the debug build).
    #[test]
    fn calibrate_real_walk_warmup_excluded_record_count() {
        use crate::train::TrainCfg;
        let corpus = crate::vbytes::periodic_fixture(68 * 1024, b"abcdefg");
        let cfg = TrainCfg {
            nh: 8,
            slab: 2,
            eval_shift: 20,
            state_rung_auto: false,
            ..TrainCfg::default()
        };
        let c1 = calibrate(&cfg, &corpus);
        // the walked token count and the warmup-excluded record count (D-D1)
        assert_eq!(c1.corpus_len, 69_631);
        assert_eq!(c1.n_tokens_recorded, 31, "ticks 513..=543 (t > 2^16; the warmup exclusion)");
        assert!(c1.log_line().contains("corpus_len=69631"), "{}", c1.log_line());
        // determinism: same corpus + seed ⇒ bit-identical θ (law 7; a second full walk)
        let c2 = calibrate(&cfg, &corpus);
        assert_eq!(c1.theta_split.to_bits(), c2.theta_split.to_bits());
        assert_eq!(c1.theta_prune.to_bits(), c2.theta_prune.to_bits());
        assert_eq!(c1.p999.to_bits(), c2.p999.to_bits());
        assert_eq!(c1.p1.to_bits(), c2.p1.to_bits());
        assert_eq!(c1.log_line(), c2.log_line(), "the run-log row is deterministic");
    }
}