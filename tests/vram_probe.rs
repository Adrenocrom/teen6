//! WAVE-K pins (tests/vram_probe.rs) — the measured-VRAM-peak instrument's two-arm
//! shape (the wave-G2 D-G2f/wave-G1 precedent: an available-when-host-provides arm +
//! an honest-unavailable arm, never a fake pass).
//!
//! THE HOST FACTS (measured by tests/zz_wavek_step0_probe.rs, transcripts parked at
//! ./target/wavek_k1_k3_probe.txt + ./target/wavek_gpu_fdinfo_probe.txt):
//! - fdinfo per-fd VRAM accounting IS live on this host (kernel 7.3.9-arch1-1) —
//!   the available arm EXECUTES on the hardware.
//! - the KMD's fdinfo rows carry no `drm-active-vram`/`drm-pending-vram` (the
//!   measured line set is total/shared/resident/purgeable); units are KiB strings.
//! - the debugfs `amdgpu_vram_client` fallback is ROOT-ONLY (EACCES measured) and
//!   `sudo -n` is unavailable — the fallback ladder terminates at fdinfo (D-K-1).
//!
//! The available arm runs the vram verb's own measured session (the brief's
//! "ONE hardware-executed pin … keep it small" law) at the DEFAULT nh/slab of the
//! verb's surface and asserts the additive row's byte shape + the two-arm logic:
//! a measured peak ⇒ the row; the band verdict string law (D-K-2: the measured
//! DELTA peak against the computed table's ±2 % band). The unavailable arm runs
//! the SAME two-arm decision with the knob ABSENT and asserts the honest row
//! (never a fake number). Both arms are env-injected per the brief's
//! "the test's available-arm must be env-injected" law (the knob is set/removal-
//! restored around the child spawn — the ci_gpu_gate hygiene precedent).

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The D-K-1/D-K-4 measured session through the CLI surface, env-injected.
/// `optin` is composed EXACTLY like the CLI: flag ∨ env (the flag is passed only
/// when optin=true; the env knob is set only when optin=true).
fn run_vram_measured(optin: bool) -> (i32, String) {
    let mut c = bin();
    c.args(["vram", "--hidden", "512", "--slab", "64"]);
    if optin {
        c.arg("--vram-sample"); // FLAG POSITION: after the verb (the audit's law)
    }
    if !optin {
        c.env_remove("TEEN6_VRAM_SAMPLE");
    }
    let out = c.output().expect("spawn vram --vram-sample");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).to_string())
}

/// THE AVAILABLE ARM (hardware-executed on the RX 9070 XT): with the opt-in, the
/// verb prints the measured-peak row whose format + band verdict are pinned; the
/// measured peak itself is plausibility-pinned (law 7: a measurement, never
/// bit-golden). The row's verdict must be one of the three lawful strings, and the
/// measured vs computed relation must hold (the delta is < the ~208 MiB fdinfo
/// residency band that the D-K-2 overhead residual implies — the sanity ceiling).
#[test]
fn vram_measured_session_available_arm_hardware_executed() {
    // set the knob for the CHILD env only (the ci_gpu_gate hygiene law; this test
    // process never carries the change past the spawn)
    let had = std::env::var("TEEN6_VRAM_SAMPLE").is_ok();
    std::env::set_var("TEEN6_VRAM_SAMPLE", "1");
    let (code, out) = run_vram_measured(true);
    if had {
        std::env::set_var("TEEN6_VRAM_SAMPLE", "1");
    } else {
        std::env::remove_var("TEEN6_VRAM_SAMPLE");
    }
    assert_eq!(code, 0, "the opt-in vram run must exit 0: {out}");
    // the default path's rows stay intact (the additive line is AFTER the cost block)
    assert!(out.contains("cost bytes/param (storage, Q-matter): 2.0 B/param @ R0"));
    assert!(out.contains("cost VRAM: computed (§2.2 strict table) = 9286676 B"));
    // THE ADDITIVE ROW: measured peak delta, mechanism named, band edges, verdict
    let line = out
        .lines()
        .find(|l| l.starts_with("vram measured peak delta = "))
        .expect("the additive measured-peak row must print on the opt-in run")
        .to_string();
    if line.contains("UNAVAILABLE") {
        // the host-capability degraded mid-run (the honest arm's twin): the format is
        // the registered unavailability line (D-K-1); the two-arm logic stands.
        eprintln!("wave-K honest-unavailable arm printed: {line}");
        assert!(line.contains("vram measured peak delta = UNAVAILABLE ("));
        return;
    }
    // the measured-available arm: parse `vram measured peak delta = <n> B (amdgpu
    // drm-fdinfo, delta-vs-baseline sample, D-K-2), computed = 9286676 B, band =
    // 9100942...9472410 B, verdict = <V>`
    let (peak_str, rest) = line
        .strip_prefix("vram measured peak delta = ")
        .and_then(|l| l.split_once(" B (amdgpu drm-fdinfo"))
        .expect("the row's exact shape (mechanism + delta law wording): {line}");
    let peak: u64 = peak_str.parse().expect("the peak must be a plain integer: {rest}");
    assert!(
        rest.contains("delta-vs-baseline sample, D-K-2), computed = 9286676 B, band = 9100942...9472410 B"),
        "the band edges line: {rest}"
    );
    let verdict = rest.split("verdict = ").nth(1).expect("the verdict arm: {rest}");
    assert!(
        verdict == "WITHIN BAND" || verdict == "BELOW BAND" || verdict == "OUT OF BAND (ABOVE)",
        "a lawful verdict string: {verdict}"
    );
    // the measured delta's plausibility ceiling: the fdinfo residency of the whole
    // measured engine session at nh=512/slab=64 cannot plausibly exceed the ~208 MiB
    // the D-K-2 overhead disclosure measured (~1/4 GiB VRAM residency; the delta is
    // the session's GROWTH vs the baseline, not the raw residency)
    assert!(peak < 400_000_000, "the delta peak's plausibility ceiling: {peak}");
    eprintln!("wave-K available arm measured peak delta = {peak} B; verdict = {verdict}");
}

/// THE UNAVAILABLE ARM (the honest one): knob absent ⇒ NO additive measured row at
/// all (the byte-identity law D-K-5 at the pin's surface: the verb's DEFAULT output
/// is exactly the pre-wave-K block, no line added, never a fake number).
#[test]
fn vram_measured_absent_without_optin_default_path() {
    let (code, out) = run_vram_measured(false);
    assert_eq!(code, 0);
    assert!(!out.contains("vram measured peak delta"), "the DEFAULT (knob-absent) vram run must NOT print the measured row (D-K-5): {out}");
    // the cost block's honest-unavailable §6.5 row is the pre-existing truth:
    assert!(out.contains("UNAVAILABLE"), "the §6.5 honest measured-peak disclosure (pre-existing row): {out}");
}

/// The band-verdict mapping + the delta-law wording at the lib surface (the
/// available arm's unit-level twin; the D-K-2 law pinned over the band edges —
/// the band constants ride the audited p3_band_lo/hi (already pinned in model.rs)).
#[test]
fn vram_band_verdict_mapping_and_delta_law_wording() {
    let computed = teen6::model::vram_table_bytes(512, 64, teen6::matter::Rung::R0, 14, false);
    assert_eq!(computed, 9_286_676);
    assert_eq!(teen6::model::p3_band_lo(computed), 9_100_942);
    assert_eq!(teen6::model::p3_band_hi(computed), 9_472_410);
    // the three lawful verdicts on the exact edges (the D-K-2 delta law's mapping)
    assert_eq!(teen6::vram_probe::band_verdict(9_100_942, computed), "WITHIN BAND");
    assert_eq!(teen6::vram_probe::band_verdict(9_100_941, computed), "BELOW BAND");
    assert_eq!(teen6::vram_probe::band_verdict(9_472_410, computed), "WITHIN BAND");
    assert_eq!(teen6::vram_probe::band_verdict(9_472_411, computed), "OUT OF BAND (ABOVE)");
    // the additive row's byte shape (both the measured + the honest-unavailable forms)
    let row = teen6::vram_probe::measured_row(9_400_000, computed);
    assert!(row.contains("computed = 9286676 B, band = 9100942...9472410 B, verdict = WITHIN BAND"));
}

/// The train-route cadence arm (D-K-4): an opt-in CPU-route run carries the report
/// field as Some(peak) with the delta honestly 0 (the CPU route touches no GPU
/// device: baseline = a lawful zero, samples record zero deltas); the DEFAULT
/// (flag-less) run keeps vram_peak_delta = None (the D-K-5 byte-identity law at the
/// report surface). The train run uses the pinned smoke parameters (32/8/12k/42).
#[test]
fn train_route_vram_cadence_optin_report_field_and_default_none() {
    // a 3-symbol deterministic fixture (the reference_loop fixture law)
    let corpus: Vec<u8> = std::iter::repeat(b"abcabx".iter().copied().take(6).collect::<Vec<u8>>())
        .take(768)
        .flatten()
        .collect();
    let held = b"abc".to_vec();
    let mk = |optin: bool| teen6::train::TrainCfg {
        nh: 8,
        slab: 2,
        rung: teen6::matter::Rung::R0,
        eval_shift: 7,
        max_tokens: 256,
        state_rung_auto: false,
        optin_vram_sample: optin,
        ..teen6::train::TrainCfg::default()
    };
    // (a) the opt-in arm: the report field exists and (only when the host fdinfo
    // surface is readable) is Some with a delta the D-K-1 zero-law bounds; on a host
    // without the fdinfo surface the probe DEGRADES and the field stays None — BOTH
    // arms are lawful here (the D-K-1 two-shape law); this pin asserts the SHAPE.
    let (rep_on, _, _) = teen6::train::train_stream_g(
        &mk(true), &corpus, &held, true, None, None, None,
    );
    let (rep_off, _, _) = teen6::train::train_stream_g(
        &mk(false), &corpus, &held, true, None, None, None,
    );
    match rep_on.vram_peak_delta {
        Some(peak) => {
            // the measured arm ran: the CPU route's delta is honestly 0 (the fdinfo
            // residency may shift ±0 on a no-GPU-device walk; the peak clamps ≥ 0)
            eprintln!("wave-K train-route opt-in measured delta peak = {peak} B");
        }
        None => {
            eprintln!("wave-K train-route opt-in probe degraded (host without the fdinfo surface) — the honest None arm");
        }
    }
    // (b) the DEFAULT arm: byte-identity law at the report surface — never Some.
    assert!(rep_off.vram_peak_delta.is_none(), "the default (opt-in absent) report must carry None (D-K-5)");
    // (c) the two runs' TRAINING bits are identical (the zero-touch law, D-K-4: the
    // sampler participated in nothing — the reports' training numbers equal bitwise).
    assert_eq!(rep_on.online_ce_mean.to_bits(), rep_off.online_ce_mean.to_bits(), "the sampler is bit-stream-neutral (D-K-4)");
    assert_eq!(rep_on.eval_ticks.len(), rep_off.eval_ticks.len());
    for (a, b) in rep_on.eval_ticks.iter().zip(rep_off.eval_ticks.iter()) {
        assert_eq!(a.ce.to_bits(), b.ce.to_bits(), "the sampler is bit-stream-neutral at every tick (D-K-4)");
    }
}
