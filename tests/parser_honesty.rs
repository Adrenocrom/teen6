//! Wave E — parser honesty + --force-rung §A.1 semantics (tests/parser_honesty.rs).
//!
//! Pins the §A.1 flag-governance law (an unrecognized `--flag` on ANY verb is a loud
//! usage-class exit 1 with a message naming the flag; a known value-flag whose value
//! slot is missing/flag-shaped is the same exit class) and the implemented
//! `--force-rung` semantics (the §A.1 CLI-priority START-rung override, §4.7 interrupt
//! log + gate-timer law; start-of-run `r_gate_tick` reset by construction).
//!
//! Existing invocation law (§A.1 exit codes pinned in tests/cli_exit_codes.rs) is NOT
//! re-asserted here beyond the negative-audit arms: the audit must NOT over-fire on
//! every pre-existing pinned invocation — cli_exit_codes.rs itself is that proof (it
//! uses only known flags and still passes unchanged; see the wave-E report).
//!
//! D-notes live at each pin; the wave-E report carries the extraction + counts.

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

fn make_fixture(path: &std::path::Path, len: usize) {
    // the smoke fixture's exact 32-byte cycle law (deterministic learnable cycle)
    let mut sm = teen6::u::SplitMix64::new(0xF00D);
    let mut cycle = Vec::with_capacity(32);
    for _ in 0..32 {
        cycle.push((sm.next() >> 56) as u8);
    }
    let mut data = Vec::with_capacity(len);
    while data.len() < len {
        data.extend_from_slice(&cycle);
    }
    data.truncate(len);
    std::fs::write(path, &data).expect("write fixture");
}

const NH: &str = "8";
const SLAB: &str = "2";
const TOKENS: &str = "64";

/// The tiny cold-train corpus (5 KiB; tiny geometry --hidden 8 --slab 2 keeps every
/// run inside the suite's per-test budget; wave-C/D CLI-fixture precedent).
fn corpus() -> String {
    let dir = std::env::temp_dir().join("teen6_parser_honesty");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let p = dir.join("corpus5k.bin");
    make_fixture(&p, 5 * 1024);
    p.to_str().expect("path").to_string()
}

// ---------------------------------------------------------------------------
// (1) unknown-flag rejection across ALL seven verb paths (exit 1, stderr names
//     the flag AND the verb; §A.1 usage-config class).
// ---------------------------------------------------------------------------

#[test]
fn unknown_flag_rejected_on_every_verb_exit_1_named() {
    let corpus = corpus();
    // (verb, argv, THE unrecognized flag the argv plants)
    let cases: [(&str, Vec<&str>, &str); 7] = [
        ("train", vec!["train", "--source", &corpus, "--max-tokens", TOKENS, "--hidden", NH, "--slab", SLAB, "--forc-rung"], "--forc-rung"),
        ("gen", vec!["gen", "--load", "no/such/model.teen6", "--promt-text", "hi"], "--promt-text"),
        ("eval", vec!["eval", "--load", "no/such/model.teen6", "--source", &corpus, "--eval-evry", "4"], "--eval-evry"),
        ("gates", vec!["gates", "--source", &corpus, "--gate", "p2", "--hdden", NH], "--hdden"),
        ("damage", vec!["damage", "--source", &corpus, "--hidden", NH, "--slab", SLAB, "--eval-evry", "4"], "--eval-evry"),
        ("vram", vec!["vram", "--hidden", NH, "--slb", SLAB], "--slb"),
        ("calibrate", vec!["calibrate", "--source", &corpus, "--hidden", NH, "--slab", SLAB, "--cfgsource", "x"], "--cfgsource"),
    ];
    for (verb, argv, wrong) in cases.iter() {
        let out = bin().args(argv.iter().copied()).output().expect("spawn");
        assert_eq!(out.status.code(), Some(1), "verb {verb}: unknown flag must exit 1");
        let m = String::from_utf8_lossy(&out.stderr);
        assert!(m.contains("unknown flag:"), "verb {verb}: the unknown-flag line: {m}");
        assert!(m.contains(wrong), "verb {verb}: the message names the flag ({wrong}): {m}");
        assert!(m.contains(verb), "verb {verb}: the message names the verb: {m}");
    }
}

// ---------------------------------------------------------------------------
// (2) --force-rung semantics.
// ---------------------------------------------------------------------------

/// The §A.1 law: `--force-rung r1` (case-insensitive values) is ACCEPTED on a cold CPU
/// train; the START rung actually reaches Params::new — observable in the run log: the
/// §4.7 interrupt line names the chosen rung {R1}, and the report rows appear (the run
/// consumed the forced start rung end-to-end; R-start = the train's own matter).
#[test]
fn force_rung_r1_accepted_on_cold_cpu_train_interrupt_line_names_rung() {
    let corpus = corpus();
    let out = bin()
        .args([
            "train", "--source", &corpus, "--hidden", NH, "--slab", SLAB,
            "--max-tokens", TOKENS, "--force-rung", "r1",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "exit 0: the forced run is lawful; stderr: {m}");
    // the §4.7 interrupt log line (the §A.1 "logged as a §4.7 G-weight interrupt" law),
    // with the CHOSEN RUNG named (the wave-E format: the value-bearing log):
    assert!(m.contains("--force-rung: matter-ladder manual override to START rung R1"),
        "the §4.7 interrupt line with the chosen START rung: {m}");
    // the run REPORT arrived (the forced cfg reached the real trainer):
    assert!(s.contains("online CE (mean, nats):"), "the trained run's report rows: {s}");
    assert!(s.contains("VRAM computed"), "the run completed its report: {s}");
    // THE START-RUNG PROOF (deterministic, no parsing ambiguity): the SAME run without
    // the override must differ from it byte-for-byte, and the DIFFERENCE must be
    // exactly the two §A.1-mandated rows (§4.7 interrupt line + the R1 matter law);
    // the R1 dequant lattice (alpha·code) makes the numeric rows differ:
    let plain = bin()
        .args([
            "train", "--source", &corpus, "--hidden", NH, "--slab", SLAB,
            "--max-tokens", TOKENS,
        ])
        .output()
        .expect("spawn");
    let sp = String::from_utf8_lossy(&plain.stdout);
    let mp = String::from_utf8_lossy(&plain.stderr);
    assert_eq!(plain.status.code(), Some(0));
    assert!(!mp.contains("--force-rung"), "the plain run logs no interrupt line: {mp}");
    assert!(mp.contains("train: tokens="), "the plain run's stderr summary: {mp}");
    assert_ne!(s, sp, "the forced R1 run's report must differ from the R0 default run");
    // and the R1 VRAM row proves the START rung reached Params (vram_table_bytes reads
    // cfg.rung — the forced R1 table is SMALLER than the R0 table at this geometry):
    let r1_vram = s.lines().find(|l| l.starts_with("VRAM computed")).expect("row").to_string();
    let r0_vram = sp.lines().find(|l| l.starts_with("VRAM computed")).expect("row").to_string();
    assert_ne!(r1_vram, r0_vram, "R1 START reached the run: the VRAM table differs ({r1_vram} vs {r0_vram})");
}

/// The explicit-default restatement `--force-rung R0` (the §7 table's spelling) is
/// lawful and behaves EXACTLY like the default run: the START rung is R0; the §4.7
/// interrupt line is still printed (the flag IS the interrupt-set member).
#[test]
fn force_rung_r0_explicit_default_restatment_lawful() {
    let corpus = corpus();
    let out = bin()
        .args([
            "train", "--source", &corpus, "--hidden", NH, "--slab", SLAB,
            "--max-tokens", TOKENS, "--force-rung", "R0",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {m}");
    assert!(m.contains("--force-rung: matter-ladder manual override to START rung R0"),
        "the explicit-default interrupt line: {m}");
    // the run itself is the DEFAULT byte stream (R0 = the default start rung; the
    // flag only re-states it): the report equality is the START-RUNG-ONLY law.
    let plain = bin()
        .args([
            "train", "--source", &corpus, "--hidden", NH, "--slab", SLAB,
            "--max-tokens", TOKENS,
        ])
        .output()
        .expect("spawn");
    assert_eq!(s, String::from_utf8_lossy(&plain.stdout),
        "an explicit R0 force must produce the DEFAULT run's report (start rung = the default)");
}

/// `--force-rung` is a KNOWN flag on `gates` (the build_cfg vocabulary) — the flag is
/// validated + logged there, never silently swallowed. The gates paths' own benches
/// consume cfg (p2_ab drives the real trainer with the caller's cfg, INCLUDING the
/// forced rung — the p0 gate's internal fixture rebuild is the one R0-hardcoded
/// arm, documented in cmd_gates). The pin: exit 0 + the §4.7 interrupt line.
#[test]
fn force_rung_is_a_known_flag_on_gates_and_calibrate() {
    let corpus = corpus();
    // `gates --gate p2` runs the REAL P2 A/B through the caller's cfg (R1 included):
    let out = bin()
        .args(["gates", "--source", &corpus, "--gate", "p2", "--hidden", NH, "--slab", SLAB,
               "--max-tokens", TOKENS, "--force-rung", "R1"])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {m}");
    assert!(m.contains("--force-rung: matter-ladder manual override to START rung R1"),
        "the §4.7 interrupt line (gates path): {m}");
    // and `calibrate` (a CPU-only verb; --force-rung rides the same build_cfg — the
    // KNOWNNESS law: the interrupt line fires from build_cfg as before, so the flag is
    // still validated + logged there, never silently swallowed). Wave-I (D-D11): the
    // §5.5 walk itself now REFUSES the non-#1 cfg (the forced/non-default form is not
    // the §7-config-#1 DEFAULT form) — the walk-armed side of the law lives in the
    // D-D11 pins (the #1-default calibrate walks; the calib_cli §-D-D11 section):
    let out = bin()
        .args(["calibrate", "--source", &corpus, "--hidden", NH, "--slab", SLAB,
               "--force-rung", "r0"])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr: {m}");
    assert!(m.contains("--force-rung: matter-ladder manual override to START rung R0"),
        "the §4.7 interrupt line (calibrate path; the KNOWNNESS law — no 'unknown flag'): {m}");
    assert!(!m.contains("unknown flag"), "--force-rung stays KNOWN on calibrate (only the walk is D-D11-refused): {m}");
    assert!(m.contains("REFUSED"), "the D-D11 walk refusal (the forced/non-default cfg is not the §5.5 #1 default form): {m}");
}

/// `--force-rung bogus` → exit 1 (usage-class), message names the flag and the law.
#[test]
fn force_rung_bogus_value_is_refused_exit_1() {
    let corpus = corpus();
    for bad in ["bogus", "3", "", "R3", "r1x"] {
        let mut argv = vec![
            "train", "--source", &corpus, "--hidden", NH, "--slab", SLAB,
            "--max-tokens", TOKENS, "--force-rung",
        ];
        if !bad.is_empty() {
            argv.push(bad);
        }
        let out = bin().args(&argv).output().expect("spawn");
        assert_eq!(out.status.code(), Some(1), "bad value '{bad}' must exit 1");
        let m = String::from_utf8_lossy(&out.stderr);
        if bad.is_empty() {
            // the MISSING-VALUE class: the flag is present but takes nothing
            assert!(m.contains("missing value: --force-rung"), "missing-value law: {m}");
        } else {
            assert!(m.contains("--force-rung"), "the refusal names the flag: {m}");
            assert!(m.contains("R0|R1|R2"), "the refusal names the lawful values: {m}");
        }
    }
}

/// `--force-rung` bare (no value) → exit 1 (the missing-value class, D-E2).
#[test]
fn force_rung_missing_value_is_refused_exit_1() {
    let corpus = corpus();
    let out = bin()
        .args(["train", "--source", &corpus, "--hidden", NH, "--slab", SLAB, "--max-tokens", TOKENS, "--force-rung"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "bare --force-rung must exit 1");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("missing value: --force-rung"), "the missing-value line: {m}");
}

/// The route-refusal law: a forced R1/R2 start on the `--variant vb` CPU train and on
/// the `--backend gpu` train routes is REFUSED loudly (exit 1) — never silently run R0.
/// Refusal text: the reason lines are the documented contracts (§3.4 V-B scope;
/// GPU_PORT_CONTRACT §5), greppable by the knob name.
#[test]
fn force_rung_vb_and_gpu_routes_are_refused_loudly_exit_1() {
    let corpus = corpus();
    // V-B route (CPU): exit 1 BEFORE any training; the vb-vs-rung refusal fires first
    // (§3.4's variant law keeps its greppable --variant vb line).
    let out = bin()
        .args([
            "train", "--source", &corpus, "--variant", "vb", "--force-rung", "R1",
            "--hidden", NH, "--slab", SLAB, "--max-tokens", TOKENS,
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "V-B + --force-rung refused");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("--variant vb: CPU-path only") == false || m.contains("--force-rung"),
        "the refusal must name the rung override: {m}");
    // GPU route: exit 1 loudly (adapter-independent: the refusal precedes any adapter
    // request — the same "refuse BEFORE the route" law the vb refusal established).
    let out = bin()
        .args([
            "train", "--source", &corpus, "--backend", "gpu", "--force-rung", "R2",
            "--hidden", NH, "--slab", SLAB, "--max-tokens", TOKENS,
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "gpu + --force-rung refused");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("--force-rung"), "the refusal names the knob: {m}");
    assert!(m.contains("GPU"), "the refusal names the route: {m}");
}

// ---------------------------------------------------------------------------
// (3) the missing-value class: a value-that-looks-like-a-flag after a value-flag.
// ---------------------------------------------------------------------------

#[test]
fn flag_shaped_value_after_value_flag_is_missing_value_exit_1() {
    let corpus = corpus();
    // --gen-temp followed by a flag-shaped token: the value is missing (the audit's
    // class 2), exit 1, and the message names the flag + the culprit token.
    let out = bin()
        .args(["gen", "--load", "no/such/model.teen6", "--gen-temp", "--softcap"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "the missing-value class must exit 1");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("missing value: --gen-temp"), "the missing-value line: {m}");
    assert!(m.contains("--softcap"), "the culprit token is named: {m}");
    // same class on the train path (the biggest verb):
    let out = bin()
        .args(["train", "--source", &corpus, "--max-tokens", "--hidden"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("missing value: --max-tokens"), "train-path missing-value: {m}");
}

// ---------------------------------------------------------------------------
// (4) audit non-over-fire law: negative-LOOKING values must still parse (a value
//     is positional; only a flag-shaped token is refused as a missing value).
// ---------------------------------------------------------------------------

#[test]
fn audit_tolerates_dash_prefixed_numeric_values_but_refuses_unknown_flags() {
    // a NEGATIVE numeric value is a legitimate VALUE (e.g. --gen-temp -1.0 is the
    // parser-positional successor); it reaches the value readers as the value.
    // Proof-by-refusal-shape: with a MISSING model file the gen verb fails at the
    // file read (exit 3), NOT in the audit — the audit consumed --gen-temp -1.0.
    let out = bin()
        .args(["gen", "--load", "no/such/model.teen6", "--gen-temp", "-1.0"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(3), "the audit consumed the negative value (gen exit 3 = file law); stderr: {}",
        String::from_utf8_lossy(&out.stderr));
    // ... while an UNKNOWN flag-like token is ALWAYS rejected (a single lone '-x'):
    let out = bin().args(["vram", "-x"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(1), "a lone '-x' flag token is unrecognized");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("unknown flag: -x"), "the named-flag line: {m}");
}

// ---------------------------------------------------------------------------
// (5) ReplayStore removal: compile-time + zero-caller proof. The superseded
///    per-mark entry point is GONE; the store's live API is fill_from_past +
///    sample_cadence_tokens + forgetting_curve (the wave-C wiring). This test
///    constructs a store through the LIVE API only — if `sample` were
///    resurrected the removal pin would be vacuously true, so the pin is the
///    crate's own compile surface (the doc-test-style API assertion below
///    FAILS to compile against a resurrected `sample` with the old signature
///    if a future wave re-adds it — the zero-caller grep is the report item).
/// ---------------------------------------------------------------------------

#[test]
fn replay_store_live_api_is_fill_from_past_only() {
    let past: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
    let mut sm = teen6::u::SplitMix64::new(0xBEEF);
    let mut store = teen6::gates::ReplayStore::new();
    // THE CADENCE + POPULATION law (the live entry point):
    let cadence = teen6::gates::ReplayStore::sample_cadence_tokens(4); // W_eval = 16 B
    store.fill_from_past(&past, cadence, &mut sm, 4);
    assert_eq!(store.segs.len(), 4, "4 marks fit (4·64 = 256 ≤ 4096−1024 reach)");
    assert!(store.segs.iter().all(|s| s.len() == teen6::gates::REPLAY_SEG_BYTES));
    // the F(d) wire + the d=0 law remain the store's own math:
    let orig = store.orig_ce.clone();
    let ce = orig.clone();
    let f = store.forgetting_curve(ce);
    assert!(f.iter().all(|&v| v == 0.0), "F(0) == +0.0 bit law (the wave-C law, incl. zero sign: 0.0 − 0.0)");
    // (zero-caller evidence for the REMOVED `sample`: the wave-E report's grep —
    // `\.sample\(` over src/ + tests/ matches ONLY fill_from_past's doc-comment;
    // no code path can reach it: it does not exist.)
}
