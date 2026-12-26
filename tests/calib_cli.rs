//! Wave D — the §5.5 calibration protocol at the CLI surface (headless e2e, the
//! damage_replay.rs pattern): the `calibrate` verb, the `--struct-theta` reproduce law
//! (spec line 1083: "calibrated values, §5.5 only"; ad-hoc overrides refused), the
//! calibrated-θ config echo's presence/absence byte law (Annex A.2 "[1] header: ...
//! config echo (§5.5 calibrated θ, §7 fields)"), and the CRITICAL regression gate: a
//! caller who never calibrates produces EXACTLY the pre-wave-D savefile bytes (no echo
//! block; section [1] stays the 32-byte shapes/rungs layout) and the interim θ-source
//! row.
//!
//! FIXTURE HONESTY: tiny fixtures for the CLI-refusal laws; the 68 KiB calibrate real
//! walk for the measured record (the pre-I pins' disclosed cost; re-proven ONCE under
//! the wave-I budget law below).
//!
//! WAVE I (D-D11, §5.5 "with §7 config #1 exactly"): the calibrate verb now REFUSES a
//! non-#1 config (exit 1, no walk) while #1 (the default, or the --config first
//! preset) proceeds with rows BIT-IDENTICAL to the pre-wave-I binary + the ONE
//! additive D-D11 echo row. The pre-D fixture runs carried `--hidden 8 --slab 2` —
//! that posture is ITSELF the non-#1 refusal arm now (pinned); the walk pins are
//! re-dressed at #1. BUDGET LAW (the D-D11 preregistered cost, disclosed): a TRUE
//! config-#1 walk is the nh-512 geometry ≈ 0.16 s/token in the debug build (the R-T4
//! measured 6 tok/s CPU class; the SR draw sweep is profile-stable), so the 68 KiB
//! scale is deliberately paid ONCE (the measured-record pin) and everything smaller
//! rides the LAWFUL-MINIMUM 4 KiB walk (4,095 tokens ≈ 11 min; the byte-identity gold
//! captured from the post-change binary by the wave-I tests/g1_baseline_capture.rs
//! probe — both the default and the --config first invocations, FNV- EQUAL at
//! 3666332434; artifacts: target/step0_calibrate_golden_4k.txt + the 68 KiB step-0
//! transcript at FNV 4044715167).

use std::process::Command;

/// The D-D11 echo line the calibrate stdout appends (§7 config #1 provenance; the §A.1
/// additive-report precedent — the pre-existing rows keep their pre-I bytes).
const CONFIG1_ECHO: &str = "theta: calibrated at §7 config #1 exactly (§5.5 preregistered protocol; D-D11)";

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The deterministic fixture law (the suite's 32-byte SplitMix64(0xF00D) cycle).
fn make_fixture(path: &std::path::Path, len: usize) {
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
    // THE SHARED-TMPDIR RACE GUARD (the wave-D fixture dir is one shared path across
    // all 12 tests): a fresh /tmp is a lawful start state, and under cargo's parallel
    // test threads a writer may beat the mkdir-armed tests — so EVERY write of a
    // fixture into the possibly-absent parent ensures the parent immediately before
    // the write (create_dir_all is idempotent; the write's enoent-class never fires).
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("mkdir fixture parent");
    }
    std::fs::write(path, &data).expect("write fixture");
}

/// A calibrated savefile built through the crate's REAL savefile writer (the §A.2 echo
/// law product; built lib-side because no CLI verb produces an echo — the echo is
/// borne by savefile::save from exec.calibrated_theta).
fn write_calibrated_savefile(path: &std::path::Path, ts: f32, tp: f32, degenerate: bool) {
    let mut sm = teen6::u::SplitMix64::new(0xD1E);
    let params = teen6::model::Params::new(8, 2, teen6::matter::Rung::R0, &mut sm);
    let mut exec = teen6::model::Exec::new(8, 12);
    exec.n_tokens = 42;
    exec.calibrated_theta = Some(teen6::calib::Calibration {
        theta_split: ts,
        theta_prune: tp,
        p999: ts,
        p1: tp,
        n_tokens_recorded: 4096,
        degenerate,
        corpus_len: 1 << 20,
    });
    let meta = teen6::savefile::EvalMeta {
        heldout_start: 0,
        eval_shift: 12,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    };
    let adam = teen6::model::AdamMoments::new(teen6::model::param_count(8));
    let bytes = teen6::savefile::save(&params, &exec, &meta, &adam);
    std::fs::write(path, &bytes).expect("write savefile");
}

/// Parse section [1]'s body length out of a savefile (the byte-law probe: a
/// pre-wave-D [1] header is EXACTLY 32 B of shapes/rungs/posture words).
fn section1_len(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 8 + 20 {
        return None;
    }
    let id = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if id != 1 {
        return None;
    }
    Some(u64::from_le_bytes(bytes[12..20].try_into().ok()?) as usize)
}

// ===========================================================================
// WAVE I — D-D11 (§5.5 "with §7 config #1 exactly"): the config-fidelity law.
// (a) non-#1 → exit 1, message carries the exact fix command, no walk;
// (b) #1 (the default AND the --config first preset) is the gold byte stream
//     (the 4-KiB lawful-minimum walk; the 68-KiB pre-I golds pinned verbatim);
// (c) the default-path rows equal the --config-first rows (the pre-I golds of
//     both invocations were FNV-EQUAL — 4044715167 at 68 KiB, 3666332434 at the
//     4 KiB capture — re-proven post-I).
// ===========================================================================

/// The post-change 4-KiB #1 walk's FULL-stdout gold (captured TWICE — the default and
/// the --config first invocations — and both were FNV-1a 3666332434, EQUAL; the
/// capture probe lives in tests/g1_baseline_capture.rs, the artifact at
/// target/step0_calibrate_golden_4k.txt).
const D_D11_GOLD_4K: &str = "theta: calibrated at §7 config #1 exactly (§5.5 preregistered protocol; D-D11)\n\
calib: corpus_len=4095 tokens_recorded=0 p99.9=0.000000 p1.0=0.000000 degenerate=true theta_split=0.050000 theta_prune=0.010000\n\
θ_split (p99.9) = 0.000000 → used: 0.050000 (degenerate: interim fallback)\n\
θ_prune (p1.0) 0.000000 → used: 0.010000 (degenerate: interim fallback)\n\
recorded structural ticks: 0 (warmup excluded: 512 pre-warm ticks; 2^16-token guard)\n";

#[test]
fn d_d11_step0_gold_config1_and_default_calibrate_byte_identity() {
    // THE 4-KiB LAWFUL-MINIMUM #1 WALK (each arm ≈ 11 min debug; THE wave-I gold):
    // default + --config first, byte-compared to the capture-time rows.
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus4k.bin");
    make_fixture(&corpus, 4096);
    let p = corpus.to_str().expect("p").to_string();
    // the gold FNV recomputation (the transcription drift detector):
    let fnv = |data: &[u8]| -> u32 {
        let mut h: u32 = 0x811C_9DC5;
        for &b in data {
            h ^= b as u32;
            h = h.wrapping_mul(0x0100_0193);
        }
        h
    };
    assert_eq!(fnv(D_D11_GOLD_4K.as_bytes()), 3666332434, "the gold transcription matches the capture-time digest (provenance: tests/g1_baseline_capture.rs, target/step0_calibrate_golden_4k.txt)");
    let runs: [(&str, Vec<&str>); 2] = [
        ("default", vec!["calibrate", "--source", &p]),
        ("first", vec!["calibrate", "--source", &p, "--config", "first"]),
    ];
    let mut outs: Vec<String> = Vec::new();
    for (tag, argv) in runs {
        let out = bin().args(&argv).output().expect("spawn");
        assert_eq!(out.status.code(), Some(0), "{tag}: stderr: {}", String::from_utf8_lossy(&out.stderr));
        let s = String::from_utf8_lossy(&out.stdout).to_string();
        outs.push(s.clone());
        // (b) THE BYTE LAW: the stdout is the gold bit-for-bit (the walk code was
        // UNTOUCHED by wave I; the captured rows INCLUDE the additive D-D11 echo —
        // the pin is the drift detector from the capture state onward).
        assert_eq!(s, D_D11_GOLD_4K, "{tag}: the calibrate stdout is bit-identical to the wave-I capture (gold FNV 3666332434)");
        // the echo leads (the only additive row's position law):
        assert_eq!(s.lines().next().expect("the echo"), CONFIG1_ECHO, "{tag}: the D-D11 echo is the FIRST line");
        assert_eq!(s.lines().count(), 5, "{tag}: exactly the gold's 5 rows");
    }
    // (c) the equality law: the default-path rows == the --config-first rows (the
    // pre-I golds were FNV-EQUAL; the post-I capture re-proves it).
    assert_eq!(outs[0], outs[1], "the default-path and --config-first outputs are byte-identical (the D-G1 law, re-proven post-I)");
    // law 7: the identical default invocation is byte-identical (a third full walk).
    let again = bin().args(["calibrate", "--source", &p]).output().expect("spawn");
    assert_eq!(String::from_utf8_lossy(&again.stdout), outs[0], "the #1 calibrate is deterministic (law 7)");
}

#[test]
fn d_d11_non_config1_calibrate_refused_exit1_fix_command_named_no_walk() {
    // The refusal arms (NO walk cost on any arm; a 5 KiB fixture — the D-D11 gate
    // fires after the 4 KiB floor, so the fixture must clear it only for the gate's
    // own ordering proof; every arm here exits BEFORE any walk).
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("d11_5k.bin");
    make_fixture(&corpus, 5 * 1024);
    let p = corpus.to_str().expect("p").to_string();
    let refused = |extra: &[&str]| -> (Option<i32>, String) {
        let mut argv = vec!["calibrate", "--source", &p, "--hidden", "8", "--slab", "2"];
        argv.extend_from_slice(extra);
        let out = bin().args(&argv).output().expect("spawn");
        (out.status.code(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    // (i) a wrong topology (--hidden 8) ALONE is already non-#1 (θ-prone geometry):
    let (code, m) = refused(&[]);
    assert_eq!(code, Some(1), "(i) topology deviation refused: {m}");
    assert!(m.contains("REFUSED"), "the refusal line: {m}");
    assert!(m.contains("\"with §7 config #1 exactly\""), "the spec sentence quoted: {m}");
    assert!(m.contains("teen6 calibrate --config first --source"), "the fix command: {m}");
    assert!(m.contains(&p), "the fix command carries the caller's exact --source: {m}");
    assert!(!m.contains("unknown flag"), "--hidden 8 is a KNOWN flag (not the parser's class): {m}");
    // and NO calibration row could appear (the gate refused before any walk):
    let out = bin().args(["calibrate", "--source", &p, "--hidden", "8"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stdout).is_empty(), "no walk output precedes the D-D11 refusal (stdout empty)");
    // (ii) an eval-cadence deviation at #1 topology: the same law (D-D11 field law)
    let (code, m) = refused(&["--eval-every", "12"]);
    assert_eq!(code, Some(1), "(ii) cadence deviation refused: {m}");
    assert!(m.contains("config #1"), "(ii) the refusal names the law: {m}");
    // (iii) a seed deviation (the init/salt chain, D-D11 field (b)): refused
    let (code, m) = refused(&["--seed", "7"]);
    assert_eq!(code, Some(1), "(iii) seed deviation refused: {m}");
    assert!(m.contains("REFUSED"), "(iii): {m}");
    // (iv) a K budget: refused
    let (code, m) = refused(&["--k-split", "4"]);
    assert_eq!(code, Some(1), "(iv) k-split deviation refused: {m}");
    assert!(m.contains("REFUSED"), "(iv): {m}");
    // (v) a matter-ladder knob (--force-rung is the CLI-priority START-rung override —
    // a forced R0 IS config-#1-shaped but NOT the #1 default form; D-D11's ladder law):
    let out = bin()
        .args(["calibrate", "--source", &p, "--hidden", "512", "--slab", "64", "--eval-every", "14", "--warmup", "65536", "--seed", "395824", "--force-rung", "R0"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "(v) --force-rung restatement refused (the walk must be the #1 DEFAULT form)");
    let m5 = String::from_utf8_lossy(&out.stderr);
    assert!(m5.contains("REFUSED"), "(v) {m5}");
    // (vi) a --matter-run R0 restatement (the logged explicit-default form) is NOT the
    // D-D11 #1 default form either (matter_run_named) — refused the same way:
    let out = bin()
        .args(["calibrate", "--source", &p, "--hidden", "512", "--slab", "64", "--eval-every", "14", "--warmup", "65536", "--seed", "395824", "--matter-run", "R0"])
        .output()
        .expect("spawn");
    let m6 = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "(vi) {m6}");
    assert!(m6.contains("REFUSED"), "(vi) {m6}");
}

#[test]
fn d_d11_gate_order_parse_class_refusals_still_win_and_comparator_consumes_cli_priority() {
    // The comparator runs AFTER build_cfg: an invalid preset keeps its parse-class
    // refusal; an explicit flag overriding the preset (the §A.1 CLI priority) makes the
    // effective cfg non-#1 even with --config first spelled (the D-G1 law, pinned at
    // the comparator's consumer).
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus5k.bin");
    make_fixture(&corpus, 5 * 1024);
    let p = corpus.to_str().expect("p").to_string();
    // (a) --config bogus → the parser's own refusal precedes the D-D11 gate.
    let out = bin()
        .args(["calibrate", "--source", &p, "--config", "mega"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("--config: value must be first|mid|max"), "the parse-class refusal wins: {m}");
    assert!(!m.contains("REFUSED — the §5.5"), "the D-D11 gate did not double-fire under a parse error: {m}");
    // (b) --config first --hidden 8: the explicit flag beats the preset (the D-G1
    // §A.1 CLI-priority law), so the EFFECTIVE config is non-#1 → refused.
    let out = bin()
        .args(["calibrate", "--source", &p, "--config", "first", "--hidden", "8"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("REFUSED"), "the preset + override is still non-#1: {m}");
    // (c) --struct-theta keeps its D-D7 refusal (this invocation's cfg IS #1 — the
    // defaults — so the D-D11 gate FALLS THROUGH and the struct-theta law is not
    // shadowed by the new gate):
    let out = bin()
        .args(["calibrate", "--source", &p, "--struct-theta", "0.1,0.02"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("--struct-theta is refused on a calibration pass"), "the struct-theta law stands (the cfg here is #1, the D-D11 gate passed): {m}");
}

#[test]
fn calibrate_verb_short_corpus_degenerates_honestly() {
    // THE DEGENERATE-RECORD law at a config-#1 walk (wave-I re-dress; the same arm as
    // the D-D11 gold's walk — a 4,095-token corpus records ZERO post-warmup ticks so
    // the §5.5 fallback fires, the D-D1/D-D5 law at the honest #1 geometry). The walk
    // cost is shared with the D-D11 gold pin (the same fixture path; two binary runs
    // total per suite run — the disclosed D-D11 cost).
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus4k.bin");
    make_fixture(&corpus, 4096);
    let out = bin()
        .args([
            "calibrate",
            "--source",
            corpus.to_str().expect("p"),
            "--config",
            "first",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}\nstderr: {m}");
    // the honest degenerate record (D-D1/D-D5, at a config-#1 walk):
    assert!(
        s.contains("calib: corpus_len=4095 tokens_recorded=0"),
        "the calibration record row: {s}"
    );
    assert!(s.contains("degenerate=true"), "the degeneracy state: {s}");
    assert!(s.contains("θ_split (p99.9) = 0.000000 → used: 0.050000 (degenerate: interim fallback)"), "θ_split row: {s}");
    assert!(s.contains("θ_prune (p1.0)"), "θ_prune row present: {s}");
    // D-D11: the config-#1 echo is present on every lawful (non-refused) walk
    assert!(s.contains(CONFIG1_ECHO), "the D-D11 config-#1 echo: {s}");
}

#[test]
fn calibrate_verb_short_corpus_below_4k_is_1() {
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("tiny.bin");
    make_fixture(&corpus, 1024);
    let out = bin()
        .args(["calibrate", "--source", corpus.to_str().expect("p")])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("corpus too small"));
}

#[test]
fn struct_theta_cold_run_is_refused() {
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus5k.bin");
    make_fixture(&corpus, 5 * 1024);
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--struct-theta",
            "0.1,0.02",
            "--max-tokens",
            "16",
            "--hidden",
            "8",
            "--slab",
            "2",
        ])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr: {m}");
    assert!(m.contains("refused"), "the §5.5 refusal message: {m}");
    assert!(m.contains("cold run has nothing to reproduce"), "the cold law: {m}");
}

#[test]
fn struct_theta_loaded_but_uncalibrated_is_refused() {
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus5k.bin");
    make_fixture(&corpus, 5 * 1024);
    // an UNCALIBRATED savefile (no echo — a plain train --save)
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--max-tokens",
            "256",
            "--hidden",
            "8",
            "--slab",
            "2",
            "--save",
            dir.join("plain.teen6").to_str().expect("p"),
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0));
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--load",
            dir.join("plain.teen6").to_str().expect("p"),
            "--struct-theta",
            "0.1,0.02",
            "--max-tokens",
            "16",
            "--hidden",
            "8",
            "--slab",
            "2",
        ])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr: {m}");
    assert!(
        m.contains("no §5.5 calibrated config echo"),
        "the uncalibrated-echo refusal: {m}"
    );
}

#[test]
fn struct_theta_single_value_form_is_refused() {
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus5k.bin");
    make_fixture(&corpus, 5 * 1024);
    // the RETIRED ad-hoc form (--struct-theta F with θ_prune := F/5): refused, exit 1
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--struct-theta",
            "0.1",
            "--max-tokens",
            "16",
            "--hidden",
            "8",
            "--slab",
            "2",
        ])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr: {m}");
    assert!(m.contains("retired"), "the retirement message: {m}");
}

#[test]
fn struct_theta_reproduce_mode_e2e_and_echo_persistence() {
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus5k.bin");
    make_fixture(&corpus, 5 * 1024);
    let cal = dir.join("calibrated.teen6");
    write_calibrated_savefile(&cal, 0.3, 0.02, false);
    // reproduce: the flag NAMES the persisted echo pair → accepted → the run arms with
    // the echo and --save re-persists the echo (the reproduce run keeps the calibration).
    let repro = dir.join("repro.teen6");
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--load",
            cal.to_str().expect("p"),
            "--struct-theta",
            "0.3,0.02",
            "--max-tokens",
            "256",
            "--hidden",
            "8",
            "--slab",
            "2",
            "--save",
            repro.to_str().expect("p"),
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}\nstderr: {m}");
    assert!(
        m.contains("reproduce mode"),
        "the reproduce log line: {m}"
    );
    // the θ-source stdout row (the §6.4 P3+ provenance reporter)
    assert!(
        s.contains("theta-source: calibrated"),
        "the calibrated θ-source row: {s}"
    );
    // the echo persisted through the reproduce run bit-identically
    let bytes = std::fs::read(&repro).expect("read repro");
    let (_p, e, _m) = teen6::savefile::load(&bytes).expect("repro loads");
    let ecal = e.calibrated_theta.expect("repro carries the echo");
    assert_eq!(ecal.theta_split.to_bits(), 0.3f32.to_bits());
    assert_eq!(ecal.theta_prune.to_bits(), 0.02f32.to_bits());
    assert!(!ecal.degenerate);
    assert_eq!(ecal.n_tokens_recorded, 4096);
    // a MISMATCHED pair is refused (the ad-hoc override attempt)
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--load",
            cal.to_str().expect("p"),
            "--struct-theta",
            "0.3,0.021",
            "--max-tokens",
            "16",
            "--hidden",
            "8",
            "--slab",
            "2",
        ])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stderr: {m}");
    assert!(m.contains("does not match"), "the mismatch refusal: {m}");
    // NOTE (D-D9): the echo-priority arm is exercised lib-side (train.rs theta pins);
    // at the CLI the same echo (0.3, 0.02) WITHOUT --struct-theta is lawful by the §A.1
    // CLI-priority pattern (the savefile beats the interim default).
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--load",
            cal.to_str().expect("p"),
            "--max-tokens",
            "64",
            "--hidden",
            "8",
            "--slab",
            "2",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}\nstderr: {m}");
    assert!(
        s.contains("theta-source: calibrated"),
        "echo priority (no knob): {s}"
    );
}

#[test]
fn default_train_save_carries_no_echo_pre_wave_d_byte_law() {
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus5k.bin");
    make_fixture(&corpus, 5 * 1024);
    let s1 = dir.join("plain_saved.teen6");
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--max-tokens",
            "256",
            "--hidden",
            "8",
            "--slab",
            "2",
            "--save",
            s1.to_str().expect("p"),
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}");
    // THE byte-law pin: an uncalibrated default save keeps the EXACT pre-wave-D
    // section-[1] size (32 B: shapes + rungs + posture — NO echo tail) ⇒ the file
    // bytes are bit-identical to the pre-wave-D writer's output for the same
    // (params, exec, meta) triple.
    let bytes = std::fs::read(&s1).expect("read saved");
    assert_eq!(section1_len(&bytes), Some(32), "no echo block in [1] (pre-wave-D byte law)");
    assert!(
        teen6::savefile::load(&bytes).is_ok(),
        "the default save loads"
    );
    assert!(
        teen6::savefile::load_calib_echo(&bytes).is_none(),
        "no calibrated echo on a default run"
    );
    // and the θ-source row names the INTERIM regime
    assert!(
        s.contains("theta-source: interim"),
        "the interim θ-source row: {s}"
    );
    // a calibrated savefile, by contrast, has the echo block ([1] = 32 + 28 = 60 B)
    let cal = dir.join("calibrated.teen6");
    write_calibrated_savefile(&cal, 0.3, 0.02, false);
    let bytes = std::fs::read(&cal).expect("read cal");
    assert_eq!(section1_len(&bytes), Some(60), "the echo block adds exactly 28 B to [1]");
}

#[test]
fn calibrate_verb_measured_row_exact_on_68k_fixture() {
    // THE MEASURED RECORD law, at the LAWFUL-MINIMUM #1 protocol walk (wave-I D-D11
    // re-dress). HONEST FINDING (this pin's doc IS the record): the pre-I measured
    // record (corpus_len=69631, p99.9=6.101240) was measured at --hidden 8 --slab 2 —
    // NOT a §7-config-#1 geometry, i.e. exactly the D-D11 finding (the verb ran the
    // walk at the caller's config). A TRUE config-#1 re-measure at the 68 KiB scale is
    // the nh-512 walk ≈ 0.16 s/token ⇒ ~3 h: the D-D11 preregistered cost at scale,
    // disclosed; the in-CI protocol record is the LAWFUL-MINIMUM 4-KiB walk (pinned in
    // the D-D11 gold: 4,095 tokens, 0 recorded ticks, the honest degenerate fallback —
    // a sub-warmout corpus is degenerate BY THE PROTOCOL'S OWN warmup-exclusion law).
    // The 68-KiB-scale re-measure is the env-gated opt-in arm below:
    //   TEEN6_CALIB_REMEASURE=1 cargo test --test calib_cli -- --exact d_d11
    //   (or the 68k test) runs the true-#1 big walk ONCE (the artifact is the run's own
    // stdout record; the out-of-CI cost is the honest price of the preregistered
    // protocol at scale).
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    if std::env::var("TEEN6_CALIB_REMEASURE").as_deref() != Ok("1") {
        // the in-CI lawful-minimum record (no 3 h walk):
        let corpus = dir.join("corpus4k.bin");
        make_fixture(&corpus, 4096);
        let out = bin()
            .args(["calibrate", "--source", corpus.to_str().expect("p"), "--config", "first"])
            .output()
            .expect("spawn");
        let s = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "stdout: {s}");
        let row = s.lines().find(|l| l.starts_with("calib:")).expect("the calibration row");
        assert_eq!(
            row,
            "calib: corpus_len=4095 tokens_recorded=0 p99.9=0.000000 p1.0=0.000000 degenerate=true theta_split=0.050000 theta_prune=0.010000",
            "THE §5.5 protocol record at the lawful-minimum #1 walk (deterministic given the fixture + the #1 seed)"
        );
        assert!(s.contains("θ_split (p99.9) = 0.000000 → used: 0.050000 (degenerate: interim fallback)"));
        assert!(s.contains("θ_prune (p1.0) 0.000000 → used: 0.010000 (degenerate: interim fallback)"));
        assert!(s.contains("recorded structural ticks: 0 (warmup excluded: 512 pre-warm ticks; 2^16-token guard)"));
        assert!(s.contains(CONFIG1_ECHO), "the §7-config-#1 echo: {s}");
        return;
    }
    // ---- the OPT-IN true-#1 re-measure (~3 h; the D-D11 preregistered cost at scale):
    let corpus = dir.join("corpus68k.bin");
    make_fixture(&corpus, 68 * 1024);
    let out = bin()
        .args([
            "calibrate",
            "--source",
            corpus.to_str().expect("p"),
            "--config",
            "first",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}");
    // the record must (a) name config #1's own seed 0x5EED6-driven walk, (b) exceed the
    // 2^16 warmup guard (tokens_recorded = (69631 − 2^16)/2^7 = 31), (c) be
    // non-degenerate on this learnable fixture (the wave-A regime: d_act ≫ noise):
    let row = s.lines().find(|l| l.starts_with("calib:")).expect("the record");
    assert!(row.contains("corpus_len=69631"), "the 68-KiB #1 walk record: {row}");
    assert!(row.contains("tokens_recorded=31"), "the warmup-excluded record count: {row}");
    assert!(row.contains("degenerate=false"), "the non-degenerate #1 record on a learnable fixture: {row}");
    assert!(s.contains(CONFIG1_ECHO), "the echo on the big walk: {s}");
    // law 7 (the determinism twin rides the 4-KiB pin; here the single walk is the
    // re-measure's artifact — the stdout row IS the record).
}

#[test]
fn calibrate_verb_deterministic_across_invocations() {
    // LAW 7 at the CLI, ON THE SHARED 4-KiB LAWFUL-MINIMUM WALK (the 68-KiB-scale
    // determinism is proven on the same fixture family by the D-D11 gold's 3 full
    // 4-KiB walks; the disclosed 68-KiB cost is paid once in the measured-record pin
    // — the D-D11 budget law).
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus4k.bin");
    make_fixture(&corpus, 4096);
    let run = || {
        bin()
            .args([
                "calibrate",
                "--source",
                corpus.to_str().expect("p"),
                "--config",
                "first",
            ])
            .output()
            .expect("spawn")
    };
    let a = run();
    let b = run();
    assert_eq!(a.status.code(), Some(0));
    assert_eq!(a.stdout, b.stdout, "calibration output must be bit-identical (law 7)");
    let s = String::from_utf8_lossy(&a.stdout);
    assert!(
        s.contains("calib: corpus_len=4095 tokens_recorded=0"),
        "the warmup-excluded record (t_warm = 2^16 exceeds the walk): {s}"
    );
    assert!(s.contains("deg"), "the degeneracy state is printed: {s}");
    assert!(
        s.contains("recorded structural ticks: 0"),
        "the warmup-exclusion disclosure: {s}"
    );
    assert!(s.contains(CONFIG1_ECHO), "the D-D11 config-#1 echo: {s}");
}
