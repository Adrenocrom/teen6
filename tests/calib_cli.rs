//! Wave D — the §5.5 calibration protocol at the CLI surface (headless e2e, the
//! damage_replay.rs pattern): the `calibrate` verb, the `--struct-theta` reproduce law
//! (spec line 1083: "calibrated values, §5.5 only"; ad-hoc overrides refused), the
//! calibrated-θ config echo's presence/absence byte law (Annex A.2 "[1] header: ...
//! config echo (§5.5 calibrated θ, §7 fields)"), and the CRITICAL regression gate: a
//! caller who never calibrates produces EXACTLY the pre-wave-D savefile bytes (no echo
//! block; section [1] stays the 32-byte shapes/rungs layout) and the interim θ-source
//! row.
//!
//! FIXTURE HONESTY: tiny fixtures (2 KiB; nh 8, slab 2) for the CLI-refusal laws; ONE
//! 68 KiB calibrate run (2× ~60 s) for the real-walk determinism row (the 2^16 warmup
//! exclusion needs > 65,536 tokens to record anything — the D-D1 law exercised at the
//! CLI for real; a shorter run records 0 ticks and honestly degenerates, pinned too).

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The deterministic fixture at 5 KiB (2^16 tokens ≫ walk: the degenerate-honest case;
/// the CLI train verb's own < 4 KiB minimum is respected).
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
    std::fs::write(path, &data).expect("write fixture");
}

/// A calibrated savefile built through the crate's REAL savefile writer (the §A.2 echo
/// law product; built lib-side because no CLI verb produces an echo yet — the echo is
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

#[test]
fn calibrate_verb_short_corpus_degenerates_honestly() {
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus8k.bin");
    make_fixture(&corpus, 5 * 1024);
    let out = bin()
        .args([
            "calibrate",
            "--source",
            corpus.to_str().expect("p"),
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
    // a 5 KiB corpus records ZERO warm-excluded structural ticks (t_warm = 2^16
    // exceeds the walk) ⇒ the recorded distribution IS degenerate ⇒ the §5.5
    // interim fallback with the flag recorded (D-D1/D-D5, honest at the CLI):
    assert!(
        s.contains("calib: corpus_len=5119 tokens_recorded=0"),
        "the calibration record row: {s}"
    );
    assert!(s.contains("degenerate=true"), "the degeneracy state: {s}");
    assert!(s.contains("θ_split (p99.9) = 0.000000 → used: 0.050000 (degenerate: interim fallback)"), "θ_split row: {s}");
    assert!(s.contains("θ_prune (p1.0)"), "θ_prune row present: {s}");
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
    // THE MEASURED RECORD (the §5.5 protocol product, hardware-executed at CLI level):
    // the same 68 KiB fixture as calibrate_verb_deterministic_across_invocations; the
    // recorded values are pinned EXACTLY (law 2: verify the artifact; the values come
    // from the crate's own ChaCha8/SplitMix64-seeded walk — no wall-clock anywhere).
    // Note the measured magnitude vs the interim default: p99.9 = 6.101240 ≫ 0.05 —
    // the interim placeholder (§5.2: "order-of-magnitude from the normalized-EMA range")
    // is ~2 decades BELOW the measured unnormalized-EMA distribution on this corpus,
    // i.e. an interim-θ run would treat every unit as a split candidate at every tick;
    // the calibrated anchor is the selective one. (The wave-A real-run pin measured
    // d_act ≈ 5–25 ≫ 0.05 on its fixture — same regime.)
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus68k.bin");
    make_fixture(&corpus, 68 * 1024);
    let out = bin()
        .args([
            "calibrate",
            "--source",
            corpus.to_str().expect("p"),
            "--hidden",
            "8",
            "--slab",
            "2",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}");
    let row = s.lines().find(|l| l.starts_with("calib:")).expect("the calibration row");
    assert_eq!(
        row,
        "calib: corpus_len=69631 tokens_recorded=31 p99.9=6.101240 p1.0=6.001748 degenerate=false theta_split=6.101240 theta_prune=6.001748",
        "THE §5.5 measured record (bit-stable given the fixture + seed)"
    );
    assert!(s.contains("θ_split (p99.9) = 6.101240 → used: 6.101240"));
    assert!(s.contains("θ_prune (p1.0) 6.001748 → used: 6.001748"));
    assert!(s.contains("recorded structural ticks: 31 (warmup excluded: 512 pre-warm ticks; 2^16-token guard)"));
}

#[test]
fn calibrate_verb_deterministic_across_invocations() {
    // LAW 7 at the CLI: two identical calibrate invocations produce identical records.
    // 68 KiB: > 2^16 tokens ⇒ the recorded set is the 31 post-warmup ticks (t >
    // 2^16, 128-token cadence) — the warmup EXCLUSION exercised for real (not the
    // all-warmup degenerate case above). Each pass walks 69,631 tokens (≈ 1 min at
    // nh 8 in the debug build; disclosed suite cost).
    let dir = std::env::temp_dir().join("teen6_calib_wave_d");
    let corpus = dir.join("corpus68k.bin");
    make_fixture(&corpus, 68 * 1024);
    let run = || {
        bin()
            .args([
                "calibrate",
                "--source",
                corpus.to_str().expect("p"),
                "--hidden",
                "8",
                "--slab",
                "2",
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
        s.contains("calib: corpus_len=69631 tokens_recorded=31"),
        "the warmup-excluded record (2^16/2^7 = 512 warm ticks dropped): {s}"
    );
    assert!(s.contains("deg"), "the degeneracy state is printed: {s}");
    assert!(
        s.contains("recorded structural ticks: 31"),
        "the warmup-exclusion disclosure: {s}"
    );
}
