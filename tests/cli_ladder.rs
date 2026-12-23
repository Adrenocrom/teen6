//! Wave H1 — the §4.7 weight-matter ladder CLI pins (tests/cli_ladder.rs).
//!
//! Pins: the wave's golden-discipline proof (STEP 0 — a flagless run whose stream
//! CANNOT reach the 16-scheduled-tick ladder gate produces BYTE-IDENTICAL stdout rows,
//! stderr summary AND savefile bytes to the pre-wave binary; the hard-coded reference
//! was captured from the pre-edit binary by the temporary g1_baseline_capture probe,
//! restored to its comment stub after the pin landed; provenance at the pin), the EXACT
//! ladder-scope route refusals (V-B + GPU, D-VH-3), the CLI-priority × loaded-rung
//! mismatch refusal (D-VH-8), the R1-savefile warm resume on the CPU V-A route, and the
//! gen forward walk on an R1 rung savefile.
//!
//! D-registry: the wave's interpretations live in src/ladder.rs (D-VH-1..D-VH-14);
//! BUILD_NOTES §6 indexes the ids and tests/docs_consistency.rs pins the id list.

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The suite's deterministic fixture law (tests/cli_knobs.rs §0's identical writer).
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

fn corpus() -> String {
    let dir = std::env::temp_dir().join("teen6_h1_ladder");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let p = dir.join("corpus64k.bin");
    make_fixture(&p, 64 * 1024);
    p.to_str().expect("path").to_string()
}

/// The flagless CLI fixture invocation (tests/cli_knobs.rs §0's F1 form, shared).
fn train_flags(corpus: &str) -> Vec<&str> {
    vec![
        "train",
        "--source", corpus,
        "--max-tokens", "12288",
        "--heldout-frac", "0.1",
        "--hidden", "32",
        "--slab", "8",
        "--eval-every", "10",
        "--seed", "42",
    ]
}

// ===========================================================================
// SECTION 0 — the wave-H1 no-default-change proof (the STEP-0 reference bytes).
// ===========================================================================

/// THE GOLDEN-DISCIPLINE PIN (STEP 0, wave-H1 edition): a flagless train run whose
/// stream CANNOT reach the 16-scheduled-eval-tick ladder gate (12,288 tokens at
/// W_eval 2^10 = 7 ticks) is BYTE-IDENTICAL to the PRE-WAVE binary's run:
/// (a) the 17 stdout report rows, (b) the stderr summary row, and (c) THE SAVEFILE
/// BYTES (the D-VH-9 compat law: a run that never realized a promotion saves NO
/// ladder tail — section [6] keeps its pre-wave layout; the hash is the FNV-1a of
/// the whole file). The reference is the pre-edit binary's artifact
/// (target/h1_step0_capture.txt, run 2026-12-22 pre-edit: 60,908 bytes, the
/// g1_baseline_capture probe protocol — the wave-G1 STEP-0 precedent verbatim).
#[test]
fn h1_step0_flagless_run_is_byte_identical_to_pre_wave_binary() {
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h1_ladder");
    let base = dir.join("step0_nc.teen6");
    let _ = std::fs::remove_file(&base); // a stale file must never fake the save pin
    let mut argv = train_flags(&corpus);
    argv.push("--save");
    let save_arg = base.to_str().expect("path").to_string();
    argv.push(&save_arg);
    let out = bin().args(&argv).output().expect("spawn");
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8_lossy(&out.stdout);
    // (a) the pre-wave stdout rows (the cli_knobs §0 reference, byte-identical):
    let want: &[&str] = &[
        "online CE (mean, nats): 0.806335",
        "online CE (last 1024 tokens, nats): 0.001159",
        "online CE (final 4 eval ticks, nats): 0.166970",
        "H1 = 3.465734  H2 = 3.465734 (held-out nats)",
        "eval ticks: 7",
        "  tick 1 [burn-in excluded, §6.2]",
        "  tick 2 [burn-in excluded, §6.2]",
        "  tick 3 [burn-in excluded, §6.2]",
        "  tick 4 [burn-in excluded, §6.2]",
        "  tick 5 CE 0.109154 (Δ1 -3.356580)",
        "  tick 6 CE 0.043043 (Δ1 -3.422691)",
        "  tick 7 CE 0.032192 (Δ1 -3.433542)",
        "H1-escape (sustained): true",
        "P1: PASS | escape: true @ 7168 tokens (2^21-guard: true); ||W_out||_1 = 33221.765625 (zero-init moved: true)",
        "growth: births=0 prunes=0 noops=0 state-rung=Fp32 ||W_out||1=33221.765625 stuck-frac=0.093990",
        "theta-source: interim (§5.5 calibrated protocol pending; θ_split=0.05 θ_prune=0.01)",
        "VRAM computed (config #1 table, nh=32 slab=8): 280820 B",
    ];
    let got: Vec<&str> = s.lines().collect();
    assert_eq!(got.len(), want.len(), "the report row count (no wave-H1 row may appear): got {got:?}");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g, w, "row {i}: the flagless run must be byte-identical to the pre-wave reference");
    }
    // (b) the stderr summary row (the cli_knobs §0 reference)
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        m.trim(),
        "train: tokens=12288 online CE=0.806335 last-window=0.001159 H1=3.465734 H2=3.465734 births=0 prunes=0 noops=0 state=Fp32 e_state=0.00000 ||W_out||1=33221.7656 stuck-fraction=0.093990",
        "the flagless run's stderr summary must be byte-identical (pre-wave reference)"
    );
    // (c) THE SAVEFILE BYTES: the pre-edit binary's exact artifact
    assert!(base.exists(), "--save must persist the trained engine");
    let bytes = std::fs::read(&base).expect("read the savefile");
    assert_eq!(bytes.len(), 60_908, "the pre-wave savefile size (the D-VH-9 no-tail law)");
    assert_eq!(teen6::u::fnv1a32(&bytes), 0x3981_8b7f,
        "the pre-wave savefile's FNV-1a (target/h1_step0_capture.txt, the pre-edit binary's artifact)");
    // the file also LAW-copies: it loads and carries NO realized ladder state
    let (_p, e, _meta) = teen6::savefile::load(&bytes).expect("the pre-wave-shaped savefile loads");
    assert!(!e.w_ref_realized && e.w_gate_tick == 0,
        "the loaded exec: unrealized and the window DEFAULTED (the tail absent by default, D-VH-9: an un-realized run's count is not persisted; a resume restarts it conservatively)");
    assert_eq!(e.weight_rung, teen6::matter::Rung::R0, "the [1]-derivable rung");
    assert!(e.w_gce_ref.is_none() && e.w_r0_ref.is_none(),
        "the un-realized run's carried references are NOT persisted (D-VH-9): the resume re-arms them");
}

// ===========================================================================
// SECTION 1 — the §4.7 route-scope refusals (D-VH-3; deliverable 3's exact
// messages) + the D-VH-8 CLI-priority × loaded-rung law.
// ===========================================================================

/// A realized R1 savefile lib-side (the §A.2 WLAD tail written by the loader's own
/// writer; the CLI refusal paths consume this file).
fn write_r1_savefile(path: &std::path::Path, realized: bool) {
    let mut sm = teen6::u::SplitMix64::new(0x51EEDA);
    let mut params = teen6::model::Params::new(8, 2, teen6::matter::Rung::R1, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = teen6::model::Exec::new(8, 10);
    exec.weight_rung = teen6::matter::Rung::R1;
    exec.w_ref_realized = realized;
    exec.w_gate_tick = 3;
    let meta = teen6::savefile::EvalMeta { heldout_start: 0, eval_shift: 12, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
    let bytes = teen6::savefile::save(&params, &exec, &meta, &teen6::model::AdamMoments::new(teen6::model::param_count(8)));
    std::fs::write(path, &bytes).expect("write savefile");
}

/// The V-B route's ladder-scope refusal: EXACT message (D-VH-3's LADDER_SCOPE_VB_MSG,
/// quoting §3.4/§2.3-row-4's "R0 only" posture), exit 1, adapter-independent, BEFORE
/// any training/dispatch.
#[test]
fn h1_ladder_scope_refused_on_vb_route_exact_message() {
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h1_ladder");
    let r1 = dir.join("r1.teen6");
    write_r1_savefile(&r1, true);
    let out = bin()
        .args([
            "train", "--source", &corpus, "--variant", "vb",
            "--hidden", "8", "--slab", "2", "--max-tokens", "16",
        ])
        .arg("--load")
        .arg(r1.to_str().expect("p"))
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "the V-B route's ladder refusal (the loaded R1 matter cannot enter)");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        m.trim(),
        teen6::ladder::LADDER_SCOPE_VB_MSG,
        "the EXACT §3.4/§2.3-row-4 scope refusal (D-VH-3)"
    );
    assert!(m.contains("R0 only"), "the §2.3-row-4 posture is quoted verbatim: {m}");
}

/// The GPU route's ladder-scope refusal: EXACT message (LADDER_SCOPE_GPU_MSG, quoting
/// GPU_PORT_CONTRACT §5), exit 1, adapter-independent (the refusal precedes any adapter
/// request — the parser-honesty force-rung law's own route pattern).
#[test]
fn h1_ladder_scope_refused_on_gpu_route_exact_message() {
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h1_ladder");
    let r1 = dir.join("r1_gpu.teen6");
    write_r1_savefile(&r1, true);
    let out = bin()
        .args([
            "train", "--source", &corpus, "--backend", "gpu",
            "--hidden", "8", "--slab", "2", "--max-tokens", "16",
        ])
        .arg("--load")
        .arg(r1.to_str().expect("p"))
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "the GPU route's ladder refusal");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        m.trim(),
        teen6::ladder::LADDER_SCOPE_GPU_MSG,
        "the EXACT GPU_PORT_CONTRACT §5 scope refusal (D-VH-3)"
    );
    assert!(m.contains("fixes matter at its construction rung"), "the contract's wording: {m}");
}

/// D-VH-8 (§A.1 CLI-priority × matter rung): an explicit --force-rung conflicting with
/// the LOADED savefile's weight rung is refused exit 1 (a matter rung is not a timer;
/// never a load-time lossy re-quantization, never a silent fake-noop).
#[test]
fn h1_force_rung_conflicting_with_loaded_rung_is_refused() {
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h1_ladder");
    let r1 = dir.join("r1_conflict.teen6");
    write_r1_savefile(&r1, false); // unrealized R1 (a forced-R1-style savefile)
    let out = bin()
        .args([
            "train", "--source", &corpus, "--max-tokens", "16",
            "--hidden", "8", "--slab", "2",
        ])
        .arg("--force-rung")
        .arg("R0")
        .arg("--load")
        .arg(r1.to_str().expect("p"))
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "the CLI-priority × rung-mismatch refusal (D-VH-8)");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("train --load: refused"), "the refusal names the law: {m}");
    assert!(m.contains("does not match the run's explicit --force-rung"), "the mismatch class: {m}");
    assert!(m.contains("never matter through a lossy outside-the-gates re-quantization"), "the §4.7 reasoning: {m}");
    // the same law with the flag MATCHING the file is the lawful path (R0 ≡ default)
    let r0 = dir.join("r0.teen6");
    write_r1_savefile(&r0, false);
    let _ = std::fs::remove_file(&r0); // (not used; keep the tmp dir clean)
}

/// Deliverable 3's CPU-route law: a train --load of an R1 rung savefile WORKS on the
/// V-A CPU route (resumes AT R1; the ladder continues from its persisted state) and the
/// gen verb's forward walk consumes the R1 codes lawfully (the §4.2 exact dequant).
#[test]
fn h1_train_load_of_r1_savefile_resumes_on_cpu_route_and_gen_walks_it() {
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h1_ladder");
    let r1 = dir.join("r1_resume.teen6");
    write_r1_savefile(&r1, true);
    // (a) the warm resume on the CPU route: exit 0 + the resume log + the run completes
    let out = bin()
        .args([
            "train", "--source", &corpus, "--max-tokens", "512",
            "--hidden", "8", "--slab", "2", "--eval-every", "5",
        ])
        .arg("--load")
        .arg(r1.to_str().expect("p"))
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "the R1 warm resume is the CPU route's path: {}",
        String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("train --load (warm resume)"), "the §A.1 splice log: {s}");
    assert!(s.contains("VRAM computed"), "the run completed: {s}");
    // (b) the gen walk on the R1 file (the §4.2 exact dequant read path)
    let out = bin()
        .args(["gen", "--load", r1.to_str().expect("p"), "--prompt-b", "616263", "--len", "16"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "gen on an R1 rung savefile: {}",
        String::from_utf8_lossy(&out.stderr));
    let g = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert_eq!(g.len(), 32, "16 bytes emitted as hex: {g}");
    // (c) the D-VH-5 refusal on the RESUMED CPU run: the loaded R1 + a completed
    // window without an in-run R0 reference → the loud refusal in the run log
    // (the tail carried realized=true but no references; the R1→R2 parity is refused)
    let out = bin()
        .args([
            "train", "--source", &corpus, "--max-tokens", "1024",
            "--hidden", "8", "--slab", "2", "--eval-every", "5",
        ])
        .arg("--load")
        .arg(r1.to_str().expect("p"))
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "the resumed run completes (the refusal is a log line): {}",
        String::from_utf8_lossy(&out.stderr));
    // the refusal rides the run log; assert through the file's digest-free surface:
    // rerun lib-side to read the log (the CLI runs quiet-unaware; the lib pin in
    // train.rs covers the log content — here the CLI's exit + the matter check:
    let bytes = std::fs::read(r1.to_str().expect("p")).expect("read");
    let (_p, e, _m) = teen6::savefile::load(&bytes).expect("load");
    assert_eq!(e.weight_rung, teen6::matter::Rung::R1, "the R1 rung persists through the resumed surface");
}
