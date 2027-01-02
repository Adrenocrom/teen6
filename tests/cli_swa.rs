//! The SWA CLI flag contract (the wave C plan's test 16): every refusal arm
//! of the train flag parser, black-box via CARGO_BIN_EXE_teen6 (the same
//! harness tests/gen_cli.rs uses). The parser's exit-1 path is reached
//! BEFORE any file I/O, so argv-only runs test the parse arms.

use std::process::Command;

fn run_cli(argv: &[&str]) -> (String, String, i32) {
    let out = Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args(argv.iter().map(std::ops::Deref::deref))
        .output()
        .expect("run the teen6 binary");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code().expect("exit code"),
    )
}

/// 16. The SWA flag contract. Each illegal combination exits 1 and stderr
///     names the offending flag (or --ssd, per the plan, for the missing
///     spine). The ordering law (source-parse-first) means the corpus file
///     is only touched AFTER the flag arms, so a nonexistent path is safe.
#[test]
fn swa_flags_contract() {
    // (argv, the substring stderr must name)
    for (args, must_name) in [
        // value 0 → the every-range arm
        (vec!["--ssd", "--swa-every", "0"], "--swa-every"),
        // value 17 → the every-range arm
        (vec!["--ssd", "--swa-every", "17"], "--swa-every"),
        // lawful every + tiny window (15 < 16) → the window-range arm
        (
            vec!["--ssd", "--swa-every", "4", "--swa-window", "15"],
            "--swa-window",
        ),
        // lawful every + huge window (1025 > 1024)
        (
            vec!["--ssd", "--swa-every", "4", "--swa-window", "1025"],
            "--swa-window",
        ),
        // explicit window without --swa-every (the lawful value 128! the
        // plan's "window 128 without --swa-every" is REFUSED BY PRESENCE,
        // naming --swa-every)
        (
            vec!["--ssd", "--swa-window", "128"],
            "--swa-every",
        ),
        // --swa-every 4 without --ssd (the default recurrent spine is
        // unlawful for SWA) → names --ssd
        (
            vec!["--swa-every", "4"],
            "--ssd",
        ),
        // --swa-every 4 with the scan spine (WITH --ssd, so the every-arm
        // passes and the scan-exclusivity arm fires) → names --scan
        (
            vec!["--ssd", "--swa-every", "4", "--scan"],
            "--scan",
        ),
    ] {
        let mut argv = vec!["train", "--source", "x.bin"];
        argv.extend(args.iter().copied());
        let (stdout, stderr, code) = run_cli(&argv);
        assert_eq!(
            code, 1,
            "{args:?} must be a usage refusal (exit 1), stderr: {stderr}"
        );
        assert!(
            stderr.contains(must_name),
            "stderr must name {must_name}, got: {stderr}"
        );
        assert_eq!(
            stdout.trim_end_matches(['\r', '\n']),
            "",
            "nothing may print on stdout for a rejected flag"
        );
    }
}

// CLI-SWA-ANCHOR

/// THE NORMALIZATION CONTRACT (round-5 pin, the supervisor-verified
/// doc-vs-behavior contradiction): a plain `--ssd` train carries NO swa flags
/// at all, yet DeepOptions::default() still holds swa_window 256 — an
/// unlawful (every 0, window 256) pairing pair in the abstract. The
/// contract: the run must COLLAPSE the window (never refuse): exit 0, and
/// the produced savefile's section-28 swa pair must be (0, 0). Black-box via
/// CARGO_BIN_EXE_teen6 (the run_cli harness above); the savefile is loaded
/// through teen6::savefile::load exactly as the gpu_deep pins do. A tiny
/// GPU train is used so the pin covers the real end-to-end path (pregate →
/// engine → savefile), not just the constructor: hidden 16, 2 layers, chunk
/// 8, budget 128 with a tiny --max-tokens so exactly ONE 8-token chunk runs.
#[test]
fn plain_ssd_train_default_swa_window_collapses() {
    // tmpdir (pid-tagged, mkdir-first — the known race class handled) + corpus
    let tag = std::process::id() as u64 ^ 0x5A5A;
    let dir = std::env::current_dir()
        .expect("cwd")
        .join("target")
        .join(format!("cli_swa_norm_{tag}"));
    std::fs::create_dir_all(&dir).expect("mkdir tmpdir");
    let corpus = dir.join("norm_corpus.bin");
    std::fs::write(&corpus, [0x61u8; 512]).expect("write a tiny corpus");
    let save = dir.join("norm_model.bin");
    let save_s = save.to_str().expect("utf8 path").to_string();
    let corpus_s = corpus.to_str().expect("utf8 path").to_string();
    // (a) the plain --ssd train: NO --swa flags on the command line.
    let (stdout, stderr, code) = run_cli(&[
        "train",
        "--source",
        &corpus_s,
        "--save",
        &save_s,
        "--hidden",
        "16",
        "--layers",
        "2",
        "--chunk",
        "8",
        "--budget",
        "128",
        "--max-tokens",
        "8",
        "--ssd",
    ]);
    assert_eq!(
        code, 0,
        "the swa-window DEFAULT must collapse, NOT refuse; stderr: {stderr}"
    );
    // stderr may carry the driver's radv banner (outside the app); what it
    // must NOT carry is any teen6 swa refusal — every pairing/window/usage
    // refusal message carries the '--swa-' flag prefix (e.g. "train:
    // --swa-every and --swa-window are a PAIR ..."), and EMPTY teen6
    // diagnostics on a successful run is the contract (the pre-fix behavior
    // printed the pairing refusal here and exited 1).
    assert!(
        !stderr.contains("--swa-"),
        "no swa refusal may print on the collapsed window; stderr: {stderr}"
    );
    assert!(stdout.contains("tokens=8"), "the run report on stdout: {stdout}");
    // (b) the produced savefile: the section-28 swa pair must be (0, 0).
    let bytes = std::fs::read(&save).expect("the savefile exists after a saved train");
    let (params, exec, _meta) = teen6::savefile::load(&bytes).expect("load");
    assert_eq!(params.deep.swa_every, 0, "the master switch stays off");
    assert_eq!(
        params.deep.swa_window, 0,
        "the default window (256) collapsed to 0 in the STORED model"
    );
    assert_eq!(exec.n_tokens, 8, "exactly one full chunk of 8 tokens ran");
    assert_eq!(
        params.param_count(),
        10768,
        "the (16, 2, default-dstate-16) ssd size"
    );
    // the file was also read from disk in one piece.
    let _ = teen6::savefile::model_len(&params, &exec, &_meta);
    // (c) sibling: a swa-window BELOW the lawful minimum (8 < 16..=1024) must
    //     be refused with exit 1, stderr naming --swa-window AND the range —
    //     the refusal class the collapse must never be confused with (a
    //     LAWLESS window is refused; a DEFAULT window alongside the OFF
    //     master switch collapses).
    let (o2, e2, c2) = run_cli(&[
        "train",
        "--source",
        "x.bin",
        "--ssd",
        "--swa-every",
        "2",
        "--swa-window",
        "8",
    ]);
    assert_eq!(
        c2, 1,
        "--swa-window 8 (below the lawful 16..=1024) must be a usage refusal"
    );
    assert!(
        e2.contains("--swa-window") && e2.contains("16") && e2.contains("1024"),
        "stderr must name --swa-window and the lawful range 16..=1024, got: {e2}"
    );
    assert_eq!(o2, "", "nothing on stdout for a rejected flag");
    eprintln!("normalization-contract savefile: {save_s} (pair stored: (0, 0))");
}

/// The train usage string documents both SWA flag names (the same
/// `--help`/no-usage mechanism gen_cli.rs checks for the gen flags).
#[test]
fn swa_flags_documented_in_train_usage() {
    // (a) the no-args path prints the usage on stderr (exit 1)
    let (stdout, stderr, code) = run_cli(&[]);
    assert_eq!(code, 1);
    assert_eq!(stdout, "", "usage on the no-args path goes to stderr");
    assert!(stderr.contains("--swa-every"), "usage documents --swa-every");
    assert!(stderr.contains("--swa-window"), "usage documents --swa-window");
    // (b) the explicit help path prints on stdout (exit 0)
    for help in ["-h", "--help"] {
        let (stdout, _stderr, code) = run_cli(&[help]);
        assert_eq!(code, 0, "{help} must exit 0");
        assert!(stdout.contains("--swa-every"), "usage documents --swa-every");
        assert!(stdout.contains("--swa-window"), "usage documents --swa-window");
    }
    // (c) an unknown flag is refused with exit 1 NAMING the flag (the
    // one-line audit message, not the usage block)
    let (_stdout, stderr, code) = run_cli(&["train", "--totally-unknown"]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("--totally-unknown"),
        "the unknown-flag refusal names the flag, got: {stderr}"
    );
}

// CLI-SWA-END
