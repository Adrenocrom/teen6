//! The patch CLI flag contract (memo item 4, the L9 refusal table (a)–(f)),
//! black-box via CARGO_BIN_EXE_teen6 (the same harness tests/cli_swa.rs uses).
//! The parser's exit-1 path is reached BEFORE any file I/O, so argv-only runs
//! test the parse arms. Wave-1 staging: a lawful patch argv reaches the GPU
//! adapter and must refuse with the STAGING usage (exit 1, the wave-4
//! contract substring), NOT a chunk/shape refusal.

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

const STAGING: &str = "patch: GPU engine pending wave 4";

/// The L9 refusal table (a)–(f) + the value-form arms. Each illegal
/// combination exits 1 and stderr names --patch-every (or the exact message
/// the law pins); nothing prints on stdout for a rejected flag.
#[test]
fn patch_flags_refusal_table() {
    let cases: Vec<(Vec<&str>, &str)> = vec![
        // (a) not ssd — mirrors the --swa-every off-spine wording
        (
            vec!["train", "--source", "x.bin", "--patch-every", "2"],
            "--patch-every: ignored off the ssd spine",
        ),
        // (b) with --scan (with --ssd, so the spine arm passes)
        (
            vec![
                "train",
                "--source",
                "x.bin",
                "--ssd",
                "--patch-every",
                "2",
                "--scan",
            ],
            "--patch-every: refused with --scan",
        ),
        // (c) with --swa-every (the at-most-one-rate-modifier law)
        (
            vec![
                "train",
                "--source",
                "x.bin",
                "--ssd",
                "--patch-every",
                "2",
                "--swa-every",
                "4",
            ],
            "--patch-every: refused with --swa-every",
        ),
        // (d) --layers 2 < 3 (byte stem + ≥1 patched + byte decoder)
        (
            vec![
                "train",
                "--source",
                "x.bin",
                "--ssd",
                "--patch-every",
                "2",
                "--layers",
                "2",
            ],
            "--patch-every: needs --layers ≥ 3",
        ),
        // (e) odd --hidden 17 (patch q = n/4 has no lawful odd n)
        (
            vec![
                "train",
                "--source",
                "x.bin",
                "--ssd",
                "--patch-every",
                "2",
                "--hidden",
                "17",
                "--layers",
                "3",
            ],
            "--patch-every with --hidden 17",
        ),
        // (f) --chunk 1 < P (a chunk shorter than the patch length has no
        //     patch tokens). P ∤ chunk (chunk 3 vs P 2) is never itself a
        //     refusal — pin the LAWFUL shape in the staging test below.
        (
            vec![
                "train",
                "--source",
                "x.bin",
                "--ssd",
                "--patch-every",
                "2",
                "--layers",
                "4",
                "--chunk",
                "1",
            ],
            "--patch-every: --chunk must be ≥ P",
        ),
        // value 0 refused (omit the flag for a patch-off stack)
        (
            vec!["train", "--source", "x.bin", "--ssd", "--patch-every", "0"],
            "--patch-every: must be in 1..=64",
        ),
        // value 65 refused
        (
            vec!["train", "--source", "x.bin", "--ssd", "--patch-every", "65"],
            "--patch-every: must be in 1..=64",
        ),
        // the -d mapping: --hidden maps -d, so -d 17 refuses identically
        (
            vec![
                "train",
                "--source",
                "x.bin",
                "--ssd",
                "--patch-every",
                "2",
                "-d",
                "17",
                "--layers",
                "3",
            ],
            "--patch-every with --hidden 17",
        ),
    ];
    for (args, must_name) in cases {
        let (stdout, stderr, code) = run_cli(&args);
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

/// Both ORDERS of the pair flags must refuse identically (the law's
/// "final consistency check" requirement: the layer/width/chunk/exclusion
/// arms live after all parses, so flag order never changes the verdict).
#[test]
fn patch_refusals_are_order_insensitive() {
    for args in [
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--chunk",
            "1",
            "--patch-every",
            "2",
        ],
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--patch-every",
            "2",
            "--chunk",
            "1",
        ],
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--layers",
            "2",
            "--patch-every",
            "2",
        ],
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--patch-every",
            "2",
            "--layers",
            "2",
        ],
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--swa-every",
            "4",
            "--patch-every",
            "2",
        ],
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--patch-every",
            "2",
            "--swa-every",
            "4",
        ],
        // the scan arm in both orders, too
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--scan",
            "--patch-every",
            "2",
        ],
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--patch-every",
            "2",
            "--scan",
        ],
    ] {
        let (stdout, stderr, code) = run_cli(&args);
        assert_eq!(code, 1, "{args:?} must refuse, stderr: {stderr}");
        assert!(
            stderr.contains("--patch-every"),
            "the refusal must name --patch-every, got: {stderr}"
        );
        assert_eq!(
            stdout.trim_end_matches(['\r', '\n']),
            "",
            "nothing on stdout for a rejected flag"
        );
    }
}

/// The value-form arms: --patch-every is value-required (a bare flag or a
/// flag-next-slot is "missing value"), a non-numeric value is the malformed
/// arm — all exit 1 naming the flag.
#[test]
fn patch_flag_value_form_arms() {
    for args in [
        vec!["train", "--source", "x.bin", "--ssd", "--patch-every"],
        vec![
            "train",
            "--source",
            "x.bin",
            "--ssd",
            "--patch-every",
            "--layers",
            "3",
        ],
        vec!["train", "--source", "x.bin", "--ssd", "--patch-every", "two"],
    ] {
        let (stdout, stderr, code) = run_cli(&args);
        assert_eq!(code, 1, "{args:?} must refuse (exit 1)");
        assert!(
            stderr.contains("--patch-every"),
            "the malformed-value refusal names the flag, got: {stderr}"
        );
        assert_eq!(
            stdout.trim_end_matches(['\r', '\n']),
            "",
            "nothing on stdout for a rejected flag"
        );
    }
}

/// The USAGE line documents the flag (both the no-args stderr path and the
/// explicit --help stdout path), inserted after --swa-window: the literal
/// `[--patch-every N]` token, sitting between --swa-window and --adam-state.
#[test]
fn patch_documents_in_usage() {
    let (stdout, stderr, code) = run_cli(&[]);
    assert_eq!(code, 1);
    assert_eq!(stdout, "");
    assert!(
        stderr.contains("[--patch-every N]"),
        "the usage documents [--patch-every N]: {stderr}"
    );
    let w = stderr
        .find("[--swa-window N]")
        .expect("the usage carries the swa window");
    let p = stderr
        .find("[--patch-every N]")
        .expect("the usage carries the patch flag");
    let a = stderr
        .find("[--adam-state fp32|int8]")
        .expect("the adam-state flag");
    assert!(
        w < p && p < a,
        "--patch-every sits between --swa-window and --adam-state"
    );
    for help in ["-h", "--help"] {
        let (stdout_h, _stderr, code_h) = run_cli(&[help]);
        assert_eq!(code_h, 0, "{help} exits 0");
        assert!(
            stdout_h.contains("[--patch-every N]"),
            "{help} documents the patch flag on stdout"
        );
    }
    // eval/gen carry NO patch flag (the L9 law: the savefile drives the
    // host mirror; no runtime override — the SWA law).
    for verb in ["eval", "gen"] {
        let (o, e, c) = run_cli(&[verb, "--patch-every", "2"]);
        assert_eq!(c, 1, "{verb} --patch-every must be refused");
        assert!(
            e.contains("unknown flag: --patch-every"),
            "{verb} must reject the patch flag as unknown, got: {e}"
        );
        let _ = o;
    }
}

/// THE STAGING CONTRACT (evolved; the wave-4 engine landed): a fully LAWFUL
/// patch argv — the even-hidden ssd stack, layers 3, chunk ≥ P and NOT a
/// multiple of P (the P ∤ chunk shape is ALWAYS lawful) — must RUN on the
/// GPU (exit 0; the L9 law: P ∤ T is never a refusal). The old staging
/// refusal (wave 1 → wave 4 contract) was REMOVED by wave 4 (the law file's
/// staging note); this pin is now the P ∤ chunk lawful-train smoke over a
/// REAL corpus byte stream. A no-adapter box degrades to exit 2 (also past
/// the gate — recorded lawfully).
#[test]
fn patch_lawful_argv_hits_staging_refusal() {
    // a real corpus (pid-tagged tmpdir; the same pattern cli_swa.rs uses):
    // the run must get PAST the source read into the pregate.
    let tag = std::process::id() as u64 ^ 0x7A7A;
    let dir = std::env::current_dir()
        .expect("cwd")
        .join("target")
        .join(format!("cli_patch_stage_{tag}"));
    std::fs::create_dir_all(&dir).expect("mkdir tmpdir");
    let corpus = dir.join("corpus.bin");
    std::fs::write(&corpus, [0x61u8; 512]).expect("write a tiny corpus");
    let corpus_s = corpus.to_str().expect("utf8 path").to_string();
    let (_stdout, stderr, code) = run_cli(&[
        "train",
        "--source",
        &corpus_s,
        "--ssd",
        "--patch-every",
        "2",
        "--hidden",
        "16",
        "--layers",
        "3",
        "--chunk",
        "3", // chunk ≥ P and NOT a multiple (P ∤ T is always lawful)
    ]);
    assert_eq!(
        code, 0,
        "the lawful patch argv must RUN (the L9 law: P ∤ T is never a \
         refusal; the staging refusal was wave-4-removed); stderr: {stderr}"
    );
    assert!(
        !stderr.contains(STAGING),
        "the staging refusal must NOT appear (wave 4 removed the line)"
    );
    // the SAME argv but chunk < P refuses EARLIER (geometry ≠ staging) —
    // this arm DOES hit I/O territory only after the chunk arm fires, so a
    // nonexistent source is safe here (the refusal precedes the read).
    let (_o2, e2, c2) = run_cli(&[
        "train",
        "--source",
        "x.bin",
        "--ssd",
        "--patch-every",
        "2",
        "--chunk",
        "1",
    ]);
    assert_eq!(c2, 1);
    assert!(
        !e2.contains(STAGING),
        "chunk < P must refuse BEFORE the staging gate (a geometry refusal)"
    );
    // the control: the SAME lawful argv MINUS --patch-every must get PAST
    // the staging gate's message (it runs the real train on the corpus —
    // tokens=3 on the report line; if the box lacks an adapter this arm
    // degrades to exit 2 which is equally past the gate).
    let (o3, _e3, c3) = run_cli(&[
        "train",
        "--source",
        &corpus_s,
        "--ssd",
        "--hidden",
        "16",
        "--layers",
        "3",
        "--chunk",
        "3",
        "--max-tokens",
        "3",
    ]);
    assert!(
        c3 == 0 || c3 == 2,
        "the patch-off control must get past the staging gate (exit {c3}): {o3}"
    );
}

// CLI-PATCH-END
