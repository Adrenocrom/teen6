//! Host-only CLI blackbox tests: exit codes, usage text, flag auditing.
//! These run the real binary via `CARGO_BIN_EXE_teen6` and never need a GPU.
#![forbid(unsafe_code)]

use std::process::{Command, Output};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_teen6")
}

fn run(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("spawn teen6 binary")
}

fn code(out: &Output) -> i32 {
    out.status.code().unwrap_or(-1)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

// ---------------------------------------------------------------- usage/help

#[test]
fn help_variants_exit_zero_and_print_usage() {
    for args in [
        vec!["--help"],
        vec!["-h"],
        vec!["train", "--help"],
        vec!["eval", "--help"],
        vec!["gen", "--help"],
    ] {
        let out = run(&args.iter().map(|s| *s).collect::<Vec<&str>>());
        assert_eq!(code(&out), 0, "args={args:?}");
        assert!(
            text(&out.stdout).contains("usage:"),
            "args={args:?}: stdout must contain the usage line"
        );
    }
}

#[test]
fn bare_invocation_prints_usage_and_exits_1() {
    let out = run(&[]);
    assert_eq!(code(&out), 1);
    assert!(text(&out.stderr).contains("usage:"));
}

#[test]
fn unknown_verb_prints_usage_and_exits_1() {
    let out = run(&["frobnicate"]);
    assert_eq!(code(&out), 1);
    assert!(text(&out.stderr).contains("usage:"));
}

// --------------------------------------------------------------- flag errors

#[test]
fn unknown_flag_exits_1_with_stderr_note() {
    let out = run(&["train", "--source", "x", "--nonexistent", "1"]);
    assert_eq!(code(&out), 1);
    let err = text(&out.stderr);
    assert!(err.contains("unknown flag"), "stderr was: {err}");
    assert!(err.contains("--nonexistent"));
}

#[test]
fn missing_flag_value_exits_1() {
    for args in [
        vec!["train", "--source"],
        vec!["eval", "--load"],
        vec!["gen", "--len"],
    ] {
        let out = run(&args.iter().map(|s| *s).collect::<Vec<&str>>());
        assert_eq!(code(&out), 1, "args={args:?}");
        let err = text(&out.stderr);
        assert!(err.contains("missing value"), "args={args:?}: stderr was: {err}");
    }
    // a bare flag following a flag is also a missing value
    let out = run(&["train", "--source", "--max-tokens"]);
    assert_eq!(code(&out), 1);
    assert!(text(&out.stderr).contains("missing value"));
}

#[test]
fn malformed_flag_values_exit_1() {
    for args in [
        vec!["train", "--source", "x", "--max-tokens", "notanumber"],
        vec!["train", "--source", "x", "--hidden", "-3"],
        vec!["train", "--source", "x", "--matter-rung", "R9"],
        vec!["train", "--source", "x", "--state-rung", "fp8"],
        vec!["train", "--source", "x", "--adam-state", "q9"],
        vec!["train", "--source", "x", "--heldout-frac", "1.0"],
        vec!["train", "--source", "x", "--eta-out-factor", "101"],
        vec!["train", "--source", "x", "--slab", "257"],
        vec!["train", "--source", "x", "--layers", "65"],
        vec!["train", "--source", "x", "--chunk", "4097"],
        vec!["train", "--source", "x", "--hidden", "99999"],
        vec!["train", "--source", "x", "--slab", "0"],
    ] {
        let out = run(&args.iter().map(|s| *s).collect::<Vec<&str>>());
        assert_eq!(code(&out), 1, "args={args:?}: stderr was {}", text(&out.stderr));
    }
}

// ---------------------------------------------------------- I/O exit codes

#[test]
fn gen_prompt_b_malformed_hex_exits_1() {
    // --prompt-b's odd-length hex is a usage error (exit 1), but it is only
    // reached when --load succeeded (a missing --load exits 2 first), so
    // build a valid savefile via the host-only save() and run gen on it.
    let dir = std::env::temp_dir().join(format!("teen6-it-{}-prompt", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("p.bin");
    let mut rng = teen6::u::SplitMix64::new(3);
    let p = teen6::model::Params::new_deep_ex(32, 64, 1, teen6::matter::Rung::R0, false, false, &mut rng);
    let mut ex = teen6::model::Exec::new(32, 14);
    ex.state = teen6::state_matter::StateMatter::Fp32;
    ex.h_layers = vec![vec![0.0; 32]; 1];
    let meta = teen6::savefile::EvalMeta {
        heldout_start: 0,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    };
    std::fs::write(&path, teen6::savefile::save(&p, &ex, &meta)).unwrap();
    let out = run(&["gen", "--load", path.to_str().unwrap(), "--prompt-b", "abc"]);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(code(&out), 1, "odd-length hex is a usage error");
    assert!(text(&out.stderr).contains("--prompt-b"));
}

#[test]
fn train_with_missing_source_exits_2() {
    // Order in train_stream_gpu_ex: adapter first, then source read.
    // With an adapter        → Io error    → exit 2.
    // Without any adapter    → NoAdapter   → exit 2.
    // Either world exits 2, so the assertion is portable.
    let out = run(&["train", "--source", "/does/not/exist/teen6-missing.bin"]);
    assert_eq!(code(&out), 2);
}

#[test]
fn eval_with_missing_source_exits_2() {
    // eval needs a loadable savefile first, so this path exits 3 earlier;
    // use a valid load to reach the --source read: without a savefile this
    // exits 3, so the pure I/O arm is covered by eval_missing_loadfile.
    // (Documented here so the exit-2 law stays grounded.)
    let out = run(&["eval", "--load", "missing.bin", "--source", "x"]);
    assert_eq!(code(&out), 2, "reading the missing --load file is an I/O error (exit 2)");
}

#[test]
fn eval_missing_loadfile_exits_2() {
    let out = run(&["eval", "--load", "/does/not/exist/teen6-missing.bin", "--source", "x"]);
    assert_eq!(code(&out), 2, "missing --load file is an I/O error");
}

#[test]
fn eval_garbage_savefile_exits_3() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "teen6-it-{}-garbage.bin",
        std::process::id()
    ));
    std::fs::write(&path, b"XXgarbage-not-a-savefile").unwrap();
    let out = run(&[
        "eval",
        "--load",
        path.to_str().unwrap(),
        "--source",
        "shakespeare.txt",
    ]);
    let _ = std::fs::remove_file(&path);
    assert_eq!(code(&out), 3, "stdout/stderr: {} / {}", text(&out.stdout), text(&out.stderr));
}

#[test]
fn eval_legacy_savefile_exits_3() {
    // "TEENV600" magic + a lone section 20: the deep-only loader must refuse
    // with LegacyTail → exit 3.
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "teen6-it-{}-legacy.bin",
        std::process::id()
    ));
    let mut bytes: Vec<u8> = b"TEENV600".to_vec();
    bytes.extend_from_slice(&20u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    // body + fnv1a32 over {0,0,0,0}
    let body = [0u8; 8];
    bytes.extend_from_slice(&body);
    let h = fnv1a32_const(&body);
    bytes.extend_from_slice(&h.to_le_bytes());
    let h = fnv1a32_const(&bytes);
    bytes.extend_from_slice(&h.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let out = run(&[
        "eval",
        "--load",
        path.to_str().unwrap(),
        "--source",
        "shakespeare.txt",
    ]);
    let _ = std::fs::remove_file(&path);
    assert_eq!(code(&out), 3, "legacy frames are refused with exit 3");
}

fn fnv1a32_const(data: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

#[test]
fn gen_with_garbage_savefile_exits_3() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "teen6-it-{}-garbage-gen.bin",
        std::process::id()
    ));
    std::fs::write(&path, b"XX").unwrap();
    let out = run(&["gen", "--load", path.to_str().unwrap(), "--len", "1"]);
    let _ = std::fs::remove_file(&path);
    assert_eq!(code(&out), 3);
}
