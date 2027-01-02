//! Binary black-box laws for gen's memo-item-5 flags (host-only, no GPU):
//! a tiny deep savefile is written through the public `savefile::save` API
//! (default `Exec`, so gen takes the cold path), then the built binary is
//! exercised over `std::process::Command` — hex output shape, usage text,
//! the full flag set at their memo-recommended values, and the exit-1
//! validation refusals (including a value glued onto the boolean
//! `--cold-start`).
use std::fs;
use std::process::Command;

use teen6::matter::Rung;
use teen6::model::{Exec, Params};
use teen6::savefile::{EvalMeta, save as save_savefile};
use teen6::u::SplitMix64;

fn temp_dir() -> std::path::PathBuf {
    let dir = std::env::current_dir()
        .expect("cwd")
        .join("target")
        .join("test_gen_cli");
    fs::create_dir_all(&dir).expect("create target/test_gen_cli");
    dir
}

fn write_savefile(path: &std::path::Path) {
    let params = Params::new_deep_ex(
        16,
        4,
        1,
        Rung::R0,
        false,
        false,
        &mut SplitMix64::new(0x57A7),
    );
    let exec = Exec::new(16, 1); // default/zero Exec: no warm states recorded
    let meta = EvalMeta {
        heldout_start: 0,
        eval_shift: 1,
        seed_chain: 0,
        gen_seed: 0,
        runlog_digest: 0,
    };
    fs::write(path, save_savefile(&params, &exec, &meta))
        .expect("write the crafted savefile");
}

fn run_gen(argv: &[&str]) -> (String, String, i32) {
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

fn is_hex16(s: &str) -> bool {
    s.len() == 16 && s.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

const BASE: [&str; 5] = ["gen", "--load", "SAVE", "--prompt-b", "61"];

// (a) plain gen: exit 0, exactly 16 lowercase hex chars on stdout, empty stderr.
#[test]
fn gen_hex_default_shape() {
    let dir = temp_dir();
    let save = dir.join("gen_a.bin");
    write_savefile(&save);
    let save = save.to_str().expect("utf8 path").to_string();
    let mut argv: Vec<String> = BASE.iter().map(|s| s.replace("SAVE", &save)).collect();
    argv.push("--len".into());
    argv.push("8".into());
    let refs: Vec<&str> = argv.iter().map(String::as_str).collect();
    let (stdout, stderr, code) = run_gen(&refs);
    assert_eq!(code, 0, "exit 0 expected, stderr: {stderr}");
    assert_eq!(stderr, "", "stderr must stay empty on success");
    assert!(
        is_hex16(stdout.trim_end_matches(['\r', '\n'])),
        "stdout must be 16 lowercase hex chars, got {stdout:?}"
    );
}

// (b) the full memo-recommended flag set parses and generates (exit 0, hex).
#[test]
fn gen_full_flag_combo_hex() {
    let dir = temp_dir();
    let save = dir.join("gen_b.bin");
    write_savefile(&save);
    let save = save.to_str().expect("utf8 path").to_string();
    let argv = vec![
        "gen",
        "--load",
        save.as_str(),
        "--prompt-b",
        "61",
        "--len",
        "8",
        "--cold-start",
        "--gen-temp",
        "1.0",
        "--repetition-penalty",
        "1.15",
        "--rep-window",
        "32",
        "--top-p",
        "0.9",
        "--min-p",
        "0.05",
    ];
    let (stdout, stderr, code) = run_gen(&argv);
    assert_eq!(code, 0, "exit 0 expected, stderr: {stderr}");
    assert_eq!(stderr, "", "stderr must stay empty on success");
    assert!(
        is_hex16(stdout.trim_end_matches(['\r', '\n'])),
        "stdout must be 16 lowercase hex chars, got {stdout:?}"
    );
}

#[test]
fn gen_refuses_out_of_range_values() {
    let dir = temp_dir();
    let save = dir.join("gen_c.bin");
    write_savefile(&save);
    let save = save.to_str().expect("utf8 path").to_string();
    // (flag, value) — each must exit 1 with the flag name in stderr
    for (flag, value) in [
        ("--top-p", "1.5"),
        ("--min-p", "1.0"),
        ("--repetition-penalty", "0.9"),
        ("--rep-window", "0"),
        ("--cold-start", "3"), // the boolean flag must not take a value
    ] {
        let argv = vec![
            "gen",
            "--load",
            save.as_str(),
            "--prompt-b",
            "61",
            "--len",
            "8",
            flag,
            value,
        ];
        let (stdout, stderr, code) = run_gen(&argv);
        assert_eq!(code, 1, "{flag} {value} must be a usage error (exit 1), stderr: {stderr}");
        assert!(
            stderr.contains(flag),
            "stderr must name the offending flag {flag}, got: {stderr}"
        );
        assert_eq!(
            stdout.trim_end_matches(['\r', '\n']),
            "",
            "nothing may be printed on stdout for a rejected flag"
        );
    }
}

// (c3) round-7 R7-4: the f32-narrowing post-cast check. --repetition-penalty
// 1e40 passes the f64 gate (finite, ≥ 1.0) but 1e40f64 as f32 is +inf —
// which would divide every positive logit to 0 (the logit-domain CTRL
// penalty). The post-cast finiteness check must refuse with exit 1, naming
// both the flag and the too-large-for-f32 condition. (--top-p / --min-p
// need no such row: their f64 range gates already reject 1e40 — that is
// the old gate, not the new check.)
#[test]
fn gen_refuses_f32_overflowing_repetition_penalty() {
    let dir = temp_dir();
    let save = dir.join("gen_e.bin");
    write_savefile(&save);
    let save = save.to_str().expect("utf8 path").to_string();
    let argv = vec![
        "gen",
        "--load",
        save.as_str(),
        "--prompt-b",
        "61",
        "--len",
        "8",
        "--repetition-penalty",
        "1e40",
    ];
    let (stdout, stderr, code) = run_gen(&argv);
    assert_eq!(
        code, 1,
        "--repetition-penalty 1e40 must be a usage error (exit 1), stderr: {stderr}"
    );
    assert!(
        stderr.contains("--repetition-penalty"),
        "stderr must name the offending flag, got: {stderr}"
    );
    assert!(
        stderr.contains("finite f32"),
        "stderr must name the too-large-for-f32 condition, got: {stderr}"
    );
    assert_eq!(
        stdout.trim_end_matches(['\r', '\n']),
        "",
        "nothing may be printed on stdout for a rejected flag"
    );
}

// (c2) end-to-end no-op identity: identity-valued controls through the CLI
// parse path must not perturb the output (the parsed values reach Sampling,
// 1.0/0.0 keep the same bytes, same RNG chain).
#[test]
fn gen_identity_flags_are_noops_end_to_end() {
    let dir = temp_dir();
    let save = dir.join("gen_d.bin");
    write_savefile(&save);
    let save = save.to_str().expect("utf8 path").to_string();
    let plain = vec![
        "gen", "--load", save.as_str(), "--prompt-b", "61", "--len", "16", "--gen-temp", "1.0",
    ];
    let with_identity = vec![
        "gen",
        "--load",
        save.as_str(),
        "--prompt-b",
        "61",
        "--len",
        "16",
        "--gen-temp",
        "1.0",
        "--repetition-penalty",
        "1.0",
        "--rep-window",
        "8",
        "--top-p",
        "1.0",
        "--min-p",
        "0.0",
    ];
    let (out_plain, err_plain, code_plain) = run_gen(&plain);
    let (out_id, err_id, code_id) = run_gen(&with_identity);
    assert_eq!(code_plain, 0, "plain run, stderr: {err_plain}");
    assert_eq!(code_id, 0, "identity-flag run, stderr: {err_id}");
    assert_eq!(
        out_plain, out_id,
        "identity-valued controls must reproduce the plain run byte-for-byte"
    );
}

// (d) --help still works for gen and now carries the two new flag names.
#[test]
fn gen_help_lists_memo_item_5_flags() {
    for help in ["-h", "--help"] {
        let (stdout, _stderr, code) = run_gen(&["gen", help]);
        assert_eq!(code, 0, "{help} must exit 0");
        assert!(stdout.contains("--cold-start"), "usage must document --cold-start");
        assert!(stdout.contains("--top-p"), "usage must document --top-p");
        assert!(stdout.contains("--min-p"), "usage must document --min-p");
        assert!(stdout.contains("--repetition-penalty"), "usage must document --repetition-penalty");
        assert!(stdout.contains("--rep-window"), "usage must document --rep-window");
    }
}
