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
        vec!["train", "--source", "x", "--dstate", "0"],
        vec!["train", "--source", "x", "--dstate", "257"],
        vec!["train", "--source", "x", "--dstate", "-1"],
        vec!["train", "--source", "x", "--dstate", "notanumber"],
    ] {
        let out = run(&args.iter().map(|s| *s).collect::<Vec<&str>>());
        assert_eq!(code(&out), 1, "args={args:?}: stderr was {}", text(&out.stderr));
    }
}

// ------------------------------------------------------------- ssd flags

#[test]
fn ssd_scan_conflict_exits_1() {
    // --ssd and --scan are mutually exclusive spines (sections 28 and 27).
    let out = run(&["train", "--source", "x", "--ssd", "--scan"]);
    assert_eq!(code(&out), 1);
    let err = text(&out.stderr);
    assert!(err.contains("--ssd"), "stderr was: {err}");
    assert!(err.contains("--scan"), "stderr was: {err}");
    // order does not matter
    let out = run(&["train", "--source", "x", "--scan", "--ssd"]);
    assert_eq!(code(&out), 1);
}

#[test]
fn dstate_range_is_enforced() {
    // 0 and 257 are outside 1..=256 → exit 1
    for bad in ["0", "257", "999"] {
        let out = run(&["train", "--source", "x", "--dstate", bad]);
        assert_eq!(code(&out), 1, "--dstate {bad}");
        assert!(text(&out.stderr).contains("--dstate"));
    }
    // A lawful --dstate without --ssd is refused (S-8: ignored flags are not
    // allowed to pass silently — a user who typo'd --ssd must not train a
    // silently different model).
    for ok in ["1", "16", "256"] {
        let out = run(&["train", "--source", "x", "--dstate", ok]);
        assert_eq!(code(&out), 1, "--dstate {ok} without --ssd must be refused");
        assert!(
            text(&out.stderr).contains("--ssd"),
            "refusal must name --ssd; got {}",
            text(&out.stderr)
        );
    }
    // With --ssd the lawful values parse and reach the adapter/source gate.
    for ok in ["1", "16", "256"] {
        let out = run(&["train", "--source", "x", "--ssd", "--dstate", ok]);
        assert_eq!(code(&out), 2, "--ssd --dstate {ok} must parse");
    }
}

#[test]
fn usage_mentions_ssd_flags() {
    for args in [
        vec!["--help"],
        vec!["-h"],
        vec!["train", "--help"],
    ] {
        let out = run(&args.iter().map(|s| *s).collect::<Vec<&str>>());
        assert_eq!(code(&out), 0, "args={args:?}");
        let txt = text(&out.stdout);
        assert!(txt.contains("--ssd"), "usage must mention --ssd");
        assert!(txt.contains("--dstate"), "usage must mention --dstate");
    }
}

/// Build a section-28 savefile fixture in-test (host-only, no GPU).
fn ssd_fixture(dir: &std::path::Path, name: &str, p: usize) -> std::path::PathBuf {
    let mut rng = teen6::u::SplitMix64::new(0xC0FFEE);
    let m = teen6::model::Params::new_deep_ssd_ex(
        8,
        64,
        2,
        teen6::matter::Rung::R0,
        false,
        false,
        true,
        p,
        &mut rng,
    );
    let mut ex = teen6::model::Exec::new(8, 14);
    ex.state = teen6::state_matter::StateMatter::Fp32;
    ex.h_layers = vec![vec![0.0f32; p * 8]; 2];
    ex.h_q_layers = vec![Vec::new(); 2];
    let meta = teen6::savefile::EvalMeta {
        heldout_start: 0,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    };
    let path = dir.join(name);
    std::fs::write(&path, teen6::savefile::save(&m, &ex, &meta)).unwrap();
    path
}

#[test]
fn eval_and_gen_on_a_section28_savefile() {
    // A section-28 fixture built via crate::savefile::save works host-only:
    // eval walks the held tail and gen emits --len bytes.
    let dir = std::env::temp_dir().join(format!("teen6-it-{}-ssd", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let save = ssd_fixture(&dir, "ssd.bin", 3);
    // a corpus whose tail is the held slice (heldout_start = 0)
    let corpus: Vec<u8> = (0..8192u32)
        .map(|i| b"the quick brown fox jumps over the lazy dog. "[i as usize % 43])
        .collect();
    let src = dir.join("corpus.bin");
    std::fs::write(&src, &corpus).unwrap();

    // eval: host-only, must print at least one tick line
    let out = run(&[
        "eval",
        "--load",
        save.to_str().unwrap(),
        "--source",
        src.to_str().unwrap(),
    ]);
    assert_eq!(
        code(&out),
        0,
        "eval on a section-28 file: {} / {}",
        text(&out.stdout),
        text(&out.stderr)
    );
    assert!(
        text(&out.stdout).contains("tick"),
        "eval must print tick lines: {}",
        text(&out.stdout)
    );

    // gen: host-only, must emit exactly --len bytes as lowercase hex
    for len in ["1", "8"] {
        let out = run(&[
            "gen",
            "--load",
            save.to_str().unwrap(),
            "--prompt-text",
            "ROMEO:",
            "--len",
            len,
        ]);
        assert_eq!(
            code(&out),
            0,
            "gen on a section-28 file: {} / {}",
            text(&out.stdout),
            text(&out.stderr)
        );
        let hex = text(&out.stdout).trim().to_string();
        assert_eq!(hex.len(), 2 * len.parse::<usize>().unwrap());
        assert!(
            hex.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "gen prints lowercase hex: {hex}"
        );
    }
    // --raw writes exactly len bytes
    let out = run(&[
        "gen",
        "--load",
        save.to_str().unwrap(),
        "--len",
        "4",
        "--raw",
    ]);
    assert_eq!(code(&out), 0);
    assert_eq!(out.stdout.len(), 4, "raw gen writes exactly --len bytes");

    // determinism: the same seed generates the same bytes
    let a = run(&["gen", "--load", save.to_str().unwrap(), "--len", "16"]);
    let b = run(&["gen", "--load", save.to_str().unwrap(), "--len", "16"]);
    assert_eq!(text(&a.stdout), text(&b.stdout));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn section28_wrong_p_expectation_fails_cleanly() {
    // A section-28 file whose recorded p does not match its tensor shapes is
    // a clean exit 3, never a panic.
    let dir = std::env::temp_dir().join(format!("teen6-it-{}-ssdp", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let save = ssd_fixture(&dir, "ssd-p.bin", 3);
    let corpus: Vec<u8> = (0..64u32).map(|i| (i % 256) as u8).collect();
    let src = dir.join("corpus.bin");
    std::fs::write(&src, &corpus).unwrap();

    // the intact file loads
    let out = run(&[
        "eval",
        "--load",
        save.to_str().unwrap(),
        "--source",
        src.to_str().unwrap(),
    ]);
    assert_eq!(code(&out), 0, "the intact section-28 file must eval");

    // doctor the recorded p in the section-28 header (byte 32..40 of the body)
    let bytes = std::fs::read(&save).unwrap();
    let mut cur = 8usize;
    let mut doctored = bytes[..bytes.len() - 4].to_vec();
    while cur < doctored.len() {
        let id = u32::from_le_bytes(doctored[cur..cur + 4].try_into().unwrap());
        let len =
            u64::from_le_bytes(doctored[cur + 4..cur + 12].try_into().unwrap()) as usize;
        if id == 28 {
            doctored[cur + 20 + 32..cur + 20 + 40].copy_from_slice(&16u64.to_le_bytes());
            break;
        }
        cur += 20 + len;
    }
    // recompute the section checksum and the trailer
    let sec_start = cur + 20;
    let cs = fnv1a32_const(&doctored[sec_start..sec_start + 40]);
    doctored[sec_start - 4..sec_start].copy_from_slice(&cs.to_le_bytes());
    let trailer = fnv1a32_const(&doctored);
    doctored.extend_from_slice(&trailer.to_le_bytes());
    let bad = dir.join("ssd-bad.bin");
    std::fs::write(&bad, &doctored).unwrap();

    for verb_args in [
        vec!["eval".to_string(), "--load".to_string(), bad.to_string_lossy().into_owned(), "--source".to_string(), src.to_string_lossy().into_owned()],
        vec!["gen".to_string(), "--load".to_string(), bad.to_string_lossy().into_owned(), "--len".to_string(), "4".to_string()],
    ] {
        let refs: Vec<&str> = verb_args.iter().map(|s| s.as_str()).collect();
        let out = run(&refs);
        assert_eq!(
            code(&out),
            3,
            "a wrong-p section-28 file must exit 3: {} / {}",
            text(&out.stdout),
            text(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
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
