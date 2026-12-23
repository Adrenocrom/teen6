//! CLI exit-code discipline (§A.1 + teen5 conventions):
//! 0 success; 1 usage/config; 2 runtime I/O; 3 savefile integrity; 5 assertion-class only.

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

#[test]
fn exit_unknown_verb_is_1() {
    let out = bin().args(["nope"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn exit_no_args_is_1() {
    let out = bin().output().expect("spawn");
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn exit_train_missing_source_is_1() {
    let out = bin().args(["train"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn exit_train_bad_eta_is_1() {
    // source exists (BUILD_NOTES.md is present and long enough); η must be finite > 0
    // Wave-F path strengthening (the pin was passing VACUOUSLY while BUILD_NOTES.md
    // was absent — a missing --source also exits 1, so the eta path was unexercised;
    // the file's restoration makes the η-validation path the reachable exit here):
    // the code is still 1, and stderr must now name the config class. The eta-validation
    // path lives in build_cfg (`--eta-core x` fails the finite->0 law → Err(1) →
    // cmd_train's `config error (1)` line) — asserted below; §A.1: usage/config class.
    let out = bin().args(["train", "--source", "BUILD_NOTES.md", "--eta-core", "x"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(
        m.contains("config error"),
        "the exit-1 must come from build_cfg's η-validation path (the config-class message); stderr: {m}"
    );
}

#[test]
fn exit_train_empty_source_is_2() {
    // runtime I/O class: nonexistent file
    let out = bin().args(["train", "--source", "no/such/file.bin", "--max-tokens", "16"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(2));
}

#[test]
fn exit_eta_out_factor_over_100_is_1() {
    // §7: η_out = factor × η_core; ≤ 100×
    let mut corpus_path = std::env::temp_dir();
    corpus_path.push("teen6_etabig.bin");
    std::fs::write(&corpus_path, vec![b'a'; 8192]).expect("write fixture");
    let out = bin()
        .args(["train", "--source", corpus_path.to_str().expect("path"), "--eta-out-factor", "200", "--max-tokens", "16"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1));
}

// D2 pins (acceptance round): the CLI `gates --gate p0` fixture must reach past the
// §6.2 global 2^12 burn-in (≥ 1 non-NaN tick pair compared), and a fixture that cannot
// must EXIT 3 with an explicit "vacuous P0" message — never a silent vacuous PASS.

fn write_cycle_fixture(path: &std::path::Path, len: usize) {
    // deterministic 32-byte cycle (same law as the smoke fixture), repeated to length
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

#[test]
fn gates_p0_compares_at_least_one_non_nan_tick_pair() {
    let dir = std::env::temp_dir().join("teen6_p0");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus16k.bin");
    write_cycle_fixture(&corpus, 16 * 1024); // fixture slice = 8 KiB ≫ burn-in 2^12
    let out = bin()
        .args(["gates", "--source", corpus.to_str().expect("path"), "--gate", "p0", "--seed", "42"])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}\nstderr: {m}");
    // D2 guard row: at least one compared tick is non-NaN in BOTH arms
    let line = s.lines().find(|l| l.starts_with("P0 non-NaN tick pairs compared:")).expect("guard row");
    let n: usize = line.split(':').nth(1).expect("counts").trim().split('/').next().expect("n").trim().parse().expect("usize");
    assert!(n >= 1, "P0 must compare ≥ 1 non-NaN tick pair (row: {line})");
    assert!(s.contains("P0: PASS"), "p0 row: {s}");
}

#[test]
fn gates_p0_vacuous_fixture_exits_3_with_message() {
    let dir = std::env::temp_dir().join("teen6_p0");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus4k.bin");
    write_cycle_fixture(&corpus, 4096); // fixture slice = 0.9·4096 − 1 < 2^12 burn-in ⇒ all ticks NaN
    let out = bin()
        .args(["gates", "--source", corpus.to_str().expect("path"), "--gate", "p0", "--seed", "42"])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(3), "stderr: {m}");
    assert!(m.contains("vacuous P0"), "explicit vacuous message required; stderr: {m}");
}

#[test]
fn exit_gen_load_missing_is_3() {
    // savefile integrity class: unreadable/nonexistent checkpoint
    let out = bin().args(["gen", "--load", "no/such/repo.teen6"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(3));
}

#[test]
fn vram_row_matches_audited_total() {
    let out = bin().args(["vram"]).output().expect("spawn");
    assert_eq!(out.status.code(), Some(0));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("918272"), "param count line: {s}");
    assert!(s.contains("9286676"), "strict total line: {s}");
}

#[test]
fn variant_vb_trains_cpu_exit_0() {
    // §3.4 V-B is implemented on the CPU path: `--variant vb` trains the RWKV-7
    // delta-rule stream and exits 0 with the same report row shape as V-A.
    let mut corpus_path = std::env::temp_dir();
    corpus_path.push("teen6_vb_cpu.bin");
    std::fs::write(&corpus_path, vec![b'a'; 8192]).expect("write fixture");
    let out = bin()
        .args([
            "train",
            "--source",
            corpus_path.to_str().expect("path"),
            "--variant",
            "vb",
            "--hidden",
            "16",
            "--slab",
            "4",
            "--max-tokens",
            "256",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}\nstderr: {}", String::from_utf8_lossy(&out.stderr));
    assert!(s.contains("online CE"), "VB train must print the online CE row: {s}");
}

#[test]
fn variant_vb_gpu_backend_is_refused_exit_1() {
    // §3.4 V-B scope law: train/gen/eval on the CPU backend only — a GPU request is
    // refused with exit 1 and a greppable "--variant vb" line (the old stub's reason
    // string was superseded by the implementation; the refusal REPLACES it as the
    // documented exit-1 example).
    let mut corpus_path = std::env::temp_dir();
    corpus_path.push("teen6_vb_gpu.bin");
    std::fs::write(&corpus_path, vec![b'a'; 8192]).expect("write fixture");
    let out = bin()
        .args([
            "train",
            "--source",
            corpus_path.to_str().expect("path"),
            "--variant",
            "vb",
            "--hidden",
            "16",
            "--slab",
            "4",
            "--max-tokens",
            "256",
            "--backend",
            "gpu",
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("--variant vb"), "refusal must log its reason: {err}");
    assert!(err.contains("CPU-path only"), "refusal must name the CPU-path-only scope: {err}");
}

#[test]
fn variant_vb_gates_and_damage_refused_exit_1() {
    // §3.4 V-B scope law: gates/damage refuse the variant with exit 1 (train/gen/eval only).
    let mut corpus_path = std::env::temp_dir();
    corpus_path.push("teen6_vb_gates.bin");
    std::fs::write(&corpus_path, vec![b'a'; 8192]).expect("write fixture");
    for verb in ["gates", "damage"] {
        let out = bin()
            .args([verb, "--source", corpus_path.to_str().expect("path"), "--variant", "vb"])
            .output()
            .expect("spawn");
        assert_eq!(out.status.code(), Some(1), "verb {verb}");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.contains("--variant vb: not supported by gates/damage"),
            "verb {verb} refusal line: {err}"
        );
    }
}
