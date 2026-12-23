//! Wave-C CLI end-to-end (task.md "C. Damage/replay wiring"): the `damage` verb now runs
//! the TRAINED bench + the wired §6.3 replay F(d) protocol (the ReplayStore/forgetting_curve
//! driver), and `gates --gate p4` emits the §6.4 rows (i)/(ii) next to (iii) P4-H — all on
//! tiny deterministic CLI fixtures (exit-code law §A.1: a tripping gate is a report → exit 0).
//!
//! BUDGET note (bench honesty): the CLI e2e fixtures are deliberately small (n_h = 8,
//! --eval-every 2 ⇒ W_eval = 4 B ⇒ cadence 64 tokens / 32 scheduled ticks) so each protocol
//! (a train pass + 32 events + the replay walks) stays inside the suite's per-test budget;
//! the protocol paths exercised are the FULL-law ones (max_segs/d_depth ride their §6.3
//! defaults). At the §7 config #1 geometry the same CLI calls are the production §6.3 runs.

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The smoke fixture's exact 32-byte cycle construction (the G-T9 law).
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

#[test]
fn cli_damage_trained_bench_and_replay_fd_rows() {
    let dir = std::env::temp_dir().join("teen6_damage_wave_c");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus8k.bin");
    make_fixture(&corpus, 2 * 1024 + 4);
    let out = bin()
        .args([
            "damage",
            "--source",
            corpus.to_str().expect("p"),
            "--hidden",
            "8",
            "--slab",
            "2",
            "--eval-every",
            "4", // W_eval = 16 B ⇒ cadence = 256 tokens ⇒ 4 warehouse marks (1,024 ≤ m ≤ T)
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}\nstderr: {m}");
    // the trained-bench rows (32 events = 4 classes × 4 p × 2 arms):
    assert!(s.contains("damage benchmark"), "bench header: {s}");
    let ev_rows = s.lines().filter(|l| l.contains("spike=")).count();
    assert_eq!(ev_rows, 32, "32 event rows (4 classes × 4 p × 2 arms): {s}");
    // the wired replay protocol (§6.3): the store + the F(d) table with the d=0 law.
    assert!(s.contains("replay: segs="), "replay header row: {s}");
    assert!(s.contains("F(d=0  ) = +0.000000 (learn-on)"), "F(0) == +0.0 bit law (the d=0 row): {s}");
    assert!(s.contains("segs measured"), "the population disclosure row: {s}");
    // the store's orig CE is MEASURED now (the pre-wave-C skeleton carried 0.0): the header
    // prints the finite trained-point means (never "NaN" on this fixture).
    let head = s.lines().find(|l| l.starts_with("replay:")).expect("replay header");
    assert!(!head.contains("NaN"), "orig means finite at the trained point: {head}");
}

#[test]
fn cli_gates_p4_emits_rows_i_ii_and_h() {
    let dir = std::env::temp_dir().join("teen6_gate_p4_wave_c");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus6k.bin");
    make_fixture(&corpus, 1 * 1024 + 64);
    let out = bin()
        .args([
            "gates",
            "--source",
            corpus.to_str().expect("p"),
            "--gate",
            "p4",
            "--hidden",
            "8",
            "--slab",
            "2",
            "--eval-every",
            "5",
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stdout: {s}\nstderr: {m}");
    // §6.4 gate discipline: rows are reports (PASS/FAIL decided by the fixture; the row SHAPE
    // is the law) — (i) and (ii) now exist next to (iii) P4-H:
    assert!(s.contains("P4 (i): all 4 classes recover within 2^17 tokens"), "(i) row: {s}");
    assert!(s.contains("P4 (ii): quantized-matter+SR"), "(ii) row: {s}");
    assert!(s.contains("P4-H: mean tau_rec SR="), "P4-H row: {s}");
    let p4_rows = s.lines().filter(|l| l.starts_with("P4")).count();
    assert_eq!(p4_rows, 4, "the P4 (i), (ii), (iii)-P4-H reports + the P4-H comparator row: {s}");
    // each row carries its explicit verdict (the report law):
    for l in s.lines().filter(|l| l.starts_with("P4") && l.contains('|')) {
        assert!(l.contains("PASS") || l.contains("FAIL"), "verdict per row: {l}");
    }
}
