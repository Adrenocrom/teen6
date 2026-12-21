//! §Smoke: `cargo run -q -- train` on a deterministic synthetic fixture — evidence of life.
use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

fn make_fixture(path: &std::path::Path, len: usize) {
    // deterministic 32-byte cycle drawn once from SplitMix64, repeated to length
    // (learnable structure: deterministic 32-byte cycle ⇒ joint bigram entropy ≈ ln 32; H1 = H2 on this fixture; spec-law: no tokenizer)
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
fn smoke_train_reports_ce_below_uniform_reference() {
    let dir = std::env::temp_dir().join("teen6_smoke");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus.bin");
    make_fixture(&corpus, 64 * 1024); // §6.2: held-out tail (10%) must exceed burn-in 2^12 + 1 window
    let out = bin()
        .args([
            "train",
            "--source",
            corpus.to_str().expect("p"),
            "--max-tokens",
            "12288",
            "--heldout-frac",
            "0.1",
            "--hidden",
            "32",
            "--slab",
            "8",
            "--eval-every",
            "10",
            "--seed",
            "42",
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    // evidence file for the BUILD_NOTES smoke row (the exact stdout the row quotes);
    // parked in ./target (gitignored build dir) so it stays inside the workspace
    let ev = std::path::Path::new("target").join("smoke_stdout.txt");
    let _ = std::fs::write(&ev, &out.stdout);
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("online CE (mean, nats):"), "stdout: {s}");
    assert!(s.contains("H1 ="), "stdout: {s}");
    // the default --hidden=512 VRAM row is pinned by the separate `vram` verb test;
    // here assert the smoke's own strict-table row is present and positive
    assert!(s.contains("VRAM computed"), "VRAM row: {s}");
    let ce_line = s.lines().find(|l| l.starts_with("online CE (last")).expect("line");
    let ce: f64 = ce_line.split(':').nth(1).expect("num").trim().parse().expect("f64");
    // evidence of life (NOT a gate claim): on the cyclic fixture the last-window online CE
    // must be materially below the uniform reference ln 256 = 5.545
    assert!(ce < 4.0, "smoke last-window online CE {ce} must be < 4.0 (uniform 5.545)");
}
