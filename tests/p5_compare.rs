//! Wave I — the §6.4 P5 research harness at the CLI surface (`p5-compare`; headless
//! e2e, the calib_cli.rs pattern): the D-VY-12 registered residual (mitosis-growth vs
//! fixed-size comparison) BUILT as a flagged, un-gated research run.
//!
//! Pins: (a) determinism — two identical invocations produce byte-identical stdout
//! (the ONE machine-dependent row, `measured wall:`, is filtered — the D-P5-2 law-7
//! disclosure); (b) the delta row exists and the CE columns parse; (c) arm F has zero
//! births/prunes/noops/no-tick-rows while arm M carries the structural cadence;
//! (d) every D-P5-3 refusal route exits 1 with the exact message; (e) the tiny-config
//! smoke stays CI-fast (--tokens 4096 ≈ ~5 s/arm at nh 512 in the debug build,
//! measured; the D-P5-2 defaults tokens=65536/seed=7/preset=first are pinned via the
//! header's always-printed defaults row — a full-default re-run is disclosed-heavy and
//! deliberately not in CI).
//!
//! D-registry: the wave's interpretations live in src/p5.rs (D-P5-1..D-P5-3);
//! BUILD_NOTES.md §6 indexes them (tests/docs_consistency.rs pins the id list).

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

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
    let dir = std::env::temp_dir().join("teen6_p5_compare");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let p = dir.join("corpus16k.bin");
    make_fixture(&p, 16 * 1024);
    p.to_str().expect("path").to_string()
}

/// The shared smoke invocation (the pinned D-P5-2 defaults MINUS the token budget:
/// --tokens 4096 keeps each arm fast; --hidden 32 --slab 8 is the suite's
/// smoke-fixture geometry — the D-G1 CLI-priority law lets the explicit flags
/// override the preset's row (the smoke's honest budget override, disclosed here;
/// the DEFAULT-VALUES law is pinned separately in the defaults pin); --eval-every 9
/// keeps eval-ticks ≥ 3 on the 16 KiB fixture in both arms).
fn smoke_args(p: &str) -> Vec<&str> {
    vec![
        "p5-compare",
        "--source", p,
        "--tokens", "4096",
        "--hidden", "32",
        "--slab", "8",
        "--eval-every", "9",
    ]
}

/// The arm-ROW anchor (the arm rows start "arm <L>: tokens=" — the D-P5-1 honesty row
/// ("arm F: structural events...") must NOT collide with it; the disambiguator is the
/// tokens column the table row always leads with).
fn is_arm_row(line: &str, label: char) -> bool {
    line.starts_with(&format!("arm {label}: tokens="))
}

/// FNV-1a over the filtered stdout (the determinism pin's digest; the wall row — the
/// ONLY machine-dependent line per D-P5-2/D-P5-1 — is filtered before hashing).
fn stdout_digest_filtered(out: &[u8]) -> (u32, String) {
    let s = String::from_utf8_lossy(out).to_string();
    let filtered: String = s
        .lines()
        .filter(|l| !l.starts_with("measured wall:"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut h: u32 = 0x811C_9DC5;
    for &b in filtered.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    (h, filtered)
}

// ---------------------------------------------------------------------------
// (a) determinism + (b) the delta row + (c) the arm shapes — the single smoke run's
//     laws (each pin re-runs the smoke internally; per-pin budget ~6 s/arm, disclosed).
// ---------------------------------------------------------------------------

#[test]
fn p5_cli_two_identical_invocations_are_byte_identical_filtered_wall() {
    let p = corpus();
    let run = || {
        bin()
            .args(smoke_args(&p))
            .output()
            .expect("spawn p5-compare")
    };
    let a = run();
    let b = run();
    assert_eq!(a.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&a.stderr));
    assert_eq!(b.status.code(), Some(0));
    // (a) THE DETERMINISM LAW: identical args ⇒ identical stdout up to the wall row.
    let (da, fa) = stdout_digest_filtered(&a.stdout);
    let (db, fb) = stdout_digest_filtered(&b.stdout);
    assert_eq!(da, db, "the filtered stdout digests must match (law 7; filtered: only the 'measured wall:' row)");
    assert_eq!(fa, fb);
    // the wall row itself IS present (twice-run names both arms) — filtered, not absent:
    let sa = String::from_utf8_lossy(&a.stdout);
    assert_eq!(
        sa.lines().filter(|l| l.starts_with("measured wall:")).count(),
        1,
        "exactly one measured-wall row (the D-P5-1/D-G2b-plausibility class): {sa}"
    );
    // (b) the delta row exists and the CE columns parse:
    let delta = sa.lines().find(|l| l.starts_with("delta (M−F):")).expect("the delta row");
    let dce = delta.split("ΔCE(mean)=").nth(1).and_then(|x| x.split(' ').next()).expect("ΔCE(mean) value");
    let dce_v: f64 = dce.parse().expect("the ΔCE(mean) column parses as f64");
    let dcew = delta.split("ΔCE(last-window)=").nth(1).and_then(|x| x.split(' ').next()).expect("ΔCE(last-window) value");
    let _dcew_v: f64 = dcew.parse().expect("the ΔCE(last-window) column parses as f64");
    assert!(dce_v.is_finite(), "ΔCE is a finite f64 ({dce_v})");
    // (c) the arm shapes (parse the two arm rows; the anchor is the tokens column —
    // the honesty row "arm F: structural..." must not collide with the table row):
    let arm_m = sa.lines().find(|l| is_arm_row(l, 'M')).expect("the arm M row");
    let arm_f = sa.lines().find(|l| is_arm_row(l, 'F')).expect("the arm F row");
    let field = |row: &str, name: &str| -> String {
        row.split(&format!("{name}="))
            .nth(1)
            .and_then(|x| x.split(' ').next())
            .unwrap_or_else(|| panic!("the {name} column parses (row: {row})"))
            .to_string()
    };
    // arm F: the FIXED-SIZE shape — zero structural events, zero tick rows,
    // end-N = N_max = 32 (the smoke's explicit --hidden 32), full-size init:
    assert_eq!(field(arm_f, "births"), "0", "arm F: zero births (D-P5-1): {arm_f}");
    assert_eq!(field(arm_f, "prunes"), "0", "arm F: zero prunes: {arm_f}");
    assert_eq!(field(arm_f, "noops"), "0", "arm F: zero noops: {arm_f}");
    assert_eq!(field(arm_f, "struct-tick-rows"), "0", "arm F: NO structural ticks scheduled: {arm_f}");
    assert_eq!(field(arm_f, "end-N"), "32", "arm F: fixed at N_init = N_max = 32 (the smoke override): {arm_f}");
    // arm M: the shipped structural law — the full T_evo cadence (4096/128 = 32 tick
    // rows, the D-mask-init N_init = 16), and on this smoke budget the growth conjuncts
    // stay closed (the DEFAULT growth constants; the crossing pin proves the live laws):
    assert_eq!(field(arm_m, "struct-tick-rows"), "32", "arm M: one D5 row per T_evo = 128 (4096/128): {arm_m}");
    assert_eq!(field(arm_m, "births"), "0", "arm M on the DEFAULT growth constants: the §5.2 conjuncts stay closed (t < t_warm): {arm_m}");
    // the CE columns of both rows parse and are finite:
    for (row, other) in [(arm_m, arm_f), (arm_f, arm_m)] {
        let ce: f32 = field(row, "online-CE(mean)").parse().unwrap_or(f32::NAN);
        assert!(ce.is_finite(), "the online-CE(mean) column parses finite: {row}");
        let cew: f32 = field(row, "CE(last-window)").parse().unwrap_or(f32::NAN);
        assert!(cew.is_finite(), "the CE(last-window) column parses finite: {row}");
        let ev: usize = field(row, "eval-ticks").parse().expect("eval-ticks parses");
        // the standard eval cadence: 4096 streamed tokens at W_eval = 512 B ⇒ 4 ticks
        // MAX (the budget bounds it — the held-out tail is longer than the budget); the
        // §6.2 eval law runs UNCHANGED in BOTH arms (the arms' shared eval shape):
        assert_eq!(ev, 4, "the §6.2 eval cadence on the smoke budget: {row}");
        // ... and BOTH arms fired the IDENTICAL tick count (the same eval law):
        assert_eq!(field(other, "eval-ticks"), field(row, "eval-ticks"),
            "the arms' eval-tick counts are IDENTICAL (the shared eval law)");
    }
    // the honesty row + the flagged-P5-class header:
    assert!(sa.contains("arm F: structural events disabled (fixed-size comparison, P5 research)"), "the D-P5-1 honesty row: {sa}");
    assert!(sa.contains("NOT a gate"), "the §6.4 flagged-research-class header: {sa}");
}

/// The harness's knobs flow: --seed changes the arms' CEs (the seed reaches BOTH arms
/// through the SAME cfg — the shared-stream law's control), and --tokens shifts the
/// tick-row count (at 2048: 16 rows) — every knob is CONSUMED, never a silent no-op.
#[test]
fn p_cli_knobs_flow_seed_and_tokens() {
    let p = corpus();
    let run_with = |seed: &str, tokens: &str| -> String {
        let out = bin()
            .args(["p5-compare", "--source", &p, "--seed", seed, "--tokens", tokens, "--hidden", "32", "--slab", "8", "--eval-every", "9"])
            .output()
            .expect("spawn");
        assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).to_string()
    };
    let a = run_with("7", "4096");
    let b = run_with("8", "4096");
    let c = run_with("7", "2048");
    let field = |row: &str, name: &str| -> String {
        row.split(&format!("{name}="))
            .nth(1)
            .and_then(|x| x.split(' ').next())
            .unwrap_or_else(|| panic!("the {name} column parses (row: {row})"))
            .to_string()
    };
    let m_a = a.lines().find(|l| is_arm_row(l, 'M')).expect("row");
    let m_b = b.lines().find(|l| is_arm_row(l, 'M')).expect("row");
    let m_c = c.lines().find(|l| is_arm_row(l, 'M')).expect("row");
    // the seed knob flows (a different seed → different bits — the §6.2 seed law):
    assert_ne!(
        field(m_a, "online-CE(mean)"),
        field(m_b, "online-CE(mean)"),
        "--seed flows into both arms ({m_a} vs {m_b})"
    );
    // the tokens knob flows (a different budget → a different tick-row count):
    assert_eq!(field(m_c, "struct-tick-rows"), "16", "--tokens 2048 → 16 tick rows: {m_c}");
    // and the seed-7/4096 run is the same rows the determinism pin saw (shared smoke shape):
    assert_eq!(field(m_a, "struct-tick-rows"), "32");
}

/// D-P5-3 (iv): EVERY refusal route exits 1 with the exact message; the refusals fire
/// BEFORE any walk (the missing --source proves the ordering: the refusal text wins).
#[test]
fn p5_cli_refusal_routes_exit1_exact_messages() {
    let corpus = corpus();
    // (1) --backend gpu (the §A.1 D-P5-3 GPU scope refusal):
    let out = bin()
        .args(["p5-compare", "--source", "no/such/file.bin", "--backend", "gpu"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "(1) gpu route refused");
    assert!(String::from_utf8_lossy(&out.stderr).contains("--backend gpu: REFUSED — the p5-compare harness is CPU V-A only"), "(1) {m}", m = String::from_utf8_lossy(&out.stderr));
    // (2) --variant vb:
    let out = bin()
        .args(["p5-compare", "--source", "no/such/file.bin", "--variant", "vb"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "(2) vb route refused");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("--variant: REFUSED on p5-compare — the V-B route cannot carry the mitosis arm"), "(2) {m}");
    // (3) the three --track flags (+ the adamax variant):
    for f in ["--track-eprop", "--track-force", "--track-decoll", "--track-decoll-adamax"] {
        let out = bin()
            .args(["p5-compare", "--source", "no/such/file.bin", f])
            .output()
            .expect("spawn");
        assert_eq!(out.status.code(), Some(1), "(3) {f} refused");
        let m = String::from_utf8_lossy(&out.stderr);
        assert!(
            m.contains(&format!("'{f}': REFUSED on p5-compare — the Annex-C learning tracks are train-session scope")),
            "(3) {f}: {m}"
        );
        assert!(m.contains("(D-A14"), "(3) {f} names the registry note: {m}");
    }
    // (4) --young-matter: THE EXACT REGISTERED WORDING (the task's wording law):
    let out = bin()
        .args(["p5-compare", "--source", "no/such/file.bin", "--young-matter"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "(4) young matter refused");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(
        m.contains("--young-matter: REFUSED — young matter is a separate P5 research run, not part of this harness (D-P5-3)"),
        "(4) the exact registered wording: {m}"
    );
    // (5) --gates / --damage combinations:
    for f in ["--gates", "--damage"] {
        let out = bin()
            .args(["p5-compare", "--source", "no/such/file.bin", f, "x"])
            .output()
            .expect("spawn");
        assert_eq!(out.status.code(), Some(1), "(5) {f} refused");
        let m = String::from_utf8_lossy(&out.stderr);
        assert!(
            m.contains("--gates/--damage: REFUSED on p5-compare — the gate/damage verbs are separate surfaces"),
            "(5) {f}: {m}"
        );
    }
    // (6) the savefile family (--save/--load/--save-every — the harness is ephemeral;
    // the VALUE-shaped flags carry a value so the missing-value audit does not win):
    for (f, val) in [("--save", "whatever"), ("--load", "whatever"), ("--save-every", "128")] {
        let argv: Vec<&str> = vec!["p5-compare", "--source", "no/such/file.bin", f, val];
        let out = bin().args(&argv).output().expect("spawn");
        assert_eq!(out.status.code(), Some(1), "(6) {f} refused");
        let m = String::from_utf8_lossy(&out.stderr);
        assert!(m.contains("ephemeral"), "(6) {f}: {m}");
    }
    // (7) a bad --tokens (below one structural tick) and a bad --config value:
    let out = bin()
        .args(["p5-compare", "--source", &corpus, "--tokens", "64"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "(7a) --tokens < T_evo refused");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("at least one T_evo structural tick"), "(7a) {m}");
    // (7b) an unknown flag stays the AUDIT's class (p5-compare's vocabulary is explicit):
    let out = bin()
        .args(["p5-compare", "--source", "no/such/file.bin", "--force-rung", "R1"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "(7b) unknown flag refused");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("unknown flag: --force-rung (teen6 p5-compare"), "(7b) {m}");
}

/// The D-P5-2 PINNED DEFAULTS: the always-printed header carries the defaults row
/// verbatim (a re-run of the FULL default (tokens=65536, ≈ 75 s/arm) is disclosed-heavy
/// and deliberately not in CI; the defaults' VALUES are pinned here instead, and the
/// smoke pins prove the knobs override them).
#[test]
fn p5_cli_defaults_pinned_in_header() {
    let out = bin()
        .args(["p5-compare", "--source", "no/such/file.bin"])
        .output()
        .expect("spawn");
    // the missing source (exit 2, I/O class) proves the HEADER already printed (the
    // header precedes the stream read — the §A.1 logged-priority echo ordering).
    assert_eq!(out.status.code(), Some(2), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("I/O error reading --source"), "the source refusal: {m}");
    // THE PIN: the header row names the pinned defaults exactly (D-P5-2):
    assert!(
        m.contains("p5-compare defaults: --tokens 65536 --seed 7 --config first (D-P5-2; pinned for re-run reproducibility)"),
        "the pinned defaults row: {m}"
    );
    // and the preset echo (the D-P5-2/D-G1 preset law, applied to BOTH arms):
    assert!(
        m.contains("p5-compare preset first: nh=512 slab=64 W_eval=2^14 warmup=65536 (applied to BOTH arms"),
        "the preset echo row: {m}"
    );
}

/// D-P5-1's mitosis-side law at the CLI: with the growth conjuncts opened
/// (--warmup 1 --age-min 1), arm M BIRTHS (the shipped §5.2 law consumes the free
/// pool; the churn is real) while arm F STAYS at its fixed full-N init with zero
/// events — the arms differ ONLY in the structural cadence (the comparison's
/// controlled variable). Smoke geometry (nh 32, ~3–6 s/arm, measured).
#[test]
fn p5_cli_open_growth_m_births_f_stays_fixed() {
    let p = corpus();
    let out = bin()
        .args(["p5-compare", "--source", &p, "--tokens", "4096", "--hidden", "32", "--slab", "8", "--warmup", "1", "--age-min", "1", "--eval-every", "9"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8_lossy(&out.stdout);
    let field = |row: &str, name: &str| -> String {
        row.split(&format!("{name}="))
            .nth(1)
            .and_then(|x| x.split(' ').next())
            .unwrap_or_else(|| panic!("the {name} column parses (row: {row})"))
            .to_string()
    };
    let arm_m = s.lines().find(|l| is_arm_row(l, 'M')).expect("the arm M row");
    let arm_f = s.lines().find(|l| is_arm_row(l, 'F')).expect("the arm F row");
    let births_m: u64 = field(arm_m, "births").parse().expect("births parses");
    let births_f: u64 = field(arm_f, "births").parse().expect("births parses");
    assert!(births_m >= 1, "arm M: the shipped §5.2 law consumed the free pool: {arm_m}");
    assert_eq!(births_f, 0, "arm F: the structural machinery is disabled: {arm_f}");
    assert_eq!(field(arm_f, "end-N"), "32", "arm F: fixed at N_max through the run: {arm_f}");
    assert_eq!(field(arm_f, "struct-tick-rows"), "0", "arm F: no tick rows: {arm_f}");
    assert_eq!(field(arm_m, "struct-tick-rows"), "32", "arm M: the full cadence: {arm_m}");
    // the delta row carries the comparison honestly:
    let delta = s.lines().find(|l| l.starts_with("delta (M−F):")).expect("the delta row");
    assert!(delta.contains("births-headroom-used="), "the headroom column: {delta}");
}
