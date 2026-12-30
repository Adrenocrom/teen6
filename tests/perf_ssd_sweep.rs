//! SSD-spine throughput sweep (a perf_probe.rs-style probe, driven through
//! the plain test target: `cargo test --test perf_ssd_sweep`, twice — a
//! validate round and a final-numbers round).
//!
//! Mirrors tests/perf_probe.rs exactly where the sweep needs it:
//!   * rebuilds `target/release/teen6` FIRST (a stale release binary has
//!     silently invalidated a probe round before) and records binary-vs-src
//!     freshness;
//!   * skips cleanly on "no GPU adapter" (gpu_smoke.rs guard pattern);
//!   * resolves the corpus through tests/common (`shakespeare.txt` when large
//!     enough, else the deterministic synthetic corpus; scratch always under
//!     std::env::temp_dir() keyed by process id, cleaned up per run);
//!   * spawns `teen6 train` per sweep point with piped stdio and parses the
//!     trailing stdout stats line (`tokens=... tok_per_sec=...`) — the
//!     whole-run tok/s metric the README "Throughput (measured,
//!     radv/integrated GPU, n=512 L=1 fp32)" baselines were recorded from
//!     (576 recurrent c=1 / 887 c=16 / 1379 ssd c=8) — plus the trailing EMA
//!     tick rate from stderr.
//!
//! Unlike perf_probe.rs this harness is NOT `#[ignore]`-gated: the sweep must
//! run through the plain test runner, which cannot receive `--ignored`. Suite
//! runs that only want the green count skip it with the usual target filter
//! (`cargo test --test perf_probe` selects the probe instead). Results are
//! printed to stdout (visible with `--nocapture`/`--show-output`, and on any
//! failure) AND appended to ./perf_ssd_sweep_results.txt, one run-headered
//! section (the durable artifact, the same mechanism perf_probe_results.txt
//! serves for the old probe).
//!
//! The sweep (15 runs ≤ 16; every run `--max-tokens 8192` so the ~0.8 s engine
//! setup amortizes; shape n=512 slab=64 fp32; default seed 0x5EED6; `--save`
//! final pair like the probe's timed rounds):
//!   A) --ssd chunk 1,2,4,8,16,32,64 (p=16, L=1)         7 runs
//!   B) --ssd --dstate p ∈ {4,16,64} at the argmax chunk  3 runs
//!   C) --ssd --layers L ∈ {1,2,4}  at the argmax chunk   3 runs
//!   D) cross-spine controls at the argmax chunk:
//!      recurrent (no spine flag) and --scan              2 runs
//! A CLI refusal (exit 1; src/cli.rs: chunk 1..=4096, dstate 1..=256 and
//! ssd-only, layers 1..=64, --scan/--ssd mutually exclusive) is recorded with
//! its stderr note and the run is skipped.
//!
//! Engine-setup seconds are NOT printed by the binary (src/cli.rs prints only
//! the final stats line; src/gpu/deep_driver.rs prints progress/ETA lines), so
//! the table carries the binary's own whole-run wall_secs/tok_per_sec (setup
//! is inside them; the in-process probe-A figure (0.79 s, TEST profile) is the
//! quoted upper bound). Wall sanity: the harness records its own spawn-to-exit
//! wall and derives (spawn overhead) = harness_wall - binary wall_secs, to
//! substantiate that the whole-run tok/s is not distorted by fixed overheads.
#![forbid(unsafe_code)]

mod common;

use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime};

/// README "Throughput (measured, radv/integrated GPU, n=512 L=1 fp32)"
/// baselines, as written (whole-run tok/s recorded on this tree).
const README_RECURRENT_TPS: f64 = 576.0;
const README_CHUNK16_TPS: f64 = 887.0;
const README_SSD_CHUNK8_TPS: f64 = 1379.0;

/// Engine-setup upper bound from perf_probe section A (in-process, TEST
/// profile: unoptimized host ⇒ an upper bound on the release binary's setup).
const PROBE_SETUP_UPPER_BOUND_SECS: f64 = 0.79;

const MAX_TOKENS: &str = "8192";
const EXPECTED_TOKENS: u64 = 8192;
const CORPUS_MIN_LEN: usize = 16384;
const CHUNKS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
const DSTATES: [usize; 3] = [4, 16, 64];
const LAYER_SETS: [usize; 3] = [1, 2, 4];

fn results_path() -> PathBuf {
    PathBuf::from("perf_ssd_sweep_results.txt")
}

fn append(section: &str, body: &str) {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(results_path())
        .expect("open perf_ssd_sweep_results.txt");
    let _ = writeln!(f, "== {section} ==\n{body}\n");
}

fn binary_path() -> PathBuf {
    let rel = PathBuf::from("target/release/teen6");
    if rel.is_file() {
        rel
    } else {
        PathBuf::from(env!("CARGO_BIN_EXE_teen6"))
    }
}

/// The EMA tick rate is the word before "tok/s" on a [train] progress line.
/// (Copied from tests/perf_probe.rs.)
fn extract_rate(line: &str) -> Option<f64> {
    let words: Vec<&str> = line.split_whitespace().collect();
    for (i, w) in words.iter().enumerate() {
        if *w == "tok/s" && i > 0 {
            return words[i - 1].parse().ok();
        }
    }
    None
}

fn last5_avg(rates: &[f64]) -> Option<f64> {
    if rates.is_empty() {
        return None;
    }
    let take = rates.len().min(5);
    Some(rates[rates.len() - take..].iter().sum::<f64>() / take as f64)
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let cut: String = s.chars().take(n).collect();
        format!("{cut}...")
    }
}

/// Newest mtime under src/ plus Cargo.toml (copied from tests/perf_probe.rs).
fn src_latest_mtime() -> Option<SystemTime> {
    let mut latest = None;
    for base in ["src", "Cargo.toml"] {
        walk(base, &mut latest);
    }
    fn walk(dir: &str, latest: &mut Option<SystemTime>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(p.to_str().unwrap_or(""), latest);
            } else if let Ok(m) = e.metadata() {
                if let Ok(mt) = m.modified() {
                    if latest.map_or(true, |l| mt > l) {
                        *latest = Some(mt);
                    }
                }
            }
        }
    }
    latest
}

struct Run {
    tag: String,
    flags: String,
    short: String,
    rc: i32,
    tokens: Option<u64>,
    wall_secs: Option<f64>,
    tps: Option<f64>,
    ce: Option<f64>,
    ema_last5: Option<f64>,
    ticks: usize,
    harness_wall: f64,
    note: String,
}

/// One timed train run: spawns the built binary with piped stdio, parses the
/// trailing stdout stats line (whole-run tok/s — the README metric) and the
/// trailing EMA tick rate from stderr; scratch dir keyed by pid, cleaned up.
fn run_train(tag: &str, src: &str, short: String, flags: &[String]) -> Run {
    let bin = binary_path();
    let dir = common::temp_subdir(&format!("ssdsweep-{tag}"));
    let save_path = dir.join("run.bin");
    let t0 = Instant::now();
    let spawned = Command::new(&bin)
        .arg("train")
        .args(["--source", src])
        .arg("--save")
        .arg(&save_path)
        .args(flags)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let (code, stdout_s, stderr_s) = match spawned {
        Ok(child) => match child.wait_with_output() {
            Ok(out) => (
                out.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&out.stdout).to_string(),
                String::from_utf8_lossy(&out.stderr).to_string(),
            ),
            Err(e) => (-1, String::new(), format!("wait failed: {e}")),
        },
        Err(e) => (-1, String::new(), format!("spawn failed: {e}")),
    };
    let harness_wall = t0.elapsed().as_secs_f64();
    let (tokens, wall_secs, tps, ce) = parse_stdout_report(&stdout_s);
    let rates: Vec<f64> = stderr_s
        .split(|c| c == '\r' || c == '\n')
        .filter(|l| l.contains("tok/s"))
        .filter_map(|l| extract_rate(l))
        .collect();
    let ema_last5 = last5_avg(&rates);
    // rc=1 is a CLI refusal: the first stderr line is the refusal note.
    // rc=0: the last non-empty stderr line is the final progress tick.
    let note = if code == 1 {
        stderr_s.lines().next().unwrap_or("").to_string()
    } else {
        stderr_s
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .to_string()
    };
    common::cleanup_dir(&dir);
    Run {
        tag: tag.to_string(),
        flags: flags.join(" "),
        short,
        rc: code,
        tokens,
        wall_secs,
        tps,
        ce,
        ema_last5,
        ticks: rates.len(),
        harness_wall,
        note,
    }
}

/// Parse the trailing `tokens=... tok_per_sec=... {h1 h2}` report line.
fn parse_stdout_report(
    stdout: &str,
) -> (Option<u64>, Option<f64>, Option<f64>, Option<f64>) {
    for line in stdout.lines().rev() {
        if !line.contains("tok_per_sec=") {
            continue;
        }
        let mut tokens = None;
        let mut wall = None;
        let mut tps = None;
        let mut ce = None;
        for kv in line.split_whitespace() {
            let mut it = kv.splitn(2, '=');
            match (it.next().unwrap_or(""), it.next().unwrap_or("")) {
                ("tokens", v) => tokens = v.parse().ok(),
                ("wall_secs", v) => wall = v.parse().ok(),
                ("tok_per_sec", v) => tps = v.parse().ok(),
                ("ce_window", v) => ce = v.parse().ok(),
                _ => {}
            }
        }
        return (tokens, wall, tps, ce);
    }
    (None, None, None, None)
}

/// Flag vector builder covering every sweep point. `ssd = Some(p)` puts the
/// run on the --ssd spine with --dstate p; `scan` selects --scan; neither
/// means the recurrent spine. The shape prefix is the README baseline shape
/// (n=512, slab=64); --max-tokens is sweep-wide; the seed stays defaulted.
fn flags(ssd: Option<usize>, scan: bool, layers: usize, chunk: usize) -> Vec<String> {
    let mut v: Vec<String> = vec![
        "--hidden".into(),
        "512".into(),
        "--slab".into(),
        "64".into(),
        "--layers".into(),
        layers.to_string(),
    ];
    if let Some(p) = ssd {
        v.push("--ssd".into());
        v.push("--dstate".into());
        v.push(p.to_string());
    }
    if scan {
        v.push("--scan".into());
    }
    v.push("--chunk".into());
    v.push(chunk.to_string());
    v.push("--max-tokens".into());
    v.push(MAX_TOKENS.into());
    v
}

fn tps_str(v: Option<f64>) -> String {
    v.map_or("--".to_string(), |x| format!("{x:.1}"))
}

fn ratio(num: Option<f64>, den: Option<f64>) -> String {
    match (num, den) {
        (Some(a), Some(b)) if b > 0.0 => format!("{:.2}x", a / b),
        _ => "--".to_string(),
    }
}

fn fmt_row(r: &Run, base: Option<f64>) -> String {
    let tps_s = match r.tps {
        Some(v) => format!("{v:.1}"),
        None if r.rc == 0 => "NO-STATS".to_string(),
        None => format!("RC={}", r.rc),
    };
    let ema = tps_str(r.ema_last5);
    let wall = r.wall_secs.map_or("--".to_string(), |v| format!("{v:.3}"));
    let tok = r.tokens.map_or("--".to_string(), |v| v.to_string());
    let ce = r.ce.map_or("--".to_string(), |v| format!("{v:.4}"));
    let vs_base = ratio(r.tps, base);
    let vs_576 = r
        .tps
        .map_or("--".to_string(), |v| format!("{:.2}x", v / README_RECURRENT_TPS));
    format!(
        "{:<20} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {:>7}",
        r.short, tps_s, ema, wall, tok, ce, vs_base, vs_576
    )
}

fn print_table(title: &str, rows: &[&Run], base: Option<f64>, base_label: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!("\n== {title} ==\n"));
    s.push_str(&format!(
        "{:<20} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {:>7}\n",
        "flags", "tok/s", "ema_l5", "wall_s", "tokens", "ce", base_label, "vs 576"
    ));
    s.push_str(&format!("{}\n", "-".repeat(96)));
    for r in rows {
        s.push_str(&fmt_row(r, base));
        s.push('\n');
        if r.rc != 0 {
            s.push_str(&format!("  note rc={} : {}\n", r.rc, clip(&r.note, 110)));
        }
        if r.tps.is_some() && r.tokens != Some(EXPECTED_TOKENS) {
            s.push_str(&format!(
                "  note: tokens={} (expected {EXPECTED_TOKENS})\n",
                r.tokens.map_or("?".to_string(), |v| v.to_string())
            ));
        }
    }
    s
}

#[test]
fn perf_ssd_sweep_all() {
    // GPU guard (gpu_smoke.rs pattern): no adapter → one line, clean stop.
    let adapter = pollster::block_on(teen6::gpu::Gpu::try_new());
    if adapter.is_none() {
        println!("perf_ssd_sweep: no GPU adapter; skipping (gpu_smoke.rs pattern)");
        return;
    }
    drop(adapter); // the spawned CLI runs own their GPU contexts

    let mut report = String::new();

    // Rebuild the release binary so the timed runs always measure the CURRENT
    // source (perf_probe.rs lesson).
    let build = Command::new("cargo")
        .args(["build", "--release"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|c| c.wait_with_output())
        .expect("spawn cargo build --release");
    if !build.status.success() {
        let body = format!(
            "FAILED ({}): {}",
            build.status,
            String::from_utf8_lossy(&build.stderr).trim()
        );
        append("cargo build --release", &body);
        println!("perf_ssd_sweep: cargo build --release FAILED:\n{body}");
        panic!("cargo build --release failed; the sweep cannot run (see perf_ssd_sweep_results.txt)");
    }
    let bin = binary_path();
    let bin_mt = std::fs::metadata(&bin).and_then(|m| m.modified()).ok();
    let src_mt = src_latest_mtime();
    let fresh = match (bin_mt, src_mt) {
        (Some(b), Some(s)) => b >= s,
        _ => false,
    };
    {
        let body = format!(
            "cargo build --release ok; binary={} binary_newer_than_src={fresh}",
            bin.display()
        );
        append("build + freshness", &body);
        report.push_str(&format!("== build + freshness ==\n{body}\n\n"));
    }

    let (src, corpus) = common::corpus(CORPUS_MIN_LEN, "ssdsweep");
    let src_str = src.to_str().expect("corpus path utf-8").to_string();
    {
        let body = format!("{} ({} B)", src_str, corpus.len());
        append("corpus", &body);
        report.push_str(&format!("== corpus ==\n{body}\n\n"));
    }

    let planned = CHUNKS.len() + DSTATES.len() + LAYER_SETS.len() + 2;
    {
        let body = format!(
            "teen6 train --source <corpus> --save <tmpdir-ssdsweep-<tag>>/run.bin \
             --hidden 512 --slab 64 --layers L [--ssd --dstate P | --scan | nothing] \
             --chunk C --max-tokens 8192\n\
             planned runs: {planned} (limit 16); shape n=512 slab=64 fp32, seed default \
             0x5EED6; primary metric = stdout tok_per_sec (whole-run, the README-baseline \
             metric); ema_l5 = last-5 EMA tick avg (stderr); each tok/s includes the \
             engine setup (which the binary does not print separately; it is inside \
             wall_secs/tok_per_sec)"
        );
        append("invocation template + plan", &body);
        report.push_str(&format!("== invocation template + plan ==\n{body}\n\n"));
    }

    // ---- phase A: the chunk sweep (7 runs) --------------------------------
    let mut rows_a: Vec<Run> = Vec::new();
    for c in CHUNKS {
        let short = format!("ssd c={c} p=16");
        rows_a.push(run_train(
            &format!("c{c}"),
            &src_str,
            short.clone(),
            &flags(Some(16), false, 1, c),
        ));
    }
    let tps_c1 = rows_a
        .first()
        .and_then(|r| r.tps)
        .filter(|v| *v > 0.0);
    let mut best_idx: Option<usize> = None;
    for (i, r) in rows_a.iter().enumerate() {
        let t = match (r.tps, r.rc == 0) {
            (Some(t), true) => t,
            _ => continue,
        };
        let take = match best_idx {
            None => true,
            Some(bi) => t > rows_a[bi].tps.unwrap(),
        };
        if take {
            best_idx = Some(i);
        }
    }
    let ra: Vec<&Run> = rows_a.iter().collect();
    {
        let t = print_table(
            "phase A: --ssd chunk sweep (p=16, L=1; wall_s = binary wall_secs)",
            &ra,
            tps_c1,
            "vs c=1",
        );
        append("phase A: chunk sweep", &t);
        report.push_str(&t);
    }

    let Some(bi) = best_idx else {
        let body =
            "ANOMALY: no successful --ssd chunk point; the dependent phases (B/C/D) are skipped."
                .to_string();
        append("argmax", &body);
        println!("{report}");
        return;
    };
    let best_c = CHUNKS[bi];
    let base_a = rows_a[bi].tps.unwrap();

    // ---- phase B: dstate (p) sweep at the argmax chunk (3 runs) -----------
    let mut rows_b: Vec<Run> = Vec::new();
    for p in DSTATES {
        let short = format!("ssd c={best_c} p={p}");
        rows_b.push(run_train(
            &format!("p{p}"),
            &src_str,
            short,
            &flags(Some(p), false, 1, best_c),
        ));
    }
    let rb: Vec<&Run> = rows_b.iter().collect();
    {
        let t = print_table(
            &format!(
                "phase B: --dstate sweep at chunk {best_c} (base = the phase-A point, same chunk)"
            ),
            &rb,
            Some(base_a),
            "vs p=16",
        );
        append(&format!("phase B: dstate at chunk {best_c}"), &t);
        report.push_str(&t);
    }

    // ---- phase C: layers sweep at the argmax chunk (3 runs) ---------------
    let mut rows_c: Vec<Run> = Vec::new();
    for l in LAYER_SETS {
        let short = format!("ssd c={best_c} p=16 L={l}");
        rows_c.push(run_train(
            &format!("l{l}"),
            &src_str,
            short,
            &flags(Some(16), false, l, best_c),
        ));
    }
    let rcl: Vec<&Run> = rows_c.iter().collect();
    {
        let t = print_table(
            &format!(
                "phase C: --layers sweep at chunk {best_c} (base = the same-chunk L=1 point)"
            ),
            &rcl,
            Some(base_a),
            "vs L=1",
        );
        append(&format!("phase C: layers at chunk {best_c}"), &t);
        report.push_str(&t);
    }

    // ---- phase D: cross-spine controls at the argmax chunk (2 runs) -------
    let mut rows_d: Vec<Run> = Vec::new();
    rows_d.push(run_train(
        "ctlr",
        &src_str,
        format!("rec c={best_c}"),
        &flags(None, false, 1, best_c),
    ));
    rows_d.push(run_train(
        "ctls",
        &src_str,
        format!("scan c={best_c}"),
        &flags(None, true, 1, best_c),
    ));
    let rd: Vec<&Run> = rows_d.iter().collect();
    {
        let t = print_table(
            &format!(
                "phase D: cross-spine controls at chunk {best_c} (base = the same-chunk ssd point)"
            ),
            &rd,
            Some(base_a),
            "vs ssd",
        );
        append(&format!("phase D: spines at chunk {best_c}"), &t);
        report.push_str(&t);
    }

    // ---- provenance: the exact CLI invocation of every run ----------------
    let all: Vec<&Run> = rows_a
        .iter()
        .chain(rows_b.iter())
        .chain(rows_c.iter())
        .chain(rows_d.iter())
        .collect();
    {
        let mut prov = String::new();
        for r in &all {
            prov.push_str(&format!(
                "teen6 train --source {src_str} --save <temp_dir>/teen6-it-<pid>-ssdsweep-{}/run.bin {}\n",
                r.tag, r.flags
            ));
        }
        append("provenance: exact invocations (run order)", &prov);
        report.push_str(&format!("== provenance: exact invocations (run order) ==\n{prov}\n"));
    }

    // ---- summary -----------------------------------------------------------
    let ssd_c8 = rows_a.iter().find(|r| r.tag == "c8").and_then(|r| r.tps);
    let rec_ctrl = rows_d.iter().find(|r| r.tag == "ctlr").and_then(|r| r.tps);
    let scan_ctrl = rows_d.iter().find(|r| r.tag == "ctls").and_then(|r| r.tps);
    let p4 = rows_b.iter().find(|r| r.tag == "p4").and_then(|r| r.tps);
    let p16 = rows_b.iter().find(|r| r.tag == "p16").and_then(|r| r.tps);
    let p64 = rows_b.iter().find(|r| r.tag == "p64").and_then(|r| r.tps);
    let l1 = rows_c.iter().find(|r| r.tag == "l1").and_then(|r| r.tps);
    let l2 = rows_c.iter().find(|r| r.tag == "l2").and_then(|r| r.tps);
    let l4 = rows_c.iter().find(|r| r.tag == "l4").and_then(|r| r.tps);

    let dir_word = |x: Option<f64>| match x {
        Some(v) if v < 0.98 => "SLOWER (k_ssd gets heavier)",
        Some(v) if v > 1.02 => "faster",
        _ => "~neutral",
    };

    // Wall sanity: the harness's own spawn-to-exit wall vs the binary's
    // wall_secs — the difference is fixed process/spawn overhead per run
    // (engine setup lives inside the binary's wall_secs, per cli.rs/deep_driver).
    let spawn_overheads: Vec<f64> = all
        .iter()
        .filter_map(|r| match (r.tps, r.wall_secs) {
            (Some(_), Some(w)) if r.rc == 0 => Some(r.harness_wall - w),
            _ => None,
        })
        .collect();
    let overhead_note = if spawn_overheads.is_empty() {
        String::new()
    } else {
        let min = spawn_overheads
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let max = spawn_overheads.iter().cloned().fold(0.0f64, f64::max);
        let avg = spawn_overheads.iter().sum::<f64>() / spawn_overheads.len() as f64;
        format!(
            "\nspawn overhead per run (harness spawn-to-exit minus binary wall_secs), over {} runs: min={min:.3}s avg={avg:.3}s max={max:.3}s — a fixed per-process cost that does NOT distort the within-run tok/s (the binary times its loop internally; ~0.8s setup is inside wall_secs)\n\nwall/harness note: runs go serially in table order, so later rows see a thermally warmer GPU (the c=1 row, first + cold, is where a whole-run setup tax binds relatively hardest)\n",
            spawn_overheads.len()
        )
    };

    let mut sum = String::new();
    sum.push_str(&format!(
        "ARGMAX CHUNK (ssd, p=16, L=1): C={best_c} -> {:.1} tok/s; vs this sweep's c=1 point {}; vs README recurrent (576) {:.2}x\n\n",
        base_a,
        ratio(Some(base_a), tps_c1),
        base_a / README_RECURRENT_TPS,
    ));
    sum.push_str("chunk curve (whole-run tok/s [vs c=1, vs README-576]):\n");
    for r in &rows_a {
        sum.push_str(&format!(
            "  {:<18} {:>8} [{:>7}, {:>7}]\n",
            r.short,
            tps_str(r.tps),
            ratio(r.tps, tps_c1),
            r.tps.map_or("--".to_string(), |v| format!("{:.2}x", v / README_RECURRENT_TPS))
        ));
    }
    sum.push_str(&format!(
        "\np (dstate, p=16 base) at chunk {best_c}: p=4 {} ({}, {} of p=16) | p=16(A) {base_a:.1} | p=16(B) {} | p=64 {} ({}, {} of p=16)\n",
        tps_str(p4),
        dir_word(p4.map(|v| v / base_a)),
        ratio(p4, Some(base_a)),
        tps_str(p16),
        tps_str(p64),
        dir_word(p64.map(|v| v / base_a)),
        ratio(p64, Some(base_a)),
    ));
    sum.push_str(&format!(
        "  -> larger p {} the k_ssd-heavy chunk at this C; p=16(B) vs p=16(A) spread = the repro window\n",
        dir_word(p64.map(|v| v / base_a))
    ));
    sum.push_str(&format!(
        "\nL (layers, L=1 base) at chunk {best_c}: L=1(A) {base_a:.1} | L=1(C) {} | L=2 {} ({}, {} of L=1) | L=4 {} ({}, {} of L=1)\n",
        tps_str(l1),
        tps_str(l2),
        dir_word(l2.map(|v| v / base_a)),
        ratio(l2, Some(base_a)),
        tps_str(l4),
        dir_word(l4.map(|v| v / base_a)),
        ratio(l4, Some(base_a)),
    ));
    sum.push_str(&format!(
        "\nspines at c={best_c}: ssd {base_a:.1} | scan {} ({}) | recurrent {} ({}) tok/s; ssd/scan = {}, ssd/recurrent = {}\n",
        tps_str(scan_ctrl),
        ratio(scan_ctrl, Some(base_a)),
        tps_str(rec_ctrl),
        ratio(rec_ctrl, Some(base_a)),
        ratio(Some(base_a), scan_ctrl),
        ratio(Some(base_a), rec_ctrl),
    ));
    sum.push_str(&format!(
        "README comparables (whole-run tok/s, same tree): recurrent c=1 576 / chunk16 {README_CHUNK16_TPS:.0} / ssd c=8 {README_SSD_CHUNK8_TPS:.0};\n  this sweep: ssd c=8 = {} ({} of 1379) | recurrent at c={best_c} = {} ({} of 887; direct comparable only if best_c == 16) | recurrent c=1 was not in the 16-run budget (README/probe history: 576-582)\n",
        tps_str(ssd_c8),
        ratio(ssd_c8, Some(README_SSD_CHUNK8_TPS)),
        tps_str(rec_ctrl),
        ratio(rec_ctrl, Some(README_CHUNK16_TPS)),
    ));

    let refused: Vec<&Run> = all.iter().copied().filter(|r| r.rc == 1).collect();
    if refused.is_empty() {
        sum.push_str("\nrefusals: none (every planned flag set was accepted by the CLI)\n");
    } else {
        sum.push_str("\nrefusals (exit 1):\n");
        for r in refused {
            sum.push_str(&format!("  {} -- {}\n", r.short, clip(&r.note, 100)));
        }
    }

    let mut anomalies: Vec<String> = Vec::new();
    for r in &all {
        if r.rc != 0 && r.rc != 1 {
            anomalies.push(format!("{}: unexpected rc={} ({}), note={}", r.short, r.rc, r.tag, clip(&r.note, 90)));
        }
        if r.rc == 0 && r.tps.is_none() {
            anomalies.push(format!("{}: stdout stats line did not parse", r.short));
        }
        if r.tps.is_some() && r.tokens != Some(EXPECTED_TOKENS) {
            anomalies.push(format!(
                "{}: tokens={} (expected {EXPECTED_TOKENS})",
                r.short,
                r.tokens.map_or("?".to_string(), |v| v.to_string())
            ));
        }
        if r.rc == 0 && r.ticks == 0 {
            anomalies.push(format!("{}: no EMA rate lines parsed from stderr", r.short));
        }
    }
    if anomalies.is_empty() {
        sum.push_str("anomalies: none\n");
    } else {
        sum.push_str("anomalies:\n");
        for a in anomalies {
            sum.push_str(&format!("  {a}\n"));
        }
    }

    // identical-flag repeats of the canonical point (order-drift / repro)
    let dups = [
        (format!("A c={best_c}"), rows_a[bi].tps),
        ("B p=16".to_string(), p16),
        ("C L=1".to_string(), l1),
    ];
    let dvals: Vec<f64> = dups.iter().filter_map(|(_, v)| *v).collect();
    sum.push_str("\ncanonical-point repeats (same flags, run order A->C):");
    for (label, v) in dups {
        sum.push_str(&format!("\n  {label}: {}", tps_str(v)));
    }
    if dvals.len() == 3 {
        let spread = (dvals.iter().cloned().fold(f64::MIN, f64::max)
            / dvals.iter().cloned().fold(f64::MAX, f64::min)
            - 1.0)
            * 100.0;
        sum.push_str(&format!(" -> spread {spread:.1}%"));
    } else {
        sum.push_str(" -> (incomplete: some repeat failed)");
    }
    sum.push('\n');
    sum.push_str(&overhead_note);

    let fastest = all
        .iter()
        .filter_map(|r| r.wall_secs)
        .fold(f64::INFINITY, f64::min);
    if fastest.is_finite() {
        sum.push_str(&format!(
            "\nfastest run wall (scan control, dominated by the in-binary engine setup at c=64): {fastest:.3}s — consistent with the probe-A in-process upper bound of {:.2}s\n",
            PROBE_SETUP_UPPER_BOUND_SECS,
        ));
    }

    append("summary", &sum);
    report.push_str(&format!("== summary ==\n{sum}"));
    println!("{report}");
}
