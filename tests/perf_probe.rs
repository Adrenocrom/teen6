//! Performance probe harness (explicitly run, not part of the green-count
//! suite): `cargo test --test perf_probe -- --ignored`
//!
//! Measures the live progress-line rate curve of train runs (default vs
//! chunked vs ssd vs snapshot cadence, with a no-snapshot control), the
//! engine-setup cost, and appends results to ./perf_probe_results.txt.
//! Rebuilds the release binary first so the timed runs always measure the
//! CURRENT source (a stale target/release once silently invalidated a probe
//! round). Review finding (2026-12-30): the apparent "tok/s falls after the
//! first seconds" is the progress line's EMA startup ramp, not a slowdown;
//! chunking is the throughput lever (+54% at chunk 16, +139% ssd/chunk 8).
#![forbid(unsafe_code)]

use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Instant;

fn results_path() -> PathBuf {
    PathBuf::from("perf_probe_results.txt")
}

fn append(section: &str, body: &str) {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(results_path())
        .expect("open perf_probe_results.txt");
    let _ = writeln!(f, "== {section} ==\n{body}\n");
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("teen6-probe-{}-{tag}", std::process::id()));
    let _ = std::fs::create_dir_all(&d);
    d
}

fn binary_path() -> PathBuf {
    let rel = PathBuf::from("target/release/teen6");
    if rel.is_file() {
        rel
    } else {
        PathBuf::from(env!("CARGO_BIN_EXE_teen6"))
    }
}

fn run_train(tag: &str, args: &[&str], save: bool) -> (Vec<String>, String) {
    let bin = binary_path();
    let dir = tmpdir(tag);
    let save_path = dir.join("run.bin");
    let mut cmd = Command::new(&bin);
    cmd.args(["train", "--source", "shakespeare.txt"]);
    if save {
        cmd.args(["--save"]).arg(&save_path);
    }
    let out = cmd
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn teen6 train")
        .wait_with_output()
        .expect("wait for teen6 train");
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let ticks: Vec<String> = stderr
        .split(|c| c == '\r' || c == '\n')
        .filter(|l| l.contains("tok/s"))
        .map(str::to_string)
        .collect();
    (ticks, stdout)
}

fn extract_rate(line: &str) -> Option<f64> {
    let words: Vec<&str> = line.split_whitespace().collect();
    for (i, w) in words.iter().enumerate() {
        if *w == "tok/s" && i > 0 {
            return words[i - 1].parse().ok();
        }
    }
    None
}

fn summarize_rates(rates: &[f64]) -> String {
    if rates.is_empty() {
        return "no rate lines parsed".to_string();
    }
    let first5: f64 = rates.iter().take(5).sum::<f64>() / 5.0;
    let last5: f64 = rates.iter().rev().take(5).sum::<f64>() / 5.0;
    let mut sorted = rates.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = sorted[sorted.len() / 2];
    format!(
        "ticks={} first5avg={first5:.1} last5avg={last5:.1} min={:.1} max={:.1} median={mid:.1}",
        rates.len(),
        sorted[0],
        sorted[sorted.len() - 1],
    )
}

fn src_latest_mtime() -> Option<std::time::SystemTime> {
    let mut latest = None;
    for base in ["src", "Cargo.toml"] {
        walk(base, &mut latest);
    }
    fn walk(dir: &str, latest: &mut Option<std::time::SystemTime>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(p.to_str().unwrap_or(""), latest);
            } else {
                if let Ok(m) = e.metadata() {
                    if let Ok(mt) = m.modified() {
                        if latest.map_or(true, |l| mt > l) {
                            *latest = Some(mt);
                        }
                    }
                }
            }
        }
    }
    latest
}

#[test]
#[ignore = "expensive throughput probe; run explicitly with --ignored"]
fn perf_probe_all() {
    let _ = std::fs::remove_file(results_path());
    // Build the release binary fresh so the timed runs measure the CURRENT
    // source, not a stale artifact (a stale binary silently invalidated the
    // first probe round).
    let build = Command::new("cargo")
        .args(["build", "--release"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|c| c.wait_with_output())
        .expect("spawn cargo build --release");
    append(
        "cargo build --release",
        &format!(
            "rc={} stderr={}",
            build.status,
            String::from_utf8_lossy(&build.stderr).trim()
        ),
    );
    // 0) binary freshness: is target/release/teen6 newer than every src file?
    let bin = binary_path();
    let bin_mt = std::fs::metadata(&bin).and_then(|m| m.modified()).ok();
    let src_mt = src_latest_mtime();
    append(
        "0 binary freshness",
        &format!(
            "binary={} (exists={}) binary_mtime={:?} src_latest_mtime={:?} binary_newer_than_src={}",
            bin.display(),
            bin.is_file(),
            bin_mt,
            src_mt,
            match (bin_mt, src_mt) {
                (Some(b), Some(s)) => b >= s,
                _ => false,
            }
        ),
    );

    // B) DEFAULT run (chunk=1, layers=1, hidden=512): full tick-rate curve.
    let (ticks_b, stdout_b) = run_train("b", &["--max-tokens", "20000"], true);
    let rates_b: Vec<f64> = ticks_b.iter().filter_map(|l| extract_rate(l)).collect();
    let mut body = format!("{}\n{}\n", summarize_rates(&rates_b), {
        let mut s = String::new();
        for (i, r) in rates_b.iter().enumerate() {
            s.push_str(&format!("{i}\t{r:.1}\n"));
        }
        s
    });
    body.push_str("final: ");
    body.push_str(stdout_b.trim());
    append("B default (chunk=1) 20000 tokens — live rate curve", &body);

    // C) same shape + snapshot cadence: quantify per-snapshot stalls.
    let (ticks_c, stdout_c) = run_train("c", &["--max-tokens", "8000", "--save-every", "512"], true);
    let rates_c: Vec<f64> = ticks_c.iter().filter_map(|l| extract_rate(l)).collect();
    append(
        "C default + --save-every 512 (8000 tokens)",
        &format!("{}\nfinal: {}", summarize_rates(&rates_c), stdout_c.trim()),
    );

    // D) chunk=16 at the same width: the documented lever.
    let (ticks_d, stdout_d) = run_train("d", &["--max-tokens", "12000", "--chunk", "16"], true);
    let rates_d: Vec<f64> = ticks_d.iter().filter_map(|l| extract_rate(l)).collect();
    append(
        "D chunk=16 (12000 tokens)",
        &format!("{}\nfinal: {}", summarize_rates(&rates_d), stdout_d.trim()),
    );

    // E) ssd spine, short.
    let (ticks_e, stdout_e) = run_train("e", &["--max-tokens", "4096", "--ssd", "--chunk", "8"], true);
    let rates_e: Vec<f64> = ticks_e.iter().filter_map(|l| extract_rate(l)).collect();
    append(
        "E ssd chunk=8 (4096 tokens)",
        &format!("{}\nfinal: {}", summarize_rates(&rates_e), stdout_e.trim()),
    );

    // F) same shape + snapshot cadence, AFTER the async-snapshot fix: compare
    // with the pre-fix C run (recorded in perf_probe_results.txt history).
    let (ticks_f, stdout_f) = run_train("f", &["--max-tokens", "8000", "--save-every", "512"], true);
    let rates_f: Vec<f64> = ticks_f.iter().filter_map(|l| extract_rate(l)).collect();
    append(
        "F default + --save-every 512 (8000 tokens) — AFTER the async-writer fix",
        &format!("{}\nfinal: {}", summarize_rates(&rates_f), stdout_f.trim()),
    );

    // G) control: the SAME 8000 tokens, no snapshot cadence at all — isolates
    // the boundary cost from the startup ramp (C/F include the ramp).
    let (ticks_g, stdout_g) = run_train("g", &["--max-tokens", "8000"], false);
    let rates_g: Vec<f64> = ticks_g.iter().filter_map(|l| extract_rate(l)).collect();
    append(
        "G default, NO --save-every (8000 tokens) — control for C/F",
        &format!("{}\nfinal: {}", summarize_rates(&rates_g), stdout_g.trim()),
    );

    // A) in-process: engine-setup cost (pipeline compilation). NOTE: this runs
    // under the TEST profile (unoptimized), so it is an upper bound; the
    // spawned runs above use the (optimized) target/release binary.
    let Some(gpu) = pollster::block_on(teen6::gpu::Gpu::try_new()) else {
        append("A engine setup", "no adapter; skipped");
        return;
    };
    let corpus = std::fs::read("shakespeare.txt").expect("corpus");
    let _ = corpus.len();
    let mut sm = teen6::u::SplitMix64::new(0x5EED6);
    let params = teen6::model::Params::new_deep_ssd_ex(
        512,
        64,
        1,
        teen6::matter::Rung::R0,
        false,
        false,
        false,
        16,
        &mut sm,
    );
    let mut exec = teen6::model::Exec::new(512, 14);
    exec.state = teen6::state_matter::StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; 512]; 1];
    let adam = teen6::model::AdamMoments::new(params.param_count());
    let mut rng = teen6::u::ChaCha8::from_u64_seed(0x5EED6 ^ 0x5A5A_5A5A_5A5A_5A5A);
    let t0 = Instant::now();
    let mut ge = teen6::gpu::deep_engine::DeepGpuEngine::new(gpu, &params, &exec, &adam, &mut rng, 1, 0);
    let setup = t0.elapsed().as_secs_f64();
    // one warm chunk (the first dispatches may JIT on the driver)
    let xy: Vec<(u8, u8)> = (0..1).map(|i| (corpus[i], corpus[i + 1])).collect();
    let t1 = Instant::now();
    let _ = ge.step_chunk(&xy, 1e-4, 1e-2, true, 1);
    let first_chunk = t1.elapsed().as_secs_f64();
    let t2 = Instant::now();
    let _ = ge.step_chunk(&xy, 1e-4, 1e-2, true, 2);
    let second_chunk = t2.elapsed().as_secs_f64();
    drop(ge);
    append(
        "A engine setup + first chunks (TEST profile, unoptimized host)",
        &format!("engine_setup={setup:.3}s first_chunk={first_chunk:.4}s second_chunk={second_chunk:.4}s"),
    );
}
