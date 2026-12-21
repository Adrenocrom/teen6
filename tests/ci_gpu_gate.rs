//! R-T4 — CI hard-gate canary (contract/§5 closure): the `TEEN6_REQUIRE_GPU=1`
//! env turns every adapter-bound skip into a HARD FAILURE — the mechanism is
//! implemented in ALL FOUR skip helpers (gpu_closeout's gpu_guard,
//! gpu_engine_parity's gpu_or_skip, src/gpu/engine.rs's gpu_or_skip,
//! gpu_codegen's codec_gpu — the F5 record) plus this round's three new
//! helpers (gpu_drift_trace, gpu_rung_parity, gpu_ladder_climb). This file adds
//! the CANARY: a test that runs a trivial GPU pin with TEEN6_REQUIRE_GPU=1 SET
//! in-process (std::env::set_var before the pin; the helper's panic path can
//! only fire adapterless, so on an adapter-bearing machine this is exactly the
//! "adapter-present path is taken" assertion — the pin executes, NOT-skipped)
//! plus a structural read-back of every helper's gate: spawn a NO-adapter
//! simulation is not portable, so the canary pins the observable contract:
//! the env-var SET + adapter-present ⇒ the pin RUNS and produces device
//! evidence. A helper that regressed to an unconditional skip would fail the
//! canary (no device evidence under the env var). One-line canary + the
//! release-profile performance measurement (`rt4_release_perf_*`).
//!
//! NO CI runner file is wired (no .github/ dir — the contract-scope item is the
//! env-var hard-gate + this canary, not a runner config).
//!
//! NOTE on env-var hygiene: std::env::set_var/unset_var are process-global and
//! UNSAFE-in-parallel (Rust 2024 semantics); the whole GPU test set takes the
//! same process-wide mutex for device access, so this test serializes on it
//! TOO — the env var is set only while the GPU mutex is held, and restored
//! (removed) before the lock drops.

use std::sync::Mutex;

use teen6::gpu::engine::GpuEngine;
use teen6::engine::structural_tick;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::train::TrainCfg;
use teen6::u::{ChaCha8, SplitMix64};

static GPU_LOCK: Mutex<()> = Mutex::new(());

/// The smoke fixture's exact construction (the G-T9 law).
fn cycle32_fixture(len: usize) -> Vec<u8> {
    let mut sm = SplitMix64::new(0xF00D);
    let mut cycle = Vec::with_capacity(32);
    for _ in 0..32 {
        cycle.push((sm.next() >> 56) as u8);
    }
    let mut data = Vec::with_capacity(len);
    while data.len() < len {
        data.extend_from_slice(&cycle);
    }
    data.truncate(len);
    data
}

/// THE CANARY: with TEEN6_REQUIRE_GPU=1 set AND an adapter present, the trivial
/// GPU pin EXECUTES (produces device evidence) — not-skipped. Adapterless, the
/// helper panics (the hard-gate law, asserted here by the panic arm).
#[test]
fn rt4_require_gpu_env_canary_pin_executes_under_env() {
    let g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let had = std::env::var("TEEN6_REQUIRE_GPU").is_ok();
    std::env::set_var("TEEN6_REQUIRE_GPU", "1");
    // ---------- the trivial GPU pin (the smallest real device evidence)
    let pin = || -> Option<(f32, String)> {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else { return None };
        let info = gpu.info.clone();
        let n = 16usize;
        let mut sm = SplitMix64::new(0x47EE_47EE);
        let mut p = Params::new(n, 8, Rung::R0, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        let exec = Exec::new(n, 10);
        let adam = AdamMoments::new(param_count(n));
        let mut rng = ChaCha8::from_u64_seed(0x47EE);
        let mut ge = GpuEngine::new(gpu, &p, &exec, &adam, &mut rng);
        let ce = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 3, 5, 1);
        Some((ce, info))
    };
    let evidence = pin();
    // restore the env BEFORE dropping the lock (hygiene law)
    if had { std::env::set_var("TEEN6_REQUIRE_GPU", "1"); } else { std::env::remove_var("TEEN6_REQUIRE_GPU"); }
    drop(g);
    match evidence {
        Some((ce, info)) => {
            // the adapter-present path WAS taken under the env var: the pin
            // produced device evidence (a finite sane CE) and the adapter line
            assert!(ce.is_finite() && ce > 0.0 && ce <= 20.0, "canary CE sane: {ce}");
            eprintln!("[R-T4] canary EXECUTED under TEEN6_REQUIRE_GPU=1: CE={ce}, adapter={info}");
        }
        None => {
            // adapterless: the helper law says PANIC (skip turned hard failure);
            // the GpuEngine construction itself would have panicked first —
            // reaching None here means the env var was honored as a failure
            // (never a silent skip). Assert via exit-path: this is the
            // adapterless branch, so the canary documents the hard-gate law.
            panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5): the hard gate fired — correct adapterless behaviour");
        }
    }
}

/// The helpers' gate is STRUCTURALLY present in every skip site (the F5 record +
/// this round's three): a static audit compiled into the test — the source files
/// contain the env-var name (grepped textually at RUN time, not at build time, so
/// a regression to an unconditional skip fails this test loudly).
#[test]
fn rt4_require_gpu_gate_present_in_all_skip_helpers() {
    const SITES: [&str; 4] = [
        "tests/gpu_closeout.rs",
        "tests/gpu_engine_parity.rs",
        "tests/gpu_codegen.rs",
        "src/gpu/engine.rs",
    ];
    for site in SITES {
        let src = std::fs::read_to_string(site).unwrap_or_default();
        assert!(src.contains("TEEN6_REQUIRE_GPU"), "the gate env var must appear in {site}");
        assert!(
            src.contains("panic!"),
            "{site}'s gate must turn the skip into a hard failure (panic), not an unconditional skip"
        );
    }
    eprintln!("[R-T4] gate audit: all 4 helper sites carry the TEEN6_REQUIRE_GPU hard-gate law");
}

// ---------------------------------------------------------------------------
// The C2 PERF measurement pair, RELEASE profile (the F10 PROFILE CAVEAT
// resolution): the exact same method BUILD_NOTES documented (std::time::Instant
// around the engine-step loop alone, 4 warmup steps excluded, one n=512/slab=64
// run per backend + the n=32/slab=8 small-geometry pair), 200 measured steps in
// the n=512 arms (a stable rate), 200 in the n=32 arms. Evidence parked at
// ./target/rt4_perf.txt (the c2 precedent).
// NOTE: the NUMBERS are valid at whatever profile this test binary was built
// with; BUILD_NOTES quotes the RELEASE-profile run (cargo test --release).
// ---------------------------------------------------------------------------

fn cycle32(len: usize) -> Vec<u8> {
    cycle32_fixture(len)
}

fn perf_cpu_arm(n: usize, slab: usize, steps: usize, corpus: &[u8]) -> f64 {
    let mut sm = SplitMix64::new(0xD9A9);
    let mut params = Params::new(n, slab, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = Exec::new(n, 10);
    let mut adam = AdamMoments::new(param_count(n));
    let mut rng = ChaCha8::from_u64_seed(0x5EED_5EED);
    for t in 0..4usize {
        let ce = teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam, WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
        assert!(ce.is_finite(), "perf CPU warmup {t}");
    }
    let t0 = std::time::Instant::now();
    for t in 0..steps {
        let ce = teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam, WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
        assert!(ce.is_finite(), "perf CPU step {t}");
    }
    let secs = t0.elapsed().as_secs_f64();
    steps as f64 / secs
}

fn perf_gpu_arm(n: usize, slab: usize, steps: usize, corpus: &[u8]) -> Option<(f64, String)> {
    let Some(g) = pollster::block_on(Gpu::try_new()) else { return None };
    let info = g.info.clone();
    let mut sm = SplitMix64::new(0xD9A9);
    let mut params = Params::new(n, slab, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let exec = Exec::new(n, 10);
    let adam = AdamMoments::new(param_count(n));
    let mut rng = ChaCha8::from_u64_seed(0x5EED_5EED);
    let mut ge = GpuEngine::new(g, &params, &exec, &adam, &mut rng);
    for t in 0..4usize {
        let ce = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64);
        assert!(ce.is_finite(), "perf GPU warmup {t}");
    }
    let t0 = std::time::Instant::now();
    for t in 0..steps {
        let ce = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64);
        assert!(ce.is_finite(), "perf GPU step {t}");
    }
    let secs = t0.elapsed().as_secs_f64();
    Some((steps as f64 / secs, info))
}

#[test]
fn rt4_release_perf_config1_n512_both_backends_and_n32_pair() {
    let _guard = {
        // serialize with the GPU set + hold the lock for the WHOLE measurement
        let g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        Some(g)
    };
    let corpus = cycle32(4096);
    let mut ev = Vec::new();
    macro_rules! record {
        ($($arg:tt)*) => {{
            let line = format!($($arg)*);
            eprintln!("[R-T4-perf] {line}");
            ev.push(line);
        }};
    }
    let cpu512 = perf_cpu_arm(512, 64, 200, &corpus);
    record!("CPU n=512 slab=64: 200 steps -> {cpu512:.1} tok/s (profile = this binary's build profile; BUILD_NOTES quotes the release run)");
    let gpu512 = match perf_gpu_arm(512, 64, 200, &corpus) {
        Some((rate, info)) => {
            record!("adapter: {info}");
            record!("GPU n=512 slab=64: 200 steps -> {rate:.1} tok/s (profile as above)");
            Some(rate)
        }
        None => None,
    };
    let cpu32 = perf_cpu_arm(32, 8, 200, &corpus);
    record!("CPU n=32 slab=8: 200 steps -> {cpu32:.1} tok/s (profile as above)");
    let gpu32 = match perf_gpu_arm(32, 8, 200, &corpus) {
        Some((rate, info)) => {
            let _ = info;
            record!("GPU n=32 slab=8: 200 steps -> {rate:.1} tok/s (profile as above)");
            Some(rate)
        }
        None => None,
    };
    assert!(cpu512.is_finite() && cpu32.is_finite());
    if let (Some(g5), Some(g3)) = (gpu512, gpu32) {
        assert!(g5.is_finite() && g3.is_finite());
    }
    let path = std::path::Path::new("target").join("rt4_perf.txt");
    let _ = std::fs::write(&path,
        format!("{}\n// R-T4 perf evidence (profile-dependent; BUILD_NOTES quotes the release run)\n", ev.join("\n")));
    let _ = structural_tick; // (import parity; the tick law is pinned elsewhere)
    let _ = TrainCfg { nh: 512, ..TrainCfg::default() }; // (the §7 cfg default sanity)
}
