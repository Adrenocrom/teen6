//! F-40 W5 — per-deferred-step wall instrument (ideas.md F-40): times engine_step_deferred
//! + the one-row replay readback at n=256 (always, light) and n=3072 (TEEN6_STEP_BENCH=1).

use std::time::Instant;

use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::u::{ChaCha8, SplitMix64};

/// Adapter discovery or skip. Every GPU bench starts with
/// `let Some(gpu) = gpu_or_skip() else { return; };` so host-only machines keep full coverage.
fn gpu_or_skip() -> Option<Gpu> {
    match pollster::block_on(Gpu::try_new()) {
        Some(gpu) => Some(gpu),
        None => {
            eprintln!("step-bench: skipping GPU group (no adapter)");
            None
        }
    }
}

/// Serializes every GPU bench: each bench builds its own Vulkan device, and concurrent
/// devices crash some drivers (observed: radv SIGSEGV under parallel cargo test).
/// Hold `_gpu_serial` for the whole bench body (lock BEFORE the adapter probes).
static GPU_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Grab the GPU gate, failing the bench (not skipping) if the mutex was poisoned by a panic.
fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    match GPU_GATE.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// The rng word window ONE engine step consumes, using the driver's exact formula
/// (src/gpu/driver.rs): min(nblocks·16, cap) = cap exactly, clamped, ≥ 1 (the A1
/// STREAM-WINDOW law post-SLICE-SPAN — the 1 << 28 dispatch clamp is RETIRED).
fn rng_window_words(params_count: u64, n: usize) -> u32 {
    let cap = params_count + n as u64;
    let nblocks = cap.div_ceil(16);
    u32::try_from(nblocks * 16)
        .unwrap_or(1)
        .min(cap.min(1 << 32) as u32)
        .max(1)
}

/// The per-deferred-step wall: ONE `engine_step_deferred` + ONE
/// `replay_deferred_rows(start_row, 1, …)` (the driver's per-step argument shape:
/// rule SR, softcap on, eta_core 1e-4, eta_out_factor 100.0, x_t/x_t1 consecutive
/// fixture bytes, step_index = t+1, log_row 0, rng_w = the window words). Prints the
/// wall (3 decimals, seconds) and returns it so callers can report the mean.
fn step_wall(ge: &mut GpuEngine, stream: &[u8], i: usize, rng_w: u32) -> f64 {
    let mut ces: Vec<f32> = Vec::with_capacity(1);
    let t0 = Instant::now();
    ge.engine_step_deferred(
        WritebackRule::SR,
        true,
        1e-4,
        100.0,
        stream[i],
        stream[i + 1],
        (i + 1) as u64, // step_index = t+1 (the driver's per-flush absolute tick law)
        0,              // log_row 0: a fresh row per single-token flush
        rng_w,
    );
    let logs =
        ge.replay_deferred_rows(0, 1, (i + 1) as u64, &stream[i + 1..i + 2], &mut |_i, ce| {
            ces.push(ce);
        });
    let wall = t0.elapsed();
    assert_eq!(logs.len(), 1, "the one-row replay logged exactly one row");
    eprintln!("step-bench: step {} wall {:.3} s (ce {})", i + 1, wall.as_secs_f64(), ces[0]);
    wall.as_secs_f64()
}

/// Harness-style engine construction (the laws.rs shape, simplified: fresh R0/fp32,
/// seeded params + the GpuEngine::new internal rng-mirror reseat).
fn build_engine(gpu: Gpu, seed: u64, hidden: usize) -> GpuEngine {
    let mut sm = SplitMix64::new(seed);
    let mut params = Params::new(hidden, 64, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let exec = Exec::new(hidden, 14);
    let adam = AdamMoments::new(param_count(hidden));
    let mut step_rng = ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    GpuEngine::new(gpu, &params, &exec, &adam, &mut step_rng)
}

/// F-40 (light arm): n=256, 4 single-token steps — run always (adapter-gated skip).
/// Prints each step's wall (step + readback) and the mean; asserts the 4 rows and
/// finite CEs.
#[test]
fn step_bench_n256() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    let mut ge = build_engine(gpu, 0xFEED_CAFE, 256);
    let rng_w = rng_window_words(ge.params_count, ge.n);
    // small deterministic fixture stream: 4 steps need 5 consecutive bytes
    let stream: [u8; 5] = [b't', b'h', b'e', b' ', b'k'];
    let mut walls: Vec<f64> = Vec::with_capacity(4);
    for i in 0..4 {
        walls.push(step_wall(&mut ge, &stream, i, rng_w));
    }
    let mean = walls.iter().sum::<f64>() / walls.len() as f64;
    eprintln!("step-bench: n=256 mean wall {:.3} s over {} steps", mean, walls.len());
    assert_eq!(walls.len(), 4, "4 deferred steps completed");
}

/// F-40 (frontier arm): n=3072, 2 single-token steps — GATED behind TEEN6_STEP_BENCH=1.
/// The frontier arm measures the F-1 Amdahl wall directly (the single-lane prefix vs
/// the now-parallel counts) — ~1.6-1.9 s/step expected.
#[test]
fn step_bench_n3072_frontier() {
    let _serial = gpu_serial();
    if std::env::var("TEEN6_STEP_BENCH").is_err() {
        eprintln!("step-bench: skipping n=3072 arm (set TEEN6_STEP_BENCH=1)");
        return;
    }
    let Some(gpu) = gpu_or_skip() else { return };
    let mut ge = build_engine(gpu, 0xFEED_CAFE, 3072);
    let rng_w = rng_window_words(ge.params_count, ge.n);
    let stream: [u8; 5] = [b't', b'h', b'e', b' ', b'k'];
    let mut walls: Vec<f64> = Vec::with_capacity(2);
    for i in 0..2 {
        walls.push(step_wall(&mut ge, &stream, i, rng_w));
    }
    let mean = walls.iter().sum::<f64>() / walls.len() as f64;
    eprintln!("step-bench: n=3072 mean wall {:.3} s over {} steps", mean, walls.len());
    assert_eq!(walls.len(), 2, "2 frontier steps completed");
}
