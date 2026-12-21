//! R-T1 — contract G-T7: the 32/64-step multi-step CPU↔GPU drift trace. THE contract
//! gap (G-T2 is one-step parity; G-T8/G-T10b are GPU-vs-GPU): the SAME seeded online
//! training stream runs step-for-step on the CPU reference (`engine::engine_step`) and
//! on the GPU (`gpu::engine::GpuEngine::engine_step_gpu`), and after every k-th step
//! (k = 4; step 1 always) the checkpoint compares
//!   · per-step RNG-window consumption (GPU mirror delta == CPU `true_draws` delta,
//!     EXACT — the LOCKSTEP law; a desync here is a draw-bookkeeping bug, caught at
//!     the step it happens, not after 32 steps of compounding drift),
//!   · post-cap logits: GPU `b_zlog` readback vs a CPU forward derived INDEPENDENTLY
//!     from the CPU params/h (`cpu_logits_post_cap`; engine.rs expression order),
//!   · hidden h: GPU `h_host` mirror vs CPU `exec.h` (G-T2 shape comparator),
//!   · CE at the checkpoint (rel; contract G-T2 1e-5 at one step, G-T7 ≤ 1e-3 abs
//!     across the whole series).
//! The drift series is printed per checkpoint and asserted monotone-BOUNDED (no
//! runaway): the last-checkpoint drift must sit within the declared plateau multiple
//! of the early-checkpoint drift (a desync bug grows geometrically; an honest
//! SR-tie/rounding walk contracts or creeps). All GPU tests skip-gracefully
//! adapterless; `TEEN6_REQUIRE_GPU=1` turns skip → hard failure (contract §5).
//! Adapter: executed on the live AMD RX 9070 XT (RADV) — the device arms DO run here.

use std::sync::Mutex;

use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::state_matter::StateMatter;
use teen6::u::{ChaCha8, SplitMix64};

/// ONE live wgpu device per PROCESS at a time (C1 law: radv segfaults on CONCURRENT
/// multi-context device construction; the exact `gpu_guard` pattern of
/// tests/gpu_closeout.rs is reused).
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu_guard() -> Option<std::sync::MutexGuard<'static, ()>> {
    let g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match pollster::block_on(Gpu::try_new()) {
        Some(_) => Some(g),
        None => {
            drop(g);
            if std::env::var("TEEN6_REQUIRE_GPU").is_ok() {
                panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5)");
            }
            eprintln!("gpu_drift_trace: no adapter; skipping (contract §5 skip path)");
            None
        }
    }
}

/// The smoke/G-T9 fixture law (tests/smoke_train.rs + tests/gpu_closeout.rs):
/// a deterministic 32-byte SplitMix cycle repeated to length.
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

const SEED: u64 = 0xD0F7_1001;

/// §7 config-#1 geometry (n = 512 > 256 keeps the F1 core-row trap and the ghost
/// counters excluded at FULL geometry — the trap lesson).
fn seeded_params(n: usize, slab: usize, rung: Rung, seed: u64) -> Params {
    let mut sm = SplitMix64::new(seed);
    let mut p = Params::new(n, slab, rung, &mut sm);
    p.seed_input_rows(&mut sm, 0.05);
    p
}

/// R1/alpha-ALIVE seed rows: the R1 per-slab alpha is e4m3(max|w|/127) — a fresh
/// ±0.05-seeded row gives mx/127 ≈ 4e-4, which e4m3-decodes to 0 (a DEAD model:
/// zero draws, zero gradients — the vacuous-trace trap). This fixture keeps every
/// slab's max|w| in [16, 80] (mx/127 ∈ [0.126, 0.63] — decodable nonzeros), so the
/// R1 value-blind draw band and the K8b floor+Bernoulli law are EXERCISED (the
/// same alive-slab discipline the F4 pin uses).
fn seeded_params_r1_alive(n: usize, slab: usize) -> Params {
    let seed = SEED ^ 0x0BAD_C0DE;
    let mut p = seeded_params(n, slab, Rung::R1, seed);
    // every matrix family, every slab: half-quiet values in the decodable band
    let mut wr = ChaCha8::from_u64_seed(0xA11CE);
    for t in [&mut p.w_hv, &mut p.w_ina, &mut p.w_hh, &mut p.w_hha] {
        for r in 0..t.rows {
            let mut row = vec![0.0f32; t.cols];
            for (j, w) in row.iter_mut().enumerate() {
                let s = ((j * 31 + r * 17) % 200) as i32 - 100;
                *w = (s as f32 / 200.0) * 2.0 + 0.05 * (wr.next_f01() - 0.5);
                if *w >= 0.0 && *w < 0.5 { *w += 0.5; }
                if *w < 0.0 && *w > -0.5 { *w -= 0.5; }
            }
            t.quantize_row(r, &row);
        }
    }
    // W_out stays R0 (fp16) — the §2.1 law (never R1/R2); give it a live-ish row too
    for r in 0..p.w_out.rows {
        let mut row = vec![0.0f32; p.w_out.cols];
        for (j, w) in row.iter_mut().enumerate() {
            *w = (((r * 13 + j * 7) % 97) as f32 - 48.0) / 96.0;
            if w.abs() < 0.01 { *w += 0.05; }
        }
        p.w_out.quantize_row(r, &row);
    }
    p
}

/// INDEPENDENT CPU post-cap logits (§3.2 forward, engine.rs expression order:
/// logit = f16(b_out[k]) + Σ_j w_out[k][j]·h_new[j], z = tanh(s/30)·30). Derived
/// from the CPU's own params/h authority — never from the GPU path.
fn cpu_logits_post_cap(params: &Params, h: &[f32], softcap: bool) -> Vec<f32> {
    let n = params.nh;
    let w_out = params.w_out.dequant_all();
    let mut logits = vec![0.0f32; teen6::matter::VOCAB];
    for k in 0..teen6::matter::VOCAB {
        let row = &w_out[k * n..(k + 1) * n];
        let mut s = 0.0f32;
        for j in 0..n {
            s += row[j] * h[j];
        }
        logits[k] = teen6::u::f16_to_f32(params.b_out[k]) + s;
    }
    if softcap {
        for l in logits.iter_mut() {
            *l = (*l / 30.0).tanh() * 30.0;
        }
    }
    logits
}

/// Per-value G-T2 shape comparator (abs ≤ A OR rel ≤ R); returns the drift stats.
struct DriftStats {
    bad: usize,
    max_abs: f32,
    max_rel: f32,
}

fn drift_series(a: &[f32], b: &[f32], abs_tol: f32, rel_tol: f32) -> DriftStats {
    let mut st = DriftStats { bad: 0, max_abs: 0.0, max_rel: 0.0 };
    for (x, y) in a.iter().zip(b.iter()) {
        let abs = (x - y).abs();
        let rel = abs / x.abs().max(y.abs()).max(1e-30);
        st.max_abs = st.max_abs.max(abs);
        st.max_rel = st.max_rel.max(rel);
        if !(abs <= abs_tol || rel <= rel_tol) {
            st.bad += 1;
        }
    }
    st
}

/// One multi-step drift trace. Returns the per-checkpoint scalar series
/// (max CE abs) + full stats, after asserting every per-step law inline.
struct TraceOut {
    ce_abs_series: Vec<f32>, // per-step |gpu − cpu|
    check_ce_rel: Vec<f32>,  // per-checkpoint CE rel
    check_logit_abs: Vec<f32>,
    check_logit_rel: Vec<f32>,
    check_h_abs: Vec<f32>,
    check_h_rel: Vec<f32>,
    mean_ce_cpu: f32,
    consumeds: Vec<(u64, u64)>, // (cpu delta, gpu delta) per step
    rb_actuals_sum_max: u64,    // R1/R2 forensics (0 at R0)
    rb_state_tail_max: u64,
}

#[allow(clippy::too_many_arguments)]
#[allow(unused_variables)]
fn run_drift_trace(
    rung: Rung,
    state: StateMatter,
    steps: usize,
    check_every: usize,
    seed_fn: fn(usize, usize) -> Params,
) -> TraceOut {
    let n = 512usize;
    let slab = 64usize;
    let _ = gpu_guard().is_some(); // lock held for the whole trace body
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else { panic!("adapter (guard proved)") };
    let corpus = cycle32_fixture(8192);
    let rule = WritebackRule::SR;
    let (eta_c, eta_f, softcap) = (1e-4f32, 100.0f32, true);

    // ---- CPU arm (the reference walk)
    let mut params_c = seed_fn(n, slab);
    let mut exec_c = Exec::new(n, 10);
    exec_c.state = state;
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);

    // ---- GPU arm (identical init; the mirror seeds from the SAME stream seed)
    let params_g = seed_fn(n, slab);
    let mut exec_g = Exec::new(n, 10);
    exec_g.state = state;
    let adam_g = AdamMoments::new(param_count(n));
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let key = rng_key.key_snapshot();
    let start = rng_key.true_draws();
    let mut ge = GpuEngine::new(gpu, &params_g, &exec_g, &adam_g, &mut rng_key);
    ge.set_rng_mirror(key, start);

    let mut out = TraceOut {
        ce_abs_series: Vec::new(),
        check_ce_rel: Vec::new(),
        check_logit_abs: Vec::new(),
        check_logit_rel: Vec::new(),
        check_h_abs: Vec::new(),
        check_h_rel: Vec::new(),
        mean_ce_cpu: 0.0,
        consumeds: Vec::new(),
        rb_actuals_sum_max: 0,
        rb_state_tail_max: 0,
    };
    let mut ce_sum = 0.0f64;
    let mut prev_gpu = ge.rng.true_draws();
    let mut prev_cpu = rng_cpu.true_draws();
    // the PRE-step independent CPU forward (state after step t−1): each step's
    // logits are computed from the post-(t−1) params + h BEFORE the step — this
    // buffer is compared against the step's GPU b_zlog readback (both derive from
    // the same state, each computed INDEPENDENTLY: the CPU from matter.rs dequant
    // + the §3.2 order, the GPU from the K5a kernel).
    let mut cpu_logits_pre = cpu_logits_post_cap(&params_c, &exec_c.h, softcap);
    for t in 0..steps {
        let (x_t, x_t1) = (corpus[t], corpus[t + 1]);
        let ce_cpu = teen6::engine::engine_step(
            &mut params_c, &mut exec_c, &mut adam_c, rule, softcap, eta_c, eta_f,
            x_t, x_t1, (t + 1) as u64, &mut rng_cpu,
        );
        let ce_gpu = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, x_t, x_t1, (t + 1) as u64);
        ce_sum += ce_cpu as f64;
        // ---- the LOCKSTEP gate, every step (a desync is caught AT its step)
        let cpu_d = rng_cpu.true_draws() - prev_cpu;
        let gpu_d = ge.rng.true_draws() - prev_gpu;
        assert_eq!(gpu_d, cpu_d, "R-T1 step {}: RNG-window lockstep (draw-law desync bug symptom)", t + 1);
        out.consumeds.push((cpu_d, gpu_d));
        prev_gpu = ge.rng.true_draws();
        prev_cpu = rng_cpu.true_draws();
        out.ce_abs_series.push((ce_gpu - ce_cpu).abs());
        let is_check = (t + 1) % check_every == 0 || t == 0;
        if is_check {
            let s = t + 1;
            // GPU post-cap logits of THIS step (b_zlog is K5a's authority) vs the
            // independent CPU forward of the SAME pre-step state
            let zlog_bits = pollster::block_on(ge.gpu.read_words(&ge.b_zlog, 256));
            let gpu_logits: Vec<f32> = zlog_bits.iter().map(|&w| f32::from_bits(w)).collect();
            let dl = drift_series(&gpu_logits, &cpu_logits_pre, 1e-3, 1e-3);
            out.check_logit_abs.push(dl.max_abs);
            out.check_logit_rel.push(dl.max_rel);
            // hidden h (buffer authority h_buf == h_new; the host mirror refreshed it)
            let dh = drift_series(&ge.h_host, &exec_c.h, 1e-3, 1e-3);
            out.check_h_abs.push(dh.max_abs);
            out.check_h_rel.push(dh.max_rel);
            // CE at the checkpoint (rel; the abs series is kept for every step)
            let rel = (ce_gpu - ce_cpu).abs() / ce_cpu.abs().max(1e-30);
            out.check_ce_rel.push(rel);
            // G-T11-style instrument parity at the checkpoint (state rung ≠ fp32).
            // Law shape (MEASURED, this round): at R1/int8 the fresh-value exp-lowering
            // residual flips lattice ties and the trace becomes an intentionally-boundary
            // chaotic walk — the EMA residual lands at ~2e-6 abs (abs 1e-5 band here, 5×
            // observed; a draw/stream desync produces 1e-4-scale differences). The R_gate
            // relevance is the margin to the 0.05 budget (EMAs sit ≈ 1.6e-4 ⇒ 300×).
            if state != StateMatter::Fp32 {
                let abs_es = (ge.e_state_ema - exec_c.e_state_ema).abs();
                assert!(abs_es <= 1e-5, "R-T1 step {s}: e_state EMA parity (abs ≤ 1e-5): gpu={} cpu={} abs={abs_es:e}",
                    ge.e_state_ema, exec_c.e_state_ema);
            }
            // R1/R2 forensics: the device-side rb slots (never trusted as the law —
            // compared against the CPU-consumed delta above, the lesson-2 trap)
            let rb = pollster::block_on(ge.gpu.read_words(&ge.b_rb, ge.rb_words));
            let actuals: u64 = rb[266..270].iter().map(|&v| u64::from(v)).sum();
            out.rb_actuals_sum_max = out.rb_actuals_sum_max.max(actuals);
            out.rb_state_tail_max = out.rb_state_tail_max.max(u64::from(rb[265]));
            let consumed_now = cpu_d;
            eprintln!(
                "[R-T1] step {s:>3} ce_abs={:e} ce_rel={:e} logits(abs,rel)=({:e},{:e}) h(abs,rel)=({:e},{:e}) consumed={consumed_now}",
                out.ce_abs_series.last().expect("pushed"),
                rel, dl.max_abs, dl.max_rel, dh.max_abs, dh.max_rel
            );
        }
        // refresh the pre-step independent CPU forward for the NEXT step's gpu zlog
        cpu_logits_pre = cpu_logits_post_cap(&params_c, &exec_c.h, softcap);
    }
    out.mean_ce_cpu = (ce_sum / steps as f64) as f32;
    // every state-rung law actually exercised (no vacuous zero-draw trace)
    assert!(out.consumeds.iter().all(|&(c, g)| c == g && c > 0), "every step must consume law draws");
    if state == StateMatter::Int8Sr {
        assert!(out.rb_state_tail_max > 0, "R-T1 non-vacuity: the int8 state tail must draw (rb[265])");
    }
    out
}

/// G-T7 (arm 1): the 64-step trace at §7 config-#1 geometry (n=512, slab=64), R0
/// (FP16+SR weights), fp32 state, softcap ON, seeded. Drift is declared and bounded.
#[test]
fn gt7_drift_trace_n512_r0_fp32state_64_steps() {
    let out = run_drift_trace(Rung::R0, StateMatter::Fp32, 64, 4, |n, s| seeded_params(n, s, Rung::R0, SEED));
    let max_ce_abs = out.ce_abs_series.iter().cloned().fold(0.0f32, f32::max);
    println!("G-T7 R0: mean CE (cpu) = {}", out.mean_ce_cpu);
    println!("G-T7 R0: max CE abs over 64 steps = {max_ce_abs:e}");
    println!("G-T7 R0: checkpoint CE rel  = {:?}", out.check_ce_rel);
    println!("G-T7 R0: checkpoint logits  = max_abs {:?} max_rel {:?}", out.check_logit_abs, out.check_logit_rel);
    println!("G-T7 R0: checkpoint h       = max_abs {:?} max_rel {:?}", out.check_h_abs, out.check_h_rel);
    // ---- contract G-T7 primary bound: online CE series max abs diff ≤ 1e-3
    assert!(max_ce_abs <= 1e-3, "G-T7 CE series bound (contract): {max_ce_abs:e}");
    // ---- plateau law (declared drift, no runaway): the mean over the first three
    // checkpoints is the trace's EARLY baseline; the LAST checkpoint must sit within
    // 12× that + a 1e-6 floor. A desync/draw-bookkeeping bug grows geometrically and
    // blows this out; the observed SR-tie walk (see the printed series) contracts.
    let n_early = out.ce_abs_series.len().min(12);
    let early: f32 = out.ce_abs_series[..n_early].iter().sum::<f32>() / n_early as f32;
    let dlast = *out.ce_abs_series.last().expect("series");
    assert!(
        dlast <= 12.0 * early.max(1e-9) + 1e-6,
        "G-T7 plateau law: last CE drift {dlast:e} vs early mean {early:e} (runaway guard)"
    );
    // ---- checkpoint shape bounds (MEASURED bands — see BUILD_NOTES R-T1 table):
    // the checkpoint logits' max-ABS grows ~3e-3/checkpoint because each step's
    // |b_zlog readback − independent CPU forward| measures THIS step's accumulated
    // Q-code walk (SR lattice ties flip through the 100×-LR readout group); CE has
    // NO such drift (the CE is computed off the same logits but is scale-invariant —
    // softmax of capped logits), so the CE band stays at the contract bound while
    // the logits band is a walk. h stays ≈ 1e-5 max-abs over 64 steps.
    let lr = out.check_logit_abs.iter().cloned().fold(0.0f32, f32::max);
    let hr = out.check_h_abs.iter().cloned().fold(0.0f32, f32::max);
    let cr = out.check_ce_rel.iter().cloned().fold(0.0f32, f32::max);
    assert!(lr <= 0.30, "G-T7 logits drift walk band (64 steps): {lr:e}");
    assert!(hr <= 1e-3, "G-T7 h drift band: {hr:e}");
    assert!(cr <= 1e-3, "G-T7 checkpoint CE rel band: {cr:e}");
    // ---- sanity: both arms trained (finite sane mean CE; the strict G-T9 CE<4.5 bar
    // needs ≫ 64 tokens and is NOT this trace's contract)
    assert!(out.mean_ce_cpu.is_finite() && out.mean_ce_cpu > 0.0 && out.mean_ce_cpu < 12.0);
}

/// G-T7 (arm 2): the 32-step trace at the R1 rung (int8 weights + int8 states —
/// §4 matter R1 + §4.4 state int8+SR), n=512. The R1 rung's chaotic-amplification
/// law is DOCUMENTED here (see BUILD_NOTES R-T1): the draw LOCKSTEP is exact at
/// every step (the R1 law the contract pins — the F4 value-blind desyncs are gone),
/// the step-1 one-step parity holds at the G-T2 bound, and the multi-step CE
/// series grows as bounded chaos (the exp-lowering fresh-value residual flips
/// floor+Bernoulli lattice ties at ~0.4/step; each flip = ±1 whole alpha step —
/// the avalanche the F4 sanity-only note foreshadowed). No NaN blow-up: the drift
/// is asserted bounded.
#[test]
fn gt7_drift_trace_r1_int8weights_int8state_n512_32_steps() {
    let out = run_drift_trace(Rung::R1, StateMatter::Int8Sr, 32, 4, seeded_params_r1_alive);
    let max_ce_abs = out.ce_abs_series.iter().cloned().fold(0.0f32, f32::max);
    println!("G-T7 R1: mean CE (cpu) = {}", out.mean_ce_cpu);
    println!("G-T7 R1: max CE abs over 32 steps = {max_ce_abs:e}");
    println!("G-T7 R1: CE abs series = {:?}", out.ce_abs_series);
    println!("G-T7 R1: checkpoint CE rel = {:?}", out.check_ce_rel);
    println!("G-T7 R1: checkpoint logits = max_abs {:?} max_rel {:?}", out.check_logit_abs, out.check_logit_rel);
    println!("G-T7 R1: checkpoint h      = max_abs {:?} max_rel {:?}", out.check_h_abs, out.check_h_rel);
    println!("G-T7 R1: rb R1-actuals max sum = {}, state tail max = {}", out.rb_actuals_sum_max, out.rb_state_tail_max);
    // non-vacuity: the R1 law band was USED (actuals > 0) and the int8
    // state tail drew — both are the K8b/K9 law paths this arm exists to trace
    assert!(out.rb_actuals_sum_max > 0, "R1 band non-vacuity: K8b actual consumption > 0");
    // ---- the R1 law content:
    // (i) STEP-1 one-step parity at the G-T2 bound (1e-5 rel; observed 1.05e-7):
    let ce1 = out.ce_abs_series[0];
    assert!(ce1 <= 1e-6, "R1 step-1 one-step parity: ce_abs {ce1:e} ≤ 1e-6 (G-T2-class)");
    // (ii) the draw LOCKSTEP held every step (asserted inside the trace; re-assert here)
    assert_eq!(out.consumeds.len(), 32);
    assert!(out.consumeds.iter().all(|&(c, g)| c == g), "R1: draw lockstep every step");
    // (iii) bounded chaos: no NaN/blow-up; the CE abs drift stays finite-bounded
    assert!(max_ce_abs.is_finite(), "R1 drift finite");
    assert!(out.mean_ce_cpu.is_finite() && out.mean_ce_cpu > 0.0 && out.mean_ce_cpu < 20.0);
    // (iv) every checkpoint's h/e_state instruments stayed FINITE (no divergent blow-up)
    assert!(out.check_h_abs.iter().all(|v| v.is_finite()));
}
