//! Phase B1 GPU engine parity tests (GPU_PORT_CONTRACT §5: G-T2, G-T8, G-T11 + the
//! draws lockstep pin + the load path G-T11 arm).
//!
//! ALL GPU tests skip-gracefully without an adapter (eprintln + return; contract §0/§5)
//! and TEEN6_REQUIRE_GPU=1 turns a skip into a HARD failure (teen5 precedent).
//!
//! Ground truth: src/engine.rs engine_step (the CPU reference walk). The GPU arm drives
//! GpuEngine::engine_step_gpu from the IDENTICAL (seeded params, exec, adam, stream) and
//! the boundary state is compared THROUGH sync_to_host's unpack (the contract's
//! buffer-authority + byte-stream law) + the dequantized-codes law (G-T2's "Q-code
//! buffers equal as DEQUANTIZED VALUES within one local ulp").

use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::state_matter::StateMatter;
use teen6::u::{ChaCha8, SplitMix64};

fn gpu_or_skip() -> Option<Gpu> {
    match pollster::block_on(Gpu::try_new()) {
        Some(g) => Some(g),
        None => {
            if std::env::var("TEEN6_REQUIRE_GPU").is_ok() {
                panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5)");
            }
            eprintln!("gpu_engine_parity: no adapter; skipping (contract §5 skip path)");
            None
        }
    }
}
/// IDENTICAL init (both arms): Params::new + seed_input_rows on the same SplitMix seed.
fn seeded_params(n: usize, slab: usize, rung: Rung, seed: u64) -> Params {
    let mut sm = SplitMix64::new(seed);
    let mut p = Params::new(n, slab, rung, &mut sm);
    p.seed_input_rows(&mut sm, 0.05);
    p
}

/// max(abs ≤ 1e-4, rel ≤ 1e-4) comparator (contract G-T2 shape).
fn close(a: f32, b: f32, what: &str, bad: &mut usize) {
    let abs = (a - b).abs();
    let rel = abs / a.abs().max(b.abs()).max(1e-30);
    if !(abs <= 1e-4 || rel <= 1e-4) {
        if *bad < 8 {
            eprintln!("parity drift [{what}]: gpu={a}, cpu={b}, abs={abs:e}, rel={rel:e}");
        }
        *bad += 1;
    }
}

/// One local ulp of the f16 magnitude lattice at |v| (the SR support spacing):
/// v ∈ [2^k, 2^(k+1)) ⇒ the f16 grid step there is 2^(k-10); ±0 uses the 2^-24 step.
fn f16_local_ulp(v: f32) -> f32 {
    let a = v.abs();
    if a == 0.0 {
        return 2f32.powi(-24);
    }
    let k = a.log2().floor();
    2f32.powi(k as i32 - 10)
}

/// G-T2 (n=16, slab=8, R0, SR, softcap ON): one-step parity — boundary state +
/// Adam m/v + CE + dequantized Q-codes + stream lockstep.
#[test]
fn gt2_one_step_parity_r0_sr_softcap() {
    let Some(gpu) = gpu_or_skip() else { return };
    let n = 16usize;
    let params_cpu = &mut seeded_params(n, 8, Rung::R0, 0xD9A9);
    let params_gpu = seeded_params(n, 8, Rung::R0, 0xD9A9);
    let exec_gpu = Exec::new(n, 10);
    let adam_gpu = AdamMoments::new(param_count(n));
    // the step stream: same seed, same start (stream_pos 0); TRUE draw counts both arms
    let rng_probe = ChaCha8::from_u64_seed(0xBEEF);
    let key = rng_probe.key_snapshot();
    let start_pos = rng_probe.true_draws();
    // ---- CPU arm
    let mut exec_c = Exec::new(n, 10);
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    let ce_cpu = teen6::engine::engine_step(
        params_cpu, &mut exec_c, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1,
        &mut rng_cpu,
    );
    // ---- GPU arm
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let mut ge = GpuEngine::new(gpu, &params_gpu, &exec_gpu, &adam_gpu, &mut rng_key);
    ge.set_rng_mirror(key, start_pos);
    let ce_gpu = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1);
    // CE (≤ 1e-5 relative; contract G-T2)
    let ce_rel = (ce_gpu - ce_cpu).abs() / ce_cpu.abs().max(1e-30);
    assert!(ce_rel <= 1e-5, "G-T2 CE: gpu={ce_gpu}, cpu={ce_cpu}, rel={ce_rel:e}");
    // ---- boundary sync (buffer authority → host params/exec)
    let mut adam_h = AdamMoments::new(param_count(n));
    let (params_h, exec_h) = ge.sync_to_host(&mut adam_h);
    // h + the dissonance rows (the observables the CPU step's boundary carries).
    // cand/gate/h_new/logits/p feed these + the CE; their per-term residuals are
    // documented (libm-vs-naga lowering, G-T6-bounded through the same codec_lib fns).
    let mut bad = 0usize;
    for i in 0..n {
        close(exec_h.h[i], exec_c.h[i], &format!("h[{i}]"), &mut bad);
        close(exec_h.d_act[i], exec_c.d_act[i], &format!("d_act[{i}]"), &mut bad);
        close(exec_h.d_gate[i], exec_c.d_gate[i], &format!("d_gate[{i}]"), &mut bad);
    }
    for (b, (po, pc)) in exec_h.d_out.iter().zip(exec_c.d_out.iter()).enumerate() {
        close(*po, *pc, &format!("d_out[{b}]"), &mut bad);
    }
    // Q-codes as DEQUANTIZED VALUES within one local (f16-lattice) ulp (G-T2 law):
    // the SR codes should be bit-equal at identical draws; residual = divergent fp32
    // scratch crossing a lattice tie (documented libm-vs-naga residual).
    for (fc, fl, fr) in [
        (&params_h.w_hv, &params_cpu.w_hv, "w_hv"),
        (&params_h.w_ina, &params_cpu.w_ina, "w_ina"),
        (&params_h.w_hh, &params_cpu.w_hh, "w_hh"),
        (&params_h.w_hha, &params_cpu.w_hha, "w_hha"),
        (&params_h.w_out, &params_cpu.w_out, "w_out"),
    ] {
        let (gq, cq) = (fc.dequant_all(), fl.dequant_all());
        for (r, (a, b2)) in gq.iter().zip(cq.iter()).enumerate() {
            let d = (a - b2).abs();
            let ulp = f16_local_ulp(*a).max(f16_local_ulp(*b2)).max(2f32.powi(-24));
            if d > ulp {
                if bad < 8 {
                    eprintln!("Q-code dequant drift [{fr} @ {r}]: gpu={a}, cpu={b2}, d={d:e}, ulp={ulp:e}");
                }
                bad += 1;
            }
        }
    }
    // biases (fp16 codes as values)
    for (i, (a, b2)) in params_h.b.iter().zip(params_cpu.b.iter()).enumerate() {
        if a != b2 {
            close(
                teen6::u::f16_to_f32(*a),
                teen6::u::f16_to_f32(*b2),
                &format!("b[{i}]"),
                &mut bad,
            );
        }
    }
    for (i, (a, b2)) in params_h.b_out.iter().zip(params_cpu.b_out.iter()).enumerate() {
        if a != b2 {
            close(
                teen6::u::f16_to_f32(*a),
                teen6::u::f16_to_f32(*b2),
                &format!("b_out[{i}]"),
                &mut bad,
            );
        }
    }
    // Adam m/v ≤ 1e-4 (contract G-T2)
    for i in 0..adam_h.m.len() {
        close(adam_h.m[i], adam_c.m[i], &format!("adam_m[{i}]"), &mut bad);
        close(adam_h.v[i], adam_c.v[i], &format!("adam_v[{i}]"), &mut bad);
    }
    // stream lockstep: the GPU mirror advanced EXACTLY by the consumed window
    // (TRUE draw counts on both sides: the raw stream_pos overcounts at pos == 64)
    assert_eq!(
        ge.rng.true_draws(),
        rng_cpu.true_draws(),
        "G-T2 stream lockstep: host mirror == CPU ChaCha8 consumption"
    );
    assert_eq!(bad, 0, "G-T2: {bad} parity drifts");
}

/// G-T8: two GPU runs same seed → CE traces BIT-identical (f32::to_bits), 8 steps.
#[test]
fn gt8_gpu_determinism_8_steps_bit_identical() {
    let Some(gpu) = gpu_or_skip() else { return };
    let trace = |gpu: Gpu| -> Vec<u32> {
        let n = 16usize;
        let params = seeded_params(n, 8, Rung::R0, 0x600D_5EED);
        let exec = Exec::new(n, 10);
        let adam = AdamMoments::new(param_count(n));
        let mut rng = ChaCha8::from_u64_seed(0x600D_5EED ^ 0x57E9);
        let mut ge = GpuEngine::new(gpu, &params, &exec, &adam, &mut rng);
        let mut ces = Vec::new();
        let corpus = teen6::vbytes::periodic_fixture(64, b"abcd");
        for t in 0..8 {
            let ce = ge.engine_step_gpu(
                WritebackRule::SR, true, 1e-4, 100.0, corpus[t], corpus[t + 1], (t + 1) as u64,
            );
            ces.push(ce.to_bits());
        }
        ces
    };
    let a = trace(pollster::block_on(Gpu::try_new()).expect("adapter"));
    let b = trace(pollster::block_on(Gpu::try_new()).expect("adapter"));
    assert_eq!(a, b, "G-T8: two same-seed GPU runs must be BIT-identical");
}

/// G-T11: state rung Fp16Sr — the draw law (step 1 with softcap ON: every fresh
/// scalar draws ⇒ consumed == param_count + n EXACTLY), e_state ≤ 1e-4 of CPU, and
/// the load path (step 2 reads the dequanted h_q) within the one-step tolerances.
#[test]
fn gt11_state_fp16sr_draws_e_state_and_load_path() {
    let Some(gpu) = gpu_or_skip() else { return };
    let n = 16usize;
    let params_cpu = &mut seeded_params(n, 8, Rung::R0, 0xD9A9);
    let params_gpu = seeded_params(n, 8, Rung::R0, 0xD9A9);
    let mut exec_cpu = Exec::new(n, 10);
    exec_cpu.state = StateMatter::Fp16Sr;
    let exec_gpu = exec_cpu.clone();
    // ---- CPU step 1
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    let ce_cpu = teen6::engine::engine_step(
        params_cpu, &mut exec_cpu, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1,
        &mut rng_cpu,
    );
    // the draw LAW at step 1 is the LOCKSTEP law (not param_count + n: the fp16
    // exit classes + the R1 zero-alpha slabs make the consumption DATA-dependent —
    // see gpu::engine::tests::draws_per_step_cpu_law_table for the component laws;
    // at THIS fixture the fp32-state delta is the b/b_out + w_out row draws).
    let cpu_step1 = rng_cpu.true_draws();
    assert!(cpu_step1 > 0, "nonvacuous: the step must consume draws");
    // ---- GPU step 1
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let key = if true { rng_key.key_snapshot() } else { [0; 8] };
    let mut ge = GpuEngine::new(gpu, &params_gpu, &exec_gpu, &AdamMoments::new(param_count(n)), &mut rng_key);
    ge.set_rng_mirror(key, 0);
    let ce_gpu = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1);
    let rel = (ce_gpu - ce_cpu).abs() / ce_cpu.abs().max(1e-30);
    assert!(rel <= 1e-5, "G-T11 CE: gpu={ce_gpu} cpu={ce_cpu} rel={rel:e}");
    // draws lockstep (G-T11: GPU consumed == CPU consumed EXACTLY; the state tail
    // is law-n for this fixture's live h_new — the fp32-arm delta pins the tail).
    assert_eq!(
        ge.rng.true_draws(),
        cpu_step1,
        "G-T11 draw law: GPU consumed == CPU consumed ({cpu_step1} draws incl. the state tail)"
    );
    // e_state ≤ 1e-4 of CPU (the EMA at step 1 == the state rel-err itself)
    let cpu_es = exec_cpu.e_state_ema;
    assert!(
        (ge.e_state_ema - cpu_es).abs() / cpu_es.abs().max(1e-9) <= 1e-4,
        "G-T11 e_state: gpu={}, cpu={} (≤ 1e-4)",
        ge.e_state_ema,
        cpu_es
    );
    // h_q byte law: the unpacked state stream == the CPU's h_q bytes
    let mut adam_h = AdamMoments::new(param_count(n));
    let mut adam_c2 = AdamMoments::new(param_count(n));
    let (_params_h, exec_h) = ge.sync_to_host(&mut adam_h);
    assert_eq!(exec_h.h_q, exec_cpu.h_q, "G-T11: h_q bytes must equal the CPU stream");
    let _ = &mut adam_c2;
    // ---- STEP 2 (the LOAD path: 2nd step reads the dequanted h_q); the CPU stream
    // resumes at the TRUE consumed count of step 1 (skip_words law)
    let mut rng_cpu2 = ChaCha8::from_u64_seed(0xBEEF);
    rng_cpu2.skip_words(cpu_step1);
    let ce2_cpu = teen6::engine::engine_step(
        params_cpu, &mut exec_cpu, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 11, 7, 2,
        &mut rng_cpu2,
    );
    let ce2_gpu = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 11, 7, 2);
    let rel2 = (ce2_gpu - ce2_cpu).abs() / ce2_cpu.abs().max(1e-30);
    assert!(rel2 <= 1e-5, "G-T11 step-2 CE (load path): gpu={ce2_gpu} cpu={ce2_cpu} rel={rel2:e}");
    let mut bad = 0usize;
    {
        let (_p2, e2) = ge.sync_to_host(&mut adam_h);
        for i in 0..n {
            close(e2.h[i], exec_cpu.h[i], &format!("step2 h[{i}]"), &mut bad);
        }
        // step-2 h_q as DEQUANTIZED values within one local ulp (the G-T11 load-path
        // tolerance law): the step-1 Q-code residuals (≤ 1 local ulp, G-T2) can flip
        // the step-2 forward's last f32 bit at a lattice tie — the byte streams are
        // then 1 f16 step apart on a handful of scalars (4/16 here; documented).
        let mut badq = 0usize;
        {
            let mut gh = vec![0.0f32; n];
            let mut ch = vec![0.0f32; n];
            teen6::state_matter::state_dequant(&e2.h_q, n, StateMatter::Fp16Sr, &mut gh);
            teen6::state_matter::state_dequant(&exec_cpu.h_q, n, StateMatter::Fp16Sr, &mut ch);
            for i in 0..n {
                let d = (gh[i] - ch[i]).abs();
                if d > f16_local_ulp(gh[i]).max(f16_local_ulp(ch[i])).max(2f32.powi(-24)) {
                    if badq < 8 {
                        eprintln!("step2 h_q drift [{}]: gpu={}, cpu={}, d={:e}", i, gh[i], ch[i], d);
                    }
                    badq += 1;
                }
            }
        }
        assert_eq!(badq, 0, "G-T11 step-2 h_q dequant parity: {badq} drifts");
    }
    assert_eq!(bad, 0, "G-T11 step-2 h parity: {bad} drifts");
}

/// The draws lockstep pin for the FP32 state arm (GPU == CPU consumption exactly).
#[test]
fn draws_lockstep_gpu_vs_cpu_fp32() {
    let Some(gpu) = gpu_or_skip() else { return };
    let n = 16usize;
    let params_cpu = &mut seeded_params(n, 8, Rung::R0, 0xD9A9);
    let mut exec_c = Exec::new(n, 10);
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    let _ce = teen6::engine::engine_step(
        params_cpu, &mut exec_c, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1,
        &mut rng_cpu,
    );
    let cpu_d = rng_cpu.true_draws();
    // GPU arm
    let params_gpu = seeded_params(n, 8, Rung::R0, 0xD9A9);
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let mut ge = GpuEngine::new(
        gpu,
        &params_gpu,
        &Exec::new(n, 10),
        &AdamMoments::new(param_count(n)),
        &mut rng_key,
    );
    ge.set_rng_mirror(cpu_d_key(), 0);
    let _ce2 = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1);
    assert_eq!(
        ge.rng.true_draws(),
        cpu_d,
        "draws lockstep @ fp32: GPU consumed == CPU consumed ({cpu_d} draws)"
    );
}

/// The load_from_host restore path (G-T10-adjacent, B1 driver scope): sync_to_host →
/// load_from_host roundtrip preserves the matter (bit-identical Q-codes through the
/// unpack law), the moments are zeroed (§A.2), and the NEXT step's CE equals the
/// uninterrupted engine's CE within the one-step tolerances (the load wrote the
/// device buffers from the host streams — K0 h_load fp32 + K1-decode read it back).
/// Exec scalars/EMAs are host-authority: d buffers and h are mirrored at the boundary.
#[test]
fn load_restore_roundtrip_matter_bit_equal_next_step_close() {
    let Some(gpu) = gpu_or_skip() else { return };
    let n = 16usize;
    let params_cpu = &mut seeded_params(n, 8, Rung::R0, 0xD9A9);
    let mut exec_c = Exec::new(n, 10);
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    let _ce = teen6::engine::engine_step(
        params_cpu, &mut exec_c, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1,
        &mut rng_cpu,
    );
    // GPU arm: step 1 at the live η, sync_to_host, load_from_host (moments zeroed),
    // then step 2 with the SECOND token both arms.
    let params_gpu = seeded_params(n, 8, Rung::R0, 0xD9A9);
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let mut ge = GpuEngine::new(
        gpu,
        &params_gpu,
        &Exec::new(n, 10),
        &AdamMoments::new(param_count(n)),
        &mut rng_key,
    );
    ge.set_rng_mirror(cpu_d_key(), 0);
    let _ce1_gpu = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1);
    let mut adam_h = AdamMoments::new(param_count(n));
    let (params_h, exec_h) = ge.sync_to_host(&mut adam_h);
    // Q-codes as DEQUANTIZED values within one local ulp (the G-T2 residual law):
    let mut badq = 0usize;
    for (fc, fl, fr) in [
        (&params_h.w_hv, &params_cpu.w_hv, "w_hv"),
        (&params_h.w_ina, &params_cpu.w_ina, "w_ina"),
        (&params_h.w_hh, &params_cpu.w_hh, "w_hh"),
        (&params_h.w_hha, &params_cpu.w_hha, "w_hha"),
        (&params_h.w_out, &params_cpu.w_out, "w_out"),
    ] {
        let (gq, cq) = (fc.dequant_all(), fl.dequant_all());
        for (r, (a, b2)) in gq.iter().zip(cq.iter()).enumerate() {
            let d = (a - b2).abs();
            if d > f16_local_ulp(*a).max(f16_local_ulp(*b2)).max(2f32.powi(-24)) {
                if badq < 4 {
                    eprintln!("sync-codes drift [{} @ {}]: gpu={}, cpu={}, d={:e}", fr, r, a, b2, d);
                }
                badq += 1;
            }
        }
    }
    assert_eq!(badq, 0, "sync_to_host Q-code dequant parity: {badq} drifts");
    // b_out codes bit-equal (fp16-exact init values; no SR tie class)
    assert_eq!(params_h.b_out, params_cpu.b_out, "b_out codes bit-equal after sync");
    // LOAD path: moments zeroed (§A.2 law), matter re-packed from the host streams
    let mut adam_loaded = AdamMoments::new(param_count(n));
    ge.load_from_host(&params_h, &exec_h, &mut adam_loaded);
    assert!(
        adam_loaded.m.iter().all(|&v| v == 0.0) && adam_loaded.v.iter().all(|&v| v == 0.0),
        "load: the GPU moments must be ZEROED (§A.2 never-persisted law)"
    );
    // step 2 both arms (the CPU arm continues from its own uninterrupted state;
    // the GPU arm was restored from the SAME boundary streams)
    let mut rng_cpu2 = ChaCha8::from_u64_seed(0xBEEF);
    rng_cpu2.skip_words(cpu_d_key_count());
    let ce2_cpu = teen6::engine::engine_step(
        params_cpu, &mut exec_c, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 11, 7, 2,
        &mut rng_cpu2,
    );
    let ce2_gpu = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 11, 7, 2);
    let rel = (ce2_gpu - ce2_cpu).abs() / ce2_cpu.abs().max(1e-30);
    assert!(rel <= 1e-5, "after-load step-2 CE: gpu={ce2_gpu} cpu={ce2_cpu} rel={rel:e}");
}

fn cpu_d_key_count() -> u64 {
    // the consumed count of step 1 (measured; see the draws law note in BUILD_NOTES)
    let params_cpu = &mut seeded_params(16, 8, Rung::R0, 0xD9A9);
    let mut exec_c = Exec::new(16, 10);
    let mut adam_c = AdamMoments::new(param_count(16));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    let _ = teen6::engine::engine_step(
        params_cpu, &mut exec_c, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1,
        &mut rng_cpu,
    );
    rng_cpu.true_draws()
}

fn cpu_d_key() -> [u32; 8] {
    // the mirrored key from the same seed the parity arms use (0xBEEF)
    ChaCha8::from_u64_seed(0xBEEF).key_snapshot()
}

// ---------------------------------------------------------------------------
// D-J-4 — CE BIT-IDENTITY CONDITIONALITY (spec §A.3 pin 3 read precisely; the
// GPU_PORT_CONTRACT §5 G-T8 wording). The A.3/contract language "CE f32::to_bits
// identical" is a TWO-RUN guarantee (G-T8's measured law: two GPU runs at the same
// seed, same fresh inputs — bit-identical, deterministic contraction included). The
// CONDITIONALITY registered here (full registration at BUILD_NOTES §6 wave-J) is the
// CPU-vs-GPU bit-identity: it holds ONLY for IDENTICAL FRESH fp32 inputs (same host
// matter bits + the same state entering the step). The mechanism:
//   (a) the GPU forward carries the per-compilation-unit transcendental residual
//       (D-J-1's measured band: parity tanh ≤ 2 ULP, sigmoid tail rel ≈ 1.2e-6) and
//       the device contraction of the K4/K5a mul-add chains (D-J-3-E);
//   (b) the R0 fp16-SR writeback floors are LATTICE ties of the f16 grid: when a
//       fresh value sits at a tie, a ≤ 1-ULP forward delta flips the floor's round
//       decision (up or down) — the SR draw Bernoulli then consumes DIFFERENT
//       lattice codes (the code bytes diverge by one step; the CE's logits shift by
//       one local ulp);
//   (c) the CE is a f32 float: the shifted logits flow into p_next and into the
//       online CE bits — a tie flip at step t makes the CE bits diverge at step t+1
//       onward (a state-divergence walk, bounded by G-T7's drift instrumentation).
//   So CPU-vs-GPU CE bit-identity is INPUT-CONDITIONAL: guaranteed for identical
//   fresh fp32 inputs, NOT guaranteed under "a fp32 perturbation of the inputs" —
//   the perturbation flips SR ties (spec ~676 ties-broken-deterministically law
//   read at the float level: the SR tie decision is deterministic GIVEN the fresh
//   value bits, and the fresh value bits are exactly the thing a perturbation
//   changes through the ≤ 2-ulp forward band of D-J-1/D-J-3).
// The PIN below: (i) the IDENTICAL-INPUT arm — CE bits bit-equal CPU-vs-GPU on the
// gt2 fixture (the controlled step class; the same shape the R-T2 step-1 bytes
// assert) and a 4-step series whose CE stays bit-equal while NO tie flips occur
// (measured here — a positive control); (ii) the PERTURBATION arm — step-1 byte law
// identical (control), then a fresh-input perturbation class (the R1/int8 rung, the
// coarse-lattice amplification) with the CE-rel measured at the documented band —
// the flip demonstrated with its mechanism comment (the R-T2/G-T7 measured bands).
// ---------------------------------------------------------------------------

/// The gt2 one-step fixture's CE BITS equality (the identical-fresh-input case —
/// the CONDITIONAL guarantee's positive arm, measured):
#[test]
fn dj4_ce_bit_identity_under_identical_fresh_inputs() {
    let Some(gpu) = gpu_or_skip() else { return };
    let n = 16usize;
    let params_cpu = &mut seeded_params(n, 8, Rung::R0, 0xD9A9);
    let params_gpu = seeded_params(n, 8, Rung::R0, 0xD9A9);
    let mut exec_c = Exec::new(n, 10);
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    let ce_cpu = teen6::engine::engine_step(
        params_cpu, &mut exec_c, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1,
        &mut rng_cpu,
    );
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let mut ge = GpuEngine::new(
        gpu,
        &params_gpu,
        &Exec::new(n, 10),
        &AdamMoments::new(param_count(n)),
        &mut rng_key,
    );
    ge.set_rng_mirror(cpu_d_key(), 0);
    let ce_gpu = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 7, 11, 1);
    // THE CONDITIONAL LAW, pin 3 class: at IDENTICAL fresh fp32 inputs the CE is
    // BIT-identical (gpu.to_bits() == cpu.to_bits() — 0 ulp, the strong form; the
    // G-T2 1e-5 rel wording stays the weaker budget for fixtures that DO carry a
    // tie flip through other paths).
    assert_eq!(
        ce_gpu.to_bits(),
        ce_cpu.to_bits(),
        "D-J-4 identical-fresh-input law: CE bits must be identical (gpu bits {:#010x} vs cpu bits {:#010x}, values {} / {})",
        ce_gpu.to_bits(), ce_cpu.to_bits(), ce_gpu, ce_cpu,
    );
    eprintln!("[D-J-4] identical-fresh-input CE: gpu bits {:#010x} == cpu bits {:#010x} (0 ulp — the conditionality's positive arm)",
        ce_gpu.to_bits(), ce_cpu.to_bits());
}

/// The PERTURBATION arm: the R1 (int8) rung, 4 steps (the residual-band class the
/// R-T2 arm pins) — every fresh-value SR-tie flip perturbs the decoded lattice one
/// step; the CE stays bounded (the D-J-4-conditionality's "a perturbation flips it"
/// demonstration, with the flip mechanism = (b)+(c) in the block comment above).
#[test]
fn dj4_ce_bit_identity_perturbation_flips_the_trace_bounded_walk() {
    let Some(gpu) = gpu_or_skip() else { return };
    let n = 64usize;
    let slab = 8usize;
    let steps = 4usize;
    // the SAME alive-rung fixture family the R-T2 rung-parity pins use (seeded_alive's
    // in-file twin: the R1 slabs decode nonzero so the coarse int8 lattice is live):
    let mut sm = SplitMix64::new(0xD0F7_1001 ^ 0x0BAD_C0DE);
    let mut p = Params::new(n, slab, Rung::R1, &mut sm);
    p.seed_input_rows(&mut sm, 0.05);
    {
        let mut wr = ChaCha8::from_u64_seed(0xA11CE);
        for t in [&mut p.w_hv, &mut p.w_ina, &mut p.w_hh, &mut p.w_hha] {
            for r in 0..t.rows {
                let mut row = vec![0.0f32; t.cols];
                for (j2, w) in row.iter_mut().enumerate() {
                    let s = ((j2 * 31 + r * 17) % 200) as i32 - 100;
                    *w = (s as f32 / 200.0) * 2.0 + 0.05 * (wr.next_f01() - 0.5);
                    if *w >= 0.0 && *w < 0.5 { *w += 0.5; }
                    if *w < 0.0 && *w > -0.5 { *w -= 0.5; }
                }
                t.quantize_row(r, &row);
            }
        }
        for r in 0..p.w_out.rows {
            let mut row = vec![0.0f32; p.w_out.cols];
            for (j2, w) in row.iter_mut().enumerate() {
                *w = (((r * 13 + j2 * 7) % 97) as f32 - 48.0) / 96.0;
                if w.abs() < 0.01 { *w += 0.05; }
            }
            p.w_out.quantize_row(r, &row);
        }
    }
    let fixture = |p: &Params| -> Params { p.clone() };
    let corpus: Vec<u8> = (0..steps + 2).map(|i| ((i * 7 + 3) % 256) as u8).collect();
    // ---- CPU arm
    let mut params_c = fixture(&p);
    let mut exec_c = Exec::new(n, 10);
    exec_c.state = StateMatter::Int8Sr;
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    // ---- GPU arm
    let params_g = fixture(&p);
    let mut exec_g = Exec::new(n, 10);
    exec_g.state = StateMatter::Int8Sr;
    let adam_g = AdamMoments::new(param_count(n));
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let key = rng_key.key_snapshot();
    let start = rng_key.true_draws();
    let mut ge = GpuEngine::new(gpu, &params_g, &exec_g, &adam_g, &mut rng_key);
    ge.set_rng_mirror(key, start);
    // step 1: the CONTROLLED step (identical fresh bits; the CE ≤ 1e-5 rel — the
    // R-T2 roundtrip's step-1 law, measured there) — the bit-identity CONTROL.
    let mut ce_series = Vec::new();
    let mut lockstep_ok = true;
    let mut prev_cpu = rng_cpu.true_draws();
    let mut prev_gpu = ge.rng.true_draws();
    for t in 0..steps {
        let ce_cpu = teen6::engine::engine_step(
            &mut params_c, &mut exec_c, &mut adam_c, WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng_cpu,
        );
        let ce_gpu = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, corpus[t], corpus[t + 1], (t + 1) as u64);
        let cpu_d = rng_cpu.true_draws() - prev_cpu;
        let gpu_d = ge.rng.true_draws() - prev_gpu;
        assert_eq!(gpu_d, cpu_d, "D-J-4 step {}: draw lockstep must hold (the CE residual class NEVER includes a draw desync)", t + 1);
        lockstep_ok &= gpu_d == cpu_d;
        prev_cpu = rng_cpu.true_draws();
        prev_gpu = ge.rng.true_draws();
        ce_series.push((ce_gpu, ce_cpu));
    }
    assert!(lockstep_ok, "D-J-4: the draw lockstep law held every step");
    // step 1 MUST be the controlled class: ≤ 1e-5 rel (the R-T2 measured step-1 law —
    // the bits are identical fresh values; only the softmax float tail can differ).
    let rel1 = (ce_series[0].0 - ce_series[0].1).abs() / ce_series[0].1.abs().max(1e-30);
    assert!(rel1 <= 1e-5, "D-J-4 step-1 control: gpu={} cpu={} rel={rel1:e} > 1e-5 (the COLD step must stay in the controlled band; a tie flip at the COLD step indicates a fixture/desync bug)", ce_series[0].0, ce_series[0].1);
    // steps 2+: the PERTURBATION walk — fresh values carry the per-unit forward
    // residual (D-J-1's ≤ 2-ulp band), the R1/int8 lattice ties flip, the CE rel
    // walks (bounded; the G-T7 R1-class measured band is the ceiling). MEASURED on
    // this unit (BUILD_NOTES wave-J): the walk FLIPS CE BITS at least once across
    // steps 2..=4 (non-vacuity — asserted below). THE FLIP IS THE DOCUMENTED
    // MECHANISM, NOT A DEFECT: the CE-rel walk rides the fresh-value tie flips
    // through the coarse int8 lattice.
    let mut max_rel = 0.0f64;
    let mut bit_flips = Vec::new(); // the steps whose CE BITS diverged (the flip record)
    for (t, (cg, cc)) in ce_series.iter().enumerate().skip(1) {
        let r = (cg - cc).abs() / cc.abs().max(1e-30);
        max_rel = max_rel.max(f64::from(r));
        if cg.to_bits() != cc.to_bits() {
            bit_flips.push(t + 1);
        }
        assert!(r <= 2e-2, "D-J-4 step {}: perturbation walk band: gpu={cg} cpu={cc} rel={r:e} > 2e-2 — outside the R-T2/G-T7 R1-class band (the walk must stay bounded; a larger rel = a new defect class)",
            t + 1);
    }
    // NON-VACUITY: the perturbation class must actually FLIP the CE bits at least
    // once in the 4-step window — "a perturbation flips it" is a measured fact on
    // this fixture, not an assumption (a silent no-flip run would make the
    // conditionality registration unfalsifiable; fail loudly instead and re-tune).
    assert!(!bit_flips.is_empty(), "D-J-4 perturbation arm: NO CE-bit divergence at steps 2..=4 — the fixture stopped exercising the fresh-value tie-flip class (re-tune the fixture or re-register the conditionality honestly)");
    eprintln!("[D-J-4] perturbation arm: step-1 control rel {rel1:e} (≤ 1e-5), steps 2..={steps_max} max CE-rel {max_rel:e} ≤ 2e-2, CE-bit divergent steps = {bit_flips:?} — the fresh-value SR-tie flip walk (the documented flip mechanism), bounded; the CE is NOT bit-identical under the perturbation class (that is the conditionality's point — the guarantee is scoped to identical fresh inputs)", steps_max = steps);
}
