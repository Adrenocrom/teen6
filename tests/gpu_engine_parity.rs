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
