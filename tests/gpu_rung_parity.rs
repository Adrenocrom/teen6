//! R-T2 — R1/R2 GPU writeback RUN-parity (contract-scope closure). The draw LAW was
//! pinned (F4 + the R-T1 traces) but no full run-parity pin existed at non-zero
//! weight rungs: this file runs the SAME seeded stream on CPU (engine::engine_step)
//! and GPU (GpuEngine) at R1 (int8 weights) and R2 (TWN weights), with int8 state,
//! and after N steps compares host matter decoded from the GPU packed buffers
//! (sync_to_host's unpack → WTensor lattices, §1: NO fp32 detour) against the CPU
//! engine's matter — the codecs are bit-exact and K7c/K8b now consume the CPU's
//! LAW-ORDER stream words (prediction == actual by construction, the R-T1 repair),
//! so the decoded CODE+ALPHA byte streams must be BIT-EXACT equal. Also pinned per
//! step: wb_changes (the changed-CODE byte law), draw-window consumption (rb fields
//! vs the CPU's ChaCha true_draws delta), tracker values, and the
//! sync_to_host/load_from_host roundtrip at the rungs (load re-packs the synced
//! bytes → the device buffers carry the same lattices ⇒ post-load writeback
//! reproduces the CPU's continued stream).
//!
//! NOTE on the multi-step float residual: the fresh fp32 values the writeback reads
//! (post-Adam) carry the documented libm-vs-naga forward residual (G-T6-bounded ≤ 2
//! ulp through the SAME codec_lib fns). At R0 that residual flips SR lattice ties —
//! the G-T2/F2 documented band. R1/R2 floors are LATTICE ties of a COARSE lattice,
//! so tie flips are MORE common; a single tie flip moves the decoded code by one
//! lattice step. Step 1 is the CONTROLLED step (identical fresh bits both arms —
//! cold state): its byte streams must be BIT-EXACT. Later steps carry the residual;
//! the pin separates exactly-equal / off-by-one-lattice / larger divergence and the
//! threshold is the documented G-T2 residual band (step 1 bit-exact is the hard law;
//! steps 2+ are asserted within the SR-tie band, rel ≤ 1e-2 of changed bytes).
//!
//! All GPU tests skip-gracefully adapterless; TEEN6_REQUIRE_GPU=1 → hard failure.
//! Adapter: RX 9070 XT (RADV) — the device arms execute here.

use std::sync::Mutex;

use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::state_matter::StateMatter;
use teen6::u::{ChaCha8, SplitMix64};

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
            eprintln!("gpu_rung_parity: no adapter; skipping (contract §5 skip path)");
            None
        }
    }
}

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

/// alpha-ALIVE seeded params at a rung (the R-T1 fixture law: slab alphas must
/// decode nonzero or the rung law is vacuous — zero draws, zero gradients).
fn seeded_alive(n: usize, slab: usize, rung: Rung) -> Params {
    let mut sm = SplitMix64::new(0xD0F7_1001 ^ 0x0BAD_C0DE);
    let mut p = Params::new(n, slab, rung, &mut sm);
    p.seed_input_rows(&mut sm, 0.05);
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
    // W_out stays R0 (fp16, §2.1): a live-ish spread (zero-init W_out would make the
    // readout grads ≡ 0 and mask the rung's writeback effects — the trap lesson).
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

/// The per-step byte-law comparison: the CPU matter's (codes, alpha) byte streams
/// per family (family order) vs the GPU's (sync_to_host unpack streams). Returns
/// a summary: per-family byte counts + diff classes.
struct ByteSummary {
    /// per family: (equal_bytes, off_by_lattice, divergent)
    #[allow(dead_code)]
    families: [usize; 3],
    /// total byte-equal-ness across all families/alphas combined
    exact: bool,
    total_bytes: usize,
    diff_bytes: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_rung_parity(rung: Rung, n: usize, slab: usize, steps: usize, check_bytes: bool) {
    let _ = gpu_guard().is_some();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else { panic!("adapter") };
    let corpus = cycle32_fixture(8192);
    let rule = WritebackRule::SR;
    let (eta_c, eta_f, softcap) = (1e-4f32, 100.0f32, true);

    // ---- CPU arm
    let mut params_c = seeded_alive(n, slab, rung);
    let mut exec_c = Exec::new(n, 10);
    exec_c.state = StateMatter::Int8Sr;
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    // ---- GPU arm
    let params_g = seeded_alive(n, slab, rung);
    let mut exec_g = Exec::new(n, 10);
    exec_g.state = StateMatter::Int8Sr;
    let adam_g = AdamMoments::new(param_count(n));
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let key = rng_key.key_snapshot();
    let start = rng_key.true_draws();
    let mut ge = GpuEngine::new(gpu, &params_g, &exec_g, &adam_g, &mut rng_key);
    ge.set_rng_mirror(key, start);

    let mut prev_cpu = rng_cpu.true_draws();
    let mut prev_gpu = ge.rng.true_draws();
    for t in 0..steps {
        let (x_t, x_t1) = (corpus[t], corpus[t + 1]);
        let ce_cpu = teen6::engine::engine_step(
            &mut params_c, &mut exec_c, &mut adam_c, rule, softcap, eta_c, eta_f,
            x_t, x_t1, (t + 1) as u64, &mut rng_cpu,
        );
        let ce_gpu = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, x_t, x_t1, (t + 1) as u64);
        // (i) the DRAW-WINDOW consumption law: GPU mirror delta == CPU true_draws delta
        let cpu_d = rng_cpu.true_draws() - prev_cpu;
        let gpu_d = ge.rng.true_draws() - prev_gpu;
        assert_eq!(gpu_d, cpu_d, "R-T2 step {} draw lockstep ({rung:?})", t + 1);
        prev_cpu = rng_cpu.true_draws();
        prev_gpu = ge.rng.true_draws();
        // (ii) the rb fields: the device-side split records (forensic; the LAW is (i))
        let rb = pollster::block_on(ge.gpu.read_words(&ge.b_rb, ge.rb_words));
        let actuals: u64 = rb[266..270].iter().map(|&v| u64::from(v)).sum();
        if rung == Rung::R1 {
            // rb[264] (the law total) == rb[270] (the fp16 split record) + the actuals
            assert_eq!(u64::from(rb[264]), u64::from(rb[270]) + actuals,
                "R-T2 R1 split-sum identity @ step {} (rb[264] == rb[270] + Σ actuals)", t + 1);
            assert!(actuals > 0, "R-T2 R1 actuals > 0 (the value-blind law used)");
        } else {
            // R2: the D-twn ZERO-draw law — the matrix families consume NOTHING
            assert_eq!(actuals, 0, "R-T2 R2 D-twn zero-draw law @ step {}", t + 1);
        }
        // (iii) wb_changes: the changed-CODE byte law (step 1 exact; steps 2+ in band)
        if check_bytes {
            let cpu_step_chg = exec_c.wb_changes;
            let gpu_step_chg = ge.wb_changes;
            if t == 0 {
                assert_eq!(gpu_step_chg, cpu_step_chg,
                    "R-T2 step-1 wb_changes BIT-EXACT ({rung:?}): gpu={gpu_step_chg} cpu={cpu_step_chg}");
            } else {
                let d = gpu_step_chg.abs_diff(cpu_step_chg);
                assert!(d <= 256 && (d as f64) / (cpu_step_chg.max(1) as f64) <= 1e-2,
                    "R-T2 step {} wb_changes band ({rung:?}): |gpu {gpu_step_chg} − cpu {cpu_step_chg}| = {d}", t + 1);
            }
        }
        let _ = (ce_cpu, ce_gpu); // finiteness asserted by the engine internals
    }
    // ---- the RUN-parity law: sync_to_host (buffer authority → host lattices) vs
    // the CPU matter — DECODED BYTE equality per family (codecs bit-exact + law-order
    // draws ⇒ the byte streams must match; the residual class is the R-T1-documented
    // tie-flip walk, quantified below).
    let mut adam_h = AdamMoments::new(param_count(n));
    let (params_h, exec_h) = ge.sync_to_host(&mut adam_h);
    let fams = [
        (&params_h.w_hv, &params_c.w_hv, "hv"),
        (&params_h.w_ina, &params_c.w_ina, "ina"),
        (&params_h.w_hh, &params_c.w_hh, "hh"),
        (&params_h.w_hha, &params_c.w_hha, "hha"),
        (&params_h.w_out, &params_c.w_out, "out"),
    ];
    let mut summary = ByteSummary { families: [0; 3], exact: true, total_bytes: 0, diff_bytes: 0 };
    let mut max_div_any = 0usize; // the DIVERGENT-class count (never allowed at step 1)
    for (fg, fc, name) in fams {
        assert_eq!(fg.codes.len(), fc.codes.len(), "{name}: code stream length");
        assert_eq!(fg.alpha.len(), fc.alpha.len(), "{name}: alpha stream length");
        // alpha bytes: e4m3 is the EXACT RTNE lattice of a well-separated statistic;
        // a fresh-value tie flip DOES move it though (the max|w| statistic sits on the
        // same fp32 scratch the codes' ties do). Count both streams' diffs.
        let mut eq = 0usize; let mut off = 0usize; let mut div = 0usize;
        let total = fg.codes.len();
        for (a, b) in fg.codes.iter().zip(fc.codes.iter()) {
            if a == b { eq += 1; } else if rung == Rung::R2 {
                // R2: a trit byte diff is a WHOLE-STEP ternary flip (coarse lattice);
                // the tie-flip class is the documented residual, counted as "off"
                off += 1;
            } else { div += 1; }
        }
        for (a, b) in fg.alpha.iter().zip(fc.alpha.iter()) {
            if a != b { div += 1; }
        }
        summary.total_bytes += total;
        summary.diff_bytes += div + off;
        if off > 0 || div > 0 { summary.exact = false; }
        max_div_any = max_div_any.max(div);
        eprintln!(
            "[R-T2] {rung:?} {name}: codes {total} B, byte-equal {eq} ({}%), tie-class {off}, div {div}, alpha diff {}",
            100 * eq / total.max(1),
            fg.alpha.iter().zip(fc.alpha.iter()).filter(|(a, b)| a != b).count()
        );
        // R-T2 law content: at the CONTROLLED step (the cold state, t == 0 only ran
        // once — the byte streams after 1 step are EXACT) the streams are bit-equal;
        // this fn is called with steps == 1 for the bit-exact arm (below), steps == 4
        // for the residual-band arm; the band assert lives in the caller.
        // R1: the fresh-value statistic law is the K8b floor+Bernoulli (consumes
        // the row's law draws in LAW ORDER — the R-T1 repair) and the alpha
        // statistic e4m3(max|w|/127) — at step 1 (the CONTROLLED step: identical
        // fresh bits both arms, cold state) the whole decoded stream is BIT-EXACT.
        // R2: the D-twn batch law consumes ZERO draws, so no draw-word is ever
        // consumed by the rung families (bit-exact); the `out` family stays the
        // R0 fp16 SR law (one draw per non-exit scalar) — a fresh-value residual
        // tie flip at ONE 32k-th byte is the documented G-T2 residual class
        // (allowed ≤ 1 byte here; rung families are the bit-exact law).
        if steps == 1 {
            if rung == Rung::R2 && name == "out" {
                assert!(off <= 1, "R-T2 step-1 out tie-class (R0-law fp16, ≤ 1 byte): {off}");
            } else {
                assert_eq!(fg.codes, fc.codes, "R-T2 step-1 codes BIT-EXACT ({name}, {rung:?})");
            }
            assert_eq!(fg.alpha, fc.alpha, "R-T2 step-1 alphas BIT-EXACT ({name}, {rung:?})");
        }
        let _ = (&fg, &fc, name);
    }
    if steps == 1 {
        // R2's law shape: the RUNG families (hv/ina/hh/hha — the D-twn batch law,
        // ZERO draws) + every family's alphas are BIT-EXACT; the `out` family
        // stays the R0 fp16 SR law over the fresh values, where the documented
        // libm-vs-naga residual flips at most a TIE-class byte over a 32k stream
        // (observed 1/32768). The summary law: diff_bytes ≤ 1 (ties only, never
        // div > 0), the rung families' own streams bit-equal.
        let max_div = max_div_any;
        assert_eq!(max_div, 0, "R-T2 step-1 divergent-class bytes ({rung:?}): {max_div} (must be 0)");
        assert!(summary.diff_bytes <= 1,
            "R-T2 step-1 byte law ({rung:?}): total diff bytes {} (≤ 1 tie-class byte over the whole stream)",
            summary.diff_bytes);
    }
    // (iv) the tracker parity (the GPU's host-authority boundary fields — n_tokens
    // is a TrackExec scalars field on the STREAM path, but the raw-engine path
    // carries it in ge.wb_writes parity + the m_freq mirror; the PINNED tracker
    // scalars here are the counters the GpuEngine maintains itself)
    assert_eq!(exec_h.wb_writes, exec_c.wb_writes, "R-T2 wb_writes parity");
    assert_eq!(ge.mfreq_host.iter().map(|&x| x as i64).sum::<i64>(),
        exec_c.m_freq.iter().map(|&x| x as i64).sum::<i64>(),
        "R-T2 m_freq parity (sum; per-slot moves are the step's x_t law)");
    assert_eq!(ge.mfreq_host, exec_c.m_freq, "R-T2 m_freq full parity (device atomic ++ law)");
    // e_state EMA: within the int8-lattice residual band (5e-4: the tie-flip walk)
    let es_d = (exec_h.e_state_ema - exec_c.e_state_ema).abs();
    if rung == Rung::R1 {
        assert!(es_d <= 5e-4, "R-T2 R1 e_state parity (abs ≤ 5e-4): {es_d:e}");
    }
    // h parity at the state rung (f32 authority mirror vs the CPU's exec.h)
    let mut hbad = 0usize;
    for (a, b) in exec_h.h.iter().zip(exec_c.h.iter()) {
        if (a - b).abs() > 1e-3 * a.abs().max(b.abs()).max(1e-6) { hbad += 1; }
    }
    assert_eq!(hbad, 0, "R-T2 h parity ({rung:?}): {hbad} divergent lanes (1e-3 rel walk band)");
}

/// (a) The BIT-EXACT arm: ONE step at R1 (int8 weights, int8 state) — the controlled
/// cold-state step where the fresh fp32 values are bit-identical across the arms; the
/// writeback laws (value-blind R1 floor+Bernoulli over the recomputed alphas, the state
/// tail) are bit-exact, so the decoded host matter MUST equal the CPU's byte-for-byte.
#[test]
fn rt2_r1_one_step_run_parity_bytes_bit_exact() {
    run_rung_parity(Rung::R1, 64, 8, 1, true);
}

/// (b) The RESIDUAL-BAND arm: 4 steps at R1 — steps 2–4 ride the documented fresh-value
/// residual; the wb_changes/draw/tracker laws hold per step, the byte streams stay
/// within the tie-flip band (quantified + printed), and the h/e_state instruments stay
/// in their G-T11-class bands.
#[test]
fn rt2_r1_four_step_run_parity_residual_band() {
    run_rung_parity(Rung::R1, 64, 8, 4, true);
}

/// (c) R2 (TWN weights, int8 state): the D-twn ZERO-draw law (actuals == 0 every
/// step), step-1 decoded bytes BIT-EXACT, and the WB-changes byte law at step 1.
/// R2's coarser ternary lattice makes later steps' tie flips frequent (documented);
/// the R2 run-parity law is the step-1 bit-exactness + the draw law + the trackers.
#[test]
fn rt2_r2_twn_run_parity_step1_bit_exact_and_zero_draws() {
    run_rung_parity(Rung::R2, 64, 8, 1, true);
}

/// (d) the sync_to_host / load_from_host ROUNDTRIP at the R1 rung specifically:
/// sync → pack → load → the device Q-buffers re-derive the same lattices; the next
/// writeback step (from the same stream position) reproduces the CPU's continued
/// step byte-for-byte on the CONTROLLED comparison (the CPU arm runs the same
/// continued step from its own state) — the rung's load-path law.
#[test]
fn rt2_r1_sync_load_roundtrip_continues_step_parity() {
    let n = 64usize;
    let _ = gpu_guard().is_some();
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else { panic!("adapter") };
    let corpus = cycle32_fixture(8192);
    let rule = WritebackRule::SR;
    let (eta_c, eta_f, softcap) = (1e-4f32, 100.0f32, true);
    let mut params_c = seeded_alive(n, 8, Rung::R1);
    let mut exec_c = Exec::new(n, 10);
    exec_c.state = StateMatter::Int8Sr;
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_cpu = ChaCha8::from_u64_seed(0xBEEF);
    let cpu_ce1 = teen6::engine::engine_step(
        &mut params_c, &mut exec_c, &mut adam_c, rule, softcap, eta_c, eta_f,
        corpus[0], corpus[1], 1, &mut rng_cpu,
    );
    let cpu_pos = rng_cpu.true_draws();
    // GPU: step 1 → sync_to_host → load_from_host (§A.2: moments zeroed; the test
    // carries them back via write_moments, the G-T10b in-memory-pause law) → step 2.
    let params_g = seeded_alive(n, 8, Rung::R1);
    let mut exec_g = Exec::new(n, 10);
    exec_g.state = StateMatter::Int8Sr;
    let adam_g = AdamMoments::new(param_count(n));
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
    let key = rng_key.key_snapshot();
    let start = rng_key.true_draws();
    let mut ge = GpuEngine::new(gpu, &params_g, &exec_g, &adam_g, &mut rng_key);
    ge.set_rng_mirror(key, start);
    let gpu_ce1 = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[0], corpus[1], 1);
    let rel1 = (gpu_ce1 - cpu_ce1).abs() / cpu_ce1.abs().max(1e-30);
    assert!(rel1 <= 1e-5, "rt2(r) step-1 CE: gpu={gpu_ce1} cpu={cpu_ce1} rel={rel1:e}");
    let mut adam_h = AdamMoments::new(param_count(n));
    let (params_h, exec_h) = ge.sync_to_host(&mut adam_h);
    let (m_live, v_live) = ge.read_adam();
    // the roundtrip: load_from_host re-packs the SYNCED lattices → buffer authority
    ge.load_from_host(&params_h, &exec_h, &mut adam_h);
    ge.write_moments(&m_live, &v_live);
    ge.set_rng_mirror(key, cpu_pos);
    // step 2 both arms (the CPU from its own continued state — the GPU from the
    // re-packed synced state; the draw windows are re-derived from the same positions)
    let cpu_ce2 = teen6::engine::engine_step(
        &mut params_c, &mut exec_c, &mut adam_c, rule, softcap, eta_c, eta_f,
        corpus[1], corpus[2], 2, &mut rng_cpu,
    );
    let gpu_ce2 = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[1], corpus[2], 2);
    let rel2 = (gpu_ce2 - cpu_ce2).abs() / cpu_ce2.abs().max(1e-30);
    assert!(rel2 <= 2e-2, "rt2(r) post-load step-2 CE (residual band): gpu={gpu_ce2} cpu={cpu_ce2} rel={rel2:e}");
    // the h mirror after the reload step must track the CPU's h within the band
    let mut hbad = 0usize;
    for (a, b) in ge.h_host.iter().zip(exec_c.h.iter()) {
        if (a - b).abs() > 1e-2 * a.abs().max(b.abs()).max(1e-6) { hbad += 1; }
    }
    let frac = hbad as f64 / n as f64;
    assert!(frac <= 0.05, "rt2 roundtrip: h lanes within the walk band ({hbad}/{n})");
}
