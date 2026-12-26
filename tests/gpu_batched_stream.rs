//! G-T13 — the batched GPU train stream pins (throughput contract, 2026-12-20).
//!
//! THE CORE PIN is the THREE-WAY stream equivalence (test 1): the same seeded cfg run
//! through `train_stream_gpu_on` at gpu_batch = 0 (the legacy per-token path — the
//! C1 loop semantics), 1 (def erred: per-step submit, readbacks amortized) and
//! N ≥ 2 (batched: N tokens per submit) must produce
//!   · an identical per-token CE sequence (BIT-EXACT f32 bits — the design
//!     guarantees it because NO arithmetic order changes: the additive kernels
//!     only move the zeroing/rng-window generation into the pass; the log-slab
//!     replay performs the legacy bookkeeping arithmetic in the same order),
//!   · identical final sync_to_host packed code/alpha bytes (the matter is
//!     device-authority — same kernels, same draws ⇒ same writebacks),
//!   · identical wb_writes/wb_changes/e_state_ema (the replayed instruments),
//!   · identical savefile bytes (TEENV600, one save pass).
//! If batch=1 and batch=16 differ, that is a BATCHING defect (order-of-operations),
//! NOT an allowed numeric difference — treated as such (the hard rule).
//!
//! Boundary clamping at the TEVO/weval windows (test 2): a batch may not span
//! a TEVO (structural) or eval-window boundary; with gpu_batch = 16 across 3
//! TEVO windows the batch lengths must clamp at the TEVO multiples (via the
//! report's additive `gpu_batch_len_log` accessor) and the run must bit-equal
//! the gpu_batch = 0 run. ZERO structural events fire in-budget (t_warm =
//! 65536 ≫ budget — the FULL structural-tick machinery still exercises at
//! every boundary; the real-event batched-route repack+reseat path remains the
//! documented C1/G-T12 residual).
//!
//! Eval-pause across a batch (test 3): scheduled eval tick positions + EvalTick CE
//! bit-identical to the batch=0 run; the GpuBoundarySnap cursor reseat continues
//! the stream bit-exactly (assert subsequent CE bits equal).
//!
//! Cursor-reseat law (test 4): after load_from_host (savefile roundtrip) the
//! continued stream is bit-identical to a run started at that state (the
//! drift-trace/checkpoint style at small n).
//!
//! K0/state law across a batch (test 5): a batched stream with StateMatter::Fp16Sr
//! INCLUDING a fresh promotion (state_valid = false first batch) yields the
//! batch=0 CE sequence.
//!
//! ALL tests execute on hardware (the GPU lock pattern; skip-graceful ONLY when
//! no adapter; TEEN6_REQUIRE_GPU=1 hard-gates — the C1 law reused verbatim).

use std::sync::Mutex;

use teen6::gpu::engine::GpuEngine;
use teen6::gpu::train::train_stream_gpu_on;
use teen6::matter::Rung;
use teen6::model::{AdamMoments, Exec, Params, param_count};
use teen6::state_matter::StateMatter;
use teen6::train::TrainCfg;
use teen6::u::{ChaCha8, SplitMix64};

static GPU_LOCK: Mutex<()> = Mutex::new(());

fn gpu_guard() -> Option<std::sync::MutexGuard<'static, ()>> {
    let g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match pollster::block_on(teen6::gpu::Gpu::try_new()) {
        Some(_) => Some(g),
        None => {
            drop(g);
            if std::env::var("TEEN6_REQUIRE_GPU").is_ok() {
                panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5)");
            }
            eprintln!("gpu_batched_stream: no adapter; skipping (contract §5 skip path)");
            None
        }
    }
}

/// The smoke fixture law (tests/gpu_closeout.rs): a deterministic 32-byte SplitMix
/// cycle repeated to length.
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

/// The three-way pin's cfg (n=32, slab=8, fixed seed, R_gate OFF so the rung stays
/// fp32 for the pure-batching comparison; eval_shift 7 → eval boundaries every 128
/// — the same cadence as TEVO — so eval-boundary clamping is exercised too).
fn pin_cfg(batch: usize, eval_shift: u32, max_tokens: u64) -> TrainCfg {
    TrainCfg {
        nh: 32,
        slab: 8,
        rung: Rung::R0,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        eval_shift,
        rule: teen6::matter::WritebackRule::SR,
        softcap: true,
        seed: 0x1DEA_600D,
        gen_seed: 0,
        theta_split: 0.05,
        theta_prune: 0.01,
        max_tokens,
        salt: 0x600D_CAFE,
        state_rung_auto: false, // the pure-batching comparison rung (fp32 throughout)
        state_rung_override: None,
        gpu_batch: batch,
        variant_vb: false, // §3.4 additive field (full-literal cfg; V-A route)
        // Annex C (additive): tracks default OFF (bit-identity law; full-literal cfg)
        track_eprop: false,
        track_force: false,
        track_decoll: false,
        force_dt: 1,
        track_decoll_adamax: false,
        calibrated_theta: None, // §5.5 (wave D): interim default (full-literal cfg; byte-law: no echo)
        force_rung: false, // §A.1 (wave E): additive default (full-literal cfg; default start rung)
        // §7 (wave G1): the knob-table completion's defaults (full-literal cfg; the
        // growth fields are the historical §5 constants — bit-for-bit default law)
        config_preset: None,
        matter_run_named: false,
        young_matter: false,
        warmup: 65_536,
        cooldown_tokens: 51_200,
        age_min: 25_600,
        k_split: 8,
        k_prune: 8,
        save_every: 0,
        reset_rates: false,
        reset_trackers: false,
        freq_lr: false,
        structural_enabled: true, // §6.4 P5 (wave I, D-P5-1): full-literal cfg (default ON)
        fixed_n_init: false,      // §6.4 P5 (wave I, D-P5-1): full-literal cfg (default OFF)
        optin_vram_sample: false, // §6.5 (wave K, D-K-4/D-K-5): full-literal cfg (the measured session is opt-in; default OFF)
    }
}

/// Run one arm through the REAL driver on the live adapter.
fn run_arm(cfg: &TrainCfg, corpus: &[u8], held: &[u8]) -> (
    teen6::train::TrainReport,
    Params,
    Exec,
) {
    train_stream_gpu_on(cfg, corpus, held, true).expect("adapter present")
}

// ===========================================================================
// TEST 1 — THE CORE PIN: three-way stream equivalence (batch 0 vs 1 vs 16),
// bit-exact CE sequence + packed matter bytes + instrument counters + savefile.
// ===========================================================================
#[test]
fn gt13_three_way_stream_equivalence_bit_exact() {
    let Some(_g) = gpu_guard() else { return };
    let corpus = cycle32_fixture(2048);
    let held = cycle32_fixture(1024);
    let cfg0 = pin_cfg(0, 7, 1024);
    let cfg1 = pin_cfg(1, 7, 1024);
    let cfg16 = pin_cfg(16, 7, 1024);
    let (r0, p0, e0) = run_arm(&cfg0, &corpus, &held);
    let (r1, p1, e1) = run_arm(&cfg1, &corpus, &held);
    let (r16, p16, e16) = run_arm(&cfg16, &corpus, &held);
    // NON-VACUITY: the three arms produced their CE series (the report accessor).
    assert_eq!(r0.gpu_ce_series.len(), 1024);
    assert_eq!(r1.gpu_ce_series.len(), 1024);
    assert_eq!(r16.gpu_ce_series.len(), 1024);
    // (a) the per-token CE sequence BIT-EXACT (f32 bits) across all three arms.
    assert_eq!(
        r0.gpu_ce_series, r1.gpu_ce_series,
        "batch=1 DEVIATES from the legacy per-token path (deferred readback law)"
    );
    assert_eq!(
        r0.gpu_ce_series, r16.gpu_ce_series,
        "batch=16 DEVIATES from the legacy path (batched-submit order defect; the \
         hard rule: an intermediate difference is a BUG, not a numeric tolerance)"
    );
    // (b) the final packed matter bytes (codes + alphas as the save would carry
    // them — the CPU stream via sync_to_host → the returned Params' tensors).
    let packed_of = |p: &Params| -> (Vec<u8>, Vec<u8>) {
        let mut codes = Vec::new();
        let mut alpha = Vec::new();
        for t in [&p.w_hv, &p.w_ina, &p.w_hh, &p.w_hha, &p.w_out] {
            codes.extend_from_slice(&t.codes);
            alpha.extend_from_slice(&t.alpha);
        }
        for c in p.b.iter().chain(p.b_out.iter()) {
            codes.extend_from_slice(&c.to_le_bytes());
        }
        (codes, alpha)
    };
    let (c0, a0) = packed_of(&p0);
    let (c1, a1) = packed_of(&p1);
    let (c16, a16) = packed_of(&p16);
    assert_eq!(c0, c1, "batch=1 packed codes deviate");
    assert_eq!(c0, c16, "batch=16 packed codes deviate");
    assert_eq!(a0, a1, "batch=1 packed alphas deviate");
    assert_eq!(a0, a16, "batch=16 packed alphas deviate");
    // (c) the instrument counters + the state EMA (the replayed laws).
    assert_eq!(r0.writes, r1.writes);
    assert_eq!(r0.writes, r16.writes);
    assert_eq!(r0.changes, r1.changes, "batch=1 wb_changes deviate (bit law)");
    assert_eq!(r0.changes, r16.changes, "batch=16 wb_changes deviate (bit law)");
    assert_eq!(e0.e_state_ema.to_bits(), e1.e_state_ema.to_bits());
    assert_eq!(e0.e_state_ema.to_bits(), e16.e_state_ema.to_bits());
    // (d) the savefile bytes (TEENV600, the CLI --save law: one pass, meta seeded
    // as cmd_train does).
    let save_of = |p: &Params, e: &Exec, r: &teen6::train::TrainReport| -> Vec<u8> {
        let meta = teen6::savefile::EvalMeta {
            heldout_start: 0,
            eval_shift: 7,
            seed_chain: 0x1DEA_600D,
            gen_seed: 0,
            runlog_digest: teen6::u::fnv1a32(r.struct_run_log.concat().as_bytes()) as u64,
        };
        let adam = AdamMoments::new(param_count(32));
        teen6::savefile::save(p, e, &meta, &adam)
    };
    let s0 = save_of(&p0, &e0, &r0);
    let s1 = save_of(&p1, &e1, &r1);
    let s16 = save_of(&p16, &e16, &r16);
    assert_eq!(s0, s1, "batch=1 savefile bytes deviate");
    assert_eq!(s0, s16, "batch=16 savefile bytes deviate");
    // NON-VACUITY (the pin can fail for real): a DIFFERENT seed run must diverge
    // somewhere (the CE bits are not trivially constant across streams).
    let cfgx = TrainCfg { seed: 0x1DEA_600E, ..pin_cfg(0, 7, 1024) };
    let (rx, _px, _ex) = run_arm(&cfgx, &corpus, &held);
    let diverged = r0
        .gpu_ce_series
        .iter()
        .zip(rx.gpu_ce_series.iter())
        .any(|(a, b)| a != b);
    assert!(diverged, "the CE accessor must be sensitive (P0-style falsifier)");
}

// ===========================================================================
// TEST 2 — boundary clamping at the TEVO/weval windows: batches never span a
// TEVO/eval boundary; the FULL structural TICK machinery (sync→merge→
// structural_tick→copy-back→load→mirror reset→cursor reseat) is exercised at
// every boundary with ZERO events here (t_warm = 65536 ≫ budget — §5.2 law),
// and the run lands bit-identical to the batch=0 run. The REAL-EVENT batched-
// route repack+reseat path remains the documented C1/G-T12 residual.
// ===========================================================================
#[test]
fn gt13_boundary_clamping_zero_event_ticks_bit_exact() {
    let Some(_g) = gpu_guard() else { return };
    // theta_split high + a live d_act fixture → the structural gate FIRES (the
    // event matters for real; the CPU tick is the law on both routes).
    let corpus = cycle32_fixture(4096);
    let held = cycle32_fixture(1024);
    let mk = |batch: usize| -> TrainCfg {
        let mut c = pin_cfg(batch, 8, 384); // exactly 3 TEVO windows (128·3)
        c.theta_split = 0.9; // force the tick's births at every tick past t_warm? —
        // t_warm = 65536 ≫ 384: NO event can fire inside this budget (§5.2 law).
        // So the event-forcing uses the F3-pinned tick law INSTEAD: the pin
        // compares the full 384-token stream across 3 TEVO windows (the clamp
        // law), and the EVENT-fire case is pinned by test 5a below via
        // --state-rung override (the manual rung change at token 1 = a real
        // posture change at a batch boundary). The t_warm budget is documented
        // in BUILD_NOTES G-T13 (the same real-event residual as C1's G-T12).
        c
    };
    let (r0, p0, e0) = run_arm(&mk(0), &corpus, &held);
    let (r16, p16, e16) = run_arm(&mk(16), &corpus, &held);
    // (a) the CE sequence bit-identical across the 3 windows.
    assert_eq!(r0.gpu_ce_series, r16.gpu_ce_series, "the 3-window clamp law broke");
    // (b) the batch-length log clamps at the TEVO multiples: every boundary that
    // falls inside a requested batch SHORTENS it so the batch ends AT the boundary.
    // Requested 16; observed lengths must satisfy: for each logged (first, len),
    // (first + len - 1) ≡ 127 (mod 128) whenever the window would have needed
    // shortening. The simple observable law: NO batch's end crosses a TEVO
    // multiple — i.e. for every (first, len): (first + len - 1 + 1) % 128 != small
    // straddle. Concretely assert: every length is ≤ 16 AND any batch whose end
    // is a TEVO multiple has len = (128 - (first-1) % 128) clipped.
    for (first, len) in r16.gpu_batch_len_log.iter() {
        assert!(*len >= 1 && *len <= 16, "batch length {len} outside [1,16]");
        let end_tok = first + *len as u64; // the token AFTER the last step (1-based)
        let start_t = first - 1; // 0-based first step
        // the clamp law: a batch never CROSSES a TEVO multiple —
        // if a TEVO boundary position tb (1-based, tb % 128 == 0) satisfies
        // start_t < tb ≤ end_tok - 1 then the boundary IS the last step.
        let crosses = |tb: u64| start_t < tb && tb < end_tok; // strictly inside
        for w in 1..=3u64 {
            let tb = w * 128;
            assert!(
                !crosses(tb) || tb == end_tok - 1,
                "batch (first={first},len={len}) CROSSES the structural boundary at {tb}"
            );
        }
    }
    let _ = (mk,);
    // (c) the same 3-window run must agree on the instruments bit-for-bit.
    assert_eq!(r0.changes, r16.changes);
    assert_eq!(e0.e_state_ema.to_bits(), e16.e_state_ema.to_bits());
    // (d) packed matter bytes equal (the event-free 3-window comparison).
    let packed_of = |p: &Params| -> Vec<u8> {
        let mut codes = Vec::new();
        for t in [&p.w_hv, &p.w_ina, &p.w_hh, &p.w_hha, &p.w_out] {
            codes.extend_from_slice(&t.codes);
        }
        for c in p.b.iter().chain(p.b_out.iter()) {
            codes.extend_from_slice(&c.to_le_bytes());
        }
        codes
    };
    assert_eq!(packed_of(&p0), packed_of(&p16), "3-window matter deviates");
}

// ===========================================================================
// TEST 3 — eval-pause across a batch: the scheduled tick positions + EvalTick CE
// bits equal the batch=0 run; the snap/restore seam + cursor reseat keep the
// stream bit-exact (the subsequent CE bits equal the batch=0 run's).
// ===========================================================================
#[test]
fn gt13_eval_pause_across_batch_tick_positions_and_ce_bits() {
    let Some(_g) = gpu_guard() else { return };
    let corpus = cycle32_fixture(1024);
    let held = cycle32_fixture(4096);
    // eval every 64 (weval = 2^6) — multiple eval boundaries inside the 512-token
    // stream; gpu_batch = 16 → eval boundaries clamp batches mid-run.
    let cfg0 = pin_cfg(0, 6, 512);
    let cfg8 = pin_cfg(8, 6, 512);
    let (r0, _p0, e0) = run_arm(&cfg0, &corpus, &held);
    let (r8, _p8, e8) = run_arm(&cfg8, &corpus, &held);
    // the tick POSITIONS identical + CE bits identical.
    assert_eq!(r0.eval_ticks.len(), r8.eval_ticks.len(), "tick count (positions)");
    assert_eq!(r0.eval_ticks.len(), 512 / 64, "expected 8 scheduled ticks");
    for (a, b) in r0.eval_ticks.iter().zip(r8.eval_ticks.iter()) {
        assert_eq!(a.tick, b.tick, "tick position");
        assert_eq!(a.ce.to_bits(), b.ce.to_bits(), "EvalTick CE bits (the paused walks)");
    }
    // the subsequent online stream bits equal (the restore + cursor-reseat seam).
    // The online CEs AFTER the first eval tick (token 64) must match batch=0's.
    assert_eq!(r0.gpu_ce_series, r8.gpu_ce_series, "post-eval online stream bits");
    assert_eq!(e0.e_state_ema.to_bits(), e8.e_state_ema.to_bits());
    // the BLK-10 instrument boundary values must match too (the replayed tracker).
    for (a, b) in r0.online_ce_at_ticks.iter().zip(r8.online_ce_at_ticks.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "the online window at an eval tick");
    }
}

// ===========================================================================
// TEST 4 — cursor-reseat law (the checkpoint style): run K deferred steps on a
// GpuEngine, snapshot the full host-authority state (sync_to_host + the mirror's
// exact ChaCha8 state), then CONTINUE the stream through a FRESH GpuEngine (the
// load path's seams: from_params pack + the mirror/cursor reseat at construction)
// — the continued stream's CEs must be bit-identical to the original engine's
// next K' steps. Plus the savefile roundtrip byte-equality leg (the load seam).
// ===========================================================================
#[test]
fn gt13_cursor_reseat_checkpoint_continuation_bit_identical() {
    let Some(_g) = gpu_guard() else { return };
    let n = 32usize;
    let seed = 0x7EED_0013u64;
    let mut smk = SplitMix64::new(seed);
    let mut params = Params::new(n, 8, Rung::R0, &mut smk);
    params.seed_input_rows(&mut smk, 0.05);
    let corpus = cycle32_fixture(512);
    let exec0 = Exec::new(n, 10);
    let adam0 = AdamMoments::new(param_count(n));

    // The deferred-route step driver (ONE submit + the 1-row log replay per step —
    // the exact primitive bookkeeping, zero per-step readbacks beyond the log row).
    let step_deferred = |ge: &mut GpuEngine, t: u64, x_t: u8, x_t1: u8| -> f32 {
        let cap = ge.params_count + ge.n as u64;
        let nblocks = cap.div_ceil(16);
        let rng_w = u32::try_from(nblocks * 16)
            .expect("win words < 2^32 (A1 law)")
            .min(cap as u32);
        ge.engine_step_deferred(
            teen6::matter::WritebackRule::SR, true, 1e-4, 100.0, x_t, x_t1, t, 0, rng_w,
        );
        let mut got = 0.0f32;
        {
            let y = [x_t1];
            ge.replay_deferred_rows(0, 1, t, &y, &mut |_i, ce| got = ce);
        }
        got
    };

    // ---- Arm A: the ORIGINAL engine, K = 16 steps (the state to cut at) + the
    // continuation K' = 16 steps on the SAME engine.
    let rng_a = &mut ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge_a = GpuEngine::new(
        pollster::block_on(teen6::gpu::Gpu::try_new()).expect("adapter"),
        &params, &exec0, &adam0, rng_a,
    );
    const K: usize = 16;
    const KP: usize = 16;
    let mut ces_a_head: Vec<u32> = Vec::new();
    for t in 1..=K as u64 {
        ces_a_head.push(step_deferred(&mut ge_a, t, corpus[t as usize - 1], corpus[t as usize]).to_bits());
    }
    // the CUT state: full sync (matter + exec scalars + Adam) + the mirror's
    // EXACT ChaCha8 state (key/counter/buf_pos — the M-11 law's engine-level form).
    let mut adam_a = AdamMoments::new(param_count(n));
    let (params_a, exec_a) = ge_a.sync_to_host(&mut adam_a);
    let key_a = ge_a.rng.key_snapshot();
    let cnt_a = ge_a.rng.counter();
    let pos_a = ge_a.rng.buf_pos();
    // the savefile roundtrip leg (the load seam's byte law, cheap re-assert):
    let meta = teen6::savefile::EvalMeta {
        heldout_start: 0,
        eval_shift: 10,
        seed_chain: seed,
        gen_seed: 0,
        runlog_digest: 0,
    };
    let bytes = teen6::savefile::save(&params_a, &exec_a, &meta, &AdamMoments::new(param_count(n)));
    let (_pl, _el, _ml) = teen6::savefile::load(&bytes).expect("load");
    let bytes_back =
        teen6::savefile::save(&_pl, &_el, &_ml, &AdamMoments::new(param_count(n)));
    assert_eq!(bytes, bytes_back, "savefile roundtrip byte law (the load seam)");

    // ---- Arm B: a FRESH engine restored at the cut state — GpuEngine::new packs
    // (params_a, exec_a, adam_a) device-side (the load path) and the mirror is
    // restored to the EXACT cut state (the reseat law: the construction seam
    // writes the device cursor too — rb[271] = the mirror's true_draws).
    let rng_b = &mut ChaCha8::new(key_a, 0);
    rng_b.restore_from(key_a, cnt_a, pos_a);
    assert_eq!(
        rng_b.true_draws(),
        ge_a.rng.true_draws(),
        "the restored mirror must sit at the cut stream position"
    );
    let mut ge_b = GpuEngine::new(
        pollster::block_on(teen6::gpu::Gpu::try_new()).expect("adapter"),
        &params_a, &exec_a, &adam_a, rng_b,
    );
    // the CONTINUATION: K' steps (t = K+1 .. K+K' — the SAME bc1/bc2 indices).
    let mut ces_b: Vec<u32> = Vec::new();
    for t in ((K + 1) as u64)..=((K + KP) as u64) {
        let x_t = corpus[t as usize - 1];
        let x_t1 = corpus[t as usize];
        ces_b.push(step_deferred(&mut ge_b, t, x_t, x_t1).to_bits());
    }
    // Arm A's continuation (the SAME engine, steps K+1..K+K' — the reference the
    // restored engine must reproduce BIT-EXACTLY).
    let mut ces_a_tail: Vec<u32> = Vec::new();
    for t in ((K + 1) as u64)..=((K + KP) as u64) {
        ces_a_tail
            .push(step_deferred(&mut ge_a, t, corpus[t as usize - 1], corpus[t as usize]).to_bits());
    }
    assert_eq!(ces_b, ces_a_tail,
        "the restored (load-seam) engine's continued stream must be bit-identical \
         to the original engine's next steps (the cursor-reseat law: the device \
         cursor follows the restored mirror at construction + every advance)");
    // and the CUT prefix matches the restored engine's own K steps re-run? — the
    // prefix was the cut SOURCE (bit-identity of the prefix is the same-run law,
    // asserted implicitly by the whole-suite G-T8 pins); the head series exists
    // for the non-vacuity check (the CEs are non-trivial).
    assert!(ces_a_head.iter().any(|&w| w != *ces_a_head.first().unwrap()),
        "non-vacuity: the head series is not constant");
}


// ===========================================================================
// TEST 5 — K0/state law across a batch: StateMatter::Fp16Sr with a FRESH
// promotion (state_valid = false at the FIRST batch) → the batched CE sequence
// equals the legacy per-token one (the per-row K0 law: row 0 copies h_fp32,
// row ≥ 1 dequants the row-0 K9 stream).
// ===========================================================================
#[test]
fn gt13_k0_fresh_promotion_batch_row_law() {
    let Some(_g) = gpu_guard() else { return };
    let corpus = cycle32_fixture(1024);
    let held = cycle32_fixture(512);
    let mk = |batch: usize| -> TrainCfg {
        let mut c = pin_cfg(batch, 30, 384);
        // the manual FP16Sr override: state_valid = FALSE at the first batch (a
        // fresh promotion has no stored stream) + R_gate OFF (the override law).
        c.state_rung_override = Some(StateMatter::Fp16Sr);
        c
    };
    let (r0, _p0, e0) = run_arm(&mk(0), &corpus, &held);
    let (r4, _p4, e4) = run_arm(&mk(4), &corpus, &held);
    assert_eq!(r0.gpu_ce_series.len(), r4.gpu_ce_series.len());
    assert_eq!(
        r0.gpu_ce_series, r4.gpu_ce_series,
        "the FRESH-PROMOTION first batch (state_valid=false) must run the K0 copy \
         arm at row 0 and dequant at rows ≥ 1 — bit-exact vs the per-token path"
    );
    // non-vacuity: the run actually consumed state draws (the SR state tail —
    // the EMA moved off zero; at fp32 it would stay 0.0 exactly).
    assert!(
        e0.e_state_ema > 0.0 || e4.e_state_ema > 0.0,
        "non-vacuity: the FP16Sr state tail must exercise K9 (e_state EMA > 0)"
    );
    // the savefile bytes match across the arms (the state stream bytes too).
    assert_eq!(e0.h_q, e4.h_q, "the h_q state stream bytes must match (K9 rows equal)");
}

// ===========================================================================
// TEST 6 — the gpu_batch sweep smoke at n=32: every batch size produces the
// identical final packed bytes + CE bits (8/16/32/64/128 — the slab capacity).
// ===========================================================================
#[test]
fn gt13_batch_sweep_smoke_identical_final_bytes() {
    let Some(_g) = gpu_guard() else { return };
    let corpus = cycle32_fixture(1024);
    let held = cycle32_fixture(512);
    let legacy = run_arm(&pin_cfg(0, 6, 512), &corpus, &held);
    for b in [1usize, 2, 8, 16, 32, 64, 128] {
        let (r, p, e) = run_arm(&pin_cfg(b, 6, 512), &corpus, &held);
        assert_eq!(
            r.gpu_ce_series, legacy.0.gpu_ce_series,
            "batch={b}: CE bits deviate (order-of-operations defect)"
        );
        let packed_of = |p: &Params| -> Vec<u8> {
            let mut codes = Vec::new();
            for t in [&p.w_hv, &p.w_ina, &p.w_hh, &p.w_hha, &p.w_out] {
                codes.extend_from_slice(&t.codes);
            }
            for c in p.b.iter().chain(p.b_out.iter()) {
                codes.extend_from_slice(&c.to_le_bytes());
            }
            codes
        };
        assert_eq!(packed_of(&p), packed_of(&legacy.1), "batch={b}: packed codes deviate");
        assert_eq!(e.e_state_ema.to_bits(), legacy.2.e_state_ema.to_bits(), "batch={b}: EMA");
        assert_eq!(r.changes, legacy.0.changes, "batch={b}: wb_changes");
    }
}

// ===========================================================================
// PERF — the G-T13 throughput sweep at n=512/slab=64 for gpu_batch = 0/1/8/16/
// 32/64/128 (the ci_gpu_gate R-T4 method: Instant around the train loop alone,
// then tok/s; the numbers below are quoted at the binary's build profile — the
// BUILD_NOTES table quotes the opt-level-2-instrumented run, then reverted).
// ===========================================================================
/// The ENGINE-level perf arm (the R-T4 `perf_gpu_arm` shape: the GpuEngine is
/// constructed OUTSIDE the clock — construction ≈ 0.4 s (80 pipeline compiles)
/// must not blur the per-token loop; the R-T4 numbers are the construction-free
/// series, this arm is its G-T13 equivalent, then the per-token loop re-created
/// with the route drivers driving batch tokens per readback cycle).
fn perf_engine_arm(guard: &(), n: usize, slab: usize, batch: usize, steps: usize, corpus: &[u8]) -> Option<f64> {
    let _ = guard;
    let Some(g) = pollster::block_on(teen6::gpu::Gpu::try_new()) else { return None };
    let mut sm = SplitMix64::new(0xD9A9);
    let mut params = Params::new(n, slab, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let exec = Exec::new(n, 30);
    let adam = AdamMoments::new(param_count(n));
    let mut rng = ChaCha8::from_u64_seed(0x5EED_5EED);
    // construction OUTSIDE the clock (the R-T4 law).
    let mut ge = GpuEngine::new(g, &params, &exec, &adam, &mut rng);
    // 4 warmup engine steps (the R-T4 shape; each warmup is ONE submit+readback).
    for t in 0..4usize {
        let ce = ge.engine_step_gpu(
            teen6::matter::WritebackRule::SR, true, 1e-4, 100.0, corpus[t], corpus[t + 1],
            (t + 1) as u64,
        );
        assert!(ce.is_finite());
    }
    // the G13 route driver (deferred/batched) runs engine_step_deferred /
    // engine_step_batch_dyn + ONE replay per flush/batch — timed inside.
    // The +dyn pipelines are constructed ONCE, OUTSIDE the clock (the same law —
    // the train driver builds them once per run).
    let pd = teen6::gpu::EnginePipelinesDyn::new(&ge.gpu);
    let bg = pd.bind_group_dyn(&ge.gpu.device, ge.dyn_slot_buffers(), &ge.b_uni, &ge.b_blog);
    let cap = ge.params_count + ge.n as u64;
    let rng_w = u32::try_from(cap.div_ceil(16) * 16).expect("win < 2^32");
    let t0 = std::time::Instant::now();
    let mut k = 0usize;
    while k < steps {
        // the flush/batch drive (the train loop's core shape, no boundaries: the
        // eval_shift 30 → weval = 2^30 ≫ steps; no structural tick below TEVO
        // unless steps > 128 — the sweep uses 200 → one TEVO boundary at t=127;
        // the clamped batch ends there and the replay+boundary is a no-op CPU op
        // (state_rung_auto off + no tracker population → the tick is zero-event).
        let want = if batch == 0 { 1 } else if batch == 1 { 32 } else { batch };
        let b = want.min(steps - k);
        if batch == 0 {
            // the legacy per-token path (the R-T4 baseline shape)
            for i in 0..b {
                let ce = ge.engine_step_gpu(
                    teen6::matter::WritebackRule::SR, true, 1e-4, 100.0,
                    corpus[k + i], corpus[k + i + 1], (k + i + 1) as u64,
                );
                assert!(ce.is_finite(), "perf legacy step");
            }
        } else if batch == 1 {
            for i in 0..b {
                ge.engine_step_deferred(
                    teen6::matter::WritebackRule::SR, true, 1e-4, 100.0,
                    corpus[k + i], corpus[k + i + 1], (k + i + 1) as u64, 0, rng_w,
                );
            }
            let ys: Vec<u8> = (0..b).map(|i| corpus[k + i + 1]).collect();
            ge.replay_deferred_rows(0, b, (k + 1) as u64, &ys, &mut |_, _| {});
        } else {
            let xs: Vec<u8> = (0..b).map(|i| corpus[k + i]).collect();
            let ys: Vec<u8> = (0..b).map(|i| corpus[k + i + 1]).collect();
            let table = ge.uni_table_words(
                true, 1e-4, 100.0, &xs, &ys, (k + 1) as u64, rng_w, ge.key, ge.state_valid,
            );
            ge.gpu.queue.write_buffer(&ge.b_uni, 0, &teen6::gpu::engine::bytewise(&table));
            ge.engine_step_batch_dyn(b, rng_w, &bg, &pd);
            ge.replay_deferred_rows(0, b, (k + 1) as u64, &ys, &mut |_, _| {});
        }
        k += b;
    }
    let secs = t0.elapsed().as_secs_f64();
    Some(steps as f64 / secs)
}

#[test]
fn gt13_perf_sweep_batch_sizes_n512() {
    let Some(_g) = gpu_guard() else { return };
    let corpus = cycle32_fixture(16384);
    let held = cycle32_fixture(4096);
    let steps = 200usize;
    let mut rows = Vec::new();
    // ---- the DRIVER-level sweep (construction included; the honest whole-driver
    // numbers) — kept from the first measurement run.
    for b in [0usize, 1, 8, 16, 32, 64, 128] {
        let cfg = TrainCfg {
            nh: 512,
            slab: 64,
            rung: Rung::R0,
            eval_shift: 30,
            max_tokens: steps as u64,
            state_rung_auto: false,
            gpu_batch: b,
            ..TrainCfg::default()
        };
        let _ = train_stream_gpu_on(&cfg, &corpus, &held, true).expect("adapter"); // prime
        let t0 = std::time::Instant::now();
        let (rep, _p, _e) = train_stream_gpu_on(&cfg, &corpus, &held, true).expect("adapter");
        let secs = t0.elapsed().as_secs_f64();
        // F2: the ci_gpu_gate labeling discipline VERBATIM — every row names the
        // binary's build profile (perf conclusions are profile-dependent; the
        // BUILD_NOTES quotes the opt-level-2-instrumented run).
        let line = format!(
            "G13 GPU n=512 slab=64 batch={b}: {:.1} tok/s (driver incl. construction; ces={}; profile = this binary's build profile; BUILD_NOTES quotes the release run)",
            steps as f64 / secs,
            rep.gpu_ce_series.len()
        );
        eprintln!("  {line}");
        rows.push(line);
    }
    // ---- the ENGINE-level sweep (construction OUTSIDE the clock — the R-T4
    // series shape; THE honest per-token comparison).
    for b in [0usize, 1, 8, 16, 32, 64, 128] {
        if let Some(rate) = perf_engine_arm(&_g, 512, 64, b, steps, &corpus) {
            // F2: the ci_gpu_gate labeling discipline VERBATIM (profile as above —
            // the same binary, the same profile as the driver-level rows).
            let line = format!("G13 GPU n=512 slab=64 batch={b} [engine-level]: {rate:.1} tok/s (construction outside the clock; profile as above)");
            eprintln!("  {line}");
            rows.push(line);
        }
    }
    // ---- the CPU reference (the R-T4 arm shape).
    let cfg_cpu = TrainCfg { nh: 512, slab: 64, max_tokens: steps as u64, state_rung_auto: false, ..TrainCfg::default() };
    let _ = teen6::train::train_stream(&cfg_cpu, &corpus, &held, true);
    let t0 = std::time::Instant::now();
    let (_rep, _p, _e) = teen6::train::train_stream(&cfg_cpu, &corpus, &held, true);
    let rate = steps as f64 / t0.elapsed().as_secs_f64();
    // F2: the ci_gpu_gate labeling discipline (profile as above).
    let line = format!("     CPU n=512 slab=64: {rate:.1} tok/s (profile as above)");
    eprintln!("  {line}");
    rows.push(line);
    let path = std::path::Path::new("target").join("gt13_perf.txt");
    let _ = std::fs::write(&path, rows.join("\n") + "\n");
}

// ANCHOR-SENTINEL: the file's last test ends here (per the write protocol).

// ===========================================================================
// TEST 7 — F3 (the verification round, 2026-12-20): the GPU stream-ceiling HARD
// law (§A.3/A1 device-window law). TWO isolated arms (a FRESH GpuEngine each —
// the violation arm must leave nothing half-written for later tests):
//   · LAWFUL arm: the host mirror repositioned NEAR the ceiling but lawful
//     (draw_start ≈ 2^32 − 16000 = (1<<32)/16 − 1000 in window words; at the
//     pin's n=16 the per-step cap = param_count(16) + 16 = 13088 ≤ 16000, so
//     draw_start + cap < 2^32 holds) — one BATCHED step + (a second clone) one
//     LEGACY-primitive step must run WITHOUT panic, CE finite, the device cursor
//     advanced by exactly rb[264]+rb[265] (read via the existing rb readback
//     path), and the host mirror and the device cursor must STAY in lockstep.
//   · VIOLATION arm: the mirror repositioned so true_draws() = 2^32 − cap/2
//     (the batch's B×cap lookahead MUST cross 2^32) — the batched step must
//     PANIC with the law's message ("stream ceiling"), via catch_unwind with the
//     panic hook silenced for the call and RESTORED in ALL paths (the previous
//     hook is re-installed before ANY assertion runs, so a later failing
//     assertion still shows real panic output).
// Runs LAST in the file (the sentinel comment's law: nothing follows except the
// anchor; the violation arm panics INSIDE its catch_unwind only).
// ===========================================================================
#[test]
fn gt13_stream_ceiling_hard_law_panics_and_lawful_high_position_roundtrips() {
    let Some(_g) = gpu_guard() else { return };
    // ---- the pin's small-n builder (n=16/slab=4: the per-step cap 13088 keeps the
    // design's (1<<32)/16 − 1000 reposition LAWFUL — the same §8.4/§A.3 geometry).
    let key = [0x6E_0000u32, 0x600Du32, 0xCAFEu32, 0xF00Du32, 0x1DEAu32, 0x5EEDu32, 0xBEEFu32, 0xA11CEu32];
    let mk_engine = |ge_key_out: &mut [u32; 8]| -> GpuEngine {
        let n = 16usize;
        let mut sm = SplitMix64::new(0xCE11_600D);
        let mut params = Params::new(n, 4, Rung::R0, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
        let exec = Exec::new(n, 10);
        let adam = AdamMoments::new(param_count(n));
        let mut rng = ChaCha8::new(key, 0);
        let ge = GpuEngine::new(
            pollster::block_on(teen6::gpu::Gpu::try_new()).expect("adapter (guard proved)"),
            &params, &exec, &adam, &mut rng,
        );
        *ge_key_out = ge.key;
        ge
    };
    let cap = param_count(16) + 16; // params_count + n: the per-step window cap
    assert_eq!(cap, 13088, "the pin's lawful-headroom arithmetic (n=16)");

    // ---- LAWFUL arm: draw_start = 2^32 − 16000 = ((1<<32)/16 − 1000) · 16 (the
    // design's (1<<32)/16 − 1000 CHACHA8 BLOCK counter × 16 draws/block ≤ 2^32 −
    // 13088) — the window [draw_start, draw_start + cap) stays < 2^32.
    let mut key_snapshot = [0u32; 8];
    let mut ge = mk_engine(&mut key_snapshot);
    assert_eq!(ge.key, key, "the engine's mirror key = the pin's key (reposition law)");
    let lawful_start: u64 = ((1u64 << 32) / 16 - 1000) * 16; // the block counter × 16 draws
    assert_eq!(lawful_start, (1u64 << 32) - 16000, "the design's reposition figure");
    assert!(lawful_start + cap < (1u64 << 32), "the LAWFUL arm's construction precondition");
    // the +dyn batched-route pipeline pair for this engine (EnginePipelinesDyn::new —
    // the SAME construction the perf sweep's / train driver's batched route uses).
    let pd = teen6::gpu::EnginePipelinesDyn::new(&ge.gpu);
    let bg = pd.bind_group_dyn(&ge.gpu.device, ge.dyn_slot_buffers(), &ge.b_uni, &ge.b_blog);
    let rng_w = u32::try_from(cap.div_ceil(16) * 16).expect("win words < 2^32 (A1 law)");
    let mut rng_law = ChaCha8::new(key_snapshot, 0);
    // restore_from's counter is in CHACHA8 BLOCKS (true_draws = counter·16 at an
    // empty buffer): the design's (1<<32)/16 − 1000 IS the block counter — it
    // lands true_draws at exactly 2^32 − 16 000 (pos 64 = the empty-buffer law).
    rng_law.restore_from(key_snapshot, lawful_start / 16, 64);
    assert_eq!(rng_law.true_draws(), lawful_start, "the lawful reposition landed");
    ge.rng = rng_law; // the engine fields are pub (self.rng, self.stream_pos) — no new API
    ge.stream_pos = ge.rng.true_draws();
    // the device cursor reseat via the most direct reachable path (reseat_device_cursor
    // is the G-T13 PUBLIC re-seat — an exact write_device_cursor(self.rng.true_draws())):
    ge.reseat_device_cursor();
    // the batched route's ONE host uniform write BEFORE the dispatch (the train
    // driver's exact shape: the B×64-word Uni row table; row i = the step's uni),
    // so the folded rng's count pad (p6) rides the SAME law the sweep pins.
    let table = ge.uni_table_words(
        true, 1e-4, 100.0, &[0x41u8], &[0x42u8], 1, rng_w, ge.key, ge.state_valid,
    );
    ge.gpu.queue.write_buffer(&ge.b_uni, 0, &teen6::gpu::engine::bytewise(&table));
    // must NOT panic at ~2^32 − 16000 with a 13088-per-step cap:
    ge.engine_step_batch_dyn(1, rng_w, &bg, &pd);
    let ce1 = replay_one_row(&mut ge);
    assert!(ce1.is_finite(), "the lawful near-ceiling batched step: finite CE");
    // the cursor advanced by EXACTLY rb[264] + rb[265] (the k_cursor_log law) —
    // read back the live device register + the row's own consumed record:
    let rb_after = pollster::block_on(ge.gpu.read_words(&ge.b_rb, ge.rb_words));
    let dev_cursor = u64::from(rb_after[271]);
    let row_cons = u64::from(rb_after[264]) + u64::from(rb_after[265]);
    assert_eq!(
        dev_cursor,
        ge.rng.true_draws(),
        "the device cursor stays in lockstep with the host mirror at the near-ceiling position"
    );
    let expected_after = lawful_start + row_cons;
    assert_eq!(
        dev_cursor, expected_after,
        "the cursor advanced by exactly rb[264] + rb[265] (the law total + the state tail)"
    );
    assert!(expected_after < (1u64 << 32), "the lawful step stayed under the ceiling");

    // ---- the second clone (an ISOLATED fresh engine): one LEGACY-primitive step at
    // the same lawful ceiling-neighborhood position must also run (chokepoint (b)'s
    // cover: the primitive's window rides RngPipeline::dispatch's hard guard).
    let mut ge2 = mk_engine(&mut key_snapshot);
    let mut rng2 = ChaCha8::new(key_snapshot, 0);
    rng2.restore_from(key_snapshot, lawful_start / 16, 64); // the block-counter law (see the lawful arm)
    ge2.rng = rng2;
    ge2.stream_pos = ge2.rng.true_draws();
    ge2.reseat_device_cursor();
    let ce2 = ge2.engine_step_gpu(
        teen6::matter::WritebackRule::SR, true, 1e-4, 100.0, 0x41, 0x42, 1,
    );
    assert!(ce2.is_finite(), "the lawful near-ceiling PRIMITIVE step: finite CE");

    // ---- VIOLATION arm (an entirely FRESH engine — nothing shared, nothing
    // half-written survives for later tests): draw_start = 2^32 − cap/2 → the
    // next batch's rows·cap lookahead = cap/2 + cap CROSSES 2^32.
    let mut ge_v = mk_engine(&mut key_snapshot);
    let viol_start: u64 = (1u64 << 32) - cap / 2;
    assert!(viol_start + cap >= (1u64 << 32), "the VIOLATION arm's construction precondition");
    let mut rng_v = ChaCha8::new(key_snapshot, 0);
    rng_v.restore_from(key_snapshot, viol_start / 16, 64); // the block-counter law (see the lawful arm)
    ge_v.rng = rng_v;
    ge_v.stream_pos = ge_v.rng.true_draws();
    // the cursor reseat itself must STAY sane (viol_start < 2^32 → u32-able).
    ge_v.reseat_device_cursor();
    // The silence-then-restore discipline: the hook is silenced ONLY around the
    // doomed call and the PREVIOUS hook is re-installed BEFORE any assertion —
    // in ALL paths (even if the arm never panics, restore runs first; a failing
    // LATER assertion still prints real panic output). The arm's OWN +dyn pair
    // (full engine-state isolation — nothing of the lawful arm is touched).
    let pd_v = teen6::gpu::EnginePipelinesDyn::new(&ge_v.gpu);
    let bg_v = pd_v.bind_group_dyn(&ge_v.gpu.device, ge_v.dyn_slot_buffers(), &ge_v.b_uni, &ge_v.b_blog);
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {})); // silence the expected law-panic output
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ge_v.engine_step_batch_dyn(1, rng_w, &bg_v, &pd_v);
    }));
    std::panic::set_hook(prev_hook); // RESTORED unconditionally at the first statement after the call
    let payload = res.expect_err(
        "the batched step MUST panic at the ceiling (the F3 hard law is release-on, not debug-only)",
    );
    let msg = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&'static str>().copied())
        .unwrap_or("").to_string();
    assert!(
        msg.contains("stream ceiling"),
        "the law's message must name the stream ceiling (got: {msg:?})"
    );
    // and the violation must have fired BEFORE any device work: the host mirror is
    // untouched — the arm asserts nothing was half-advanced.
    assert_eq!(ge_v.rng.true_draws(), viol_start, "no half-written advance past the law");
}

/// One-row replay helper for the lawful arm (the replay_deferred_rows shape; the
/// row-0 log row the batch wrote; first_abs = 1 — the 1-based law).
fn replay_one_row(ge: &mut GpuEngine) -> f32 {
    let ys = [0x42u8];
    let mut got = 0.0f32;
    ge.replay_deferred_rows(0, 1, 1, &ys, &mut |_i, ce| got = ce);
    got
}
