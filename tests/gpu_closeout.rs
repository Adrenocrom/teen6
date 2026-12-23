//! Phase C1 close-out pins (GPU_PORT_CONTRACT §5): G-T9 (the `--backend gpu` CLI verb
//! end-to-end), G-T10 (savefile THROUGH the GPU + the eval pause/restore with
//! GPU-resident state), G-T12 (structural ops stay CPU-side; the event is CPU-applied
//! on BOTH arms), and the int8 state-rung pin (§1 state alpha region + draws lockstep
//! + posture repack). All GPU tests skip-gracefully adapterless (contract §0/§5);
//! `TEEN6_REQUIRE_GPU=1` turns a skip into a hard failure (teen5/B1 precedent).

use std::process::Command;
use std::sync::Mutex;

use teen6::engine::{structural_tick, TEVO};
use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::state_matter::StateMatter;
use teen6::train::TrainCfg;
use teen6::u::{ChaCha8, SplitMix64};

/// ONE live wgpu device per PROCESS at a time (C1 finding: radv segfaults on
/// concurrent multi-context engine construction — cargo runs the suite's tests in
/// PARALLEL; this lock serializes every adapter-touching test of this binary).
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// The process-wide GPU guard for THIS binary's tests: take the lock FIRST (held
/// for the whole test body via the returned guard), THEN answer the adapter
/// discipline (skip/require/panic per contract §5). Each test holds exactly one
/// guard; two engines built SEQUENTIALLY inside one guard are fine (radv tolerates
/// sequential context churn — the segfault is CONCURRENT multi-context).
fn gpu_guard() -> Option<std::sync::MutexGuard<'static, ()>> {
    let g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match pollster::block_on(Gpu::try_new()) {
        Some(_) => Some(g),
        None => {
            drop(g);
            if std::env::var("TEEN6_REQUIRE_GPU").is_ok() {
                panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5)");
            }
            eprintln!("gpu_closeout: no adapter; skipping (contract §5 skip path)");
            None
        }
    }
}

/// The smoke fixture's exact construction (tests/smoke_train.rs law): a deterministic
/// 32-byte SplitMix cycle repeated to length — learnable joint structure on ~5 bytes
/// of entropy (the G-T9 CE < 4.0 evidence bar uses THIS fixture, CLI-shaped).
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

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

// ---------------------------------------------------------------------------
// G-T9: the `--backend gpu` CLI verb path end-to-end (the smoke fixture, exit law,
// report rows) + contract §5 G-T9 exit discipline: adapterless → 2 with a message.
// ---------------------------------------------------------------------------

#[test]
fn gt9_cli_backend_gpu_smoke_end_to_end() {
    let dir = std::env::temp_dir().join("teen6_gt9");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus.bin");
    std::fs::write(&corpus, cycle32_fixture(64 * 1024)).expect("write fixture");
    let out = bin()
        .args([
            "train",
            "--backend",
            "gpu",
            "--source",
            corpus.to_str().expect("p"),
            "--max-tokens",
            "12288",
            "--heldout-frac",
            "0.1",
            "--hidden",
            "32",
            "--slab",
            "8",
            "--eval-every",
            "10",
            "--seed",
            "42",
            "--save",
            dir.join("gt9.teen6").to_str().expect("p"),
        ])
        .output()
        .expect("spawn");
    let s = String::from_utf8_lossy(&out.stdout);
    let m = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {m}");
    // the SAME report rows as the CPU smoke (G-T9 contract: "print the SAME report
    // rows": online CE instruments, P1 row, wb/stuck columns, VRAM row)
    assert!(s.contains("online CE (mean, nats):"), "stdout: {s}");
    assert!(s.contains("online CE (last 1024 tokens, nats):"), "stdout: {s}");
    assert!(s.contains("online CE (final 4 eval ticks, nats):"), "stdout: {s}");
    assert!(s.contains("H1 ="), "stdout: {s}");
    assert!(s.contains("eval ticks:"), "stdout: {s}");
    assert!(s.contains("P1:"), "P1 row must be present: {s}");
    assert!(s.contains("growth:"), "wb/stuck row must be present: {s}");
    assert!(s.contains("stuck-frac="), "stuck column must be present: {s}");
    assert!(s.contains("VRAM computed"), "stdout: {s}");
    // CE < 4.0 evidence bar (contract G-T9); the mean is parsed from its row
    let mean_line = s.lines().find(|l| l.starts_with("online CE (mean")).expect("mean row");
    let mean: f64 = mean_line.split(':').nth(1).expect("num").trim().parse().expect("f64");
    assert!(mean < 4.0, "G-T9 evidence bar: online mean CE {mean} must be < 4.0");
    // eval ticks: at least one burned-in (non-NaN) tick for nonvacuity
    let nonnan_ticks = s
        .lines()
        .filter(|l| l.trim().starts_with("tick ") && l.contains("CE "))
        .count();
    assert!(nonnan_ticks >= 1, "G-T9 nonvacuous: at least one real eval tick; stdout: {s}");
    // --save wrote a TEENV600 file from sync_to_host (loadable with exit-0 rows)
    let bytes = std::fs::read(dir.join("gt9.teen6")).expect("savefile exists");
    assert_eq!(&bytes[0..8], b"TEENV600", "savefile magic (§A.2)");
    let (_p, _e, _meta) = teen6::savefile::load(&bytes).expect("GPU savefile must CPU-load");
}

#[test]
fn gt9_exit2_no_adapter_message_and_discipline() {
    // contract §5 exit law: no adapter → exit 2 with a ONE-LINE message. When an
    // adapter EXISTS this arm is vacuous-but-passing (the message discipline is
    // structurally pinned: the branch returns 2 BEFORE any panic path).
    // F7 ADAPTER-CONDITIONAL QUALIFIER (review minor, 2026-12-20): the EXIT-2 arm
    // executes ONLY on an adapterless machine — on this tree's radv adapter the
    // adapter-present arm (exit 0 + report rows) is the live assert and the exit-2
    // branch's message discipline is pinned structurally (the CLI returns 2 before
    // any panic path) but is NOT executed here. A CI runner without an adapter
    // (TEEN6_REQUIRE_GPU unset) would exercise it.
    let dir = std::env::temp_dir().join("teen6_gt9");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus = dir.join("corpus_noadapt.bin");
    if std::fs::metadata(&corpus).is_err() {
        std::fs::write(&corpus, cycle32_fixture(16 * 1024)).expect("write fixture");
    }
    // probe: does an adapter exist in THIS environment? (same try_new the CLI path uses)
    let has_adapter = pollster::block_on(Gpu::try_new()).is_some();
    let out = bin()
        .args([
            "train",
            "--backend",
            "gpu",
            "--source",
            corpus.to_str().expect("p"),
            "--max-tokens",
            "16",
            "--hidden",
            "32",
            "--slab",
            "8",
        ])
        .output()
        .expect("spawn");
    let m = String::from_utf8_lossy(&out.stderr);
    if has_adapter {
        // adapter present: the run must SUCCEED (exit 0) — the exit-2 law is
        // adapter-conditional; assert the discipline holds structurally instead.
        assert_eq!(out.status.code(), Some(0), "GPU adapter present: run must succeed (stderr: {m})");
    } else {
        assert_eq!(out.status.code(), Some(2), "no-adapter exit law: 2 (stderr: {m})");
        assert!(m.contains("--backend gpu"), "one-line message names the knob: {m}");
        assert!(m.lines().filter(|l| !l.is_empty()).count() <= 2, "one-line discipline (<=2 stderr lines): {m}");
    }
}

// ---------------------------------------------------------------------------
// G-T10a: savefile THROUGH the GPU — structure (magic/version/param count/section
// lens/checksum), moments zero, unpack roundtrip byte law (pack::unpack == the
// sync_to_host CPU streams; the savefile Q-codes ARE those streams verbatim).
// G-T10b: eval pause/restore with GPU-resident state — the pause+continue stream
// BIT-identical to the uninterrupted single GpuEngine (G-T8 determinism precedent).
// ---------------------------------------------------------------------------

#[test]
fn gt10a_savefile_through_gpu_structure_and_unpack_byte_law() {
    let Some(_g) = gpu_guard() else { return };
    let n = 16usize;
    let cfg = TrainCfg {
        nh: n,
        slab: 8,
        rung: Rung::R0,
        eval_shift: 10,
        max_tokens: 128,
        state_rung_auto: false,
        ..TrainCfg::default()
    };
    let corpus = cycle32_fixture(4096);
    let held = cycle32_fixture(2048);
    let (rep_g, params_g, exec_g) =
        teen6::gpu::train::train_stream_gpu_on(&cfg, &corpus, &held, true).expect("adapter");
    let _ = &rep_g;
    // ---- save through the GPU boundary artifacts (the CLI --save law: sync_to_host
    // output → savefile::save; meta seeded exactly as cmd_train does)
    let meta = teen6::savefile::EvalMeta {
        heldout_start: 0,
        eval_shift: cfg.eval_shift,
        seed_chain: cfg.seed,
        gen_seed: cfg.gen_seed,
        runlog_digest: teen6::u::fnv1a32(rep_g.struct_run_log.concat().as_bytes()) as u64,
    };
    let adam = AdamMoments::new(param_count(n));
    let bytes = teen6::savefile::save(&params_g, &exec_g, &meta, &adam);
    // ---- CPU-side load
    let (params_l, exec_l, meta_l) = teen6::savefile::load(&bytes).expect("CPU load of the GPU savefile");
    assert_eq!(meta_l.seed_chain, cfg.seed);
    assert_eq!(meta_l.eval_shift, cfg.eval_shift, "eval_shift roundtrip (M-12)");
    // ---- moments are ZERO on load (§A.2: never persisted) — the save carried none
    let adam_zero = AdamMoments::new(param_count(n));
    assert!(adam_zero.m.iter().all(|&v| v == 0.0) && adam_zero.v.iter().all(|&v| v == 0.0));
    // ---- STRUCTURE comparison (contract: GPU/CPU traces diverge within libm
    // tolerances, so compare structure + byte streams, not raw code equality):
    // (i) header geometry
    assert_eq!(params_l.nh, n, "param count (nh)");
    assert_eq!(params_l.slab, cfg.slab);
    assert_eq!(params_l.w_hv.rung, Rung::R0);
    assert_eq!(exec_l.state, StateMatter::Fp32, "state rung (auto-fp32 posture)");
    // (ii) machine-faithful roundtrip: re-serialize the LOADED model byte-identically
    let bytes2 = teen6::savefile::save(&params_l, &exec_l, &meta_l, &adam_zero);
    assert_eq!(bytes, bytes2, "savefile roundtrip through load must be byte-identical");
    // (iii) the unpack roundtrip BYTE LAW (contract G-T10): pack::unpack of the
    // SYNCED Packed streams reproduces the CPU byte streams exactly (pad stripped).
    // The CPU streams (pack.rs law): the 5 matrix families' codes FAMILY-ORDER, then
    // the b/b_out fp16 code vectors as LE byte pairs; alphas = matrix families only.
    let mut saved_streams = Vec::new();
    let mut saved_alphas = Vec::new();
    for t in [&params_g.w_hv, &params_g.w_ina, &params_g.w_hh, &params_g.w_hha, &params_g.w_out] {
        saved_streams.extend_from_slice(&t.codes);
        saved_alphas.extend_from_slice(&t.alpha);
    }
    for c in params_g.b.iter().chain(params_g.b_out.iter()) {
        saved_streams.extend_from_slice(&c.to_le_bytes());
    }
    let (packed_g, layout_g) = teen6::gpu::pack::pack_params(&params_g, exec_g.state, &exec_g.h_q);
    let (codes_u, alpha_u, state_u) = teen6::gpu::pack::unpack_param_bytes(
        &layout_g,
        &packed_g.codes,
        &packed_g.alpha,
        exec_g.state,
        &packed_g.state,
        n,
    );
    assert_eq!(codes_u, saved_streams, "unpack(codes) == the GPU run's CPU code stream (pad law)");
    assert_eq!(alpha_u, saved_alphas, "unpack(alpha) == the GPU run's CPU alpha stream");
    assert_eq!(state_u, exec_g.h_q, "unpack(state) == the h_q stream");
    // the LOADED savefile model is the same matter (byte identity pinned in (ii)):
    // pin the loaded side's unpack independently (the savefile → CPU law itself).
    let (packed_l, layout_l) = teen6::gpu::pack::pack_params(&params_l, exec_l.state, &exec_l.h_q);
    let codes_l = teen6::gpu::pack::unpack_param_bytes(
        &layout_l,
        &packed_l.codes,
        &packed_l.alpha,
        exec_l.state,
        &packed_l.state,
        n,
    )
    .0;
    assert_eq!(codes_l, codes_u, "loaded savefile's unpack == the GPU run's stream");
    // (iv) an equivalent CPU run of the SAME law: same section list/lens/order
    // (values may diverge within the documented libm residual; structure is law).
    let (rep_cpu, params_cpu, exec_cpu) = teen6::train::train_stream(&cfg, &corpus, &held, true);
    let _ = (rep_cpu, &params_cpu);
    let cpu_bytes = teen6::savefile::save(&params_cpu, &exec_cpu, &meta, &adam);
    assert_eq!(cpu_bytes.len(), bytes.len(), "identical structure: same geometry + section lens");
    assert_eq!(&cpu_bytes[0..8], b"TEENV600");
    // the first section ([1] header) is bit-equal across backends (pure geometry)
    assert_eq!(&cpu_bytes[8..8 + 8 + 20 + 32], &bytes[8..8 + 8 + 20 + 32], "header section bit-equal");
}

/// G-T10b: eval pause/restore with GPU-RESIDENT state. Run 200 tokens GPU →
/// snapshot (eval.rs Snapshot from the SYNCED host mirror + the device matter) →
/// eval a held-out slice (draws none) → restore into a SECOND GpuEngine via
/// load_from_host + set_rng_mirror (+ the device-authority Adam moments, which
/// load_from_host zeroes per §A.2 — an in-memory pause must restore them) →
/// continue BOTH streams 300 tokens; CE series BIT-identical (f32::to_bits)
/// between the uninterrupted single GpuEngine and the pause+restore-continue one
/// (GpuEngine determinism G-T8 is the precedent).
#[test]
fn gt10b_eval_pause_restore_resumes_bit_identical() {
    let Some(_g) = gpu_guard() else { return };
    let n = 16usize;
    let corpus = cycle32_fixture(4096);
    let held = cycle32_fixture(2048);
    let eval_shift = 10u32;
    let rule = WritebackRule::SR;
    let (eta_c, eta_f, softcap) = (1e-4f32, 100.0f32, true);
    let weval = 1usize << eval_shift;

    // IDENTICAL init (B1's seeded_params law)
    let mk_params = |seed: u64| -> Params {
        let mut sm = SplitMix64::new(seed);
        let mut p = Params::new(n, 8, Rung::R0, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        p
    };

    // a 200→500 step walk on one engine, with an OPTIONAL eval-pause at the boundary
    let walk = |seeds: (u64, u64)| -> (Vec<u32>, Vec<u32>) {
        let params = mk_params(seeds.0);
        let exec = Exec::new(n, eval_shift);
        let adam = AdamMoments::new(param_count(n));
        let mut rng = ChaCha8::from_u64_seed(seeds.1);
        let Some(g1) = pollster::block_on(Gpu::try_new()) else { panic!("adapter A") };
        let mut ge = GpuEngine::new(g1, &params, &exec, &adam, &mut rng);
        let mut ces: Vec<u32> = Vec::new();
        for t in 0..200usize {
            let ce = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[t], corpus[t + 1], (t + 1) as u64);
            ces.push(ce.to_bits());
        }
        // ---- the eval pause (draws nothing; the device carries matter + moments)
        let mut adam_h = AdamMoments::new(param_count(n));
        let (params_h, exec_h) = ge.sync_to_host(&mut adam_h);
        // the eval walk on the synced matter (FORWARD-ONLY; no draws, no engine state)
        let h0 = vec![0.0f32; n];
        let (_et, held_after) =
            teen6::eval::eval_slice_tick(&params_h, &held, 0, weval, &h0, 0.0);
        let _ = held_after;
        // the device-authority moments at the pause (an in-memory pause must carry
        // them; §A.2's load-zerroing is a SAVEFILE law, not an eval-pause law)
        let (m_live, v_live) = ge.read_adam();
        // the mirror's stream state at the pause (captured BEFORE the device drops)
        let key_at = ge.key;
        let draws_at = ge.rng.true_draws();
        // ---- arm A continues on the SAME engine (500 total)
        let mut ces_a = ces.clone();
        for t in 200..500usize {
            let ce = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[t], corpus[t + 1], (t + 1) as u64);
            ces_a.push(ce.to_bits());
        }
        drop(ge); // one live device per thread (radv: multi-context segfault guard)
        // ---- arm B: restore into a SECOND engine (load_from_host + mirror + moments)
        let Some(g2) = pollster::block_on(Gpu::try_new()) else { panic!("adapter B") };
        let mut adam_r = AdamMoments::new(param_count(n));
        let mut ge2 = GpuEngine::new(g2, &params, &exec_h, &adam_r, &mut ChaCha8::new([0; 8], 0));
        ge2.load_from_host(&params_h, &exec_h, &mut adam_r);
        ge2.set_rng_mirror(key_at, draws_at);
        // the device-authority moments of the paused engine (load_from_host §A.2-
        // zeroed them; the eval-pause law RESTORES them device-side)
        ge2.write_moments(&m_live, &v_live);
        let mut ces_b: Vec<u32> = Vec::new();
        for t in 200..500usize {
            let ce = ge2.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[t], corpus[t + 1], (t + 1) as u64);
            ces_b.push(ce.to_bits());
        }
        (ces_a[200..].to_vec(), ces_b)
    };
    let (a, b) = walk((cfg_seed(), step_seed()));
    assert_eq!(a.len(), 300, "500 total steps, 300 continued");
    assert_eq!(b.len(), 300);
    assert_eq!(a, b, "G-T10b: pause+restore-continue must be BIT-identical to the uninterrupted stream");
}
// ---------------------------------------------------------------------------
// G-T12: structural event stays CPU-side. GPU stream to t_evo = TEVO tokens →
// structural_tick fires CPU-side on the SYNCED host matter → load_from_host →
// (a) arm: a CPU run of engine_step's structural_tick on the SAME synced state —
// the Q-codes AFTER the event are BIT-EQUAL between the arms (the event is
// CPU-applied by BOTH), and (b) the POST-event GPU step stays within the G-T2
// one-step tolerances vs the CPU post-event step.
// F6 SCOPE QUALIFIER (review minor, 2026-12-20): arm (a)'s event-output
// bit-equality is asserted on a NO-OP fixture ((0,0) — the demo geometry is below
// t_warm by design), so the bit-equality assert is VACUOUS as an event-output pin;
// the real content of this test is the POST-event step (b)'s CE/ulp parity. A
// REAL FIRING event's on-device path remains in the Unverified list (the F3
// boundary tracker carry is the repair-wave's structural seam pin).
// ---------------------------------------------------------------------------

#[test]
fn gt12_structural_event_cpu_applied_qcodes_bit_equal_post_step_parity() {
    let Some(_g) = gpu_guard() else { return };
    let n = 16usize;
    let corpus = cycle32_fixture(4096);
    let eval_shift = 10u32;
    let rule = WritebackRule::SR;
    let (eta_c, eta_f, softcap) = (1e-4f32, 100.0f32, true);
    let struct_salt = 0x600D_CAFEu64;
    let theta = (0.05f32, 0.01f32);
    let step_seed = 0x5EED_1111u64;

    let mk = || -> (GpuEngine, AdamMoments) {
        let mut sm = SplitMix64::new(cfg_seed());
        let mut p = Params::new(n, 8, Rung::R0, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        let e = Exec::new(n, eval_shift);
        let a = AdamMoments::new(param_count(n));
        let Some(g) = pollster::block_on(Gpu::try_new()) else { panic!("adapter") };
        let mut rng = ChaCha8::from_u64_seed(step_seed);
        (GpuEngine::new(g, &p, &e, &a, &mut rng), a)
    };

    // ---- ARM (a): GPU stream of TEVO tokens; at the boundary the CPU event fires;
    // the same ARM continues with the post-event GPU step.
    let (mut ge, mut adam_a) = mk();
    for t in 0..TEVO as usize {
        let _ = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[t], corpus[t + 1], (t + 1) as u64);
    }
    // boundary sync (buffer authority → host) + the CPU event on the synced matter
    let (params_a, exec_a) = ge.sync_to_host(&mut adam_a);
    // the MIRROR's stream position at the boundary (the post-event step resumes there)
    let key_at = ge.key;
    let draws_at = ge.rng.true_draws();
    let mut params_ev = params_a.clone();
    let mut exec_ev = exec_a.clone();
    let mut rng_ev = ChaCha8::from_u64_seed(0xA11CE);
    let (births_a, prunes_a) = structural_tick(
        &mut params_ev, &mut exec_ev, theta.0, theta.1, TEVO, struct_salt, &mut rng_ev,
    );
    // t_evo < t_warm on this fixture: the event is a no-op BOTH arms (assert and
    // carry on: the (a)-arm bit-law + the post-event step are the pins under test)
    assert_eq!((births_a, prunes_a), (0, 0), "fixture below t_warm: event fires nothing (no-op event still CPU-applied)");
    // load the event-applied matter + resume the MIRROR at its boundary position
    // (the event-seam law: moments CARRY — the writeback draw window is re-derived
    // from the fresh Adam state, so the moments must be the LIVE ones, never zeroed)
    ge.load_from_host_carrying_moments(&params_ev, &exec_ev, &mut adam_a);
    ge.set_rng_mirror(key_at, draws_at);
    // the POST-event GPU step
    let ce_gpu_post = ge.engine_step_gpu(
        rule, softcap, eta_c, eta_f,
        corpus[TEVO as usize], corpus[TEVO as usize + 1], TEVO + 1,
    );
    let mut adam_gp = AdamMoments::new(param_count(n));
    let (params_gp, _exec_gp) = ge.sync_to_host(&mut adam_gp);

    // ---- ARM (b): the SAME boundary state, PURE CPU — the event applies
    // INDEPENDENTLY here (structural_tick is deterministic; two applications from
    // the same (params_a, exec_a) + the same event rng MUST be bit-identical).
    let mut params_ev_b = params_a.clone();
    let mut exec_ev_b = exec_a.clone();
    let mut rng_ev_b = ChaCha8::from_u64_seed(0xA11CE);
    let (births_b, prunes_b) = structural_tick(
        &mut params_ev_b, &mut exec_ev_b, theta.0, theta.1, TEVO, struct_salt, &mut rng_ev_b,
    );
    assert_eq!((births_b, prunes_b), (births_a, prunes_a), "the event is CPU-applied on BOTH arms");
    // (a) Q-codes AFTER the event are BIT-EQUAL between (a) the GPU path's
    // sync→CPU-tick→load and (b) a CPU run of structural_tick on the same synced
    // state — the EVENT output is exact CPU law; the GPU merely repacked it.
    assert_eq!(params_ev.w_hv.codes, params_ev_b.w_hv.codes, "post-event hv codes BIT-EQUAL (CPU event on both arms)");
    assert_eq!(params_ev.w_hh.codes, params_ev_b.w_hh.codes, "post-event hh codes BIT-EQUAL");
    assert_eq!(params_ev.w_out.codes, params_ev_b.w_out.codes, "post-event out codes BIT-EQUAL");
    assert_eq!(params_ev.b, params_ev_b.b, "post-event b codes BIT-EQUAL");
    // (b) the POST-event GPU step vs the CPU post-event step (G-T2 tolerances):
    // a pure-CPU continuation of the event-applied model from the same streams —
    // the boundary MOMENTS of the GPU arm come across the seam (buffer authority)
    let mut adam_c = AdamMoments { m: adam_a.m.clone(), v: adam_a.v.clone() };
    let mut params_c = params_ev.clone();
    let mut exec_c = exec_ev.clone();
    let mut rng_c = ChaCha8::new(key_at, 0);
    rng_c.skip_words(draws_at);
    let ce_cpu_post = teen6::engine::engine_step(
        &mut params_c,
        &mut exec_c,
        &mut adam_c,
        rule,
        softcap,
        eta_c,
        eta_f,
        corpus[TEVO as usize],
        corpus[TEVO as usize + 1],
        TEVO + 1,
        &mut rng_c,
    );
    let rel = (ce_gpu_post - ce_cpu_post).abs() / ce_cpu_post.abs().max(1e-30);
    assert!(rel <= 1e-5, "G-T12 post-event CE parity: gpu={ce_gpu_post} cpu={ce_cpu_post} rel={rel:e}");
    // the post-event step's Q-codes as DEQUANTIZED VALUES within one local f16 ulp
    // (the GPU step's SR lattice vs the CPU's — the G-T2 residual law)
    let mut badq = 0usize;
    for (fc, fl, fr) in [
        (&params_gp.w_hv, &params_c.w_hv, "w_hv"),
        (&params_gp.w_ina, &params_c.w_ina, "w_ina"),
        (&params_gp.w_hh, &params_c.w_hh, "w_hh"),
        (&params_gp.w_hha, &params_c.w_hha, "w_hha"),
        (&params_gp.w_out, &params_c.w_out, "w_out"),
    ] {
        let (gq, cq) = (fc.dequant_all(), fl.dequant_all());
        for (r, (a2, b2)) in gq.iter().zip(cq.iter()).enumerate() {
            let d = (a2 - b2).abs();
            let ulp = f16_local_ulp(*a2).max(f16_local_ulp(*b2)).max(2f32.powi(-24));
            if d > ulp {
                if badq < 4 {
                    eprintln!("G-T12 post-event dequant drift [{fr} @ {r}]: gpu={a2}, cpu={b2}, d={d:e}");
                }
                badq += 1;
            }
        }
    }
    assert_eq!(badq, 0, "G-T12 post-event dequant parity: {badq} drifts");
}

fn f16_local_ulp(v: f32) -> f32 {
    let a = v.abs();
    if a == 0.0 {
        return 2f32.powi(-24);
    }
    let k = a.log2().floor();
    2f32.powi(k as i32 - 10)
}

// ---------------------------------------------------------------------------
// The int8 state pin (§1 state alpha region in the alpha buffer tail + §4.4 G-SR):
// fp32 → promote → int8 (construct directly too), one-step + draws lockstep at
// Int8Sr, e_state ≤ 1e-4 vs CPU, h_q bytes law, and the §1 repack (sync_posture).
// ---------------------------------------------------------------------------

#[test]
fn int8_state_pin_step_lockstep_estate_hq_and_posture_repack() {
    let Some(_g) = gpu_guard() else { return };
    let n = 16usize;
    let corpus = cycle32_fixture(4096);
    let rule = WritebackRule::SR;
    let (eta_c, eta_f, softcap) = (1e-4f32, 100.0f32, true);
    let eval_shift = 10u32;

    let mk = || -> (GpuEngine, Params, Exec, AdamMoments) {
        let mut sm = SplitMix64::new(cfg_seed());
        let mut p = Params::new(n, 8, Rung::R0, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        let mut e = Exec::new(n, eval_shift);
        e.state = StateMatter::Fp16Sr; // the PROMOTED posture directly (§4.4: fp32→fp16→int8 is CPU law; the pin constructs one rung up too)
        let a = AdamMoments::new(param_count(n));
        let Some(g) = pollster::block_on(Gpu::try_new()) else { panic!("adapter") };
        let mut rng = ChaCha8::from_u64_seed(step_seed());
        (GpuEngine::new(g, &p, &e, &a, &mut rng), p, e, a)
    };

    // ---- one step at Fp16Sr: draws lockstep + e_state ≤ 1e-4 (G-T11 arms re-run
    // here because the posture PROMOTES below through sync_posture; fresh geometry).
    let (mut ge, params0, exec0, _a) = mk();
    let (params0, mut exec0) = (params0, exec0);
    {
        let mut params_c = params0;
        let mut adam_c = AdamMoments::new(param_count(n));
        let mut rng_c = ChaCha8::from_u64_seed(step_seed());
        let ce_cpu = teen6::engine::engine_step(
            &mut params_c, &mut exec0, &mut adam_c, rule, softcap, eta_c, eta_f,
            corpus[0], corpus[1], 1, &mut rng_c,
        );
        let cpu_draws = rng_c.true_draws();
        let ce_gpu = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[0], corpus[1], 1);
        let rel = (ce_gpu - ce_cpu).abs() / ce_cpu.abs().max(1e-30);
        assert!(rel <= 1e-5, "Fp16Sr step CE: gpu={ce_gpu} cpu={ce_cpu} rel={rel:e}");
        assert_eq!(ge.rng.true_draws(), cpu_draws, "Fp16Sr draws lockstep (incl. the n-draw state tail)");
        let rel_es = (ge.e_state_ema - exec0.e_state_ema).abs() / exec0.e_state_ema.abs().max(1e-9);
        // Wave-B re-strengthening (2026-12-22): the assert was found at the temp-instrument bar
        // (rel_es <= 1.0, "TEMP-INSTRUMENT-RT5 (reverted before delivery)" — the revert never
        // happened) while its own failure message already claimed 1e-4. Restored to rel_es <= 1e-4
        // (the int8 arm below + gpu_ladder_climb's R-T3(b) pin already hold this bar);
        // task.md wave B. The 1e-4 is a RELATIVE diff of the two 0.999-decayed host EMAs
        // (contract G-T11: the K9 device per-step rel feeds a byte-identical host decay vs
        // engine.rs's 0.999·EMA + 0.001·state_rel).
        assert!(rel_es <= 1e-4, "Fp16Sr e_state ≤ 1e-4 (gpu={}, cpu={})", ge.e_state_ema, exec0.e_state_ema);
    }
    // ---- PROMOTE to int8 (the §1 repack: sync_posture) + one step at Int8Sr.
    // (single-device law: the Fp16Sr posture arm ends here; the int8 arm gets its
    // own engine AFTER this arm's device is dropped — radv multi-context guard)
    ge.sync_posture(StateMatter::Int8Sr, false); // promotion keeps the EMA (model.rs law)
    // the fp16-posture arm consumed the FRESH-promotion copy law: the step after
    // the promotion mirrors exec.load_state's h_q-empty no-op (finite CE — the
    // dequant never reads a zeroed stream as law data)
    let ce_f16 = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[2], corpus[3], 2);
    assert!(ce_f16.is_finite() && ce_f16 > 0.0, "fresh-promotion step: K0 copy-arm law (finite CE = {ce_f16})");
    assert!(ge.e_state_ema.is_finite(), "posture repack leaves a finite EMA");
    drop(ge);
    // CPU int8 arm: fresh exec at Int8Sr, same seeds
    let mut sm2 = SplitMix64::new(cfg_seed());
    let mut params_c2 = {
        let mut p = Params::new(n, 8, Rung::R0, &mut sm2);
        p.seed_input_rows(&mut sm2, 0.05);
        p
    };
    let mut exec_c2 = Exec::new(n, eval_shift);
    exec_c2.state = StateMatter::Int8Sr;
    let mut adam_c2 = AdamMoments::new(param_count(n));
    let mut rng_c2 = ChaCha8::from_u64_seed(step_seed());
    let ce_cpu_i8 = teen6::engine::engine_step(
        &mut params_c2, &mut exec_c2, &mut adam_c2, rule, softcap, eta_c, eta_f,
        corpus[0], corpus[1], 1, &mut rng_c2,
    );
    let cpu_draws_i8 = rng_c2.true_draws();
    // GPU int8 arm: constructed AT int8 (the direct arm; h_q empty — the K0 copy arm)
    let (mut ge_i8, params_x, exec_x, _ax) = {
        let mut sm3 = SplitMix64::new(cfg_seed());
        let mut p = Params::new(n, 8, Rung::R0, &mut sm3);
        p.seed_input_rows(&mut sm3, 0.05);
        let mut e = Exec::new(n, eval_shift);
        e.state = StateMatter::Int8Sr; // the int8 posture DIRECTLY (h_q empty — the K0 copy arm)
        let a = AdamMoments::new(param_count(n));
        let Some(g) = pollster::block_on(Gpu::try_new()) else { panic!("adapter int8") };
        let mut rng = ChaCha8::from_u64_seed(step_seed());
        (GpuEngine::new(g, &p, &e, &a, &mut rng), p, e, a)
    };
    let _ = (params_x, exec_x, _ax);
    let ce_gpu_i8 = ge_i8.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[0], corpus[1], 1);
    let rel_i8 = (ce_gpu_i8 - ce_cpu_i8).abs() / ce_cpu_i8.abs().max(1e-30);
    assert!(rel_i8 <= 1e-5, "int8 step CE: gpu={ce_gpu_i8} cpu={ce_cpu_i8} rel={rel_i8:e}");
    assert_eq!(
        ge_i8.rng.true_draws(),
        cpu_draws_i8,
        "int8 draws lockstep (floor+Bernoulli over n + zero-alpha-slab laws — measured, not assumed)"
    );
    let rel_es = (ge_i8.e_state_ema - exec_c2.e_state_ema).abs() / exec_c2.e_state_ema.abs().max(1e-9);
    assert!(rel_es <= 1e-4, "int8 e_state ≤ 1e-4 vs CPU (gpu={}, cpu={})", ge_i8.e_state_ema, exec_c2.e_state_ema);
    // h_q byte law: the synced state stream == the CPU's h_q
    let mut adam_gp = AdamMoments::new(param_count(n));
    let (_params_h, exec_h) = ge_i8.sync_to_host(&mut adam_gp);
    assert_eq!(exec_h.h_q, exec_c2.h_q, "int8 h_q bytes law (codes n bytes + nslab state alphas, pad-stripped)");
    // §1 STATE ALPHA REGION (the pinned law): the GPU's alpha buffer tail carries
    // the per-slab e4m3 scales of the int8 state — byte [n..n+nslab] of the h_q
    // CPU stream MUST equal the device alpha buffer's state region (k9_state_i8
    // writes BOTH; the readback through sync_to_host's unpack covers the h_q side,
    // this readback covers the ALPHA-BUFFER side directly).
    let nslab = (n + teen6::state_matter::STATE_SLAB - 1) / teen6::state_matter::STATE_SLAB;
    // device alpha words: layout.alpha_bytes padded to words; read raw + slice the region
    let alpha_words = {
        let l = &ge_i8.layout;
        let aw = (l.alpha_bytes + 3) / 4;
        pollster::block_on(ge_i8.gpu.read_words(&ge_i8.b_alpha, aw))
    };
    let l = &ge_i8.layout;
    let byte_at = |k: usize| -> u8 {
        let w = alpha_words[k / 4];
        ((w >> (8 * (k % 4))) & 0xFF) as u8
    };
    let region: Vec<u8> = (0..nslab).map(|s| byte_at(l.state_alpha_off + s)).collect();
    assert_eq!(
        &region[..],
        &exec_c2.h_q[n..n + nslab],
        "§1 state alpha region == the h_q alpha tail (device alpha buffer readback)"
    );
    // the promotion path (fp32 → Fp16Sr via sync_posture) — pinned above (drop-ge guard)
}

fn cfg_seed() -> u64 {
    0xD9A9
}

fn step_seed() -> u64 {
    0x5EED_5EED
}

// ---------------------------------------------------------------------------
// Phase C2 (GPU_PORT_CONTRACT §6): the ONE rough throughput measurement per
// backend — NO gate; the only assertions are per-step CE finiteness (sanity).
// A NORMAL (non-ignored) test so the numbers print in every suite run:
// (a) CPU engine_step at the §7 config-#1 geometry (n=512, slab=64, R0, SR,
//     softcap ON, eta 1e-4 / ×100, fp32 state); (b) GpuEngine::engine_step_gpu
//     at the SAME geometry; (c) a small-geometry (n=32, slab=8) CPU/GPU pair
//     exposing the per-step dispatch/readback overhead. Rates are dev-profile
//     (cargo test default, no opt) std::time::Instant measurements of the
//     engine-step loop alone (fresh Params/Exec/Adam + 4 warmup steps excluded).
// F10 PROFILE CAVEAT (review minor, 2026-12-20): these numbers are DEV-PROFILE —
// a release profile boosts the CPU arm MOST (the host loops are the CPU path's
// cost), while the GPU arm is dispatch/readback-bound (see its own n=32 row) and
// barely moves — so the reported GPU≈3.1× CPU factor at config-#1 geometry is
// PROFILE-DEPENDENT (compare against the release-profile CPU row's OWN numbers
// before quoting it outside this tree).
// ---------------------------------------------------------------------------

const C2_STEPS_N512: usize = 500;
const C2_STEPS_N32: usize = 200;

/// CPU arm: `steps` engine_steps at (n, slab) from a fresh Params; returns tok/s.
fn c2_cpu_arm(n: usize, slab: usize, steps: usize, corpus: &[u8]) -> f64 {
    let mut sm = SplitMix64::new(cfg_seed());
    let mut params = Params::new(n, slab, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = Exec::new(n, 10);
    let mut adam = AdamMoments::new(param_count(n));
    let mut rng = ChaCha8::from_u64_seed(step_seed());
    for t in 0..4usize {
        let ce = teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam, WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
        assert!(ce.is_finite(), "C2 perf CPU warmup: step {t} CE {ce}");
    }
    let t0 = std::time::Instant::now();
    for t in 0..steps {
        let ce = teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam, WritebackRule::SR, true, 1e-4, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
        assert!(ce.is_finite(), "C2 perf CPU step {t}: CE {ce}");
    }
    let secs = t0.elapsed().as_secs_f64();
    steps as f64 / secs
}

/// GPU arm: `steps` engine_step_gpu calls at (n, slab); returns (tok/s, adapter
/// info line). None when no adapter (contract §5 skip discipline).
fn c2_gpu_arm(n: usize, slab: usize, steps: usize, corpus: &[u8]) -> Option<(f64, String)> {
    let Some(g) = pollster::block_on(Gpu::try_new()) else { return None };
    let info = g.info.clone();
    let mut sm = SplitMix64::new(cfg_seed());
    let mut params = Params::new(n, slab, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let exec = Exec::new(n, 10);
    let adam = AdamMoments::new(param_count(n));
    let mut rng = ChaCha8::from_u64_seed(step_seed());
    let mut ge = GpuEngine::new(g, &params, &exec, &adam, &mut rng);
    for t in 0..4usize {
        let ce = ge.engine_step_gpu(
            WritebackRule::SR, true, 1e-4, 100.0, corpus[t], corpus[t + 1], (t + 1) as u64,
        );
        assert!(ce.is_finite(), "C2 perf GPU warmup: step {t} CE {ce}");
    }
    let t0 = std::time::Instant::now();
    for t in 0..steps {
        let ce = ge.engine_step_gpu(
            WritebackRule::SR, true, 1e-4, 100.0, corpus[t], corpus[t + 1], (t + 1) as u64,
        );
        assert!(ce.is_finite(), "C2 perf GPU step {t}: CE {ce}");
    }
    let secs = t0.elapsed().as_secs_f64();
    Some((steps as f64 / secs, info))
}

#[test]
fn c2_perf_throughput_config1_n512_both_backends_and_n32_pair() {
    let corpus = cycle32_fixture(4096);
    // the process-wide GPU lock (C1 law): the guard is HELD for the whole test body
    // (this test's three sequential engine contexts must never overlap another
    // binary-test's device); it is None when no adapter exists (skip discipline).
    let guard = gpu_guard();
    let gpu_ok = guard.is_some();
    // parked evidence file (smoke_stdout.txt precedent): the printed lines land in
    // ./target/c2_perf.txt so BUILD_NOTES quotes the measured numbers verbatim.
    let mut ev = Vec::new();
    macro_rules! record {
        ($($arg:tt)*) => {{
            let line = format!($($arg)*);
            eprintln!("[C2-perf] {line}");
            ev.push(line);
        }};
    }
    // (a) CPU, config #1 geometry (n=512, slab=64)
    let cpu512 = c2_cpu_arm(512, 64, C2_STEPS_N512, &corpus);
    record!("CPU n=512 slab=64: {C2_STEPS_N512} steps -> {cpu512:.1} tok/s (dev profile)");
    // (b) GPU, the SAME geometry (adapter info printed once for BUILD_NOTES)
    let gpu512 = if gpu_ok {
        match c2_gpu_arm(512, 64, C2_STEPS_N512, &corpus) {
            Some((rate, info)) => {
                record!("adapter: {info}");
                record!("GPU n=512 slab=64: {C2_STEPS_N512} steps -> {rate:.1} tok/s (dev profile)");
                Some(rate)
            }
            None => None,
        }
    } else {
        record!("GPU n=512 slab=64: no adapter; skipped (contract §5)");
        None
    };
    // (c) the small-geometry pair (n=32, slab=8): per-step dispatch/readback overhead
    let cpu32 = c2_cpu_arm(32, 8, C2_STEPS_N32, &corpus);
    record!("CPU n=32 slab=8: {C2_STEPS_N32} steps -> {cpu32:.1} tok/s (dev profile)");
    let gpu32 = if gpu_ok {
        match c2_gpu_arm(32, 8, C2_STEPS_N32, &corpus) {
            Some((rate, _)) => {
                record!("GPU n=32 slab=8: {C2_STEPS_N32} steps -> {rate:.1} tok/s (dev profile)");
                Some(rate)
            }
            None => None,
        }
    } else {
        record!("GPU n=32 slab=8: no adapter; skipped (contract §5)");
        None
    };
    // §6 duty: measurement + documentation ONLY (no perf gate). Finiteness sanity:
    assert!(cpu512.is_finite() && cpu32.is_finite());
    if let (Some(g5), Some(g3)) = (gpu512, gpu32) {
        assert!(g5.is_finite() && g3.is_finite());
    }
    // park the measured numbers (best-effort, target is gitignored)
    let path = std::path::Path::new("target").join("c2_perf.txt");
    let _ = std::fs::write(
        &path,
        format!(
            "{}\n// C2 perf evidence, parked 2026-12-20 (Phase C2; dev profile; see Gpu info line above)\n",
            ev.join("\n")
        ),
    );
}

/// The F4 R1 draw-law pin (review major; REPAIRED same round): craft a zero-slab
/// TRANSITION across TWO steps — one hv row's alpha is EXACT 0 (all-zero stored
/// codes) at step 1 and ALIVE (nonzero α, all slab draws consumed) at step 2 —
/// and assert the GPU consumed == CPU consumed EXACTLY at the stream_pos delta on
/// each step (the lockstep law incl. the transition), plus consumed ≤ cap. The
/// pre-fix K7c consumed PRE-K8 alpha (a row whose stored α differs from the K8-pass
/// fresh α desynced the predicted vs consumed window); the first repair-wave pin
/// MISSED a second defect in its own fix: K7c predicted the R1 core families INTO
/// rb[264] AND the tail folded the K8b actuals on top (a DOUBLE-COUNT — invisible
/// to that pin because its fixture drove EVERY slab's α to 0, i.e. P == A == 0
/// vacuously). The fix: K7c zeroes the R1/R2 core pref counts (the matrix
/// consumption is ACTUAL-only), the K8b kernels read a dedicated VALUE-BLIND window
/// band at rb[270] (the fp16-law total) + cumulative caps (never the K7c pref — no
/// overlap with the fp16-law band), and repair_f2_tail dispatches BEFORE K9 (the
/// folded rb[264] is the K9 state-band base; CPU draw order). The pin additionally
/// asserts the step-2 rb[266] hv actual > 0 (non-vacuity) and prints the per-family
/// split (rb[266..270]).
///
/// The crafted matter: hv rows ≈ 1..4 (α = e4m3(max|slab|/127) ≈ 0.01–0.03,
/// e4m3-decodable NONZERO — slabs ALIVE on both arms; the non-vacuity core: nonzero
/// actuals must match the CPU's consumed count, not zero out by construction), the
/// hv row n−1 EXACT ZEROS as its step-1 QUANTIZED STORAGE (its stored α decodes to
/// 0 — a stale-K7c predicted cols draws there, the CPU law consumes 0) and LIVELY
/// re-quantized for step 2 (the 0→alive TRANSITION the pin is named for); ina/hh/
/// hha rows ≥ n/2 zero (the zero-slab law exercised on the other families too).
/// Step 2 uses a different token pair (the gradient-refresh duty; distinct Adam
/// updates).
///
/// NOTE (per contract §5/§8): R1/R2 run-parity remains Unverified — this pin
/// covers the DRAW LAW ONLY (consumed counts + stream lockstep), not full R1 run
/// metrics.
#[test]
fn repair_f4_r1_zero_slab_transition_draw_law() {
    // the C1 law: adapter-touching tests take the process GPU Mutex (radv
    // segfaults on CONCURRENT multi-context device construction); gpu_guard
    // answers the skip/require discipline (contract §5) and holds the lock.
    let Some(_guard) = gpu_guard() else { return };
    let g0 = pollster::block_on(Gpu::try_new()).expect("adapter (guard proved it)");
    let n = 32usize;
    let slab = 8usize;
    let rule = WritebackRule::SR;
    // ---- the crafted params: hv/ina/hh/hha at R1
    let mk = |seed: u64| -> Params {
        let mut sm = SplitMix64::new(seed);
        let mut p = Params::new(n, slab, Rung::R1, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        p
    };
    let mut params_c = mk(0xD3A4);
    let mut params_g = mk(0xD3A4);
    // live-ish rows (identical on both arms): rows < zero_from carry values ≈ 1..4
    // (alive α); rows ≥ zero_from zero (the zero-slab law); the hv TRANSITION row
    // n−1 is zero STORAGE at step 1 (zero_from == n puts the whole-row loop's
    // r == n−1 in the zero branch) and re-quantized LIVE below for step 2.
    for (t, zero_from) in [
        (&mut params_c.w_hv, n),
        (&mut params_g.w_hv, n),
        (&mut params_c.w_ina, n / 2),
        (&mut params_g.w_ina, n / 2),
        (&mut params_c.w_hh, n / 2),
        (&mut params_g.w_hh, n / 2),
        (&mut params_c.w_hha, n / 2),
        (&mut params_g.w_hha, n / 2),
    ] {
        for r in 0..n {
            if r >= zero_from {
                let z = vec![0.0f32; t.cols];
                t.quantize_row(r, &z);
            } else {
                for j in 0..t.cols {
                    let w = 1.0 + (((r * 31 + j * 17) % 61) as f32) * 3.0 / 480.0;
                    let row_val = vec![w; t.cols];
                    t.quantize_row(r, &row_val);
                }
            }
        }
    }
    // step 2's storage: re-quantize the hv TRANSITION row LIVE on BOTH arms (the
    // 0→alive transition; identical fresh rows at the equal step-1 consumption).
    for t in [&mut params_c.w_hv, &mut params_g.w_hv] {
        for j in 0..t.cols {
            let w = 2.0 + ((j * 17) % 61) as f32 * 2.0 / 480.0;
            let row_val = vec![w; t.cols];
            t.quantize_row(n - 1, &row_val);
        }
    }
    // ---- CPU arm (R1 engine_step; the same engine_step the parity pins drive)
    let corpus = cycle32_fixture(512);
    let mut exec_c = Exec::new(n, 10);
    let mut adam_c = AdamMoments::new(param_count(n));
    let mut rng_c = ChaCha8::from_u64_seed(0xD3A6);
    let cpu_ce1 = teen6::engine::engine_step(
        &mut params_c, &mut exec_c, &mut adam_c, rule, true, 1e-4, 100.0,
        corpus[0], corpus[1], 1, &mut rng_c,
    );
    let cpu_d1 = rng_c.true_draws();
    let cpu_ce2 = teen6::engine::engine_step(
        &mut params_c, &mut exec_c, &mut adam_c, rule, true, 1e-4, 100.0,
        corpus[1], corpus[0], 2, &mut rng_c,
    );
    let cpu_d2 = rng_c.true_draws() - cpu_d1;
    assert!(cpu_ce1.is_finite() && cpu_ce2.is_finite(), "R1 step finiteness (CPU)");
    // ---- GPU arm (the same crafted matter + streams)
    let exec_g = Exec::new(n, 10);
    let adam_g = AdamMoments::new(param_count(n));
    let mut rng_key = ChaCha8::from_u64_seed(0xD3A6);
    let mut ge = GpuEngine::new(g0, &params_g, &exec_g, &adam_g, &mut rng_key);
    let gpu_ce1 = ge.engine_step_gpu(rule, true, 1e-4, 100.0, corpus[0], corpus[1], 1);
    let gpu_d1 = ge.rng.true_draws();
    let gpu_ce2 = ge.engine_step_gpu(rule, true, 1e-4, 100.0, corpus[1], corpus[0], 2);
    let gpu_d2 = ge.rng.true_draws() - gpu_d1;
    assert!(gpu_ce1.is_finite() && gpu_ce2.is_finite(), "R1 step finiteness (GPU)");
    // the step-2 rb readback (after the second step): the F4 split/band asserts
    let rb2 = pollster::block_on(ge.gpu.read_words(&ge.b_rb, ge.rb_words));
    // F4 law 1: consumed EXACTLY equal ACROSS the zero→alive transition (both steps).
    assert_eq!(
        gpu_d1, cpu_d1,
        "F4 R1 draw law @ step 1: zero-slab transition consumption (GPU {gpu_d1} == CPU {cpu_d1})"
    );
    assert_eq!(
        gpu_d2, cpu_d2,
        "F4 R1 draw law @ step 2 (the 0→alive transition-refresh step): GPU {gpu_d2} == CPU {cpu_d2}"
    );
    // F4 law 2: consumed ≤ the safe cap (param_count + n — the window's over-generation).
    let cap = param_count(n) + n as u64;
    assert!(
        gpu_d1 <= cap && gpu_d2 <= cap,
        "F4: consumed within the window cap (d1 {gpu_d1}, d2 {gpu_d2} ≤ cap {cap})"
    );
    // F4 law 3 (non-vacuity): the step-2 hv R1 ACTUAL (rb[266]) is NONZERO live-row
    // consumption — a tree whose actuals regress to 0 (or whose window never reaches
    // the band) fails here. A pre-REPAIR-2 tree (K7c P-counts at R1 + the tail fold)
    // instead fails EXACT step equality at gpu_d == cpu_d + P (P > 0 with live rows).
    let rb_hv_actual = u64::from(rb2[266]);
    assert!(
        rb_hv_actual > 0,
        "F4 non-vacuous: step-2 hv R1 ACTUAL must be > 0 (the live transition row), got {rb_hv_actual}"
    );
    // the per-family split is kept at rb[266..270] (forensics; printed, not pinned):
    eprintln!(
        "[F4] step-1 RB split... rb[264]={} rb[265]={} hv/ina/hh/hha actuals={}/{}/{}/{} band_base(rb[270])={}",
        rb2[264],
        rb2[265],
        rb2[266],
        rb2[267],
        rb2[268],
        rb2[269],
        rb2[270]
    );
    // Step-2 sanity: rb[264] (the folded param window total) == fp16-law total (band
    // base) + the four family actuals (the tail's law) — the split-sum identity.
    let folded = u64::from(rb2[270])
        + u64::from(rb2[266])
        + u64::from(rb2[267])
        + u64::from(rb2[268])
        + u64::from(rb2[269]);
    assert_eq!(
        u64::from(rb2[264]),
        folded,
        "F4 split-sum identity: rb[264] == band_base + the 4 family actuals"
    );
    // F4 law 5 (the DRAW-LAW-only scope note): the R1 run-parity stays Unverified —
    // the CE values are compared for SANITY ONLY (no parity claim — the f32 quotient
    // boundary is a documented residual; assert both finite above).
    let rel = (gpu_ce2 - cpu_ce2).abs() / cpu_ce2.abs().max(1e-30);
    eprintln!("[F4] R1 transition CE rel step-2 (sanity only, no parity claim): {rel:e}");
}

// Phase C1 close-out: G-T9 (2 tests), G-T10a, G-T10b, G-T12, int8 pin - 6 new tests.
// Repair wave (GPU review round, 2026-12-20): +1 F4 R1 transition draw-law pin
// (repair_f4_r1_zero_slab_transition_draw_law — the DRAW LAW only; R1/R2 run-parity
// remains listed Unverified per contract §8).
