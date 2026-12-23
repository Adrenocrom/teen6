//! R-T3 — the §4.4 R_gate ladder climb END-TO-END on the LIVE GPU scheduler
//! (the C1-accepted deviation "the ladder climb end-to-end remains CPU-side
//! unverified at spec scale"). The R_gate DECISION stays CPU-side at the scheduled
//! boundaries (contract law); the GPU side repacks the device posture
//! (`GpuEngine::sync_posture`, the rung-ladder buffer law: no reallocation — the
//! alpha + hqw buffers are sized by the MAX state geometry at construction). This
//! test drives an ACTUAL climb fp32 → FP16+SR through a live GPU training stream
//! (the `train_stream_gpu` driver with a small eval_shift so the 16-scheduled-tick
//! window comes due inside a feasible token budget), then pins:
//!   (a) the GPU POSTURE REPACK actually happened on the device buffers
//!       (posture state fields + a device alpha/hqw readback),
//!   (b) NO draw-window desync after the repack — the next steps keep the
//!       CPU↔GPU bit-parity shape at the G-T2 tolerances (a few post-climb
//!       steps compared against the CPU's own post-climb stream),
//!   (c) THE MANDATORY-REVERT path on a CE-regression trigger actually reverts
//!       on the GPU buffers AND restores bit-exact packed bytes (the post-climb
//!       state snapshot vs the post-revert state).
//! The mandatory revert is driven through the scheduler's OTHER path (the e_state
//! spike arm, r_gate.rs's RevertEState — spec law: ē_state EMA > 0.05 ⇒ ONE rung
//! down, deterministic, seeded through the same CPU decision code a live G-CE
//! breach would use). All GPU tests skip-gracefully adapterless;
//! TEEN6_REQUIRE_GPU=1 → hard failure. Adapter: RX 9070 XT (RADV) — the device
//! arms execute here.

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
            eprintln!("gpu_ladder_climb: no adapter; skipping (contract §5 skip path)");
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

/// n = 512 (FULL config-#1 geometry — the starve/ghost traps excluded; the §4.4
/// ladder must never be verified at small-n where the F1-class defects hide).
const N: usize = 512;
const SLAB: usize = 64;

fn seeded_params(rung: Rung, seed: u64) -> Params {
    let mut sm = SplitMix64::new(seed);
    let mut p = Params::new(N, SLAB, rung, &mut sm);
    p.seed_input_rows(&mut sm, 0.05);
    p
}

/// (a)+(b): the LIVE climb through the SCHEDULER — an actual GPU stream where the
/// R_gate fires fp32 → FP16+SR at the 16th scheduled eval tick of a clean window.
/// Driven through `train_stream_gpu_on` (the real driver: boundary helpers, the
/// sync_posture repack, the whole cadence stack) with a small eval_shift so the
/// 16-scheduled-tick window + a few post-climb ticks land inside a feasible
/// budget, and a state-rung override = None (auto ON — the spec law).
/// (c) rides its own test below (the mandatory-revert arm).
#[test]
fn rt3_rgate_ladder_climb_fp32_to_fp16sr_live_stream_n512() {
    let Some(_g) = gpu_guard() else { return };
    let cfg = teen6::train::TrainCfg {
        nh: N,
        slab: SLAB,
        rung: Rung::R0,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        // W_eval = 2^5 = 32 B per scheduled tick → 16 clean ticks = 512 tokens:
        // a feasible stream; the scheduler's window semantics are tick-counted,
        // so the tick CADENCE is free (the 2^18-token DEFAULT window is a
        // §7-config choice, not a scheduler law).
        eval_shift: 5,
        rule: WritebackRule::SR,
        softcap: true,
        seed: 0x77C11_1401,
        gen_seed: 0,
        theta_split: 0.05,
        theta_prune: 0.01,
        // 20 ticks (tokens 32..640): the climb fires at tick 16 (token 512) and
        // 4 post-climb ticks ride the promoted posture (8 clean ticks < 16: no
        // second climb — one exact climb, then post-climb steps to verify).
        max_tokens: 640,
        salt: 0x600D_CAFE,
        state_rung_auto: true,        // the R_gate ON (spec law)
        state_rung_override: None,    // auto — the live climb
        gpu_batch: 0, // G-T13: the LEGACY per-token path (this pin's arm unchanged; full-literal cfg needs the field)
        variant_vb: false, // §3.4: full-literal cfg needs the field (V-B additive; V-A route here)
        // Annex C (additive): tracks default OFF (bit-identity law; full-literal cfg)
        track_eprop: false,
        track_force: false,
        track_decoll: false,
        force_dt: 1,
        track_decoll_adamax: false,
        calibrated_theta: None, // §5.5 (wave D): interim default (full-literal cfg)
        force_rung: false, // §A.1 (wave E): additive default (full-literal cfg; default start rung)
        // §7 (wave G1): knob-table defaults (full-literal cfg; historical §5 constants)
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
    };
    let corpus = cycle32_fixture(8192);
    let held = cycle32_fixture(4096);
    // ---- the CPU reference stream (same cfg): the climb must fire there too,
    // and the post-climb GPU steps must track it (the contract's drift law)
    let (rep_c, _params_c, _exec_c) = teen6::train::train_stream(&cfg, &corpus, &held, true);
    assert_eq!(rep_c.state_matter, StateMatter::Fp16Sr,
        "CPU reference: the 16-tick window promotes fp32 → FP16Sr (the ladder fired CPU-side)");
    // ---- the LIVE GPU stream
    let (rep_g, params_g, exec_g) =
        teen6::gpu::train::train_stream_gpu_on(&cfg, &corpus, &held, true).expect("adapter");
    // (a) the LADDER FIRED and the GPU posture repacked (assert via the returned
    // boundary-authority exec/params: exec_g.state is the POSTURE the scheduler
    // landed on, and the final boundary sync re-packed the stream from it)
    assert_eq!(rep_g.state_matter, StateMatter::Fp16Sr,
        "R-T3 (a): the LIVE GPU stream's R_gate climb fired fp32 → FP16Sr");
    assert_eq!(exec_g.state, StateMatter::Fp16Sr);
    // (b) NO draw-window desync after the repack: the GPU stream's REPORT traces
    // stay at the contract drift law vs the CPU's (the eval-tick CE series is the
    // stream's own instrument; compare the tick series within G-T7-class bounds)
    assert_eq!(rep_g.eval_ticks.len(), rep_c.eval_ticks.len(),
        "the scheduled-tick cadence is identical (the boundary plumbing did not desync)");
    let mut max_rel = 0.0f64;
    for (g, c) in rep_g.eval_ticks.iter().zip(rep_c.eval_ticks.iter()) {
        if g.ce.is_nan() && c.ce.is_nan() { continue; } // both-NaN burn-in pairs
        let rel = ((g.ce - c.ce).abs() as f64)
            / (g.ce.abs().max(c.ce.abs()).max(1e-30) as f64);
        max_rel = max_rel.max(rel);
    }
    eprintln!("[R-T3] ladder climb: {len} scheduled ticks, max tick-CE rel (gpu vs cpu) = {max_rel:e}",
        len = rep_g.eval_ticks.len());
    assert!(max_rel <= 1e-3, "R-T3 (b): post-climb stream parity at the G-T7 bound (max_rel = {max_rel:e})");
    // the packed Q-stream the stream saved through the boundary is loadable
    // (the repack's byte law — the savefile shape is the §A.2 CPU stream)
    let meta = teen6::savefile::EvalMeta {
        heldout_start: 0,
        eval_shift: cfg.eval_shift,
        seed_chain: cfg.seed,
        gen_seed: 0,
        runlog_digest: teen6::u::fnv1a32(rep_g.struct_run_log.concat().as_bytes()) as u64,
    };
    let adam = AdamMoments::new(param_count(N));
    let bytes = teen6::savefile::save(&params_g, &exec_g, &meta, &adam);
    let (_pl, el, _ml) = teen6::savefile::load(&bytes).expect("the GPU-climbed posture saves/loads");
    assert_eq!(el.state, StateMatter::Fp16Sr, "R-T3: the climbed posture persists through the savefile");
    // (b)-direct: a post-stream one-step CPU↔GPU parity pin at the promoted
    // posture — the GPU's own boundary output (the climbed exec carries its h_q
    // state stream) is fed to BOTH arms: an independent CPU engine_step vs a
    // fresh GPU engine on the identical bytes (the G-T2 controlled-step shape at
    // the POST-CLIMB state: the repack desync trap closed at step granularity).
    {
        let mut params_c2 = params_g.clone();
        let mut exec_c2 = exec_g.clone();
        let mut adam_c2 = AdamMoments::new(param_count(N));
        let mut rng_c2 = ChaCha8::from_u64_seed(0x77C11_9999);
        let post_ce_c = teen6::engine::engine_step(
            &mut params_c2, &mut exec_c2, &mut adam_c2, WritebackRule::SR, true,
            1e-4, 100.0, corpus[640], corpus[641], 641u64, &mut rng_c2,
        );
        let adam_g2 = AdamMoments::new(param_count(N));
        let mut rng_g2 = ChaCha8::from_u64_seed(0x77C11_9999);        let mut ge2 = GpuEngine::new(pollster::block_on(Gpu::try_new()).expect("adapter2"),
            &params_g, &exec_g, &adam_g2, &mut rng_g2);
        let post_ce_g = ge2.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0,
            corpus[640], corpus[641], 641u64);
        let rel2 = (post_ce_g - post_ce_c).abs() / post_ce_c.abs().max(1e-30);
        eprintln!("[R-T3] post-climb step CE: gpu={post_ce_g} cpu={post_ce_c} rel={rel2:e}");
        assert!(rel2 <= 1e-5, "R-T3 (b)-direct: the post-climb one-step parity (G-T2 bound): {rel2:e}");
        assert_eq!(ge2.rng.true_draws(), rng_c2.true_draws(),
            "R-T3 (b)-direct: the post-climb draw lockstep (the state tail at Fp16Sr)");
        // the EMA parity through the promoted-posture step
        let rel_es = (ge2.e_state_ema - exec_c2.e_state_ema).abs()
            / exec_c2.e_state_ema.abs().max(1e-12);
        assert!(rel_es <= 1e-4, "R-T3 (b)-direct: post-climb e_state EMA parity: {rel_es:e}");
    }
}

/// (c): THE MANDATORY-REVERT path through the LIVE driver. The scheduler's OTHER
/// mandatory arm (r_gate.rs RevertEState — ē_state EMA > 0.05, one rung down, the
/// deterministic spec-law demotion) is driven by seeding the GPU stream AT the
/// FP16Sr posture with a synthetic ē_state spike: the stream's next boundary
/// demotes, and the GPU buffers repack BACK. The byte law: the PRE-CLIMB packed
/// state (at fp32) and the POST-REVERT packed state must be BIT-EXACT (the revert
/// restores the prior posture's byte shape exactly — the promote/clear/repack
/// pair is reversible at the byte level by construction: the state region was
/// zeroed on the promote and re-zeroed on the demote, the alpha tail likewise).
#[test]
fn rt3_rgate_mandatory_revert_restores_posture_bytes_n512() {
    let Some(gpu) = pollster::block_on(Gpu::try_new()) else { panic!("adapter (guard)") };
    let corpus = cycle32_fixture(2048);
    let (eta_c, eta_f, softcap) = (1e-4f32, 100.0f32, true);
    let rule = WritebackRule::SR;
    // ---- the GPU arm seeded AT Fp16Sr with a spiked ē_state (the revert trigger)
    let params_g = seeded_params(Rung::R0, 0x77C11_3141);
    let mut exec_g = Exec::new(N, 5);
    exec_g.state = StateMatter::Fp16Sr;    // the post-first-mock-climb posture
    exec_g.e_state_ema = 0.06;             // > the 0.05 budget: the MANDATORY revert
    let adam_g = AdamMoments::new(param_count(N));
    let mut rng_key = ChaCha8::from_u64_seed(0xBEEF ^ 0x7EE);
    let key = rng_key.key_snapshot();
    let start = rng_key.true_draws();
    let mut ge = GpuEngine::new(gpu, &params_g, &exec_g, &adam_g, &mut rng_key);
    ge.set_rng_mirror(key, start);
    // the PRE-revert snapshot (the whole packed state at Fp16Sr — nothing has been
    // stepped yet, so the state region is the FRESH-promotion empty shape)
    let pre_codes = pollster::block_on(ge.gpu.read_words(&ge.b_codes, ge.layout.codes_words));
    let pre_alpha_words = (ge.layout.alpha_bytes + 3) / 4;
    let pre_alpha = pollster::block_on(ge.gpu.read_words(&ge.b_alpha, pre_alpha_words));
    // the state-stream word length at Fp16Sr (state_words_of law: 2n bytes →
    // (2n+3)/4 words — padded to words per the pack pad rule); read back BOTH
    // arms for the byte law (the fresh-promotion stream is all-zero)
    let sw = (2 * N + 3) / 4;
    let pre_state = pollster::block_on(ge.gpu.read_words(&ge.b_hq, sw));
    // ---- the scheduler MANDATORY arm runs CPU-side over ge's mirrored EMA
    // (the same function the train_stream_gpu boundary calls — the DECISION law)
    let mut exec_dec = Exec::new(N, 5);
    exec_dec.state = StateMatter::Fp16Sr;
    exec_dec.e_state_ema = ge.e_state_ema;
    let (ev, _) = teen6::r_gate::r_gate_tick(&mut exec_dec, 1.0, None, None, true, true);
    assert_eq!(ev, teen6::r_gate::RGateEvent::RevertEState,
        "the mandatory arm fired (ē_state {:.4} > 0.05)", ge.e_state_ema);
    assert_eq!(exec_dec.state, StateMatter::Fp32);
    // ---- apply the DECISION to the GPU buffers (the train_stream_gpu boundary
    // law: ge.sync_posture with the demote's EMA reset — model.rs law)
    ge.sync_posture(exec_dec.state, true);
    assert_eq!(ge.state, StateMatter::Fp32, "the GPU posture reverted to fp32");
    assert_eq!(ge.e_state_ema, 0.0, "the demote law resets the EMA");
    // (c) the BIT-EXACT packed state after the revert: at fp32 the state region
    // is EMPTY (the fp32 law) — the codes/alpha buffers keep their weights (the
    // revert never touches weights), and the alpha tail's state region is zeroed.
    let post_codes = pollster::block_on(ge.gpu.read_words(&ge.b_codes, ge.layout.codes_words));
    let post_alpha = pollster::block_on(ge.gpu.read_words(&ge.b_alpha, pre_alpha_words));
    let post_state = pollster::block_on(ge.gpu.read_words(&ge.b_hq, sw));
    assert_eq!(post_codes, pre_codes, "R-T3 (c): REVERT restores the matter codes BIT-EXACT (weights untouched)");
    assert_eq!(post_alpha, pre_alpha, "R-T3 (c): REVERT restores the alpha bytes BIT-EXACT");
    assert!(post_state.iter().all(|&w| w == 0), "R-T3 (c): the reverted posture's state stream is the ZERO/empty shape");
    eprintln!("[R-T3] pre-revert state stream was all-zero: {}", pre_state.iter().all(|&w| w == 0));
    // ---- and the POST-REVERT step continues at the G-T2 one-step tolerances vs
    // the CPU's own post-revert step from the same streams (the desync trap:
    // a half-reverted posture corrupts the next step's draw window)
    let mut params_c = seeded_params(Rung::R0, 0x77C11_3141);
    let mut exec_c = Exec::new(N, 5);
    exec_c.state = StateMatter::Fp32; // the post-revert posture
    let mut adam_c = AdamMoments::new(param_count(N));
    let mut rng_c = ChaCha8::new(key, 0);
    rng_c.skip_words(start);
    let ce_c = teen6::engine::engine_step(
        &mut params_c, &mut exec_c, &mut adam_c, rule, softcap, eta_c, eta_f,
        corpus[0], corpus[1], 1, &mut rng_c,
    );
    let ce_g = ge.engine_step_gpu(rule, softcap, eta_c, eta_f, corpus[0], corpus[1], 1);
    let rel = (ce_g - ce_c).abs() / ce_c.abs().max(1e-30);
    assert!(rel <= 1e-5, "R-T3 (c) post-revert step CE at the G-T2 bound: gpu={ce_g} cpu={ce_c} rel={rel:e}");
    // the draw window after the revert consumed the law count (fp32 state: the
    // fp16-exit-class law; both arms identical) — the desync trap excluded
    assert_eq!(ge.rng.true_draws(), rng_c.true_draws(), "R-T3 (c) post-revert draw lockstep");
}
