//! Phase C1: the GPU training-stream driver (GPU_PORT_CONTRACT §5 G-T9/G-T10/G-T12).
//! Mirrors src/train.rs's `train_stream` loop structure with ONE difference: the
//! per-token step runs on device (`GpuEngine::engine_step_gpu`).
//!
//! CPU-side law (stays CPU, per contract §5/§7):
//!   · structural ticks (§3.5 step 8): sync_to_host → engine::structural_tick (the
//!     UNCHANGED CPU module) → load_from_host; a fired event repacks buffers, so the
//!     post-event step is G-T12's "(a) GPU path" arm.
//!   · §4.4 R_gate: the state rung stays a CPU DECISION at scheduled ticks; a rung
//!     change is applied via apply_posture(§1 repack) before load_from_host.
//!   · the INTERLEAVED eval (M-6, §6.2): snapshot/restore of the host-authority Exec +
//!     the GPU-RESIDENT matter at the boundary (GpuEngine::snapshot_state/restore_state)
//!     — the device carries the exact Q-codes forward through the pause; the online
//!     stream's draws are mirror-consumed only by the learning steps (eval draws none).
//!   · save/CLI artifacts: sync_to_host output → savefile::save (TEENV600, one pass)
//!     + the §6.4 instrument rows (report shape = src/train.rs TrainReport).
//!
//! GPU/CPU trace tolerance: the per-step CE differs within the documented libm-vs-naga
//! residual (G-T2/T6 bounded); determinism G-T8 holds GPU-side (bit-identical traces).

use crate::engine::{structural_tick, TEVO};
use crate::eval::{EvalTick, sustained_escape, sustained_escape_tick};
use crate::gpu::engine::GpuEngine;
use crate::gpu::Gpu;
use crate::matter::WritebackRule;
use crate::model::{AdamMoments, Exec, Params, param_count, vram_table_bytes};
use crate::state_matter::StateMatter;
use crate::gpu::engine::{bytewise, state_words_of};
use crate::train::{TrainCfg, TrainReport, struct_tick_log_line, w_out_l1, cost_rows_unmeasured};
use crate::u::{ChaCha8, SplitMix64};
use crate::vbytes::{h1_unigram, h2_bigram};

/// GpuMatterSnapshot is defined ONCE, in the boundary-helpers section at the file
/// tail (eval-pause G-T10 types live with their seams).

// ---------------------------------------------------------------------------
// Phase C1 §1 pin: the §4.4 R_gate posture application on the GPU path. The RUNG
// DECISION is CPU law (model.rs promote_state/demote_state: clears h_q, resets the
// EMA on demote); the GPU side ONLY repacks: the alpha buffer + hqw carry the
// MAX-STATE-GEOMETRY sizes from construction (int8 region is strictly larger than
// fp16's empty region and ≥ fp16's tail for n ≥ 1), so a rung change NEVER
// reallocates — it rewrites the state region words (layout law) and marks the
// stream invalid (the next step's K0 takes the fp32-copy arm, mirroring the CPU's
// load_state no-op on a cleared h_q).
// ---------------------------------------------------------------------------

/// The max state-word count over the SR rungs at n (a fresh GpuEngine sizes its b_hq
/// + alpha tail by THIS so every §4.4 rung change fits without reallocation).
fn max_state_words(n: usize) -> usize {
    state_words_of(n, StateMatter::Fp16Sr).max(state_words_of(n, StateMatter::Int8Sr))
}

impl GpuEngine {
    /// Sync the device posture to `new` (after the CPU scheduler flipped the rung —
    /// r_gate_tick runs promote_state/demote_state internally): update the
    /// layout/state fields, zero the alpha STATE REGION + the hqw stream (a fresh
    /// rung carries no stored state), and mark the stream invalid. The matrix
    /// families' alpha offsets are rung-INDEPENDENT (the state region is the packed
    /// tail, §1) — nothing else moves. `reset_ema`: the model.rs demote law RESETS
    /// ē_state to 0 (mandatory revert); the promote law does NOT (it is 0 at fp32
    /// anyway — promote passes false; the Fp16→int8 promotion keeps the live EMA).
    pub fn sync_posture(&mut self, new: StateMatter, reset_ema: bool) {
        debug_assert_ne!(
            self.state, new,
            "sync_posture: only rung CHANGES go through here (the posture fields are set by the CPU exec methods)"
        );
        let l = crate::gpu::pack::build_layout(self.n, self.slab, self.rung, new, self.n);
        // zero the new state alpha region (word-aligned: the region byte offset is
        // even per the pack pad rule) + the whole hqw stream words
        if l.state_alpha_len > 0 {
            let zwords = l.state_alpha_len.div_ceil(2);
            let z = vec![0u32; zwords];
            let byte_off = l.state_alpha_off;
            debug_assert_eq!(byte_off % 4, 0, "state alpha region must be word-aligned (even pack law)");
            self.gpu
                .queue
                .write_buffer(&self.b_alpha, byte_off as u64, &bytewise(&z));
        }
        let sw = max_state_words(self.n);
        self.gpu.queue.write_buffer(&self.b_hq, 0, &bytewise(&vec![0u32; sw]));
        self.state = new;
        self.layout = l;
        self.state_valid = false;
        // D-L-3 (wave L OPT-2) note: the posture change writes buffer CONTENT
        // (above) — no buffer is re-created, so the deferred route's cached bind
        // group stays resource-identical and CORRECT (the bind group binds the
        // buffers, not their contents); the cache is NOT invalidated here — the
        // identity the cache relies on is buffer identity, which this path keeps.
        if reset_ema {
            self.e_state_ema = 0.0; // the demote law (model.rs demote_state resets the EMA)
        }
    }
}

// ---------------------------------------------------------------------------
// The train stream (§3.5 mirror; G-T9/G-T10/G-T12). Structure IDENTICAL to
// src/train.rs train_stream; the per-token step is engine_step_gpu.
// ---------------------------------------------------------------------------

/// Returns Err(()) when no adapter exists (CLI exit 2, contract exit law).
pub fn train_stream_gpu(
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
) -> Result<(TrainReport, Params, Exec), ()> {
    train_stream_gpu_on(cfg, corpus, held_out, quiet).ok_or(())
}

/// The GPU train stream on its OWN adapter request (test-facing: same device law,
/// fresh request; the adapter re-request is cheap and keeps Gpu non-Copy).
pub fn train_stream_gpu_on(
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
) -> Option<(TrainReport, Params, Exec)> {
    let gpu = pollster::block_on(Gpu::try_new())?;
    Some(_train_stream_gpu_dev(gpu, cfg, corpus, held_out, quiet))
}

/// G-T13 (test-facing): the train stream on an OWNED Gpu — the perf sweep's
/// one-device law (rapid sequential device create/drop churn is the radv
/// hazard the C1 lock exists for; the sweep reuses ONE adapter across arms).
pub fn train_stream_gpu_with(
    gpu: Gpu,
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
) -> (TrainReport, Params, Exec) {
    _train_stream_gpu_dev(gpu, cfg, corpus, held_out, quiet)
}

/// The core on an owned Gpu.
fn _train_stream_gpu_dev(
    gpu: Gpu,
    cfg: &TrainCfg,
    corpus: &[u8],
    held_out: &[u8],
    quiet: bool,
) -> (TrainReport, Params, Exec) {
    debug_assert!(
        cfg.rule == WritebackRule::SR,
        "train_stream_gpu: rule==RN is rejected on the GPU v1 path (engine_step_gpu asserts; route RN arms CPU-side)"
    );
    let mut sm = SplitMix64::new(cfg.seed);
    let mut params = Params::new(cfg.nh, cfg.slab, cfg.rung, &mut sm);
    params.seed_input_rows(&mut sm, 0.05); // D-init (train.rs law, IDENTICAL chain order)
    let n_params = param_count(cfg.nh);
    let mut adam = AdamMoments::new(n_params);
    // the loop-local tracker exec (the per-token scalar laws the boundary carries)
    let mut trk = TrackExec::new(cfg.nh, cfg.eval_shift);
    if let Some(m) = cfg.state_rung_override {
        if m != StateMatter::Fp32 {
            eprintln!("--state-rung: matter-ladder manual override (logged §4.7 G-weight interrupt; gate timers reset)");
            trk.exec.state = m;
            trk.exec.r_gate_tick = 0;
        }
    }
    let h1 = h1_unigram(held_out);
    let h2 = h2_bigram(held_out);

    let struct_salt = sm.next();

    let train_len = corpus.len().saturating_sub(1);
    let mut online_sum = 0.0f64;
    let mut online_n: u64 = 0;
    let mut births_t = 0u64;
    let mut prunes_t = 0u64;
    let mut struct_run_log: Vec<String> = Vec::new();
    let rgate_active = cfg.state_rung_auto && cfg.state_rung_override.is_none();
    let target = train_len.min(cfg.max_tokens as usize);

    let mut online_at_ticks: Vec<f32> = Vec::new();
    let mut online_last: Vec<f32> = Vec::with_capacity(1024);
    let weval = 1usize << cfg.eval_shift;
    let mut held_state: Vec<f32> = vec![0.0f32; cfg.nh];
    let mut held_cursor: usize = 0;
    let mut eval_ticks: Vec<EvalTick> = Vec::new();
    let mut held_ce_prev: Option<f64> = None;
    let mut g_ce_ref: Option<f64> = None;
    let mut escape_at: Option<u64> = None;
    let mut wout_l1_at_ticks: Vec<f32> = Vec::new();
    let mut last_wout_l1 = 0.0f32;
    // the §6.2 GpuMatterSnapshot/GpuBoundarySnap eval-pause types are defined in the
    // boundary-helpers section at the file tail (with their seams).

    // ---- the DEVICE engine (the one difference: per-token steps run here).
    // GpuEngine::new CLONES the mirror from the step stream seed (identical start
    // law to the CPU arm's ChaCha8::from_u64_seed(cfg.seed ^ 0x5A5A...); the MIRROR
    // advances by the consumed window per step — B1 law).
    let step_rng = &mut ChaCha8::from_u64_seed(cfg.seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge = GpuEngine::new(gpu, &params, &trk.exec, &adam, step_rng);

    // ---- G-T13: the route selection + the batched-route machinery. The LEGACY
    // path (gpu_batch == 0) is byte-for-byte the C1 loop; the DEFERRED (1) and
    // BATCHED (≥ 2) routes drive the SAME per-step kernels additively (k_zero →
    // … → k_cursor_log) and replay the primitive's bookkeeping from the log slab
    // at each batch boundary (design (A)-(F)); every boundary block runs on the
    // FULL REPLAYED tracker at the SAME token position as the legacy loop.
    let legacy_route = cfg.gpu_batch == 0;
    // the +dyn pipelines (batched route only; built ONCE per run — the same
    // fail-fast compile law at first construction; None otherwise).
    let pipes_dyn: Option<crate::gpu::EnginePipelinesDyn> = if cfg.gpu_batch >= 2 {
        Some(crate::gpu::EnginePipelinesDyn::new(&ge.gpu))
    } else {
        None
    };
    // the boundary-clamped effective batch law (design (E)): a batch (or a deferred
    // READBACK window — the same law applies: the flush may not span a boundary
    // either, the boundary needs the FULL tracker state + repacked matter) may not
    // span a structural tick (TEVO) or a scheduled eval tick (weval) or overshoot
    // target. `want` = the requested window (gpu_batch for ≥ 2, deferred_flush for 1).
    let clamped_batch = |want: usize, t: usize, target: usize, weval: usize| -> usize {
        // the log-slab capacity law: the slab has LOG_ROWS_CAP rows — a batch may
        // never exceed it (documented: gpu_batch > 128 is capped, not an error).
        let want = want.min(crate::gpu::engine::LOG_ROWS_CAP);
        let to_struct = TEVO as usize - (t % TEVO as usize);
        let to_eval = weval - (t % weval);
        want.min(to_struct).min(to_eval).min(target - t)
    };
    // the DEFERRED route's replay granularity (design (A) mode 1: per-step submit,
    // NO per-step readback): flush every DEFERRED_FLUSH tokens — the flush length
    // is clamped to target; a boundary cannot fire MID-flush in a way that a
    // per-token replay misses, because the flush REPLAYS every step's instruments
    // before any boundary block runs at the containing token (the boundary blocks
    // read only the post-replay trackers — see the loop below).
    let deferred_flush = 32usize;
    // G13: the per-run batch-length log ((first token + 1, rows)) — the test
    // accessor for the clamping pin, carried out through TrainReport's additive
    // `gpu_batch_len_log` field (the design's "additive field is fine"; documented).
    let mut batch_len_log: Vec<(u64, usize)> = Vec::new();
    // the G13 per-token CE series (the three-way pin's accessor; f32 bits later).
    let mut ce_series: Vec<f32> = Vec::with_capacity(target);

    // THE SHARED BOUNDARY BLOCKS (the legacy loop's §3.5 steps 8/9 byte-for-byte:
    // structural tick + eval pause/restore + R_gate) — a macro (hygiene: the body
    // resolves at the EXPANSION site, so both call sites share the live locals).
    // ($tt: the token index the blocks evaluate AT (the legacy loop's `t`)).
    macro_rules! boundary_blocks {
        ($tt:expr) => {{
            let t = $tt;
            // ---- §3.5 step 8: structural gate every T_evo tokens (CPU
            // structural_tick on the SYNCED host matter; a fired event repacks
            // the device buffers — G-T12)
            if (t + 1) % TEVO as usize == 0 {
                // STREAM LAW (M-13, train.rs): ONE stream serves the learning steps
                // AND the event's draws in sequence. The MIRROR holds the learning
                // position; the event draws flow from a restored copy of it
                // (ChaCha8::restore_from is the pinned mid-block law) and the
                // mirror lands AFTER them.
                let ev_key = ge.rng.key_snapshot();
                let ev_cnt = ge.rng.counter();
                let ev_pos = ge.rng.buf_pos();
                // boundary sync (device scalars; tracker scalars merged)
                let (mut params_f, mut exec_f) = ge.sync_to_host(&mut adam);
                trk.merge(&mut exec_f);
                // F3 pre-tick POPULATION duty (review law): the structural trackers
                // are re-asserted from the tracker's live values before the tick
                // consumes them (age 0-mask-resurrection guard).
                exec_f.age = trk.exec.age.clone();
                exec_f.cooldown = trk.exec.cooldown.clone();
                exec_f.mask_h = trk.exec.mask_h.clone();
                exec_f.interrupts = trk.exec.interrupts;
                exec_f.tick_count = trk.exec.tick_count;
                exec_f.eval_shift = trk.exec.eval_shift;
                // the event rng: the mirror's exact state advanced by the event draws
                let mut rng_ev = ChaCha8::new(ev_key, 0);
                rng_ev.restore_from(ev_key, ev_cnt, ev_pos);
                let noops_before = exec_f.birth_limited_noops;
                let (b, p_) = structural_tick(
                    &mut params_f,
                    &mut exec_f,
                    cfg.theta_split,
                    cfg.theta_prune,
                    (t + 1) as u64,
                    struct_salt,
                    &mut rng_ev,
                );
                // F3 post-event COPY-BACK: the tracker adopts the event-applied
                // trackers so the NEXT boundary (and the final save) carries them.
                trk.exec.age = exec_f.age.clone();
                trk.exec.cooldown = exec_f.cooldown.clone();
                trk.exec.mask_h = exec_f.mask_h.clone();
                trk.exec.interrupts = exec_f.interrupts;
                trk.exec.tick_count = exec_f.tick_count;
                trk.exec.eval_shift = exec_f.eval_shift;
                // §4.7: births/prunes AND a qualifying logged no-op are unscheduled
                // G-weight interrupts — the R_gate window restarts (§4.4 law)
                if b > 0 || p_ > 0 || exec_f.birth_limited_noops > noops_before {
                    exec_f.interrupts += 1;
                    exec_f.r_gate_tick = 0;
                }
                births_t += b as u64;
                prunes_t += p_ as u64;
                let tick_no = ((t + 1) as u64) / TEVO;
                let noop_pool = exec_f.birth_limited_noops - noops_before;
                struct_run_log.push(struct_tick_log_line(
                    tick_no,
                    b as u64,
                    p_ as u64,
                    noop_pool,
                    exec_f.birth_limited_noops,
                ));
                // ---- the CPU-applied event repacks the device buffers (G-T12 law).
                // The event-seam law: the Adam moments CARRY across a structural
                // event (only a SAVEFILE load zeroes them, §A.2).
                ge.load_from_host_carrying_moments(&params_f, &exec_f, &mut adam);
                ge.rng = ChaCha8::new(ev_key, 0);
                ge.rng.restore_from(ev_key, rng_ev.counter(), rng_ev.buf_pos());
                ge.stream_pos = ge.rng.true_draws();
                // G-T13 CURSOR RESEAT (the structural seam): the host mirror landed
                // at the post-event stream; the DEVICE cursor follows it (the next
                // batch's folded rng continues the post-event stream position)
                // — the seam lives in GpuEngine (a public re-seat for this path;
                // load_from_host's internal write saw the PRE-event mirror).
                ge.reseat_device_cursor();
            }

            // ---- §3.5 step 9 (M-6): scheduled held-out eval, INTERLEAVED — the §6.2
            // snapshot/restore through the GPU boundary (G-T10)
            if (t + 1) % weval == 0 && held_cursor < held_out.len() {
                let boundary_tokens = (t + 1) as u64;
                // the params for eval + the P1 row: the sync boundary (eval reads
                // dequantized matter; the snapshot/restore is what G-T10 pins).
                // §6.2 eval snapshot: the eval.rs Snapshot freezes the tracker-Exec
                // scalars + Adam + THE MIRROR's stream state (M-11 bit-exact law).
                let (ev_params, _ev_exec) = ge.sync_to_host(&mut adam);
                let snap = GpuBoundarySnap {
                    host: crate::eval::snapshot(&trk.exec, &adam, &ev_params, &mut ge.rng),
                    matter: ge.snapshot_state(),
                    mirror_key: ge.key,
                    mirror_pos: ge.rng.true_draws(),
                };
                let (et, held_after) = crate::eval::eval_slice_tick(
                    &ev_params, held_out, held_cursor, weval, &held_state, h1,
                );
                eval_ticks.push(EvalTick { tick: boundary_tokens / (weval as u64), ..et });
                held_state = held_after;
                held_cursor += weval;
                // BLK-10: the running §2.2 window of the LIVE stream at the boundary
                online_at_ticks.push(trk.exec.ce_decay_ema);
                // ---- restore the online world exactly (bit-exact M-11): host
                // scalars + the GPU-resident matter words + the mirror position
                crate::eval::restore(&mut trk.exec_tracked(), &mut adam, &mut ge.rng, snap.host);
                ge.restore_state(&snap.matter);
                ge.set_rng_mirror(snap.mirror_key, snap.mirror_pos);
                // (set_rng_mirror carries the G-T13 cursor re-seat internally.)
                // ---- §4.4 R_gate scheduler (BLK-9), one consultation per scheduled
                // tick — the RUNG DECISION stays CPU-side (contract §5/§7).
                // (wave H1, D-VH-3: the GPU route's weight matter is FIXED at the
                // construction rung — GPU_PORT_CONTRACT §5 — so the §4.4 G-weight
                // conjunct is trivially satisfied for the whole run: weight_stable =
                // true. The wave-H1 ladder itself is scope-refused on the route.)
                if rgate_active {
                    trk.exec.e_state_ema = ge.e_state_ema;
                    let (ev, new_ref) =
                        crate::r_gate::r_gate_tick(&mut trk.exec, et.ce as f64, held_ce_prev, g_ce_ref, quiet, true);
                    match ev {
                        crate::r_gate::RGateEvent::Promote => {
                            if ge.state != trk.exec.state {
                                // model.rs promote law: EMA NOT reset (it is 0 at fp32 anyway)
                                ge.sync_posture(trk.exec.state, false);
                            }
                        }
                        crate::r_gate::RGateEvent::RevertEState => {
                            if ge.state != trk.exec.state {
                                // model.rs demote law: ē_state EMA RESETS to 0 on revert
                                ge.sync_posture(trk.exec.state, true);
                            }
                        }
                        _ => {}
                    }
                    g_ce_ref = new_ref;
                    // G-T13 CURSOR RESEAT (the posture seam): sync_posture zeroes the
                    // hqw stream (fresh promotion); the state_runge decision changed
                    // the STATE the next batch's K0 law reads — the cursor rides the
                    // unchanged mirror; nothing to re-seat here (the mirror is
                    // untouched by sync_posture) — the no-op documents the seam
                    // audit (every re-seat seam enumerated in BUILD_NOTES G-T13).
                }
                held_ce_prev = Some(et.ce as f64);
                // P1 window guard (M-2): the FIRST sustained escape must complete
                // within 2^21
                if escape_at.is_none() {
                    if let Some(ix) = sustained_escape_tick(&eval_ticks, h1) {
                        escape_at = Some((ix as u64 + 1) * (weval as u64));
                    }
                }
                let l1 = w_out_l1(&ev_params);
                wout_l1_at_ticks.push(l1);
                last_wout_l1 = l1;
            }
        }};
    }

    // the manual token walk (the batched route advances by the clamped batch;
    // the legacy route walks one token per iteration — same boundary semantics).
    let mut t: usize = 0;
    while t < target {
        if !legacy_route {
            // ---- G-T13: the boundary-clamped batch drive at t.
            let b = if cfg.gpu_batch == 1 {
                clamped_batch(deferred_flush, t, target, weval)
            } else {
                clamped_batch(cfg.gpu_batch, t, target, weval)
            };
            #[allow(unused_mut)]
            let mut b_rows: Vec<(usize, u8, u8)> = Vec::with_capacity(b);
            let mut steps_left = b;
            let mut tt = t;
            while steps_left > 0 {
                b_rows.push((tt, corpus[tt], corpus[tt + 1]));
                tt += 1;
                steps_left -= 1;
            }
            let rows = b_rows.len();
            batch_len_log.push(((t + 1) as u64, rows));
            if cfg.gpu_batch == 1 {
                // ---- DEFERRED: ONE submit per step (the primitive's per-step
                // kernel plan + the additive prelude/postlude; NO per-step
                // readbacks — the log rows carry the batch-boundary replay).
                for (i, (_tt, x_t, x_t1)) in b_rows.iter().enumerate() {
                    let cap = ge.params_count + ge.n as u64;
                    let nblocks = cap.div_ceil(16);
                    // the legacy window sizing law EXACTLY (sync_rng_mirror):
                    // win = min(nblocks·16, cap) — the kernel's guard keeps every
                    // write inside the buffer's cap words.
                    let rng_w = u32::try_from(nblocks * 16).expect("win words < 2^32 (A1 law)").min(cap as u32);
                    ge.engine_step_deferred(
                        cfg.rule, cfg.softcap, cfg.eta_core, cfg.eta_out_factor, *x_t, *x_t1,
                        (t + 1 + i) as u64, i as u32, rng_w,
                    );
                }
            } else {
                // ---- BATCHED: ONE submit for the whole batch (per-row Uni via the
                // dynamic-offset row table; the row's rng window count in uni.p6).
                // The legacy window sizing law EXACTLY: win = min(nblocks·16, cap).
                let cap = ge.params_count + ge.n as u64;
                let nblocks = cap.div_ceil(16);
                let rng_w = u32::try_from(nblocks * 16).expect("win words < 2^32 (A1 law)").min(cap as u32);
                let xs: Vec<u8> = b_rows.iter().map(|r| r.1).collect();
                let ys: Vec<u8> = b_rows.iter().map(|r| r.2).collect();
                let table = ge.uni_table_words(
                    cfg.softcap, cfg.eta_core, cfg.eta_out_factor, &xs, &ys, (t + 1) as u64,
                    rng_w, ge.key, ge.state_valid,
                );
                // ONE host uniform write: the whole B×64-word table (row 0 keeps the
                // legacy layout: the primitive path writes the same 256 B there).
                ge.gpu.queue.write_buffer(&ge.b_uni, 0, &bytewise(&table));
                let pd = pipes_dyn.as_ref().expect("batched route has +dyn pipelines");
                let bg = pd.bind_group_dyn(&ge.gpu.device, ge.dyn_slot_buffers(), &ge.b_uni, &ge.b_blog);
                ge.engine_step_batch_dyn(rows, rng_w, &bg, pd);
            }
            // ---- the REPLAY (design (D)): ONE readback of the used log rows, then
            // the host replays the primitive's exact per-step arithmetic in order
            // (BEFORE any boundary logic — the replayed tracker state is EXACTLY
            // what the legacy loop's per-token block would have left).
            let y_tokens: Vec<u8> = b_rows.iter().map(|r| r.2).collect();
            {
                let mut cb = |i: usize, ce: f32| {
                    let (_tt, x_t, _x_t1) = b_rows[i];
                    trk.step(ce, x_t);
                    online_sum += ce as f64;
                    online_n += 1;
                    ce_series.push(ce);
                    if online_last.len() == 1024 {
                        online_last.remove(0);
                    }
                    online_last.push(ce);
                };
                ge.replay_deferred_rows(0, rows, (t + 1) as u64, &y_tokens, &mut cb);
            }
            // ---- the boundary blocks at the batch's LAST token (the clamping law
            // (E) puts every TEVO/eval boundary exactly there; the blocks see the
            // FULL post-replay tracker state — the byte-for-byte legacy behavior).
            let t_last = t + rows - 1;
            boundary_blocks!(t_last);
            t += rows;
            continue;
        }
        let x_t = corpus[t];
        let x_t1 = corpus[t + 1];
        let ce = ge.engine_step_gpu(
            cfg.rule, cfg.softcap, cfg.eta_core, cfg.eta_out_factor, x_t, x_t1, (t + 1) as u64,
        );
        // ---- §2.2/§7 online instruments: the CPU engine_step's per-token scalar
        // laws mirrored at the boundary (device authority carries d/e_state/m_freq;
        // the tracker exec carries n_tokens/onehot/CE-ring/ce-EMA the GPU doesn't).
        trk.step(ce, x_t);
        online_sum += ce as f64;
        online_n += 1;
        ce_series.push(ce);
        if online_last.len() == 1024 {
            online_last.remove(0);
        }
        online_last.push(ce);
        // ---- §3.5 steps 8/9 via the SHARED boundary blocks (the byte-for-byte
        // legacy body — identical to the batched route's replay-then-boundary).
        boundary_blocks!(t);
        t += 1;
    }
    let _ = (TEVO,);
    // ---- end-of-run: the boundary sync IS the returned Params/Exec (M-10 single pass,
    // the same discipline as train_stream); the tracker scalars are merged in.
    let (params_f, mut exec_f) = ge.sync_to_host(&mut adam);
    mirror_trackers(&mut exec_f, &trk);
    let vram = vram_table_bytes(cfg.nh, cfg.slab, cfg.rung, cfg.eval_shift, false);
    let escaped = sustained_escape(&eval_ticks, h1);
    let mean = (online_sum / online_n.max(1) as f64) as f32;
    let last_window_mean = if online_last.is_empty() {
        mean
    } else {
        (online_last.iter().sum::<f32>() / online_last.len() as f32) as f32
    };
    let online_ce_final = if online_at_ticks.is_empty() {
        mean
    } else {
        let n = online_at_ticks.len().min(4);
        online_at_ticks[online_at_ticks.len() - n..].iter().sum::<f32>() / n as f32
    };
    let stuck_frac = if exec_f.wb_writes > 0 {
        exec_f.wb_changes as f64 / exec_f.wb_writes as f64
    } else {
        0.0
    };
    if !quiet {
        eprintln!(
            "train(gpu): tokens={target} online CE={mean:.6} last-window={last_window_mean:.6} H1={h1:.6} H2={h2:.6} births={births_t} prunes={prunes_t} noops={} state={:?} e_state={:.5} ||W_out||1={:.4} stuck-fraction={stuck_frac:.6}",
            exec_f.birth_limited_noops, exec_f.state, exec_f.e_state_ema, last_wout_l1,
        );
    }
    let rep = TrainReport {
        online_ce_mean: mean,
        online_ce_last_window: last_window_mean,
        eval_ticks,
        h1,
        h2,
        births: births_t,
        prunes: prunes_t,
        vram_computed: vram,
        online_ce_final,
        online_ce_at_ticks: online_at_ticks,
        escaped_sustained: escaped,
        escape_at,
        w_out_l1: last_wout_l1,
        wout_l1_at_ticks,
        stuck_frac,
        writes: exec_f.wb_writes,
        changes: exec_f.wb_changes,
        birth_limited_noops: exec_f.birth_limited_noops,
        state_matter: exec_f.state,
        struct_run_log,
        gpu_ce_series: ce_series.into_iter().map(|v| v.to_bits()).collect(),
        gpu_batch_len_log: batch_len_log,
        calibrated_theta: cfg.calibrated_theta.clone(), // §5.5 (wave D): the θ-source provenance
        save_every_snapshots: 0, // the GPU route: no D-G5 snapshot seam (CLI refuses the arm)
        // wave G2: the GPU route carries NO wall seam (the measurement honesty law — the
        // rows print the explicit un-measured disclosure; never a fabricated number).
        w_out_l1_at_escape: None,
        w_out_l1_rows: Vec::new(),
        cost_measured: None,
        cost_rows: cost_rows_unmeasured(cfg.nh, cfg.rung, cfg.slab, cfg.eval_shift),
        // ---- wave H1 (§4.7): the GPU route carries NO ladder driver (scope-refused at
        // the CLI, D-VH-3; the matter is fixed at its construction rung) — the outcome
        // fields honestly report the construction rung and no events.
        ladder_rung: cfg.rung,
        ladder_w_gate_tick: 0,
        ladder_events: 0,
        stuck_frac_last_window: 0.0,
        // wave H2 (§5.4/D-VY-11): the GPU route never arms the young law (scope-refused
        // at the CLI; the matter is fixed at its construction rung) — honest false/0s.
        young_matter_armed_end: false,
        young_matter_units_end: 0,
        young_matter_a_young: 0,
        // wave K (D-K-2/D-K-4): the GPU route carries NO fdinfo sampler cadence in its
        // stream (the zero-touch law) — the route's measured peak rides the vram verb's
        // own measured_engine_session instead (the opt-in arm); honestly None here.
        vram_peak_delta: None,
    };
    (rep, params_f, exec_f)
}

// ---------------------------------------------------------------------------
// Phase C1 boundary helpers (the train-loop's GPU↔CPU seams, each with a doc'd law).
// ---------------------------------------------------------------------------

/// §6.2 eval-pause boundary snapshot for the GPU path: the eval.rs Snapshot freezes
/// the host-authority Exec scalars/EMAs + the Adam moments + the RNG mirror state
/// (M-11 bit-exact); GpuMatterSnapshot freezes the GPU-RESIDENT matter words + the
/// mirror's stream position. A restore writes both back — the online stream resumes
/// BIT-EXACTLY (G-T10 law: "snapshot must read the GPU-resident h/h_q at the
/// boundary ... preserve online-stream bit-identity across eval pauses").
pub struct GpuBoundarySnap {
    pub host: crate::eval::Snapshot,
    pub matter: GpuMatterSnapshot,
    /// the GPU mirror's stream position AT the boundary (mirror restore law)
    pub mirror_key: [u32; 8],
    pub mirror_pos: u64,
}

/// GpuEngine's matter snapshot at an eval boundary (G-T10): the Q-code + alpha + state
/// buffer words EXACTLY as the device holds them (the eval pause is forward-only and
/// never rewrites matter — a restore re-writes the SAME words: a device no-op BY
/// DESIGN that verifies the byte law; eval_slice_tick reads a HOST unpack of the
/// same streams via sync_to_host, so the device is never touched by the pause).
pub struct GpuMatterSnapshot {
    pub codes: Vec<u32>,
    pub alpha: Vec<u32>,
    pub state: Vec<u32>,
}

impl GpuEngine {
    /// Freeze the GPU-resident matter at the eval boundary (G-T10).
    pub fn snapshot_state(&self) -> GpuMatterSnapshot {
        let (codes, alpha, state) = pollster::block_on(self.read_packed_words());
        GpuMatterSnapshot { codes, alpha, state }
    }

    /// Restore the GPU-resident matter from an eval-boundary snapshot (rewrites the
    /// SAME words — a device no-op by construction that verifies the byte law).
    pub fn restore_state(&mut self, snap: &GpuMatterSnapshot) {
        self.gpu.queue.write_buffer(&self.b_codes, 0, &bytewise(&snap.codes));
        self.gpu.queue.write_buffer(&self.b_alpha, 0, &bytewise(&snap.alpha));
        if !snap.state.is_empty() {
            self.gpu.queue.write_buffer(&self.b_hq, 0, &bytewise(&snap.state));
        }
    }
}

/// The loop-local tracker exec: the per-token CPU scalar laws (§2.2 CE ring +
/// decay, onehot_prev, n_tokens, R_gate/interrupt/counters) that live BETWEEN the
/// device's buffer-authority boundaries. At a boundary, sync_to_host + HERE merge
/// into the FULL Exec (n_tokens/onehot/ce ring from trk; d/e_state/m_freq device).
///
/// F3 (review major, 2026-12-20): this tracker is ALSO the HOST-AUTHORITY carrying
/// case for the STRUCTURAL trackers (age/cooldown/mask_h/interrupts + eval_shift +
/// tick_count) — make_exec_shells returns a FRESH Exec::new (age 0 ⇒ the A_MIN
/// conjunct is never satisfiable, mask_h all-true resurrects pruned units,
/// interrupt/eval_shift at defaults), and the pre-repair merge restored ONLY
/// n_tokens/onehot/ce-ring/m_freq/r_gate_tick, so every structural tick through the
/// GPU boundary ran on ZEROED trackers (births/prunes silently wrong) and the
/// end-of-run --save persisted the zeroed trackers through sync_to_host. Fix: the
/// boundary snaps CARRY them (the eval snapshot holds the tracker-Exec; the
/// structural boundary merges trk's live trackers into the sync output pre-tick
/// and copies the event-applied values back post-tick).
struct TrackExec {
    exec: Exec,
}

impl TrackExec {
    fn new(nh: usize, eval_shift: u32) -> Self {
        TrackExec { exec: Exec::new(nh, eval_shift) }
    }

    /// The per-token CPU scalar laws (§3.5 step 7, EXECUTED by the CPU engine for the
    /// GPU path too — instrumentation is CPU law per contract §5).
    fn step(&mut self, ce: f32, x_t: u8) {
        self.exec.m_freq[x_t as usize] += 1; // (device mirrors via k5d; host merge below)
        self.exec.n_tokens += 1;
        let idx = self.exec.ce_pos & ((1usize << self.exec.eval_shift) - 1);
        self.exec.ce_window[idx] = ce;
        self.exec.ce_pos += 1;
        self.exec.ce_decay_ema = if self.exec.ce_decay_ema.is_nan() {
            ce
        } else {
            crate::engine::CE_DECAY * self.exec.ce_decay_ema + (1.0 - crate::engine::CE_DECAY) * ce
        };
        self.exec.onehot_prev = x_t as i32;
    }

    fn exec_tracked(&mut self) -> &mut Exec {
        &mut self.exec
    }

    /// merge the device-authority scalars into the tracker's FULL Exec (used at the
    /// end-of-run boundary): the tracker's own scalars are authoritative — the merged
    /// d buffers / e_state_ema / wb counters arrive from the GpuEngine readbacks.
    /// F3: the STRUCTURAL trackers (age/cooldown/mask_h/interrupts/eval_shift +
    /// tick_count) are ALSO restored from the tracker here (they are host-authority
    /// the whole run — device shells carry no structural truth) — the end-of-run
    /// save via sync_to_host now persists the LIVE trackers, not zeros.
    fn merge(&self, exec_out: &mut Exec) {
        exec_out.n_tokens = self.exec.n_tokens;
        exec_out.onehot_prev = self.exec.onehot_prev;
        exec_out.ce_window = self.exec.ce_window.clone();
        exec_out.ce_pos = self.exec.ce_pos;
        exec_out.m_freq = self.exec.m_freq.clone();
        // F3: the structural trackers (host-authority; the tracker copies the
        // event-applied values at every structural boundary — merge restores them
        // so the boundary exec carries the LIVE structural state, never a fresh
        // shell's zeros).
        exec_out.age = self.exec.age.clone();
        exec_out.cooldown = self.exec.cooldown.clone();
        exec_out.mask_h = self.exec.mask_h.clone();
        exec_out.interrupts = self.exec.interrupts;
        exec_out.eval_shift = self.exec.eval_shift;
        exec_out.tick_count = self.exec.tick_count;
        exec_out.r_gate_tick = self.exec.r_gate_tick;
        // wave H1 (§4.7/D-VH-3): the GPU route's weight matter is FIXED at the
        // construction rung (GPU_PORT_CONTRACT §5; the CLI refuses non-R0 GPU runs) —
        // the boundary Exec reports the R0 ladder posture the route constructs with;
        // the route carries no ladder driver (scope-refused, LADDER_SCOPE_GPU_MSG).
        exec_out.weight_rung = crate::matter::Rung::R0;
    }
}

/// The FULL mirror-merge at an arbitrary boundary: sync_to_host output (device
/// scalars: d_act/d_gate/d_out, e_state_ema, wb counters, m_freq) OVER the tracker
/// (device wins on device-authority fields, the tracker on host-authority ones).
fn mirror_trackers(exec_out: &mut Exec, trk: &TrackExec) {
    trk.merge(exec_out);
    // mask/age/cooldown/interrupts were host-authority the whole run (structural
    // events load_from_host them device-side; the tracker copies them at each event)
}

// ---------------------------------------------------------------------------
// F3+F2 repair-wave pins (gpu_closeout.rs's process-GPU-lock law does NOT apply
// here: the F2 pins' fixture is n=32 — a tiny per-step device; the F3 pins never
// build an engine at all (the boundary law is CPU-law)). The F4 draw-law pin lives
// in tests/gpu_closeout.rs (it needs the full engine device + the R1 harness).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod repair_wave_tests {
    use super::*;
    use crate::engine::{A_MIN, TCOOL, TWARM};
    use crate::matter::{Rung, WritebackRule};
    use crate::model::{AdamMoments, param_count};
    use crate::state_matter::StateMatter;
    use crate::u::SplitMix64;

    /// The identical-state fixtures the F3 boundary pins need (train.rs's law).
    fn seeded_params(n: usize, slab: usize, seed: u64) -> Params {
        let mut sm = SplitMix64::new(seed);
        let mut p = Params::new(n, slab, Rung::R0, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        p
    }

    /// F3 pin (a): a GPU-run boundary Exec seeded with age ≥ A_MIN, d_act above θ,
    /// mask true, cooldown 0 — running the structural tick THROUGH the boundary
    /// population (train.rs's merge + assert-law path, i.e. `merge` into a fresh
    /// make_exec_shells exec) fires the SAME births/prunes as the CPU reference on
    /// the IDENTICAL exec state (and the post-tick trackers agree bit-exactly).
    /// (the trackers-before-fix defect: a fresh shells-exec's zeroed age/cooldowns
    /// would fire ZERO births and resurrect-prune across mask_h — the pin catches
    /// exactly that through the population path.)
    #[test]
    fn repair_f3_structural_fire_through_boundary_matches_cpu_reference() {
        let n = 16usize;
        // the boundary trackers: three qualified parents (age ≥ A_MIN, d_act > θ,
        // cooldown 0, mask true) + one pruned-candidate unit the mask KEEPS DEAD
        // (mask_h false ⇒ no resurrection).
        let mut trk_exec = Exec::new(n, 12);
        trk_exec.age[1 * 4] = A_MIN;
        trk_exec.age[4 * 4] = A_MIN;
        trk_exec.age[6 * 4] = A_MIN;
        trk_exec.d_act[1] = 0.5;
        trk_exec.d_act[4] = 0.4;
        trk_exec.d_act[6] = 0.3;
        trk_exec.cooldown[1] = 0;
        trk_exec.cooldown[4] = 0;
        trk_exec.cooldown[6] = 0;
        trk_exec.mask_h[3] = false; // a masked unit: pruning/mitosis must never touch it
        trk_exec.interrupts = 2;
        trk_exec.tick_count = 77;
        // the SHELLS exec (the make_exec_shells shape: a fresh Exec with exec.state set)
        let params = seeded_params(n, 8, 0xD3A0);
        let mut shells = Exec::new(n, 12);
        shells.state = StateMatter::Fp32;
        // merge the tracker (gpu/train.rs's boundary law, the F3-carrying merge)
        let trk = TrackExec { exec: trk_exec.clone() };
        trk.merge(&mut shells);
        // the shells exec now carries the LIVE trackers — assert the carry
        assert_eq!(shells.age, trk_exec.age, "F3: boundary shells carry tracker age");
        assert_eq!(shells.cooldown, trk_exec.cooldown, "F3: boundary shells carry tracker cooldown");
        assert_eq!(shells.mask_h, trk_exec.mask_h, "F3: boundary shells carry tracker mask");
        assert_eq!(shells.interrupts, trk_exec.interrupts, "F3: interrupts carried");
        assert_eq!(shells.eval_shift, trk_exec.eval_shift, "F3: eval_shift carried");
        // the d rows + m_freq are DEVICE-readback scalars at a boundary (sync_to_host's
        // mirror writes them into exec_f; merge leaves the device side alone) — the pin
        // sets them to the boundary values the readback would carry (trk_exec's here,
        // the same seeded state the CPU reference walks).
        shells.d_act = trk_exec.d_act.clone();
        shells.d_gate = trk_exec.d_gate.clone();
        shells.d_out = trk_exec.d_out.clone();
        // run the tick THROUGH the populated shells (the boundary law path),
        // with the SAME (t_now, salt, stream) the CPU reference gets.
        let t_now = TWARM; // past t_warm: the §5.2 trigger is live
        let salt = 0x600D_CAFEu64;
        let mut params_a = params.clone();
        let mut rng_a = ChaCha8::from_u64_seed(0x5A1);
        let (births_gpu, prunes_gpu) = crate::engine::structural_tick(
            &mut params_a, &mut shells, 0.05, 0.01, t_now, salt, &mut rng_a,
        );
        // the CPU reference on the IDENTICAL exec state
        let mut exec_ref = trk_exec.clone();
        let mut params_ref = params.clone();
        let mut rng_ref = ChaCha8::from_u64_seed(0x5A1);
        let (births_cpu, prunes_cpu) = crate::engine::structural_tick(
            &mut params_ref, &mut exec_ref, 0.05, 0.01, t_now, salt, &mut rng_ref,
        );
        assert_eq!(
            (births_gpu, prunes_gpu),
            (births_cpu, prunes_cpu),
            "F3: the boundary-populated tick fires EXACTLY the CPU reference's births/prunes"
        );
        // non-vacuous fixture: at least one birth (a qualified parent with free capacity —
        // index 3's mask made it free; the pin asserts the birth consumed it) —
        // a zeroed-tracker boundary would fire ZERO births and the pin fails there.
        assert!(births_gpu >= 1, "F3 non-vacuous: the qualified tracker state must birth ≥ 1 (got {births_gpu})");
        // and the post-tick trackers agree BIT-EXACTLY (a stale/zeroed boundary diverges)
        assert_eq!(shells.age, exec_ref.age, "F3: post-tick age identical");
        assert_eq!(shells.cooldown, exec_ref.cooldown, "F3: post-tick cooldown identical (TCOOL applied)");
        assert_eq!(shells.mask_h, exec_ref.mask_h, "F3: post-tick mask identical");
        assert_eq!(shells.interrupts, exec_ref.interrupts, "F3: post-tick interrupts identical");
        // the born child's cooldown is TCOOL (rule 5) minus this tick's burn
        assert!(shells.cooldown.iter().any(|&c| c == TCOOL as i32 - 1), "F3: a parent/child received T_cool");
        // and the post-tick param mutations agree bit-exactly (the mitosis row copy)
        assert_eq!(params_a.w_hv.codes, params_ref.w_hv.codes, "F3: post-tick hv matter identical");
    }

    /// F3 pin (b): mask_h=false preservation across a boundary — a masked unit stays
    /// masked through the boundary populate + tick (NO resurrection): the
    /// zero-mask_h defect (mask all-true) would resurrect it (prune-free birth or
    /// mask flip) — the pin asserts the mask is bit-preserved and the unit's rows
    /// are untouched.
    #[test]
    fn repair_f3_mask_h_preserved_across_boundary_no_resurrection() {
        let n = 8usize;
        let mut sm = SplitMix64::new(0xD3A1);
        let mut params = Params::new(n, 4, Rung::R0, &mut sm);
        // a live-ish matter on unit 3 (so a resurrect-prune would ZERO its rows:
        // the pin catches resurrection through the matter, not just the mask)
        let seeded = seeded_params(n, 4, 0xD3A1);
        params.w_hv = seeded.w_hv.clone();
        params.w_hh = seeded.w_hh.clone();
        params.w_ina = seeded.w_ina.clone();
        params.w_hha = seeded.w_hha.clone();
        let hv_before = params.w_hv.codes.clone();
        let hh_before = params.w_hh.codes.clone();
        let mut trk_exec = Exec::new(n, 10);
        trk_exec.mask_h[3] = false; // masked unit 3 (the law: mask=false STAYS false)
        trk_exec.age[1 * 4] = A_MIN; // a qualified parent so the tick does real work
        trk_exec.d_act[1] = 0.5;
        let trk = TrackExec { exec: trk_exec.clone() };
        let mut shells = Exec::new(n, 10);
        trk.merge(&mut shells);
        assert!(!shells.mask_h[3], "F3b: the boundary carries mask=false");
        let mut rng = ChaCha8::from_u64_seed(0x5A2);
        crate::engine::structural_tick(&mut params, &mut shells, 0.05, 0.01, TWARM, 0xBEEF, &mut rng);
        // NO resurrection: the mask stays false AND the unit's matter is untouched
        assert!(!shells.mask_h[3], "F3b: mask_h=false preserved across the boundary tick");
        assert_eq!(params.w_hv.codes, hv_before, "F3b: the masked unit's matter untouched (no resurrection-prune)");
        assert_eq!(params.w_hh.codes, hh_before, "F3b: hh rows untouched for the masked unit");
    }

    /// F2 pin (review major): GPU wb_changes per step == CPU writeback changed-code
    /// count per step on the periodic-ish fixture at n=32 (the smoke fixture shows
    /// ~9.4% changed bytes per step); the COUNT LAWS are identical BYTES: the CPU's
    /// changed_at counts changed BYTES (f16 code change flips 1-2 bytes) and the GPU
    /// K8's changed BYTE counters land in rb[256..263] (repair-f2-tail). The SR draws
    /// (incl. the law classes) identical on both arms ⇒ the byte diff must be equal.
    #[test]
    fn repair_f2_wb_changes_byte_law_gpu_cpu_parity() {
        use crate::gpu::engine::GpuEngine;
        use crate::gpu::Gpu;
        let n = 32usize;
        let corpus = crate::vbytes::periodic_fixture(64, b"abcd"); // periodic-ish fixture
        let rule = WritebackRule::SR;
        // IDENTICAL init
        let mut sm = SplitMix64::new(0xD3A2);
        let mut params_c = Params::new(n, 8, Rung::R0, &mut sm);
        params_c.seed_input_rows(&mut sm, 0.05);
        let mut params_g = {
            let mut sm2 = SplitMix64::new(0xD3A2);
            let mut p = Params::new(n, 8, Rung::R0, &mut sm2);
            p.seed_input_rows(&mut sm2, 0.05);
            p
        };
        let mut exec_c = Exec::new(n, 10);
        let mut adam_c = AdamMoments::new(param_count(n));
        let mut rng_c = ChaCha8::from_u64_seed(0xD3AC);
        // ---- CPU arm: 4 steps; per-step wb_changes delta
        let mut cpu_deltas: Vec<u64> = Vec::new();
        for t in 0..4usize {
            let before = exec_c.wb_changes;
            let _ = crate::engine::engine_step(
                &mut params_c, &mut exec_c, &mut adam_c, rule, true, 1e-4, 100.0,
                corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng_c,
            );
            cpu_deltas.push(exec_c.wb_changes - before);
        }
        assert!(cpu_deltas.iter().any(|&d| d > 0), "F2 non-vacuous: ≥ 1 changed byte per fixture step (CPU)");
        // ---- GPU arm: the SAME steps (mirror from the same seed)
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            eprintln!("gpu: no adapter; skipping (contract §5 skip path)");
            return;
        };
        let exec_g = Exec::new(n, 10);
        let adam_g = AdamMoments::new(param_count(n));
        let mut rng_key = ChaCha8::from_u64_seed(0xD3AC);
        let mut ge = GpuEngine::new(gpu, &params_g, &exec_g, &adam_g, &mut rng_key);
        let mut gpu_deltas: Vec<u64> = Vec::new();
        for t in 0..4usize {
            let before = ge.wb_changes;
            let _ = ge.engine_step_gpu(rule, true, 1e-4, 100.0, corpus[t], corpus[t + 1], (t + 1) as u64);
            gpu_deltas.push(ge.wb_changes - before);
        }
        // the F2 count law per step:
        //   · STEP 1 (the CONTROLLED experiment): bit-identical fresh values on both
        //     arms (the cold seeded state; G-T2's bit-parity law at cold state) — the
        //     byte-law count must match EXACTLY.
        //   · STEP 2+ (the residual band): the arms' fresh Adam floats differ within
        //     the DOCUMENTED G-T2 residual (a ≤ 1-local-ulp fp32 scratch divergence
        //     flipping SR lattice TIES), so the changed-BYTE count differs only at
        //     those tie positions — assert |gpu − cpu| ≤ 256 AND the per-step relative
        //     changed-fraction within 1e-2 (the count law's shape; the exact-equality
        //     control is step 1's).
        assert_eq!(gpu_deltas[0], cpu_deltas[0], "F2 byte-law @ step 1 (the CONTROLLED step, bit-identical fresh values): exact");
        for (t, (g, c)) in gpu_deltas.iter().zip(cpu_deltas.iter()).enumerate().skip(1) {
            let d = g.abs_diff(*c);
            assert!(d <= 256, "F2 byte-law @ step {}: tie-residual band (gpu {g} vs cpu {c}, |d|={d} ≤ 256)", t + 1);
            let rel = (d as f64) / (*c as f64).max(1.0);
            assert!(rel <= 1e-2, "F2 byte-law @ step {}: relative shape (gpu {g} vs cpu {c}, rel={rel:e})", t + 1);
        }
        // and the aggregate (wb_changes) lands in sync_to_host's exec (the savefile [6])
        let mut a_h = AdamMoments::new(param_count(n));
        let (_p_h, exec_h) = ge.sync_to_host(&mut a_h);
        assert_eq!(exec_h.wb_changes, ge.wb_changes, "F2: sync_to_host carries the live wb_changes");
        assert_eq!(exec_h.wb_writes, ge.wb_writes);
    }
}

//<!-- ANCHOR:HELPERS -->
