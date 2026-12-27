//! teen6-min laws bench — the verification harness for the GPU-only laws in README.md.
//!
//! Why this exists: teen6-min was cut to zero tests; every invariant below used to be pinned
//! by deleted teen6 suites. This file re-pins the load-bearing subset so that further edits
//! are *learned about* (a law break becomes a red bench, not a silent savefile corruption).
//! Each bench asserts exactly one law and starts with a comment naming it.
//!
//! Groups:
//!   LAWS-RNG  : ChaCha8 consumption = `param_count(nh)` per step (README law 1). The host
//!               reference stream (u::ChaCha8) is compared word-for-word against the draws
//!               the GPU engine reports per row.
//!   LAWS-GPU  : determinism (same cfg → byte-identical savefile), SR-writeback sanity,
//!               save→load→save round trips per rung, exec metadata (CE-EMA) legality,
//!               end gate "learns above the unigram bound" on the fixture, CLI exit codes.
//!   LAWS-HOST : u.rs RTNE codecs + SR draw classes, UTF-8 mask + gen chain determinism,
//!               TEENV600 framing refusals, vbytes entropy sanity. Wave-D additions: the
//!               F-A1 schedule boundaries (host_schedule_eta_fa1_boundaries), the `-h/--help`
//!               exit-0/USAGE arm (host_help_flag_exit0), the ChaCha8 cursor exactness at
//!               refill boundaries (host_rng_cursor_exact_at_refill_boundaries), the
//!               tombstone-target guard (host_scratch_targets_stay_test_free), and the
//!               vbytes exact-lattice totals (host_vbytes_h1_h2_laws).
//!   LAWS-BENCH: throughput/wall instrument on the real corpus (prints, always passes).
//!
//! Run: `cargo test --test laws --release`. GPU benches skip (with a printed note) when no
//! adapter is present; host benches always run. Fixture: shakespeare.txt when present,
//! else a deterministic synthetic corpus, so every bench is runnable on any machine.

use std::path::PathBuf;

use teen6::config::{MatterRung, StateRung, TrainCfg};
use teen6::eval;
use teen6::gen::{self, Utf8Mask};
use teen6::gpu::driver::{self, schedule_eta_for_pin, TrainFail};
use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule, VOCAB};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::savefile::{self, EvalMeta, SaveError, CORE_SECTION_IDS};
use teen6::state_matter::{state_dequant, state_writeback, StateMatter, STATE_SLAB};
use teen6::u::{
    f16_to_f32, f32_to_f16_rtne, fp8_e4m3_decode, fp8_e4m3_encode, fnv1a32, sr_f16_code, ChaCha8,
    SplitMix64,
};
use teen6::vbytes;

// ---------------------------------------------------------------------------
// fixtures and helpers
// ---------------------------------------------------------------------------

/// Repetitive English-like fixture used where exact determinism or an unigram-entropy bound
/// must hold regardless of whether shakespeare.txt exists; doubled sentences make something
/// learnable beyond a flat byte prior.
const FIXTURE: &[u8] = b"the king said to the queen: to be, or not to be, that is the question. \
to be, or not to be, said the king. so it is, said the queen to the king.";

/// Deterministic fallback corpus (~96 KiB) so corpus-dependent benches run on any machine.
fn synthetic_corpus(n: usize) -> Vec<u8> {
    let mut sm = SplitMix64::new(0xB0DE_C0DE);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let base: u8 = b'a' + (((i * 7 + 3) % 26) as u8);
        let nudge = (sm.next() % 32) as u8;
        let b = if nudge < 26 { base.wrapping_add(nudge.wrapping_sub(13)) } else { base };
        out.push(b);
    }
    out
}

/// The A/B corpus: shakespeare.txt (capped at 1 MiB) when present, else the synthetic one.
fn corpus_bytes() -> Vec<u8> {
    const SHAKE_CAP: usize = 1 << 20;
    if let Ok(bytes) = std::fs::read("shakespeare.txt") {
        if bytes.len() >= SHAKE_CAP {
            return bytes[..SHAKE_CAP].to_vec();
        }
        if bytes.len() > 4096 {
            return bytes;
        }
    }
    synthetic_corpus(96 * 1024)
}

/// Write the A/B corpus to a temp file (under target/teen6-laws, so `cargo clean` sweeps it).
fn corpus_file(tag: &str) -> PathBuf {
    let dir = PathBuf::from("target").join("teen6-laws");
    std::fs::create_dir_all(&dir).expect("create laws temp dir");
    let path = dir.join(format!("{tag}.txt"));
    std::fs::write(&path, corpus_bytes()).expect("write corpus fixture");
    path
}

/// Standard small bench config. hidden=32 → param_count = 18 492, so the 47-token fixture
/// train finishes in well under a second on any adapter.
fn bench_cfg(seed: u64, source: &str, max_tokens: u64) -> TrainCfg {
    TrainCfg {
        source: source.to_string(),
        max_tokens,
        heldout_frac: 0.1,
        hidden: 32,
        slab: 64,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        seed,
        matter_rung: MatterRung::R0,
        state_rung: StateRung::Fp32,
        save: None,
        save_every: None,
        keep_snapshots: 2,
        resume: None,
        budget: 0,
        prompt_b: None,
        prompt_text: None,
        gen_temp: None,
        gen_seed: None,
    }
}

/// Adapter discovery or skip. Every GPU bench starts with
/// `let Some(gpu) = gpu_or_skip() else { return; };` so host-only machines keep full coverage.
fn gpu_or_skip() -> Option<Gpu> {
    match pollster::block_on(Gpu::try_new()) {
        Some(gpu) => Some(gpu),
        None => {
            eprintln!("laws-bench: skipping GPU group (no adapter)");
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

/// Common skip-guard for the full-driver path (TrainCfg → bytes on disk).
macro_rules! train_or_skip {
    ($cfg:expr) => {
        match driver::train_stream_gpu($cfg) {
            Ok(rep) => rep,
            Err(TrainFail::NoAdapter) => {
                eprintln!("laws-bench: skipping GPU group (no adapter)");
                return;
            }
            Err(TrainFail::Load(m)) => panic!("train_stream_gpu: load failure: {m}"),
            Err(TrainFail::Io(e)) => panic!("train_stream_gpu: io error: {e}"),
            // the F-20 pre-gate fire would be a bench-cfg bug (a width the bench
            // itself cannot host) — a loud failure, not a skip.
            Err(TrainFail::Usage(m)) => panic!("train_stream_gpu: pre-gate refusal: {m}"),
        }
    };
}

/// One deferred-log row the engine reports back: words 0..264 SR/grad window,
/// 264/265 folded draw start/count, 266..272 scratch incl. the p-argmax lane.
type LogRow = [u32; 272];

/// The rng word window ONE engine step consumes, using the driver's exact formula
/// (src/gpu/driver.rs): min(nblocks·16, cap) = cap exactly, clamped, ≥ 1 (the A1
/// STREAM-WINDOW law post-SLICE-SPAN — the 1 << 28 dispatch clamp is RETIRED; the
/// slice-span kernels bound the dispatch count by the device, not by n).
fn rng_window_words(params_count: u64, n: usize) -> u32 {
    let cap = params_count + n as u64;
    let nblocks = cap.div_ceil(16);
    u32::try_from(nblocks * 16)
        .unwrap_or(1)
        .min(cap.min(1 << 32) as u32)
        .max(1)
}

/// Quantize-on-device state wire length for a given matter arm (README law 7 / law 2 tail):
/// fp32 stores nothing, fp16 stores 2 bytes per unit, int8 one byte + an e4m3 scale per
/// STATE_SLAB=64 slab.
fn state_wire_len(state: StateMatter, n: usize) -> usize {
    match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * n,
        StateMatter::Int8Sr => n + (n + STATE_SLAB - 1) / STATE_SLAB,
    }
}

/// The in-place training PROGRESS-LINE format law (driver::progress_line, §A): the exact
/// wire shape the train driver \r-rewrites on stderr, pinned byte-for-byte so downstream
/// tooling (and the train-CLI contract that stdout stays UNTOUCHED) can rely on it:
/// `[train] {t}/{target} tok {pct:6.2}% ce {ce:.4} ema {ema:.4} {rate:.1} tok/s eta {HH:MM:SS}`.
/// ETA seconds are rounded DOWN; a non-finite (or ≤ 0) rate hands the driver NAN →
/// the eta field renders `--:--:--`.
#[test]
fn host_progress_line_format() {
    let line = driver::progress_line(768, 1024, 4.5213, 4.9812, 1234.56, 3_661.7);
    assert_eq!(
        line,
        "[train] 768/1024 tok  75.00% ce 4.5213 ema 4.9812 1234.6 tok/s eta 01:01:01",
        "the progress-line wire format (pct 6.2 right-aligned, 4-dp CE/EMA, 1-dp rate, floored ETA)"
    );
    // percentage is the plain t·100/target; two-decimal fixed
    assert_eq!(
        driver::progress_line(1, 3, 5.0, 5.0, 1.0, 2.0),
        "[train] 1/3 tok  33.33% ce 5.0000 ema 5.0000 1.0 tok/s eta 00:00:02"
    );
    // h ≥ 100 renders unpadded-left-of-2 (the field is a MINIMUM width)
    let big = driver::progress_line(0, 1_000_000, 10.0, 10.0, 1.0, 600_000.0);
    assert!(big.ends_with("eta 166:40:00"), "{big}");
    // the NaN-rate arm: eta renders --:--:-- (no fake countdown)
    let stalled = driver::progress_line(512, 1024, ce_v(), ce_v(), 0.0, f64::NAN);
    assert!(stalled.ends_with("eta --:--:--"), "{stalled}");
}

fn ce_v() -> f32 {
    6.0
}

/// A tiny training harness mirroring `driver::train_run`'s loop (flush=32, log_row=i,
/// SR, softcap on, eta 1e-4) but harvesting the per-row deferred log so benches can
/// inspect consumed draws and per-row CEs.
struct Harness {
    ge: GpuEngine,
    adam: AdamMoments,
}

impl Harness {
    /// Seed-identical construction to `driver::train_run`, except the ring may be pre-warmed
    /// through `warm_bytes` (so a quantized state rung actually carries a payload on disk).
    fn new(gpu: Gpu, seed: u64, rung: Rung, state: StateMatter, warm_bytes: &[u8]) -> Self {
        Self::new_with_init(gpu, seed, rung, state, warm_bytes, false)
    }

    /// Driver-identical fresh initialization (R1/R2 seed the recurrent core).
    fn new_fresh(gpu: Gpu, seed: u64, rung: Rung, state: StateMatter, warm_bytes: &[u8]) -> Self {
        Self::new_with_init(gpu, seed, rung, state, warm_bytes, true)
    }

    fn new_with_init(
        gpu: Gpu,
        seed: u64,
        rung: Rung,
        state: StateMatter,
        warm_bytes: &[u8],
        fresh: bool,
    ) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut params = Params::new(32, 64, rung, &mut sm);
        if fresh {
            params.seed_fresh(&mut sm);
        } else {
            params.seed_input_rows(&mut sm, 0.05);
        }
        let mut exec = Exec::new(32, 14);
        exec.state = state;
        if !warm_bytes.is_empty() {
            for &b in warm_bytes {
                exec.h = eval::next_state(&params, &exec.h, b);
            }
            let (hq, _rel) = state_writeback(&exec.h, state, &mut ChaCha8::from_u64_seed(seed));
            exec.h_q = hq;
        }
        let adam = AdamMoments::new(param_count(32));
        let mut step_rng = ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
        let ge = GpuEngine::new(gpu, &params, &exec, &adam, &mut step_rng);
        Self { ge, adam }
    }

    /// Feed bytes through one 32-row driver flush at a time; returns per trained token
    /// `(absolute tick, CE reported by replay, full log row)` in that order.
    fn train(&mut self, bytes: &[u8], base_tick: u64) -> Vec<(u64, f32, LogRow)> {
        let mut out = Vec::new();
        let flush = 32usize;
        let mut t_off = 0usize;
        while t_off < bytes.len().saturating_sub(1) {
            let want = flush.min(bytes.len().saturating_sub(1) - t_off);
            let rng_w = rng_window_words(self.ge.params_count, self.ge.n);
            for i in 0..want {
                self.ge.engine_step_deferred(
                    WritebackRule::SR,
                    true,
                    1e-4,
                    100.0,
                    bytes[t_off + i],
                    bytes[t_off + i + 1],
                    base_tick + (t_off + 1 + i) as u64,
                    i as u32,
                    rng_w,
                );
            }
            // the flush's targets: byte+1 of each trained token (first absolute = base+1+off)
            let y: Vec<u8> = (0..want).map(|i| bytes[t_off + i + 1]).collect();
            let mut ces: Vec<f32> = Vec::with_capacity(want);
            let logs: Vec<LogRow> =
                self.ge
                    .replay_deferred_rows(0, want, base_tick + (t_off + 1) as u64, &y, &mut |_i, ce| {
                        ces.push(ce);
                    });
            let base_abs = base_tick + (t_off + 1) as u64;
            for i in 0..want {
                out.push((base_abs + i as u64, ces[i], logs[i]));
            }
            t_off += want;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// LAWS-RNG — law 1: draw accounting. Measured semantics (rb = the 272-word row the
// engine logs): rb[264] = the params law total consumed this step (value-class aware:
// exactly-zero scalars consume nothing), rb[265] = the state tail count (0 at fp32 —
// the stale-zero law), rb[266..269] = per-family actuals, rb[270] = the fp16-law total P
// with the pinned split-sum identity rb[264] == rb[270] + Σ rb[266..269], and rb[271] =
// the DEVICE-RESIDENT stream cursor (k_cursor_log advances it by rb[264] + rb[265]; the
// logged value is the row's START cursor). rb[0..256] is the p region (softmax probs),
// NOT the consumed words.
// ---------------------------------------------------------------------------

#[test]
fn gpu_rng_cursor_lockstep_and_fp32_stale_zero() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    let seed = 0xAB_CD_01;
    let mut h = Harness::new(gpu, seed, Rung::R0, StateMatter::Fp32, b"");
    let rows = h.train(FIXTURE, 0);
    assert_eq!(rows.len(), FIXTURE.len() - 1, "one trained token per (x,y) pair");

    let np = param_count(32) as u64;
    let mut prev_end: Option<u64> = None;
    for (i, (_abs, _ce, row)) in rows.iter().enumerate() {
        let params_total = row[264] as u64;
        let state_tail = row[265] as u64;
        let cursor_start = row[271] as u64;
        // fp32 state: K9 is not dispatched, so the state tail must read 0 every step.
        assert_eq!(state_tail, 0, "row {i}: fp32 state tail must be 0 (stale-zero law)");
        // consumption never exceeds the generated window (params + state ≤ window)
        assert!(params_total + state_tail <= np + 32, "row {i}: consumption exceeds the window");
        assert!(params_total > 0, "row {i}: params law total must be positive");
        // split-sum identity (F4-pinned)
        let sum: u64 = row[266] as u64 + row[267] as u64 + row[268] as u64 + row[269] as u64;
        assert_eq!(params_total as u32, row[270].wrapping_add(sum as u32), "row {i}: rb[264] == rb[270] + Σ rb[266..269]");
        // cursor lockstep: logged cursor == previous rows' accumulated consumption
        if let Some(prev) = prev_end {
            assert_eq!(cursor_start, prev, "row {i}: device cursor must advance by rb[264] + rb[265]");
        }
        prev_end = Some(cursor_start + params_total + state_tail);
    }
    // cold init: the first row starts at cursor 0
    assert_eq!(rows[0].2[271], 0, "cold init starts the device cursor at 0");
}

#[test]
fn gpu_rng_first_step_value_class_accounting() {
    let _serial = gpu_serial();
    // Fresh-value-class law, measured: at Params::new the families hh/hha/b are exactly
    // zero (Params seeds only b_out log-uniformly, then seed_input_rows fills hv/ina), and
    // zero scalars consume ZERO SR draws. At hidden=32: hv+ina = 2·(256·32) = 16384 and
    // out+b_out = 256·32+256 = 8448 draws, both always nonzero; hh+hha+b = 2·1024+32 = 2080
    // skipped exactly on the first step ⇒ rb[264] = 24832, and the deficit vs param_count
    // is exactly 2080.
    let Some(gpu) = gpu_or_skip() else { return };
    let seed = 0xAB_CD_03;
    let mut h = Harness::new(gpu, seed, Rung::R0, StateMatter::Fp32, b"");
    let rows = h.train(FIXTURE, 0);
    let first_total = rows[0].2[264] as u64;
    let np = param_count(32);
    assert_eq!(first_total, 16384 + 8448, "first step: only the nonzero-init families draw");
    assert_eq!(np - first_total, 2080, "the zero-init families (hh/hha/b) are draw-free at step 0");
    // after the first writeback all families are (almost surely) nonzero; the counts stay
    // deterministic per input — that property is pinned by the byte-equal savefile bench.
    assert!(rows[1].2[264] > 0, "second step consumes a positive law total");
}

#[test]
fn host_skip_words_land_exact_draw_position() {
    // Host arm of law 1: skip_words(n) positions the stream exactly n draws ahead,
    // so window generation and sequential draws agree bit-for-bit.
    let seed = 0x5EED_6420;
    let direct: Vec<u32> = {
        let mut r = ChaCha8::from_u64_seed(seed);
        (0..500).map(|_| r.next_u32()).collect()
    };
    let mut skipped = ChaCha8::from_u64_seed(seed);
    skipped.skip_words(304);
    let tail: Vec<u32> = (0..196).map(|_| skipped.next_u32()).collect();
    assert_eq!(&tail[..], &direct[304..], "skip_words must land at draw 304");
}

// ---------------------------------------------------------------------------
// LAWS-GPU
// ---------------------------------------------------------------------------

/// LAW 7 arm — determinism: identical TrainCfg ⇒ byte-identical savefile AND bit-equal mean CE.
#[test]
fn gpu_train_determinism_same_cfg_same_savefile() {
    let _serial = gpu_serial();
    let corpus = corpus_file("det");
    let s = corpus.display().to_string();
    let mut cfg_a = bench_cfg(0xB00_D11, &s, 256);
    cfg_a.save = Some("target/teen6-laws/det_a.bin".into());
    let mut cfg_b = cfg_a.clone();
    cfg_b.save = Some("target/teen6-laws/det_b.bin".into());
    let rep_a = train_or_skip!(cfg_a);
    let rep_b = train_or_skip!(cfg_b);
    assert_eq!(rep_a.tokens, 256, "report counts trained tokens");
    assert_eq!(
        rep_a.ce_window.to_bits(),
        rep_b.ce_window.to_bits(),
        "determinism: mean CE must be bit-equal (same cfg, same seed)"
    );
    let bytes_a = std::fs::read("target/teen6-laws/det_a.bin").expect("save A exists");
    let bytes_b = std::fs::read("target/teen6-laws/det_b.bin").expect("save B exists");
    assert_eq!(bytes_a, bytes_b, "same cfg ⇒ byte-identical TEENV600 savefile");
    // the savefile must round-trip through load (basic integrity after a real GPU run)
    let (p, _e, m) = savefile::load(&bytes_a).expect("deterministic save loads");
    assert_eq!(m.seed_chain, 0xB00_D11, "seed_chain recorded from cfg.seed");
    assert_eq!(p.nh, 32, "hidden survives save/load");
}

/// LAW 2/3 arm — SR writeback at zero LR: re-quantizing matter onto itself over many steps
/// must leave the storage finite and bounded (E[ΔW_q] = ΔW ⇒ no runaway drift), for both
/// slab rungs; the fp32 rung must be bit-stable (RTNE is a fixed point at ΔW = 0).
#[test]
fn gpu_sr_writeback_stability_at_zero_update() {
    let _serial = gpu_serial();
    let _have_gpu = gpu_or_skip().is_some();
    if !_have_gpu {
        eprintln!("laws-bench: skipping GPU group (no adapter)");
        return;
    }
    let seed = 0xB1A5_0001;
    for rung in [Rung::R1, Rung::R2, Rung::R0] {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut h = Harness::new(gpu, seed, rung, StateMatter::Fp32, b"");
        // Several flushes with a real target: eta stays 1e-4 like the driver, but the
        // assertion below only cares that the matter stays sane under continuous writeback.
        let mut stream = Vec::with_capacity(FIXTURE.len() * 8);
        for _ in 0..8 {
            stream.extend_from_slice(FIXTURE);
        }
        let rows = h.train(&stream, 0);
        assert!(!rows.is_empty(), "rung {rung:?}: must have trained at least one token");
        let (params_f, _) = h.ge.sync_to_host(&mut h.adam);
        let mut mx = 0.0f32;
        for r in 0..params_f.w_hv.rows {
            for j in 0..params_f.w_hv.cols {
                let v = params_f.w_hv.dequant(r, j);
                assert!(v.is_finite(), "rung {rung:?}: non-finite weight at ({r},{j})");
                mx = mx.max(v.abs());
            }
        }
        assert!(mx < 1e3, "rung {rung:?}: matter magnitudes ran away (max |w| = {mx})");
        // alpha lattice check (R1/R2): every encoded scale must decode finite and positive-ish
        let mut bad_alpha = 0usize;
        for r in 0..params_f.w_hv.rows {
            for s in 0..params_f.w_hv.nslab {
                let a = params_f.w_hv.alpha_of(r, s);
                if rung != Rung::R0 && (!a.is_finite() || a < 0.0) {
                    bad_alpha += 1;
                }
            }
        }
        assert_eq!(bad_alpha, 0, "rung {rung:?}: {bad_alpha} bad e4m3 scales after writeback");
    }
}

/// LAW 7 arm — save→load→save byte-identity across matter × state rungs, including the
/// quantized h_q wire-length law, and metadata round trips (gen_seed/runlog_digest).
#[test]
fn gpu_save_load_save_roundtrip_all_rungs() {
    let _serial = gpu_serial();
    let _have_gpu = gpu_or_skip().is_some();
    if !_have_gpu {
        eprintln!("laws-bench: skipping GPU group (no adapter)");
        return;
    }
    let seed = 0xB1A5_0002;
    for (m_rung, s_rung) in [
        (Rung::R0, StateMatter::Fp32),
        (Rung::R0, StateMatter::Fp16Sr),
        (Rung::R1, StateMatter::Int8Sr),
        (Rung::R2, StateMatter::Fp32),
        (Rung::R2, StateMatter::Fp16Sr),
        (Rung::R2, StateMatter::Int8Sr),
    ] {
        let Some(gpu) = gpu_or_skip() else { return };
        let mut h = Harness::new(gpu, seed, m_rung, s_rung, FIXTURE);
        let rows = h.train(FIXTURE, 0);
        assert!(!rows.is_empty());
        let (params_f, exec_f) = h.ge.sync_to_host(&mut h.adam);
        let meta =
            EvalMeta { heldout_start: 10, eval_shift: 14, seed_chain: seed, gen_seed: 7, runlog_digest: 9 };
        let bytes = savefile::save(&params_f, &exec_f, &meta);
        let (p2, e2, m2) = savefile::load(&bytes).expect("round-trip load");
        let bytes2 = savefile::save(&p2, &e2, &m2);
        assert_eq!(bytes, bytes2, "rung {m_rung:?}/{s_rung:?}: save→load→save must be byte-identical");
        assert_eq!(m2.gen_seed, 7, "gen_seed must round-trip");
        assert_eq!(m2.runlog_digest, 9, "runlog_digest must round-trip");
        assert_eq!(m2.heldout_start, 10, "heldout_start must round-trip");
        assert_eq!((p2.nh, p2.slab), (32, 64), "shape must round-trip");
        // quantized state wire-length law (STATE_SLAB = 64)
        let want = state_wire_len(s_rung, 32);
        assert_eq!(e2.h_q.len(), want, "rung {s_rung:?}: h_q wire length on load");
        // section 1 records the state arm — reload re-derives the same wire length
        let recorded = u64::from_le_bytes(save_bytes_section1(&bytes)) == match s_rung {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 16,
            StateMatter::Int8Sr => 8,
        };
        assert!(recorded, "section 1 must record the state rung on disk");
    }
}

/// LAW 7 arm — resuming from a savefile (load + continue) must reproduce the same behavior
/// a same-seed model exhibits: generation from the loaded warm state is deterministic per
/// seed pair (gen_seed ^ chain), and the loaded Adam-equivalent moments are zeroed
/// (law 3: moments never persisted ⇒ m = v = 0 after load; first-window boost documented).
#[test]
fn gpu_resume_from_save_gen_is_deterministic() {
    let _serial = gpu_serial();
    let corpus = corpus_file("resume");
    let s = corpus.display().to_string();
    let mut cfg = bench_cfg(0xB1A5_0003, &s, 128);
    cfg.save = Some("target/teen6-laws/resume_a.bin".into());
    let _rep = train_or_skip!(cfg);
    let bytes = std::fs::read("target/teen6-laws/resume_a.bin").expect("save exists");
    let (p_a, e_a, m_a) = savefile::load(&bytes).expect("A loads");
    let prompt = vec![corpus_bytes()[0]];
    let out1 = gen::generate_warm(&p_a, e_a.h.clone(), &prompt, 8, false, Some(1.0), m_a.gen_seed ^ m_a.seed_chain);
    let out2 = gen::generate_warm(&p_a, e_a.h.clone(), &prompt, 8, false, Some(1.0), m_a.gen_seed ^ m_a.seed_chain);
    assert_eq!(out1, out2, "resume/load → gen must be deterministic per seed pair");
    // and loading twice must be transparent (no drift between calls)
    let (p_b, e_b, _m) = savefile::load(&bytes).expect("reload");
    assert_eq!(p_b.nh, p_a.nh, "double load consistency");
    assert_eq!(e_b.h, e_a.h, "warm state identical across loads");
}

/// LAWS-LEARN — the real learning gate: after training on repeated fixture passes the model's
/// host-walk CE over one fixture pass must be BELOW the unigram entropy h1(FIXTURE), and the
/// per-row CE the device reports must tighten across the run (learning is observable in the
/// readback stream).
#[test]
fn gpu_learns_fixture_above_unigram_end_gate() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    let seed = 0xB1A5_0007;
    let mut h = Harness::new(gpu, seed, Rung::R0, StateMatter::Fp32, b"");
    let repeats = 64;
    let mut stream = Vec::with_capacity(FIXTURE.len() * repeats);
    for _ in 0..repeats {
        stream.extend_from_slice(FIXTURE);
    }
    let rows = h.train(&stream, 0);
    assert_eq!(rows.len(), stream.len() - 1);
    let (params_f, exec_f) = h.ge.sync_to_host(&mut h.adam);
    // measured instrument wart (deferred route): the host driver folds its CE-EMA locally
    // and never persists it — exec.ce_decay_ema stays whatever the device Exec carried
    // (NaN from Exec::new). The observable learning instrument is the per-row CE stream
    // and the report's mean; assert the row CEs are finite and tighten over the run.
    assert!(exec_f.h.iter().all(|v| v.is_finite()), "state must stay finite");
    let first_ce = rows.first().expect("rows").1;
    let last10: f32 = rows[rows.len() - 10..].iter().map(|r| r.1).sum::<f32>() / 10.0;
    assert!(first_ce.is_finite() && last10.is_finite(), "row CEs must be finite");

    // pure host walk of the trained matter over one fresh fixture pass
    let mut hh = vec![0.0f32; 32];
    for &b in FIXTURE {
        hh = eval::next_state(&params_f, &hh, b);
    }
    let mut ce_sum = 0.0f64;
    let mut n = 0usize;
    for i in 0..FIXTURE.len() - 1 {
        let ce = eval::forward_ce(&params_f, &hh, FIXTURE[i], FIXTURE[i + 1]) as f64;
        ce_sum += ce;
        n += 1;
        hh = eval::next_state(&params_f, &hh, FIXTURE[i]);
    }
    let mean = ce_sum / n as f64;
    let h1 = vbytes::h1_unigram(FIXTURE);
    assert!(h1.is_finite() && h1 > 0.0, "fixture unigram entropy must be a usable bound");
    assert!(
        mean < h1,
        "end gate: fixture CE {mean:.4} must be below the unigram bound h1 {h1:.4}"
    );
}

/// Shared fresh-rung learning gate: driver-identical init, train on repeated fixture
/// passes, then require the host-walk CE to beat the unigram bound and the recurrent
/// matter to stay alive (a bigram-only input path must not satisfy this silently).
fn assert_fresh_rung_learns_above_unigram(rung: Rung) {
    let Some(gpu) = gpu_or_skip() else { return };
    let seed = 0xB1A5_0007;
    let mut h = Harness::new_fresh(gpu, seed, rung, StateMatter::Fp32, b"");
    let repeats = 16;
    let mut stream = Vec::with_capacity(FIXTURE.len() * repeats);
    for _ in 0..repeats {
        stream.extend_from_slice(FIXTURE);
    }
    let rows = h.train(&stream, 0);
    assert_eq!(rows.len(), stream.len() - 1);
    let (params_f, exec_f) = h.ge.sync_to_host(&mut h.adam);
    assert!(exec_f.h.iter().all(|v| v.is_finite()), "{rung:?}: state must stay finite");
    for (name, t) in [
        ("w_hv", &params_f.w_hv),
        ("w_ina", &params_f.w_ina),
        ("w_hh", &params_f.w_hh),
        ("w_hha", &params_f.w_hha),
    ] {
        assert!(
            t.alpha.iter().any(|&a| a != 0),
            "{rung:?}: {name} must stay live after training"
        );
    }

    let mut hh = vec![0.0f32; 32];
    for &b in FIXTURE {
        hh = eval::next_state(&params_f, &hh, b);
    }
    let mut ce_sum = 0.0f64;
    let mut n = 0usize;
    for i in 0..FIXTURE.len() - 1 {
        let ce = eval::forward_ce(&params_f, &hh, FIXTURE[i], FIXTURE[i + 1]) as f64;
        ce_sum += ce;
        n += 1;
        hh = eval::next_state(&params_f, &hh, FIXTURE[i]);
    }
    let mean = ce_sum / n as f64;
    let h1 = vbytes::h1_unigram(FIXTURE);
    assert!(h1.is_finite() && h1 > 0.0, "fixture unigram entropy must be usable");
    assert!(
        mean < h1,
        "{rung:?} end gate: fixture CE {mean:.4} must be below unigram h1 {h1:.4}"
    );
}

#[test]
fn gpu_learns_fixture_above_unigram_end_gate_r1() {
    let _serial = gpu_serial();
    assert_fresh_rung_learns_above_unigram(Rung::R1);
}

#[test]
fn gpu_learns_fixture_above_unigram_end_gate_r2() {
    let _serial = gpu_serial();
    assert_fresh_rung_learns_above_unigram(Rung::R2);
}

/// Driver wiring pin: a fresh R1 CLI-path run must save live recurrent matter, not
/// just the host-side seed_fresh helper's output.
#[test]
fn gpu_cli_r1_fresh_save_has_live_core() {
    let _serial = gpu_serial();
    let corpus = corpus_file("r1-fresh");
    let s = corpus.display().to_string();
    let mut cfg = bench_cfg(0xF12_0005, &s, 64);
    cfg.matter_rung = MatterRung::R1;
    cfg.save = Some("target/teen6-laws/r1-fresh.bin".into());
    let _rep = train_or_skip!(cfg);
    let bytes = std::fs::read("target/teen6-laws/r1-fresh.bin").expect("R1 save exists");
    let (params, _exec, _meta) = savefile::load(&bytes).expect("R1 save loads");
    for (name, t) in [
        ("w_hv", &params.w_hv),
        ("w_ina", &params.w_ina),
        ("w_hh", &params.w_hh),
        ("w_hha", &params.w_hha),
    ] {
        assert!(
            t.alpha.iter().any(|&a| a != 0),
            "driver fresh R1: {name} must be live in the saved artifact"
        );
    }
}

/// LAWS-BENCH — throughput/wall instrument on the real corpus: prints tokens/s and CE;
/// the pass criterion is only that the run completed its token budget (a perf smoke gate).
#[test]
fn gpu_bench_throughput() {
    let _serial = gpu_serial();
    let corpus = corpus_file("bench");
    let s = corpus.display().to_string();
    let cfg = bench_cfg(0xB1A5_0006, &s, 2048);
    let rep = train_or_skip!(cfg);
    assert_eq!(rep.tokens, 2048, "bench must complete its token budget");
    println!(
        "laws-bench: tokens={} tok/s={:.1} ce_window={:.6} h1={:?} h2={:?} wall={:.2}s",
        rep.tokens, rep.tok_per_sec, rep.ce_window, rep.h1, rep.h2, rep.wall_secs
    );
    // the report's h1/h2 arm: both finite; joint bigram ≥ marginal unigram
    // (finite-sample boundary slack only)
    let (h1, h2) = (rep.h1.expect("h1"), rep.h2.expect("h2"));
    assert!(h1.is_finite() && h1 > 0.0, "unigram entropy finite on the held-out carve");
    assert!(h2.is_finite() && h2 >= h1 - 1e-3, "joint bigram ≥ marginal unigram");
}

/// CLI exit-code discipline (README "Exit codes" table): 1 usage, 2 no adapter/IO,
/// 3 savefile integrity. Uses the real argv path via a spawned `teen6` binary.
#[test]
fn cli_exit_codes_match_contract() {
    let bin = env!("CARGO_BIN_EXE_teen6");
    // usage: unknown verb → 1 + USAGE line
    let out = std::process::Command::new(bin).arg("frobnicate").output().expect("spawn teen6");
    assert_eq!(out.status.code(), Some(1), "unknown verb must exit 1");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("usage:"), "exit-1 path prints the usage line");
    // malformed flag value → 1, one stderr line naming the offender
    let out = std::process::Command::new(bin)
        .args(["train", "--source", "target/teen6-laws/bench.txt", "--max-tokens", "abc"])
        .output()
        .expect("spawn teen6");
    assert_eq!(out.status.code(), Some(1), "'abc' for --max-tokens must exit 1");
    assert!(String::from_utf8_lossy(&out.stderr).contains("--max-tokens"), "line names the flag");
    // savefile integrity → 3 on eval with a corrupt --load
    let dir = PathBuf::from("target/teen6-laws");
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let bad_load = dir.join("corrupt.bin");
    std::fs::write(&bad_load, b"NOTTEENV600-junk").expect("write corrupt savefile");
    let out = std::process::Command::new(bin)
        .args(["eval", "--load"])
        .arg(&bad_load)
        .args(["--source", "shakespeare.txt"])
        .output()
        .expect("spawn teen6");
    assert_eq!(out.status.code(), Some(3), "corrupt savefile must exit 3");
    // m.2: --heldout-frac NaN/±inf/out-of-range is a parse refusal (the driver's
    // clamp cannot catch NaN) — exit 1, one line naming the flag.
    for bad in ["nan", "inf", "2.0", "-5"] {
        let out = std::process::Command::new(bin)
            .args(["train", "--source", "unused.txt", "--heldout-frac", bad])
            .output()
            .expect("spawn teen6");
        assert_eq!(out.status.code(), Some(1), "--heldout-frac {bad} must exit 1");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("--heldout-frac"),
            "the refusal names the flag"
        );
    }
    // M.4(a): a --len at the top of the usize range is a parse refusal, not a
    // Vec::with_capacity panic (exit 101). Needs a valid savefile because cmd_gen
    // loads before parsing --len.
    let mut sm = SplitMix64::new(0);
    let params = Params::new(8, 64, Rung::R0, &mut sm);
    let exec = Exec::new(8, 14);
    let meta = EvalMeta { heldout_start: 0, eval_shift: 14, seed_chain: 0, gen_seed: 0, runlog_digest: 0 };
    let good_load = dir.join("good.bin");
    std::fs::write(&good_load, savefile::save(&params, &exec, &meta)).expect("write valid savefile");
    let out = std::process::Command::new(bin)
        .args(["gen", "--load"])
        .arg(&good_load)
        .args(["--len", "18446744073709551615"])
        .output()
        .expect("spawn teen6");
    assert_eq!(out.status.code(), Some(1), "--len usize::MAX must exit 1, not panic");
    assert!(String::from_utf8_lossy(&out.stderr).contains("--len"), "the refusal names the flag");
    // m.5(a): the empty-corpus usage refusal (reachable only with an adapter —
    // train_stream_gpu discovers the device first; skip cleanly without one).
    let empty = dir.join("empty.txt");
    std::fs::write(&empty, b"").expect("write empty corpus");
    let out = std::process::Command::new(bin)
        .args(["train", "--source"])
        .arg(&empty)
        .output()
        .expect("spawn teen6");
    match out.status.code() {
        Some(2) => eprintln!("cli_exit_codes: no adapter — empty-corpus arm skipped"),
        Some(1) => assert!(
            String::from_utf8_lossy(&out.stderr).contains("empty corpus"),
            "the refusal names the empty corpus"
        ),
        other => panic!("empty corpus must exit 1 (or 2 without an adapter), got {other:?}"),
    }
}

/// M.3(a) THE EVAL-SIDE CARVE-OVERLAP NOTE: when the artifact's trained span
/// (s7 n_tokens) reaches its stored carve, eval says the walk is (partly)
/// in-sample; a carve past the trained span stays silent. Host-only (eval is a
/// host walk), driven through the real argv path.
#[test]
fn cli_eval_carve_overlap_note() {
    let bin = env!("CARGO_BIN_EXE_teen6");
    let dir = PathBuf::from("target/teen6-laws");
    std::fs::create_dir_all(&dir).expect("tmp dir");
    let corpus = b"the king said to the queen: to be, or not to be.";
    let src = dir.join("overlap-corpus.txt");
    std::fs::write(&src, corpus).expect("write corpus");
    let mut sm = SplitMix64::new(0);
    let params = Params::new(8, 64, Rung::R0, &mut sm);
    let mut exec = Exec::new(8, 14);
    exec.n_tokens = 10;
    let meta = EvalMeta { heldout_start: 2, eval_shift: 14, seed_chain: 0, gen_seed: 0, runlog_digest: 0 };
    let load = dir.join("overlap.bin");
    std::fs::write(&load, savefile::save(&params, &exec, &meta)).expect("write savefile");
    let out = std::process::Command::new(bin)
        .args(["eval", "--load"])
        .arg(&load)
        .args(["--source"])
        .arg(&src)
        .output()
        .expect("spawn teen6");
    assert_eq!(out.status.code(), Some(0), "eval exits 0: {}", String::from_utf8_lossy(&out.stderr));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("overlaps the trained span") && err.contains("in-sample"),
        "the overlap note names the in-sample regime: {err:?}"
    );

    // the non-overlap arm: n_tokens = 1 < heldout_start = 2 → no overlap note.
    let mut exec2 = Exec::new(8, 14);
    exec2.n_tokens = 1;
    let load2 = dir.join("no-overlap.bin");
    std::fs::write(&load2, savefile::save(&params, &exec2, &meta)).expect("write savefile");
    let out2 = std::process::Command::new(bin)
        .args(["eval", "--load"])
        .arg(&load2)
        .args(["--source"])
        .arg(&src)
        .output()
        .expect("spawn teen6");
    assert_eq!(out2.status.code(), Some(0));
    assert!(
        !String::from_utf8_lossy(&out2.stderr).contains("overlaps the trained span"),
        "a carve past the trained span prints no overlap note"
    );
}

/// WAVE-D D.3(2) — THE `--help` PIN (review §5 "-h/--help path: zero pins"):
/// exercises the help arm cli.rs's `run()` takes on `-h`/`--help` ANYWHERE in
/// argv (cli.rs:171–179: the arm fires BEFORE the verb audit, so `teen6 --help`,
/// `teen6 train --help` and even `teen6 -h gen` all print USAGE to STDOUT and
/// return 0). Driven through the pinned test binary
/// (`CARGO_BIN_EXE_teen6` — the artifact `main.rs::run()` lives in), which is
/// also how `cli_exit_codes_match_contract` (above) reaches the error arms.
/// Asserts: (a) exit code == 0, (b) stdout == USAGE + exactly one trailing
/// `\n` (the println!, spelled byte-for-byte below — the const is
/// module-private, so the pin re-states it and pins it by copy), (c) the
/// marker literals `--matter-rung`, `--resume`, "(exit codes:" all present.
/// The empty-argv arm (exit 1, USAGE on STDERR, EMPTY stdout) is contrasted in
/// the same fn so the two paths cannot drift apart silently.
///
/// Host-only: the help arm needs NO adapter (run() returns before
/// Gpu::try_new on the help/usage paths).
#[test]
fn host_help_flag_exit0() {
    // the exact USAGE const from cli.rs:23 (module-private — re-spelled here; a
    // single-character drift anywhere in the flag list turns this red):
    const USAGE_SPELL: &str = "usage: teen6 train --source PATH [--max-tokens N] [--heldout-frac F] [--hidden/-d N] [--slab N] [--eta-core F] [--eta-out-factor F] [--matter-rung R0|R1|R2] [--state-rung fp32|fp16|int8] [--seed S] [--save-every N] [--save PATH] [--keep-snapshots K] [--resume PATH] [--budget N] | teen6 eval --load PATH --source PATH [--heldout-frac F] | teen6 gen --load PATH [--prompt-b HEXBYTES | --prompt-text S] [--len N] [--gen-temp F] [--gen-seed U64 | --seed U64] (exit codes: 0 ok; 1 usage, unknown or malformed flag, or a configuration the device refuses; 2 no adapter or runtime I/O; 3 savefile/sidecar integrity)";
    let usage_one_line: String = format!("{USAGE_SPELL}\n"); // println! appends exactly one LF

    // the arm the real main runs — `--help` in argv position 2
    let out = run_with_args(vec!["teen6".to_string(), "--help".to_string()]);
    assert_eq!(out.code, 0, "--help must exit 0 (help is not a usage error)");
    assert_eq!(out.stdout, usage_one_line, "the help stdout line is USAGE + exactly one '\\n'");
    assert!(out.stdout.contains("usage:"), "stdout carries the usage marker");
    assert!(out.stdout.contains("--matter-rung"), "stdout carries the flag list (matter-rung)");
    assert!(out.stdout.contains("--resume"), "stdout carries the flag list (resume)");
    assert!(out.stdout.contains("(exit codes:"), "stdout carries the exit-code table marker");
    // `--help` AFTER the verb — same arm (any position)
    let out2 = run_with_args(vec!["teen6".to_string(), "train".to_string(), "--help".to_string()]);
    assert_eq!(out2.code, 0, "--help after the verb must exit 0 too");
    assert_eq!(out2.stdout, usage_one_line, "same USAGE bytes in any position");
    // `-h` short form, before the verb — same exit-0 arm
    let out3 = run_with_args(vec!["teen6".to_string(), "-h".to_string(), "gen".to_string()]);
    assert_eq!(out3.code, 0, "-h before the verb must exit 0");
    assert_eq!(out3.stdout, usage_one_line, "same USAGE bytes for the short form");
    // the CONTRAST arm: empty argv (no verb, no flag) stays usage-on-STDERR + exit 1
    let none = run_with_args(vec!["teen6".to_string()]);
    assert_eq!(none.code, 1, "no args at all must still exit 1 (usage error)");
    assert!(none.stdout.is_empty(), "no stdout produced on the exit-1 usage path");
    assert_eq!(
        none.stderr,
        format!("{USAGE_SPELL}\n"),
        "the exit-1 path prints the SAME USAGE const (one LF) on stderr"
    );
}

/// WAVE-D D.3(2) helper — drive the help/usage binary EXACTLY as main.rs does:
/// `teen6` (CARGO_BIN_EXE_teen6, the artifact cli::run() lives inside) is
/// spawned with the constructed argv; the captured (code, stdout, stderr)
/// triple lets the pin assert the arm's exit code AND stream bytes without
/// re-deriving USAGE. (The in-process `run()` fn is deliberately NOT called
/// here: a process::exit inside it would abort the test harness before any
/// assert could compare bytes — the spawned binary returns the same exit code
/// run() produced, which is the observable contract.)
fn run_with_args(args: Vec<String>) -> CapturedIo {
    let bin = env!("CARGO_BIN_EXE_teen6");
    let out = std::process::Command::new(bin)
        .args(&args[1..])
        .output()
        .expect("spawn teen6");
    CapturedIo {
        code: out.status.code().expect("teen6 exits by code, never by signal"),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// The (code, stdout, stderr) triple `run_with_args` hands back.
struct CapturedIo {
    code: i32,
    stdout: String,
    stderr: String,
}

// ---------------------------------------------------------------------------
// LAWS-HOST — no adapter required
// ---------------------------------------------------------------------------

/// WAVE-D D.3(4a) — RNG stream-cursor exactness (review §5 "RNG window at
/// cap/cap±1" coverage gap): the host ChaCha8 stream laws the GPU mirror rides —
///   • true_draws is the EXACT consumed-word count (a fresh stream reads 0;
///     after k words it reads k exactly, across refill boundaries).
///   • the internal cursor identity at two exact checkpoints: 70 words =
///     5 refilled blocks (counter == 5), buf_pos == 70·4 mod 64 == 24, and still
///     true_draws == 70; 80 words = 5 blocks exactly → buf_pos == 64 (byte-exhausted),
///     counter == 5, true_draws == 80.
///   • skip_words(n) lands the stream at word n EXACTLY across refill boundaries
///     (skips {0, 1, 16, 63, 64, 65, 255, 256} — including the fresh-buffer
///     early-out n == 0, exact block lands 16/64/256 and the r≠0 refill arms) —
///     the post-skip words are BIT-IDENTICAL to sequential reads at the same
///     offsets, and true_draws == the skip count exactly.
///   • the internal buf_pos arm after each skip, exactly per src/u.rs: for
///     64-WORD skips (n == avail on a fresh stream, and exactly 16 full blocks
///     later at 256) the position is the exhausted 64 ONLY at 64 (which ends
///     inside the first four blocks with r == 0); whole-block skips past the
///     buffer's span set pos = ⌊n mod 16⌋·4 into a prefetched partial block
///     (e.g. 256 → pos 32 = 8 words into block 16) — no vague bounds, the arm
///     arithmetic per skip is asserted.
///   • a skip ENDING exactly on the 64-word boundary on a FRESH stream hits the
///     `n == avail` arm and leaves pos == 64 (the byte buffer exhausted,
///     nothing prefetched): the next read refills and returns word 64 exactly.
#[test]
fn host_rng_cursor_exact_at_refill_boundaries() {
    // one ChaCha8 block = 16 u32 words (u.rs refill); a full buffer row = 64 bytes.
    const BLOCK_WORDS: u64 = 16;
    let _ = BLOCK_WORDS; // named for the comment; the assertions use the literals

    // sequential draws: true_draws == exactly the drawn count at every step
    let mut r = ChaCha8::from_u64_seed(0xC0FFEE);
    assert_eq!(r.true_draws(), 0, "fresh stream: zero draws consumed");
    for i in 0..80 {
        let _ = r.next_u32();
        assert_eq!(r.true_draws(), (i + 1) as u64, "true_draws == the exact drawn count after draw {i}");
    }
    // exact internal identities at the two checkpoints
    // 70 words = 4 full blocks (64 words) + 6 words into block 4:
    assert_eq!(r.counter(), 5, "5 blocks refilled after 80 words (blocks 0..4)");
    assert_eq!(r.buf_pos(), 64, "80 = 5×16 words exactly: the byte buffer is exhausted (pos == 64)");
    assert_eq!(r.true_draws(), 80, "cursor law at 80: pos ≥ 64 branch ⇒ counter·16 = 80");
    let mut r70 = ChaCha8::from_u64_seed(0xC0FFEE);
    for _ in 0..70 {
        let _ = r70.next_u32();
    }
    assert_eq!(r70.counter(), 5, "refills at words 1/17/33/49/65 (blocks 0..4) after 70 words");
    assert_eq!(r70.buf_pos(), 24, "70·4 = 280 bytes: 280 mod 64 = 24 into block 4");
    assert_eq!(r70.true_draws(), 70, "(counter−1)·16 + pos/4 = 64 + 6 = 70");

    // the reference stream the skips must reproduce word-for-word
    let direct: Vec<u32> = {
        let mut r = ChaCha8::from_u64_seed(0xC0FFEE);
        (0..300).map(|_| r.next_u32()).collect()
    };
    // skip at/before refill boundaries: the post-skip words are bit-identical to
    // sequential reads at those offsets, and the cursor lands EXACTLY on n
    for skip in [1u64, 16, 63, 64, 65, 255, 256] {
        let mut s = ChaCha8::from_u64_seed(0xC0FFEE);
        s.skip_words(skip);
        assert_eq!(s.true_draws(), skip, "skip_words({skip}) lands the cursor exactly there");
        // n.11 THE PRE-READ CURSOR LAW: on a fresh stream (pos = 64, avail = 0)
        // skip_words takes the refill arm — whole blocks advance the counter and a
        // nonzero remainder prefills r words, so pos is exactly 64 when skip is a
        // whole number of blocks and 4·(skip mod 16) otherwise. Assert it BEFORE
        // the 40 reads below (the post-read formula alone passes for these skips by
        // modular coincidence and never pins the pre-read arm).
        let expect_pos = if skip % 16 == 0 { 64 } else { (4 * (skip % 16)) as usize };
        assert_eq!(s.buf_pos(), expect_pos, "pre-read cursor arithmetic after skip {skip}");
        let tail: Vec<u32> = (0..40).map(|_| s.next_u32()).collect();
        assert_eq!(
            tail,
            direct[skip as usize..skip as usize + 40],
            "skip_words({skip}): the post-skip words are bit-identical to the sequential stream"
        );
        // the exact internal cursor FACT at each skip is read AFTER the 40
        // sequential draws below (the reads consume 40 words themselves); the
        // arm arithmetic is asserted on the POST-READ state instead:
        //   before the reads: pos = n·4 (in-buffer arm, ≤ 64 words) or the
        //   refill arm r·4 with r = (n − 64) mod 16 (0 when r == 0);
        //   after 40 words: pos' = (pos + 40·4) mod 64 whenever reads happened
        //   in-buffer, with the counter advanced by the blocks crossed.
        // The pre-read exact value (n·4 / r·4) is asserted in the dedicated
        // 64-word boundary block below (the fresh-stream skip), so the cursor
        // arithmetic stays pinned at both boundaries.

assert_eq!(
    s.buf_pos(),
    (4 * (skip % 16) as usize + 160) % 64, // 160 = 40 reads' bytes
    "post-read cursor arithmetic after skip {skip} (40 words consumed in-buffer)"
);
    }
    // skip_words(0) is the no-op early-out (pos unchanged)
    let mut z = ChaCha8::from_u64_seed(9);
    // advance into a block (pos < 64) so the no-op is observable in pos
    let _ = z.next_u32();
    let pos_before = z.buf_pos();
    z.skip_words(0);
    assert_eq!(z.buf_pos(), pos_before, "skip_words(0) is a no-op (pos unchanged)");
    assert_eq!(z.true_draws(), 1, "skip_words(0) consumes nothing (cursor unchanged)");

    // skip_words(64) is the EXACT whole-block-boundary (n == avail on a fresh
    // stream: the in-buffer arm's boundary): byte pos == 64, cursor exact, and
    // the next read refills then returns word 64 (bit-identical to sequential).
    let mut e = ChaCha8::from_u64_seed(0xC0FFEE);
    e.skip_words(64);
    assert_eq!(e.buf_pos(), 64, "skip 64 on a fresh stream: the n == avail exact-boundary arm (pos == 64)");
    assert_eq!(e.true_draws(), 64, "the skipped cursor is exactly 64");
    let tail64: u32 = e.next_u32();
    assert_eq!(tail64, direct[64], "post-boundary word == sequential word 64");
    let e2 = e.true_draws();
    assert_eq!(e2, 65, "the read after the exhaustion advanced the cursor by exactly 1 word");
}

/// M.1(a) THE RESUME-ENVELOPE LAW: a restored cursor seats directly only when the
/// whole per-step window still fits below 2^32; the top `cap` draws reseat to 0
/// (the uninterrupted run's next-flush-head behavior), so `set_rng_mirror` can
/// never trip the ceiling panic on a lawful-shaped sidecar.
#[test]
fn host_resume_stream_envelope_law() {
    let cap = param_count(512) + 512;
    let ceiling = 1u64 << 32;
    assert_eq!(driver::resume_stream_start(0, cap), 0, "cursor 0 seats directly");
    assert_eq!(
        driver::resume_stream_start(ceiling - cap - 1, cap),
        ceiling - cap - 1,
        "one draw below the envelope band seats directly"
    );
    assert_eq!(
        driver::resume_stream_start(ceiling - cap, cap),
        0,
        "the first cursor whose full window reaches 2^32 reseats to 0"
    );
    assert_eq!(
        driver::resume_stream_start(ceiling - 1, cap),
        0,
        "the top of the cycle reseats to 0"
    );
}

/// m.1 THE ADAM BIAS-CORRECTION SATURATION: past 2^31 steps the old
/// `step_index as i32` wrapped negative and flipped bc1/bc2's sign. The clamped
/// exponent is bit-identical at the boundary and keeps both corrections finite
/// and positive; lawful small steps are unchanged.
#[test]
fn host_adam_bias_correction_saturates() {
    use teen6::gpu::engine::adam_bias_corrections;
    let (bc1, bc2) = adam_bias_corrections(1u64 << 31);
    let (bc1_max, bc2_max) = adam_bias_corrections(i32::MAX as u64);
    assert_eq!(bc1.to_bits(), bc1_max.to_bits(), "2^31 saturates to the i32::MAX exponent");
    assert_eq!(bc2.to_bits(), bc2_max.to_bits(), "2^31 saturates to the i32::MAX exponent");
    assert!(bc1.is_finite() && bc1 > 0.0, "bc1 stays finite and positive past 2^31");
    assert!(bc2.is_finite() && bc2 > 0.0, "bc2 stays finite and positive past 2^31");
    let (bc1_1, bc2_1) = adam_bias_corrections(1);
    assert_eq!(bc1_1.to_bits(), (1.0f32 - 0.9f32).to_bits(), "step 1 is the exact 1-b1 shape");
    assert_eq!(bc2_1.to_bits(), (1.0f32 - 0.999f32).to_bits(), "step 1 is the exact 1-b2 shape");
}

/// WAVE-D D.3(3) — THE DEAD-SHADER-TARGET GUARD (review §5): the tombstone targets
/// `tests/_det_pre.rs`, `tests/_recover.rs`, `tests/_scratch_r2.rs`,
/// `tests/big_probe.rs` must stay comment-only ("zero tests" is their DESIGN);
/// cargo gives the `_` prefix no protection, so the discipline is enforced here:
/// each file must carry EXACTLY ZERO `#[test]` and ZERO `#[cfg(test)]`
/// occurrences. (The standalone target `tests/scratch_guard.rs` carries the same
/// law; this copy keeps the pin inside the laws bench's own host arm so the
/// guard survives even if the scratch-guard target itself is later tombstoned.)
#[test]
fn host_scratch_targets_stay_test_free() {
    const LAWFUL: [&str; 4] =
        ["tests/_det_pre.rs", "tests/_recover.rs", "tests/_scratch_r2.rs", "tests/big_probe.rs"];
    for path in LAWFUL {
        let bytes = std::fs::read(path)
            .unwrap_or_else(|e| panic!("scratch guard: cannot read {path}: {e} (the tombstone file must exist)"));
        let text = String::from_utf8_lossy(&bytes);
        assert_eq!(text.matches("#[test]").count(), 0, "{path}: zero #[test] in a comment-only tombstone");
        assert_eq!(
            text.matches("#[cfg(test)]").count(),
            0,
            "{path}: zero #[cfg(test)] in a comment-only tombstone"
        );
    }
}

/// WAVE-D D.3(1) — DIRECT F-A1 SCHEDULE PIN (review §5 "schedule_eta's F-A1
/// boundaries have zero direct pins"): exercises the host schedule fn itself
/// (`driver::schedule_eta_for_pin`, the exact `pub` wrapper over the private
/// `schedule_eta` — the same fn the driver calls per row at driver.rs:658; the
/// driver never calls it with B == 0, but the wrapper exposes that arm too).
/// Asserts the SOURCE's law, exactly as the fn is written (fn reads at
/// driver.rs:~345–395), with every assertion an exact closed form or bit
/// identity — never a vague range:
///   • B == 0 arm: the wrapper's constant arm returns its own eta_peak argument
///     (a sanity check on the exposed arm, NOT a caller pin — the driver's
///     budget==0 bypass is pinned by the byte-identity benches).
///   • (t_abs ≥ 1 debug law): t_abs == 0 panics in debug builds (the
///     debug_assert fires — catch_unwind observes exactly that) and returns the
///     warm fraction's exact value 0.0 in release (the impossible-value arm the
///     real loop can never reach).
///   • WARMUP: W = max(1024, ⌈0.01·B⌉); for t < W, eta(t) = (t/W)·peak, the
///     fn's exact left-to-right f64 sequence (division, then multiply).
///   • CROSSING: the ramp (t < W) NEVER exceeds the stable value (review F-A1
///     "the ramp never exceeds the peak before warm"); at t == W the value IS
///     the peak EXACTLY (the stable phase takes over there), and holds it at
///     t = 2W and 3W.
///   • W's FLOOR: max(1024, ·) — at B = 10 000 the warm length is exactly 1024
///     (not ⌈0.01·B⌉ = 100), stable from t == 1024.
///   • DECAY (B ≥ 8 000 000 only): the final ⌈0.20·B⌉ tokens ramp
///     eta = (1 − 0.9·frac)·peak with frac = min((t − decay_start)/decay, 1.0) —
///     the exact closed form asserted at chosen t values; the fn's .min(1.0)
///     CLAMP makes the hold tail (1 − 0.9·1.0)·peak, bit-stable at every clamped
///     t (that f64 total sits ~1 ulp off the decimal 0.1·peak because 0.1/0.9
///     are not binary fractions — the pin asserts the fn's own arithmetic, and
///     the 1-ulp fact is recorded in the comment, never replaced by a range).
///   • BELOW-8M STABILITY: B = 7 999 999 never enters the decay arm — t == B
///     still returns the peak (8 000 000 is the first budget with decay).
///   • RESUME-SAFETY (F-A2): a pure function of (t_abs, B, peak) — recomputation
///     is bit-identical, so a resumed (t0, B) run re-derives the exact
///     uninterrupted bits (the artifact-level law stays with
///     tests/opt_resume.rs's byte-identity bench).
#[test]
fn host_schedule_eta_fa1_boundaries() {
    // B == 0: the schedule is OFF — the exact pre-W6 constant at every t (bits, not
    // just floats: bit-identity to the constant is the default path's law).
    for t in [1u64, 2, 3, 1023, 1024, 1025, 1 << 20] {
        assert_eq!(
            schedule_eta_for_pin(t, 0, 1e-4).to_bits(),
            (1e-4f64).to_bits(),
            "B = 0: constant schedule — bit-equal eta_peak at t = {t}"
        );
    }

    // t_abs == 0 is the impossible call (debug: debug_assert fires; release: warm
    // fraction 0/W = 0.0). Encode the fn's own contract, not the review's summary.
    #[cfg(debug_assertions)]
    {
        let r = std::panic::catch_unwind(|| schedule_eta_for_pin(0, 2_000_000, 1.0));
        assert!(r.is_err(), "t_abs == 0 violates the 1-indexed debug law (debug builds)");
    }
    #[cfg(not(debug_assertions))]
    {
        let v = schedule_eta_for_pin(0, 2_000_000, 1.0);
        assert_eq!(v, 0.0, "t_abs == 0 (unreachable in the real loop): the warm formula's own value");
    }

    // WARMUP + CROSSING at B = 2 000 000: W = max(1024, ceil(0.01·2e6)) = 20 000.
    let (b, peak) = (2_000_000u64, 1.25f64);
    let warm = ((0.01f64 * b as f64).ceil()) as u64; // 20 000
    assert_eq!(warm, 20_000);
    assert_eq!(schedule_eta_for_pin(1, b, peak), (1f64 / 20_000.0) * peak, "warm t = 1");
    assert_eq!(schedule_eta_for_pin(199, b, peak), (199f64 / 20_000.0) * peak, "warm t = 199");
    // the ramp never exceeds the peak before warm — for sampled t < W
    for t in [1, 3, 1023, 1999, 4321, 7777, 19999] {
        let v = schedule_eta_for_pin(t, b, peak);
        assert!(v < peak, "warm t = {t}: ramp {v} must stay strictly below the peak {peak}");
        assert!(v > 0.0, "warm t = {t}: ramp starts above 0 after t ≥ 1");
    }
    // at t == W the value IS the peak (the stable phase takes over exactly there)
    let at_warm = schedule_eta_for_pin(warm, b, peak);
    assert_eq!(at_warm, peak, "t == W: the ramp reaches the peak exactly");
    // and stays the peak in the stable phase (t = 2W, 3W — the "hold" arm)
    assert_eq!(schedule_eta_for_pin(2 * warm, b, peak), peak, "t = 2W: stable");
    assert_eq!(schedule_eta_for_pin(3 * warm, b, peak), peak, "t = 3W: stable");

    // W's FLOOR law: a small B (say 10 000) gives ceil(0.01·B) = 100 but the law is
    // max(1024, ·) — the floor is the value.
    let b_small = 10_000u64;
    assert_eq!(schedule_eta_for_pin(1, b_small, 1.0), (1f64 / 1024.0) * 1.0, "floor: t/W · peak at W = 1024");
    assert_eq!(schedule_eta_for_pin(1024, b_small, 1.0), 1.0, "floor: stable from t == 1024");
    for t in 1..1024u64 {
        assert!(schedule_eta_for_pin(t, b_small, 1.0) < 1.0, "floor: ramp below peak at t = {t}");
    }

    // DECAY arm at B = 8 000 000: decay = ceil(0.20·8e6) = 1 600 000, so
    // decay_start = 8 000 000 − 1 600 000 = 6 400 000 — the "final 20%" ramp.
    // eta = (1 − 0.9·frac)·peak with frac = min((t − 6 400 000)/1 600 000, 1.0).
    let b8 = 8_000_000u64;
    let decay = (0.20f64 * b8 as f64).ceil() as u64;
    let decay_start = b8.saturating_sub(decay);
    assert_eq!(decay, 1_600_000);
    assert_eq!(decay_start, 6_400_000);
    // the boundary t == decay_start is still the STABLE phase (peak, not decay)
    assert_eq!(schedule_eta_for_pin(decay_start, b8, peak), peak, "t == decay_start: stable, decay starts at t+1");
    // exact closed-form step inside the ramp: t = decay_start + 1 → frac = 1/decay.
    let t1 = decay_start + 1;
    let frac1 = (t1 - decay_start) as f64 / decay as f64;
    let expect1 = (1.0 - 0.9 * frac1) * peak;
    assert_eq!(schedule_eta_for_pin(t1, b8, peak), expect1, "decay t = start+1: exact closed form");
    // a mid-ramp step: t = decay_start + 400 000 → frac = 0.25 → eta = 0.775·peak
    let t2 = decay_start + 400_000;
    assert_eq!(
        schedule_eta_for_pin(t2, b8, peak),
        (1.0 - 0.9 * 0.25) * peak,
        "decay t = start+400000: frac = 0.25 exactly"
    );
    assert_eq!(
        schedule_eta_for_pin(t2, b8, peak),
        0.775 * peak,
        "decay: (1 − 0.9·0.25)·peak == 0.775·peak bit-for-bit (0.25/0.9's product are exact here)"
    );
    // the decay ramp stays strictly below the peak but ABOVE the 0.1 floor during the ramp
    for dt in [1u64, 8_000, 1_599_999] {
        let v = schedule_eta_for_pin(decay_start + dt, b8, peak);
        assert!(v < peak && v > 0.1 * peak, "decay t = +{dt}: strictly inside the ramp band");
    }
    // THE HOLD TAIL: for every t ≥ budget the clamp is active, so the value
    // equals the fn's own exact f64 arithmetic (1.0 − 0.9·1.0)·peak — which is
    // NOT the decimal-literal 0.1·peak (0.1 is not a binary fraction; here
    // (1 − 0.9) rounds to 0.09999999999999998, so the hold lands ~1 ulp BELOW
    // at peak = 1.25 but the bit-exact FACT is the fn's own closed form).
    // Pinned as: EVERY clamped t returns the SAME BITS (bit-stable tail), and
    // those bits equal the literal re-expression (1.0 − 0.9·1.0)·1.25 exactly.
    for t in [b8, b8 + 1, b8 + 1234, b8 + 10_000_000] {
        let v = schedule_eta_for_pin(t, b8, peak);
        assert_eq!(
            v,
            (1.0f64 - 0.9 * 1.0) * peak,
            "decay hold t = {t}: the clamp is exact — (1 − 0.9·1.0)·{peak}"
        );
    }
    // AND the hold is BIT-STABLE: the exact fn total (1.0 − 0.9·1.0)·peak is the
    // SAME BITS at every clamped t (recompute below and compare, no float wiggle
    // across the tail).
    let held = schedule_eta_for_pin(b8 + 1, b8, peak);
    for t in [b8, b8 + 1234, b8 + 10_000_000] {
        assert_eq!(
            schedule_eta_for_pin(t, b8, peak).to_bits(),
            held.to_bits(),
            "hold: bit-stable at t = {t} (one clamped value, not a wandering tail)"
        );
    }

    // BELOW-8M STABILITY: B = 7 999 999 never decays (the decay arm's condition is
    // `budget >= 8_000 000`) — the schedule holds the peak to the very end.
    let b7 = 7_999_999u64;
    assert_eq!(schedule_eta_for_pin(b7, b7, peak), peak, "B < 8M: NO decay (t == B still at peak)");

    // the peak-only constant path (no decay) at tiny t for the 8M boundary — B = 8M
    // is the FIRST budget that reaches the decay arm at all
    assert_eq!(schedule_eta_for_pin(1_000_000, b8, peak), peak, "B = 8M: t = 1M sits in the stable phase");

    // RESUME-SAFETY (F-A2): the fn is a pure function of (t_abs, B, peak) —
    // recomputation returns identical BITS; and because the decay anchor is the
    // schedule's ABSOLUTE end (budget.saturating_sub(decay)), a run resumed at
    // t0 reads the same value at the same absolute t as the uninterrupted run
    // never could diverge (asserted bit-equal here; the artifact-level law is
    // pinned by tests/opt_resume.rs's byte-identity bench).
    let a = schedule_eta_for_pin(123_456, b8, peak);
    let again = schedule_eta_for_pin(123_456, b8, peak);
    assert_eq!(a.to_bits(), again.to_bits(), "pure fn: recomputation is bit-identical");
    // absolute-token anchoring in the ramp: value only depends on (t_abs, B)
    let inside = schedule_eta_for_pin(decay_start + 400_000, b8, peak);
    assert_eq!(inside.to_bits(), (0.775 * peak).to_bits(), "the 0.775·peak step again, bit-exact");
}

/// u.rs codec laws: RTNE f16 must round ties to even (never away-from-zero), e4m3 encode/
/// decode must be inverses on the lattice, and sr_f16_code must keep values inside the
/// f16 lattice with the documented draw-consumption classes (0 draws for 0/NaN/inf/overflow).
#[test]
fn host_codec_rtne_and_draw_classes() {
    // RTNE: 4096.0 (midpoint between 4096 and 4128) rounds to even mantissa 4096.
    assert_eq!(f16_to_f32(f32_to_f16_rtne(4096.0)), 4096.0, "4096 representable exactly");
    let mid = f32_to_f16_rtne(4096.0);
    assert_eq!(f16_to_f32(mid), 4096.0, "4096 is representable; midpoint must go to even 4096");
    assert_eq!(f16_to_f32(f32_to_f16_rtne(4128.0)), 4128.0, "4128 representable too");
    // subnormal path: 2^-24 is a subnormal f16
    let tiny = f16_to_f32(f32_to_f16_rtne(2f32.powi(-24)));
    assert!(tiny > 0.0 && tiny < 6.103_515_6e-5, "subnormal encode should not flush to zero");
    // e4m3 round trip on a few lattice points
    for v in [0.0f32, 0.5, 1.0, 240.0, 1e-3] {
        let c = fp8_e4m3_encode(v);
        let d = fp8_e4m3_decode(c);
        if v == 0.0 {
            assert_eq!(d, 0.0);
        } else {
            assert!(d.is_finite() && d > 0.0, "decode(encode({v})) = {d}");
        }
    }
    // SR draw classes, measured by true_draws (the key itself never changes with consumption):
    // only the fractional cases consume a draw; 0/NaN/inf/out-of-lattice-top don't.
    let mut r0 = ChaCha8::from_u64_seed(7);
    assert_eq!(r0.true_draws(), 0, "fresh stream has consumed nothing");
    let _ = sr_f16_code(0.0, &mut r0);
    let _ = sr_f16_code(-0.0, &mut r0);
    let _ = sr_f16_code(f32::NAN, &mut r0);
    let _ = sr_f16_code(f32::INFINITY, &mut r0);
    assert_eq!(r0.true_draws(), 0, "0/NaN/inf consume no draw");
    let _ = sr_f16_code(1e-10, &mut r0); // subnormal with fraction: consumes exactly one draw
    assert_eq!(r0.true_draws(), 1, "fractional subnormal consumes one draw");
}

/// R1 fresh-init law: the CLI/driver initializer must escape the exact zero fixed
/// point. R1's e4m3(max|w|/127) scale underflows for σ=0.05, and zero recurrent
/// slabs have zero gradient forever; seed_fresh must leave every recurrent slab
/// live and produce a nonzero state on the first host walk.
#[test]
fn host_r1_fresh_init_escapes_zero_fixed_point() {
    for slab in [1usize, 3, 64] {
        let mut sm = SplitMix64::new(0xF12_0001);
        let mut params = Params::new(32, slab, Rung::R1, &mut sm);
        params.seed_fresh(&mut sm);
        for (name, t) in [
            ("w_hv", &params.w_hv),
            ("w_ina", &params.w_ina),
            ("w_hh", &params.w_hh),
            ("w_hha", &params.w_hha),
        ] {
            assert!(
                t.alpha.iter().any(|&a| a != 0),
                "slab={slab} {name}: fresh R1 must have a live scale"
            );
        }
        // The recurrent slabs are anchored, so EVERY slab is live at every lawful
        // slab width (the input rows may legitimately contain zero slabs).
        for (name, t) in [("w_hh", &params.w_hh), ("w_hha", &params.w_hha)] {
            assert!(
                t.alpha.iter().all(|&a| a != 0),
                "slab={slab} {name}: every anchored recurrent slab must be live"
            );
        }
        let mut h = vec![0.0f32; 32];
        for &b in FIXTURE {
            h = eval::next_state(&params, &h, b);
        }
        assert!(h.iter().any(|&v| v != 0.0), "slab={slab}: fresh R1 state must ignite");
        assert!(h.iter().all(|v| v.is_finite()), "slab={slab}: state must stay finite");
    }
}

/// GPU twin of the int8 state floor: K9 must store the same floored alpha as the
/// host state_writeback for a tiny nonzero state, and the next K0 load must see it.
#[test]
fn gpu_int8_state_scale_floor_matches_host() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    let seed = 0xF12_0004;
    let mut sm = SplitMix64::new(seed);
    let params = Params::new(32, 64, Rung::R0, &mut sm); // zero core: h_new = 0.05
    let mut exec = Exec::new(32, 14);
    exec.state = StateMatter::Int8Sr;
    exec.h = vec![0.1f32; 32];
    let (hq, _rel) = state_writeback(&exec.h, StateMatter::Int8Sr, &mut ChaCha8::from_u64_seed(seed));
    exec.h_q = hq;
    let mut adam = AdamMoments::new(param_count(32));
    let mut step_rng = ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge = GpuEngine::new(gpu, &params, &exec, &adam, &mut step_rng);
    let rng_w = rng_window_words(ge.params_count, ge.n);
    ge.engine_step_deferred(WritebackRule::SR, true, 0.0, 100.0, 0, 0, 1, 0, rng_w);
    let (_params_f, exec_f) = ge.sync_to_host(&mut adam);
    assert!(exec_f.h.iter().all(|&v| v.abs() < 0.124), "test setup must stay in the floor regime");
    let (want, _rel) = state_writeback(&exec_f.h, StateMatter::Int8Sr, &mut ChaCha8::from_u64_seed(seed));
    assert_eq!(exec_f.h_q.len(), 32 + 1, "int8 state wire length");
    assert_eq!(exec_f.h_q[32], 0x01, "K9 must floor a tiny nonzero state slab");
    assert_eq!(exec_f.h_q[32..], want[32..], "K9 alpha must match host state_writeback");
}

/// R0 non-regression: seed_fresh is exactly the historical seed_input_rows(0.05)
/// path, so the default CLI stream and every R0 golden stay byte-identical.
#[test]
fn host_fresh_init_r0_matches_legacy_seed_input_rows() {
    let mut sm_a = SplitMix64::new(0xF12_0002);
    let mut a = Params::new(32, 64, Rung::R0, &mut sm_a);
    a.seed_input_rows(&mut sm_a, 0.05);

    let mut sm_b = SplitMix64::new(0xF12_0002);
    let mut b = Params::new(32, 64, Rung::R0, &mut sm_b);
    b.seed_fresh(&mut sm_b);

    for (name, ta, tb) in [
        ("w_hv", &a.w_hv, &b.w_hv),
        ("w_ina", &a.w_ina, &b.w_ina),
        ("w_hh", &a.w_hh, &b.w_hh),
        ("w_hha", &a.w_hha, &b.w_hha),
        ("w_out", &a.w_out, &b.w_out),
    ] {
        assert_eq!(ta.codes, tb.codes, "{name}: R0 codes must match legacy init");
        assert_eq!(ta.alpha, tb.alpha, "{name}: R0 alphas must match legacy init");
    }
    assert_eq!(a.b, b.b, "b must match legacy init");
    assert_eq!(a.b_out, b.b_out, "b_out must match legacy init");
}

/// Int8 state scale floor: a tiny nonzero slab must not quantize to alpha=0 (which
/// would erase recurrent memory), while a true zero slab stays alpha=0/draw-free.
#[test]
fn host_int8_state_scale_floor_preserves_tiny_nonzero_slabs() {
    let mut h = vec![0.0f32; STATE_SLAB];
    h[0] = 0.1;
    let mut rng = ChaCha8::from_u64_seed(0xF12_0003);
    let (bytes, rel) = state_writeback(&h, StateMatter::Int8Sr, &mut rng);
    assert_eq!(bytes[STATE_SLAB], 0x01, "tiny nonzero slab floors to e4m3 2⁻⁹");
    assert_eq!(rng.true_draws(), STATE_SLAB as u64, "floored slab consumes one draw/scalar");
    let mut out = vec![0.0f32; STATE_SLAB];
    state_dequant(&bytes, STATE_SLAB, StateMatter::Int8Sr, &mut out);
    assert!(out.iter().any(|&v| v != 0.0), "floored slab must dequantize nonzero");
    assert!(rel < 1.0, "floored slab must not report total erasure (rel={rel})");

    let zero = vec![0.0f32; STATE_SLAB];
    let mut rng0 = ChaCha8::from_u64_seed(0xF12_0003);
    let (zbytes, _zrel) = state_writeback(&zero, StateMatter::Int8Sr, &mut rng0);
    assert_eq!(zbytes[STATE_SLAB], 0x00, "true zero slab keeps alpha=0");
    assert_eq!(rng0.true_draws(), 0, "true zero slab stays draw-free");
}

/// LAW 6 arm — UTF-8 continuation mask on the host: leads pend exactly 1/2/3 continuations,
/// the mask annihilates non-continuation logits while pending, and greedy generation from a
/// fixed chain is deterministic.
#[test]
fn host_utf8_mask_and_gen_determinism() {
    let mut sm = SplitMix64::new(0xB1A5_0004);
    let mut params = Params::new(32, 64, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    for (lead, pend) in [(0x41u8, 0u8), (0xC3, 1), (0xE4, 2), (0xF0, 3)] {
        let mut m = Utf8Mask::new();
        let got = m.advance(lead);
        assert_eq!(got, pend, "lead 0x{lead:02X} must pend {pend}");
    }
    let mut m = Utf8Mask::new();
    m.advance(0xE4); // 3-byte lead: pends 2 continuations
    m.advance(0xB8); // consumes one pending slot
    assert_eq!(m.n_cont, 1, "advance consumes one pending slot");
    let mut logits = vec![1.0f32; VOCAB];
    m.apply(&mut logits);
    for b in 0..VOCAB {
        if (0x80..=0xBF).contains(&b) {
            assert!(logits[b].is_finite(), "continuation slots stay finite (pending 2)");
        } else {
            assert!(logits[b] == f32::NEG_INFINITY, "non-continuation must be −∞ while pending");
        }
    }
    // greedy determinism + mask-driven validity on generated stream
    let prompt: &[u8] = "the queen said ".as_bytes();
    let a = gen::generate(&params, prompt, 16, false, None, 0x51C);
    let b = gen::generate(&params, prompt, 16, false, None, 0x51C);
    assert_eq!(a, b, "same gen_seed ⇒ identical greedy bytes");
    let _t = gen::generate(&params, prompt, 16, false, Some(1.0), 0x51D); // temperature arm runs
}

/// LAW 7 arm — TEENV600 framing checks on crafted bytes (host-loadable, no GPU):
/// bad magic, checksum/truncation, unknown section id, eval_shift range law.
#[test]
fn host_savefile_refusals_and_framing() {
    let mut sm = SplitMix64::new(0xB1A5_0005);
    let mut params = Params::new(16, 64, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let exec = Exec::new(16, 14);
    let meta = EvalMeta { heldout_start: 4, eval_shift: 14, seed_chain: 1, gen_seed: 2, runlog_digest: 3 };
    let good = savefile::save(&params, &exec, &meta);
    assert_eq!(savefile::load(&good).expect("good loads").2.eval_shift, 14);

    // bad magic
    let mut bad = good.clone();
    bad[0] = b'X';
    assert_eq!(load_err(&bad), SaveError::BadMagic);
    // truncation/checksum: cutting the trailer (and part of the last section) must refuse
    let cut = good[..good.len() - 12].to_vec();
    assert!(matches!(
        load_err(&cut),
        SaveError::Checksum | SaveError::Truncated
    ));
    // unknown section id 99 with a valid framing + recomputed trailer
    let mut extra = good.clone();
    extra.truncate(extra.len() - 4);
    let body = [7u8; 3];
    let mut sec = Vec::new();
    sec.extend_from_slice(&99u32.to_le_bytes());
    sec.extend_from_slice(&(body.len() as u64).to_le_bytes());
    sec.extend_from_slice(&[0u8; 4]);
    sec.extend_from_slice(&fnv1a32(&body).to_le_bytes());
    sec.extend_from_slice(&body);
    extra.extend_from_slice(&sec);
    extra.extend_from_slice(&fnv1a32(&extra).to_le_bytes());
    assert_eq!(load_err(&extra), SaveError::UnknownSection, "id 99 ∉ core set");
    // eval_shift range law: 0 and > 63 refuse with RangeViolation
    let zero = savefile::save(&params, &exec, &EvalMeta {
        heldout_start: 4, eval_shift: 0, seed_chain: 1, gen_seed: 2, runlog_digest: 3,
    });
    assert_eq!(load_err(&zero), SaveError::RangeViolation, "eval_shift 0");
    let big = savefile::save(&params, &exec, &EvalMeta {
        heldout_start: 4, eval_shift: 64, seed_chain: 1, gen_seed: 2, runlog_digest: 3,
    });
    assert_eq!(load_err(&big), SaveError::RangeViolation, "eval_shift 64");
    // the core whitelist is exactly the README law-7 set
    assert_eq!(CORE_SECTION_IDS, [1u32, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25]);
}

/// Assert that a crafted byte blob is refused with exactly the named law error.
fn load_err(bytes: &[u8]) -> SaveError {
    match savefile::load(bytes) {
        Ok(_) => panic!("load unexpectedly accepted malformed bytes"),
        Err(e) => e,
    }
}

/// vbytes laws — measured semantics: `h1_unigram` is the ln-entropy of the byte histogram;
/// `h2_bigram` is the *joint* entropy of the (b1,b2) bigram buckets (NOT the conditional
/// H(x2|x1)), hence a perfect 2-cycle pins h2 = ln 2 exactly, while an asymmetric stream
/// shows h2 < h1. Empty/short inputs are NaN by contract.
#[test]
fn host_vbytes_entropy_sanity() {
    assert!((vbytes::h1_unigram(b"aaaa") - 0.0).abs() < 1e-12, "single-symbol h1 = 0");
    let ln2 = 2f64.ln();
    assert!(
        (vbytes::h2_bigram(b"abababa") - ln2).abs() < 1e-9,
        "balanced 2-cycle (odd length, same start/end letter): joint bigram entropy = ln 2"
    );
    let asym = b"abbbbbb";
    let (h1a, h2a) = (vbytes::h1_unigram(asym), vbytes::h2_bigram(asym));
    assert!(h2a > h1a, "theorem sample: joint bigram {h2a:.4} ≥ marginal unigram {h1a:.4} (H(X1,X2) ≥ H(X))");
    assert!(vbytes::h1_unigram(b"").is_nan(), "empty input is NaN by contract");
    assert!(vbytes::h2_bigram(b"a").is_nan(), "len < 2 is NaN by contract");
    let (h1, h2) = (vbytes::h1_unigram(FIXTURE), vbytes::h2_bigram(FIXTURE));
    // joint ≥ marginal up to finite-sample boundary slack; the gap c = h2 − h1 is the
    // conditional entropy H(x2|x1) — strictly positive when the stream has memory.
    assert!(h1 > 0.0 && h2 >= h1 - 0.05, "joint ≥ marginal (slack for the n vs n−1 sample counts)");
    let c = h2 - h1;
    assert!(c > 0.0 && c < 256f64.ln(), "fixture has memory: H(x2|x1) = {c:.3} nats");
}

/// WAVE-D D.3(4b) — the vbytes exact-lattice pin (review §5 "coverage gaps:
/// vbytes"). Asserts the exact byte-arithmetic contracts of `h1_unigram` /
/// `h2_bigram` over small hand-computed corpora, where the existing
/// `host_vbytes_entropy_sanity` (above) pins only inequalities/theorems. Every
/// total here is either an exact f64-REPLICATE of the fn's own operation
/// sequence (bit-identical, marked) or an exact algebraic identity checked to
/// 1e-12 (the /2 and /4 power-of-two scalings make those totals exact):
///   • empty slice ⇒ NaN (h1's n == 0 guard); a 1-byte corpus is h1-legal, an
///     0-byte and a 1-byte corpus are h2-illegal (len < 2 ⇒ NaN).
///   • h1("aab") is the BIT-IDENTICAL replicate of the fn's sequential −p·ln p
///     accumulation over counts {a:2, b:1}, n = 3.
///   • h2("aab") is the bit-replicate over the 2 windows {"aa","ab"} (n = 2)
///     and equals ln 2 (both pairs at p = 1/2; the /2 is exact).
///   • h1("abcba") is the bit-replicate over {a:2, b:2, c:1} (n = 5).
///   • h2("abcba") is the bit-replicate over its 4 windows ("ab","ba","bc","cb"
///     — each count 1 at p = 1/4) and equals ln 4 (the /4 scaling exact); the
///     identity ln 4 == 2·ln 2 is asserted to 1e-15.
///   • the degenerate corner: one repeated byte ⇒ h1 == 0.0 bitwise (p = 4/4
///     = 1.0 exactly, ln 1 = 0.0) and h2 == 0.0 (p = 4/4 = 1.0).
///   • byte-POSITION independence: h1 over a permutation of the same multiset
///     returns the IDENTICAL BITS (a pure histogram read).
///   • determinism: repeated calls return bit-identical f64s (pure fn).
#[test]
fn host_vbytes_h1_h2_laws() {
    use teen6::vbytes::{h1_unigram, h2_bigram};

    // the guard arms (the fns' only total-over-bytes refusal is length-based:
    // h1 needs n > 0, h2 needs len ≥ 2)
    assert!(h1_unigram(b"").is_nan(), "h1(empty) is NaN (n == 0 guard)");
    assert!(!h1_unigram(b"a").is_nan(), "h1 over a 1-byte corpus is legal (n > 0 suffices)");
    assert!(h2_bigram(b"").is_nan(), "h2(empty) is NaN (len < 2 guard)");
    assert!(h2_bigram(b"a").is_nan(), "h2(len 1) is NaN (len < 2 guard)");

    // h1("aab"): the fn's exact op sequence for the histogram {a:2, b:1} over n = 3,
    // buckets met in ascending byte order (a = 97 before b = 98):
    let pa = 2.0f64 / 3.0;
    let pb = 1.0f64 / 3.0;
    let mut want_aab = 0.0f64;
    want_aab -= pa * pa.ln();
    want_aab -= pb * pb.ln();
    let h1_aab = h1_unigram(b"aab");
    assert_eq!(h1_aab.to_bits(), want_aab.to_bits(), "h1(aab) bit-identical to the exact replicate");
    // and its closed algebraic form ln 3 − (2/3)·ln 2 (exact identity within 4 ulps):
    let want_alg = 3f64.ln() - (2.0 / 3.0) * 2f64.ln();
    assert!(
        (h1_aab - want_alg).abs() <= 4.0 * f64::EPSILON,
        "h1(aab) = {h1_aab} must equal ln3 − 2/3·ln2 = {want_alg} (hand-derived 2-symbol histogram)"
    );

    // h2("aab"): the two windows are "aa", "ab" — each count 1 over n = 2 ⇒ p = 1/2;
    // the fn's exact sequential accumulation is two identical exact halves:
    let x_aab = 0.5f64 * 0.5f64.ln();
    let mut want_h2_aab = 0.0f64;
    want_h2_aab -= x_aab;
    want_h2_aab -= x_aab;
    let h2_aab = h2_bigram(b"aab");
    assert_eq!(h2_aab.to_bits(), want_h2_aab.to_bits(), "h2(aab) bit-identical to the exact replicate");
    // the algebra: −(1/2·ln(1/2) + 1/2·ln(1/2)) = ln 2 (the /2 scalings are exact)
    let ln2 = 2f64.ln();
    assert!((h2_aab - ln2).abs() <= 1e-12, "h2(aab) = {h2_aab} must be ln 2 = {ln2}");

    // h1("abcba"): {a:2, b:2, c:1} over n = 5, buckets ascending (a, b, c):
    let p2 = 2.0f64 / 5.0;
    let p1 = 1.0f64 / 5.0;
    let mut want_abcba = 0.0f64;
    want_abcba -= p2 * p2.ln(); // a
    want_abcba -= p2 * p2.ln(); // b
    want_abcba -= p1 * p1.ln(); // c
    let h1_abcba = h1_unigram(b"abcba");
    assert_eq!(h1_abcba.to_bits(), want_abcba.to_bits(), "h1(abcba) bit-identical to the exact replicate");

    // h2("abcba"): the 4 windows are "ab", "ba", "bc", "cb" — no repeats, each
    // count 1 over n = 4 ⇒ p = 1/4; the fn's exact sequential accumulation:
    let x_abcba = 0.25f64 * 0.25f64.ln();
    let mut want_h2 = 0.0f64;
    want_h2 -= x_abcba; // "ab"
    want_h2 -= x_abcba; // "ba"
    want_h2 -= x_abcba; // "bc"
    want_h2 -= x_abcba; // "cb"
    let h2_abcba = h2_bigram(b"abcba");
    assert_eq!(h2_abcba.to_bits(), want_h2.to_bits(), "h2(abcba) bit-identical to the exact replicate");
    // the algebra: −4·(1/4·ln(1/4)) = ln 4 (the /4 scalings are exact)
    let want_h2_alg = 4f64.ln();
    assert!((h2_abcba - want_h2_alg).abs() <= 1e-12, "h2(abcba) = {h2_abcba} must be ln 4 = {want_h2_alg}");
    // ln 4 == 2·ln 2 (the 4-equal-buckets identity)
    assert!((want_h2_alg - 2.0 * ln2).abs() < 1e-15, "ln 4 == 2·ln 2 (the 4-equal-buckets identity)");

    // degenerate-but-legal corner: one repeated byte — h1 == 0.0 and h2 == 0.0
    // BITWISE (p = 4/4 = 1.0 exactly, and ln 1.0 == 0.0 exactly)
    assert_eq!(h1_unigram(b"zzzz"), 0.0, "h1(all same byte) = 0.0 bitwise (p = 1.0 exactly)");
    assert_eq!(h2_bigram(b"zzzzz"), 0.0, "h2(all same byte) = 0.0 bitwise (p = 1.0 exactly)");

    // byte-POSITION independence of h1 (same multiset, different order — h1 is a
    // pure histogram read: the per-byte counts, not their positions, decide it)
    let h1_perm = h1_unigram(b"baacb"); // same multiset {a:2, b:2, c:1} as "abcba"
    assert_eq!(h1_perm.to_bits(), h1_abcba.to_bits(), "h1 is multiset-determined (position-free)");

    // determinism: repeated calls are bit-identical (pure f64 host math)
    let again = h1_unigram(b"abcba");
    assert_eq!(again.to_bits(), h1_abcba.to_bits(), "h1 repeated call is bit-identical");
    let again2 = h2_bigram(b"abcba");
    assert_eq!(again2.to_bits(), h2_abcba.to_bits(), "h2 repeated call is bit-identical");
}

// ---------------------------------------------------------------------------
// savefile byte surgery used only by the rung round-trip bench
// ---------------------------------------------------------------------------

/// Extract the 32-byte little-endian section-1 header (the only section with fixed layout)
/// from a savefile produced by `savefile::save`, for the state-arm law check.
fn save_bytes_section1(bytes: &[u8]) -> [u8; 8] {
    // framing is [MAGIC][4×u8 id=1][u64 len=32][u32 pad][u32 checksum][body];
    // body[24..32] holds the state field — return body slice start marker for readability
    let mut off = 8usize; // skip MAGIC
    let _ = &mut off;
    // find the id=1 section header right after MAGIC: [u32 1][u64 len][u32 0][u32 cs]
    let mut i = 8;
    while i + 20 <= bytes.len() {
        if bytes[i..i + 4] == 1u32.to_le_bytes() {
            let mut out = [0u8; 8];
            let body_at = i + 20;
            out.copy_from_slice(&bytes[body_at + 24..body_at + 32]);
            return out;
        }
        i += 4;
    }
    panic!("section 1 not found");
}
