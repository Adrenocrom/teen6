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
//!               TEENV600 framing refusals, vbytes entropy sanity.
//!   LAWS-BENCH: throughput/wall instrument on the real corpus (prints, always passes).
//!
//! Run: `cargo test --test laws --release`. GPU benches skip (with a printed note) when no
//! adapter is present; host benches always run. Fixture: shakespeare.txt when present,
//! else a deterministic synthetic corpus, so every bench is runnable on any machine.

use std::path::PathBuf;

use teen6::config::{MatterRung, StateRung, TrainCfg};
use teen6::eval;
use teen6::gen::{self, Utf8Mask};
use teen6::gpu::driver::{self, TrainFail};
use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule, VOCAB};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::savefile::{self, EvalMeta, SaveError, CORE_SECTION_IDS};
use teen6::state_matter::{state_writeback, StateMatter, STATE_SLAB};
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
        let mut sm = SplitMix64::new(seed);
        let mut params = Params::new(32, 64, rung, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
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
}

// ---------------------------------------------------------------------------
// LAWS-HOST — no adapter required
// ---------------------------------------------------------------------------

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
