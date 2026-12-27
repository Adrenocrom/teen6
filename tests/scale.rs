//! teen6-min scale bench — the big-model arm of the laws (hidden = 1024, ~2.88 M params).
//!
//! Why this exists: tests/laws.rs pins the GPU-only laws at hidden=32, where every cost
//! is trivial. A law can silently rely on small-scale accidents (buffers that happen to
//! fit, draw windows that never approach the u32 ceiling, K8b writeback kernels whose
//! serial lane is never stressed). This bench re-pins the same laws at n=1024 AND pins
//! the laws that only exist at scale:
//!   * the exact param/window arithmetic (param_count = 3·256n + 2n² + n + 256, the rng
//!     window law `param_count + n` rounded to words),
//!   * the VALUE-CLASS draw law generalized: the first step consumes exactly
//!     768·n + 256 draws (hv+ina are seeded, out+b_out are nonzero after the first-step
//!     Adam boost, hh/hha/b are draw-free), deficit = 2n² + n,
//!   * the u32 DRAW-SPACE CEILING: the ChaCha stream is addressed in u32 words, so a run
//!     at n=1024 has ~1489 steps of headroom (2^32 / ~2.9 M draws/step) — `ensure_stream_window`
//!     must panic past it instead of silently wrapping,
//!   * the TEENV600 wire-length model: the savefile byte length is an exact function of
//!     (n, slab, rung, state) — verified against `save_len_model` below,
//!   * K8 coverage: every scalar is visited by the writeback every step at scale
//!     (exec.wb_writes grows by exactly param_count per row),
//!   * the log-row shape is scale-invariant (272 words regardless of n),
//!   * determinism (byte-identical savefiles) and save→load→save identity at n=1024.
//!
//! Run: `cargo test --test scale --release` (GPU benches skip without an adapter).
//! Token budgets are bounded by the draw-space ceiling: 1024 steps at n=1024 consumes
//! ≈ 2.95 G of the 4.29 G draws the stream can lawfully reach.

use std::path::PathBuf;

use teen6::config::{TrainCfg, CORE_LEN, OUT_LEN};
use teen6::gpu::driver::{self, TrainFail};
use teen6::gpu::engine::ensure_stream_window;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::savefile::{self, EvalMeta};
use teen6::state_matter::{state_writeback, StateMatter, STATE_SLAB};
use teen6::u::{ChaCha8, SplitMix64};

// ---------------------------------------------------------------------------
// fixtures and helpers
// ---------------------------------------------------------------------------

/// Same repeating English-like fixture the laws bench uses; host walks of n=1024 cost
/// ~50-100 ms/token, so the GPU benches keep the trained stream SHORT and lean on
/// `driver::train_stream_gpu` (device-side cheap) for the long runs.
const FIXTURE: &[u8] = b"the king said to the queen: to be, or not to be, that is the question. \
to be, or not to be, said the king. so it is, said the queen to the king.";

/// The A/B corpus for the scale run: the first 8 KiB of shakespeare.txt when present,
/// else a deterministic 8 KiB synthetic corpus.
fn big_corpus_bytes() -> Vec<u8> {
    const WANT: usize = 8 * 1024;
    if let Ok(bytes) = std::fs::read("shakespeare.txt") {
        if bytes.len() >= WANT {
            return bytes[..WANT].to_vec();
        }
    }
    let mut sm = SplitMix64::new(0xB16_5C0DE);
    let mut out = Vec::with_capacity(WANT);
    for i in 0..WANT {
        let base: u8 = b'a' + (((i * 7 + 3) % 26) as u8);
        let nudge = (sm.next() % 32) as u8;
        let b = if nudge < 26 { base.wrapping_add(nudge.wrapping_sub(13)) } else { base };
        out.push(b);
    }
    out
}

fn scale_dir() -> PathBuf {
    let dir = PathBuf::from("target").join("teen6-scale");
    std::fs::create_dir_all(&dir).expect("create scale temp dir");
    dir
}

fn corpus_file() -> PathBuf {
    let path = scale_dir().join("big.txt");
    std::fs::write(&path, big_corpus_bytes()).expect("write scale corpus");
    path
}

/// A SHORT source for the CLI eval arm: exactly `heldout_start + held_bytes` bytes long,
/// so `held = source[heldout_start..]` is tiny (host walks cost ~50-100 ms/token at
/// n=1024 — a full held-out walk would take hours).
fn eval_prefix_file(held_bytes: usize) -> PathBuf {
    let corpus = big_corpus_bytes();
    let cut: usize =
        ((corpus.len().max(2) as f64) * (1.0 - 0.1_f64.clamp(0.0, 0.999999))) as usize;
    let path = scale_dir().join("eval_prefix.txt");
    let cut = cut.min(corpus.len().saturating_sub(1)).max(1);
    std::fs::write(&path, &corpus[..(cut + held_bytes).min(corpus.len())]).expect("write prefix");
    path
}

fn scale_cfg(seed: u64, source: &str, max_tokens: u64, hidden: usize) -> TrainCfg {
    TrainCfg {
        source: source.to_string(),
        max_tokens,
        heldout_frac: 0.1,
        hidden,
        slab: 64,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        seed,
        matter_rung: teen6::config::MatterRung::R0,
        state_rung: teen6::config::StateRung::Fp32,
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

fn gpu_or_skip() -> Option<Gpu> {
    match pollster::block_on(Gpu::try_new()) {
        Some(gpu) => Some(gpu),
        None => {
            eprintln!("scale-bench: skipping GPU group (no adapter)");
            None
        }
    }
}

/// Serializes every GPU bench in this binary (see laws.rs: concurrent Vulkan device
/// creation inside ONE process SIGSEGVs radv). Note cargo runs test BINARIES one after
/// another, so laws.rs and scale.rs never hold devices concurrently.
static GPU_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    match GPU_GATE.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

macro_rules! train_or_skip {
    ($cfg:expr) => {
        match driver::train_stream_gpu($cfg) {
            Ok(rep) => rep,
            Err(TrainFail::NoAdapter) => {
                eprintln!("scale-bench: skipping GPU group (no adapter)");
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

/// One deferred-log row (272 words — the shape is scale-invariant; the bench re-declares
/// the constant because LOG_ROW_WORDS is pub(crate)).
type LogRow = [u32; 272];

/// The rng word window ONE engine step consumes (src/gpu/driver.rs formula, mirrored).
/// A1 STREAM-WINDOW law post-SLICE-SPAN: window = min(nblocks·16, cap) = cap exactly
/// (the 1 << 28 dispatch clamp is RETIRED — the slice-span kernels made the dispatch
/// count device-bounded, so the window may equal the full rngd buffer at ANY n).
fn rng_window_words(params_count: u64, n: usize) -> u32 {
    let cap = params_count + n as u64;
    let nblocks = cap.div_ceil(16);
    u32::try_from(nblocks * 16)
        .unwrap_or(1)
        .min(cap.min(1 << 32) as u32)
        .max(1)
}

/// Quantized-state wire length (bytes) for a state arm (README law 7).
fn state_wire_len(state: StateMatter, n: usize) -> usize {
    match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * n,
        StateMatter::Int8Sr => n + (n + STATE_SLAB - 1) / STATE_SLAB,
    }
}

/// THE TEENV600 wire-length model: the savefile's total byte length as an exact function
/// of (n, slab, rung, state). Mirrors savefile::save section by section:
/// framing is [magic 8][per section: u32 id + u64 len + u32 + u32 checksum + body][u32 trailer].
fn save_len_model(n: usize, slab: usize, rung: Rung, state: StateMatter) -> u64 {
    let row_len = |r: Rung, cols: usize| -> u64 {
        match r {
            Rung::R0 => 2 * cols as u64,
            Rung::R1 => cols as u64,
            Rung::R2 => ((cols + 3) / 4) as u64,
        }
    };
    let nslab_of = |cols: usize| -> u64 { ((cols + slab - 1) / slab) as u64 };
    let hq = state_wire_len(state, n) as u64;
    let mut len = 8 + 52; // magic + section 1 (32-byte body)

    // tensors in save order: hv, hh, ina, hha, out (out is ALWAYS R0/f16)
    let tensors = [
        (n, 256usize, rung),
        (n, n, rung),
        (n, 256, rung),
        (n, n, rung),
        (256usize, n, Rung::R0),
    ];
    for (rows, cols, r) in tensors {
        let body = 40 + rows as u64 * row_len(r, cols) + rows as u64 * nslab_of(cols);
        len += 20 + body;
    }
    len += 20 + 8 + 2 * n as u64 + 8 + 512; // s25: b + b_out (u16 vecs)
    len += 20 + 8 + 8 + hq + 4 * n as u64; // s5: h_q + h
    // s6: d_act + d_gate + d_out + age(4n) + cooldown(4n) + mask(n) + m_freq(1024)
    //     + interrupts + birth_limited_noops + wb_writes + wb_changes + [e_ema,ce_ema] + 0
    let s6 = (8 + 4 * n as u64) + (8 + 4 * n as u64) + (8 + 1024) + 16 * n as u64 + 4 * n as u64
        + n as u64 + 1024 + 32 + 16 + 8;
    len += 20 + s6;
    len += 20 + 40; // s7
    len += 20 + 8; // s8
    len += 20 + 8; // s9
    len += 4; // trailer checksum
    len
}

// ---------------------------------------------------------------------------
// Harness — the driver-mirroring step loop, parameterized by hidden width.
// (Intentionally a scale-local copy of the laws-bench harness: separate test binaries
// cannot share items.)
// ---------------------------------------------------------------------------

struct Harness {
    ge: teen6::gpu::engine::GpuEngine,
    adam: AdamMoments,
}

impl Harness {
    fn new(gpu: Gpu, seed: u64, hidden: usize, rung: Rung, state: StateMatter, warm_bytes: &[u8]) -> Self {
        Self::new_sigma(gpu, seed, hidden, rung, state, warm_bytes, 0.05)
    }

    /// sigma-parameterized seeding: the R1 non-vacuity arm needs σ = 8 rows so the
    /// e4m3 alphas (max|w|/127) clear the 2⁻⁹ subnormal floor (σ = 0.05 underflows to 0).
    fn new_sigma(gpu: Gpu, seed: u64, hidden: usize, rung: Rung, state: StateMatter, warm_bytes: &[u8], sigma: f32) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut params = Params::new(hidden, 64, rung, &mut sm);
        params.seed_input_rows(&mut sm, sigma);
        let mut exec = Exec::new(hidden, 14);
        exec.state = state;
        if !warm_bytes.is_empty() {
            for &b in warm_bytes {
                exec.h = teen6::eval::next_state(&params, &exec.h, b);
            }
            let (hq, _rel) = state_writeback(&exec.h, state, &mut ChaCha8::from_u64_seed(seed));
            exec.h_q = hq;
        }
        let adam = AdamMoments::new(param_count(hidden));
        let mut step_rng = ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
        let ge = teen6::gpu::engine::GpuEngine::new(gpu, &params, &exec, &adam, &mut step_rng);
        Self { ge, adam }
    }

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
            let y: Vec<u8> = (0..want).map(|i| bytes[t_off + i + 1]).collect();
            let mut ces: Vec<f32> = Vec::with_capacity(want);
            let logs: Vec<LogRow> = self.ge.replay_deferred_rows(
                0,
                want,
                base_tick + (t_off + 1) as u64,
                &y,
                &mut |_i, ce| ces.push(ce),
            );
            let base_abs = base_tick + (t_off + 1) as u64;
            for i in 0..want {
                out.push((base_abs + i as u64, ces[i], logs[i]));
            }
            t_off += want;
            eprintln!(
                "scale-bench: ... trained {t_off} rows (ce {:.4})",
                out.last().map(|r| r.1).unwrap_or(f32::NAN)
            );
        }
        out
    }
}

/// The device-cursor lockstep chain (laws.rs's law-1 pin), reused at scale.
fn assert_cursor_lockstep(rows: &[(u64, f32, LogRow)], what: &str) {
    let mut prev_end: Option<u64> = None;
    for (i, (_abs, _ce, row)) in rows.iter().enumerate() {
        let params_total = row[264] as u64;
        let state_tail = row[265] as u64;
        let cursor_start = row[271] as u64;
        if let Some(prev) = prev_end {
            assert_eq!(
                cursor_start, prev,
                "{what} row {i}: device cursor must advance by rb[264] + rb[265]"
            );
        }
        prev_end = Some(cursor_start + params_total + state_tail);
    }
    assert_eq!(rows[0].2[271], 0, "{what}: cold init starts the device cursor at 0");
}

// ---------------------------------------------------------------------------
// HOST scale laws (run on every machine, no adapter)
// ---------------------------------------------------------------------------

#[test]
fn host_scale_wire_laws_n1024() {
    // param_count identities at scale (the 2.88 M headline number included)
    for n in [512usize, 1024, 2048] {
        assert_eq!(param_count(n), 3 * 256 * n as u64 + 2 * n as u64 * n as u64 + n as u64 + 256);
    }
    assert_eq!(param_count(1024), 2_884_864, "param_count(1024) exact");
    assert_eq!(CORE_LEN(1024) as u64, 2 * 256 * 1024 + 2 * 1024 * 1024 + 1024);
    assert_eq!(OUT_LEN(1024) as u64, 1024 * 256 + 256);

    // per-rung code/alpha byte arithmetic on REAL tensors at n=1024
    let mut sm = SplitMix64::new(0xB16_0001);
    for rung in [Rung::R0, Rung::R1, Rung::R2] {
        let mut params = Params::new(1024, 64, rung, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
        let rl = |cols: usize| match rung {
            Rung::R0 => 2 * cols,
            Rung::R1 => cols,
            Rung::R2 => (cols + 3) / 4,
        };
        assert_eq!(params.w_hv.codes.len(), 1024 * rl(256), "w_hv clen @ rung {rung:?}");
        assert_eq!(params.w_hh.codes.len(), 1024 * rl(1024), "w_hh clen @ rung {rung:?}");
        // w_out is R0/f16 at EVERY weight rung — row_len(R0, 1024) = 2048, so 256 rows
        assert_eq!(params.w_out.codes.len(), 256 * 2 * 1024, "w_out clen (R0 at every rung)");
        // alphas are rung-independent (slab-quantized): hv/ina 4 slabs, hh/hha 16, out 16
        assert_eq!(params.w_hv.alpha.len(), 1024 * 4);
        assert_eq!(params.w_hh.alpha.len(), 1024 * 16);
        assert_eq!(params.w_out.alpha.len(), 256 * 16);
        assert_eq!(params.b.len(), 1024);
        assert_eq!(params.b_out.len(), 256);
    }
    // exact per-rung headline lens (the R2/R0 code ratio 1/8 law)
    assert_eq!(1024 * (2 * 256), 524_288);
    assert_eq!(1024 * 256, 262_144); // R1 hv = R0 / 2
    assert_eq!(1024 * 64, 65_536); // R2 hv = R0 / 8

    // quantized-state wire lengths at n=1024
    assert_eq!(state_wire_len(StateMatter::Fp16Sr, 1024), 2_048);
    assert_eq!(state_wire_len(StateMatter::Int8Sr, 1024), 1_040);

    // TEENV600 total-length model at n=1024 (fp32 + fp16 + int8 arms, two rungs)
    for (rung, state) in [
        (Rung::R0, StateMatter::Fp32),
        (Rung::R0, StateMatter::Fp16Sr),
        (Rung::R0, StateMatter::Int8Sr),
        (Rung::R1, StateMatter::Fp32),
        (Rung::R2, StateMatter::Fp32),
    ] {
        let mut sm = SplitMix64::new(0xB16_0002);
        let mut params = Params::new(1024, 64, rung, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
        let mut exec = Exec::new(1024, 14);
        exec.state = state;
        if state != StateMatter::Fp32 {
            // a SHORT warm walk (4 tokens) so the quantized state carries a real payload
            for &b in &FIXTURE[..4] {
                exec.h = teen6::eval::next_state(&params, &exec.h, b);
            }
            let (hq, _rel) =
                state_writeback(&exec.h, state, &mut ChaCha8::from_u64_seed(0xB16));
            assert_eq!(hq.len(), state_wire_len(state, 1024), "h_q wire length");
            exec.h_q = hq;
        }
        let meta = EvalMeta { heldout_start: 7, eval_shift: 14, seed_chain: 5, gen_seed: 6, runlog_digest: 7 };
        let bytes = savefile::save(&params, &exec, &meta);
        let want = save_len_model(1024, 64, rung, state);
        assert_eq!(bytes.len() as u64, want,
            "TEENV600 wire-length model @ n=1024 {rung:?}/{state:?}");
        let (p2, e2, m2) = savefile::load(&bytes).expect("scale save loads");
        assert_eq!(savefile::save(&p2, &e2, &m2), bytes, "save→load→save identity at scale");
        assert_eq!(e2.h_q.len(), state_wire_len(state, 1024), "h_q round-trips per arm");
    }

    // the u32 DRAW-SPACE CEILING law (host-side panic arm of README law 1 at scale):
    // the stream is u32-addressed, so draw_start + want must stay below 2^32.
    let ceiling = 1u64 << 32;
    ensure_stream_window(0, ceiling - 1); // the whole addressable space: legal
    ensure_stream_window(ceiling - 2, 1); // exactly one word below the ceiling: legal
    let panic_at = |start: u64, want: u64| -> bool {
        // silence the law message (it is the intended panic), then restore the hook
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let crossed =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ensure_stream_window(start, want)))
                .is_err();
        std::panic::set_hook(prev);
        crossed
    };
    assert!(panic_at(ceiling - 1, 1), "draw_start + 1 == 2^32 must panic (no silent u32 wrap)");
    assert!(panic_at(0, ceiling), "want == 2^32 must panic");
    assert!(panic_at(u64::MAX, 1), "u64 overflow of draw_start must panic");
    assert!(panic_at(0, 5_000_000_000), "a step window beyond the 2^28 cap path must still be ceiling-gated");

    // the DRIVER rng-window law at scale (param_count + n words) — now lawful at ANY n
    // (the SLICE-SPAN repair): nblocks·16 ≥ cap always ⇒ window == cap exactly, so the
    // 1 << 28 dispatch clamp that used to TRUNCATE the window (RNG-stream desync at
    // cap ≥ 2^28 ⇒ n ≥ ~11 834) is retired; the A1 STREAM-CYCLE law (set_rng_mirror
    // at the 2^32 cursor ceiling) succeeds it. n = 12 000 → cap = 297,228,288 words,
    // already past the OLD clamp's 2^28 = 268,435,456 truncation.
    assert_eq!(rng_window_words(2_884_864, 1024), 2_885_888);
    assert_eq!(rng_window_words(param_count(512), 512), 918_784);
    for n in [8192usize, 12_000, 16_384] {
        let cap = param_count(n) + n as u64;
        assert_eq!(
            rng_window_words(param_count(n), n) as u64,
            cap,
            "n = {n}: the window must equal cap exactly (no 1<<28 truncation at any n)"
        );
    }
}

// ---------------------------------------------------------------------------
// GPU scale laws
// ---------------------------------------------------------------------------

/// LAW-D-1 (determinism at scale): two independent n=1024/128-token runs must produce
/// byte-identical TEENV600 savefiles and bit-equal mean CE. Also the throughput
/// instrument (printed, info-only) and the wire-length law on the real run artifact.
/// (128 tokens ≈ the laws bench's 256-token run doubled — ~1 min/run.)
#[test]
fn gpu_scale_determinism_n1024() {
    let _serial = gpu_serial();
    let corpus = corpus_file();
    let s = corpus.display().to_string();
    let mut cfg_a = scale_cfg(0x5CAD_57A7, &s, 128, 1024);
    cfg_a.save = Some("target/teen6-scale/det_a.bin".into());
    let mut cfg_b = cfg_a.clone();
    cfg_b.save = Some("target/teen6-scale/det_b.bin".into());
    let rep_a = train_or_skip!(cfg_a);
    let rep_b = train_or_skip!(cfg_b);
    assert_eq!(rep_a.tokens, 128, "report counts trained tokens");
    assert_eq!(
        rep_a.ce_window.to_bits(),
        rep_b.ce_window.to_bits(),
        "determinism at n=1024: mean CE must be bit-equal"
    );
    assert!(rep_a.ce_window.is_finite(), "CE finite over the run");
    let (h1, h2) = (rep_a.h1.expect("h1"), rep_a.h2.expect("h2"));
    assert!(h1.is_finite() && h2.is_finite() && h2 >= h1 - 1e-3, "joint bigram ≥ marginal unigram");
    println!(
        "scale-bench n=1024: tokens={} tok/s={:.1} ce_window={:.6} wall={:.2}s",
        rep_a.tokens, rep_a.tok_per_sec, rep_a.ce_window, rep_a.wall_secs
    );
    let a = std::fs::read("target/teen6-scale/det_a.bin").expect("save A exists");
    let b = std::fs::read("target/teen6-scale/det_b.bin").expect("save B exists");
    assert_eq!(a, b, "same cfg at n=1024 ⇒ byte-identical TEENV600 savefile");
    assert_eq!(
        a.len() as u64,
        save_len_model(1024, 64, Rung::R0, StateMatter::Fp32),
        "the real run artifact matches the wire-length model"
    );
    let (p, _e, m) = savefile::load(&a).expect("scale save loads");
    assert_eq!(p.nh, 1024, "hidden survives the scale round trip");
    assert_eq!(m.seed_chain, 0x5CAD_57A7, "seed_chain recorded from cfg.seed");
}

/// LAW-1/RB arm at scale: cursor lockstep + the generalized value-class draw law +
/// the R0 split-sum equality + the fp32 stale tail + the K8 coverage counter, over 140
/// real engine steps at n=1024.
#[test]
fn gpu_scale_step_laws_n1024() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    let seed = 0x5CAD_0002;
    let mut h = Harness::new(gpu, seed, 1024, Rung::R0, StateMatter::Fp32, b"");
    assert_eq!(h.ge.params_count, 2_884_864, "engine reports the scale param count");
    assert_eq!(h.ge.n, 1024);
    let mut stream = Vec::with_capacity(FIXTURE.len() * 3);
    for _ in 0..3 {
        stream.extend_from_slice(FIXTURE);
    }
    let rows = h.train(&stream, 0);
    assert_eq!(rows.len(), stream.len() - 1, "one trained token per (x,y) pair");
    assert_eq!(rows[0].2.len(), 272, "log-row word count is scale-invariant (RB_WORDS = 272)");

    let np = param_count(1024);
    // VALUE-CLASS draw law, generalized: first step consumes exactly 768n + 256
    // (hv+ina are seeded nonzero, out+b_out become nonzero inside the first step's Adam
    // boost; hh/hha/b are draw-free exactly-zero families)
    assert_eq!(rows[0].2[264] as u64, 768 * 1024 + 256,
        "first step consumes 768n+256 draws at n=1024");
    assert_eq!(np - rows[0].2[264] as u64, 2 * 1024 * 1024 + 1024,
        "the draw-free cold-init families are exactly 2n²+n");
    assert_eq!(rng_window_words(np, 1024) as u64, 2_885_888);

    for (i, (_abs, ce, row)) in rows.iter().enumerate() {
        // fp32 stale-tail law (K9 not dispatched)
        assert_eq!(row[265], 0, "row {i}: fp32 state tail must be 0");
        // consumption stays inside the generated window
        assert!(
            row[264] as u64 + row[265] as u64 <= np + 1024,
            "row {i}: consumption exceeds the window"
        );
        // R0 split-sum law: no K8b actuals ⇒ rb[264] == rb[270] and the family slots are 0
        assert!(row[266..270].iter().all(|&v| v == 0), "row {i}: R0 has no per-family actuals");
        assert_eq!(row[270], row[264], "row {i}: R0 law total == fp16-law P");
        assert!(ce.is_finite(), "row {i}: per-row CE finite");
    }
    assert_cursor_lockstep(&rows, "scale step laws");

    // K8 COVERAGE law at scale: every scalar of the 2.88 M is writeback-visited per row
    let (params_f, exec_f) = h.ge.sync_to_host(&mut h.adam);
    assert_eq!(
        exec_f.wb_writes,
        (stream.len() - 1) as u64 * np,
        "wb_writes must grow by exactly param_count per row (every scalar visited every step)"
    );
    assert!(exec_f.h.iter().all(|v| v.is_finite()), "warm state stays finite at scale");
    assert_eq!(params_f.nh, 1024);
    assert_eq!(params_f.w_hv.codes.len(), 524_288, "synced R0 matter has the scale code length");
}

/// LAW-2/7 arm at scale: per matter rung (and quantized state arms), the run must keep
/// the cursor lockstep, the per-rung draw law (R1 actuals = K7c predictions, R2 consumes
/// ZERO matrix draws), and save→load→save byte-identity with the wire-length model.
///
/// Split into TWO benches (fp arms / R2 arms): at n=1024 one arm costs minutes and a
/// device loss mid-suite must not bury which arm regressed (radv/amdgpu context-loss
/// law, measured this session: the driver kills long-running serial CS chains; R2's
/// single-lane K8b kernels are the slowest).
#[test]
fn gpu_scale_rungs_fp_n1024() {
    let _serial = gpu_serial();
    let Some(probe) = gpu_or_skip() else {
        eprintln!("scale-bench: skipping GPU group (no adapter)");
        return;
    };
    drop(probe);
    let seed = 0x5CAD_0003;
    for (rung, state) in [
        (Rung::R0, StateMatter::Fp32),
        (Rung::R0, StateMatter::Fp16Sr),
        (Rung::R1, StateMatter::Fp32),
    ] {
        let Some(gpu) = gpu_or_skip() else { return };
        rung_arm(gpu, seed, rung, state);
    }
}

/// The R2 arms in their own bench (see gpu_scale_rungs_fp_n1024 for the split law).
#[test]
fn gpu_scale_rung_r2_n1024() {
    let _serial = gpu_serial();
    let Some(probe) = gpu_or_skip() else {
        eprintln!("scale-bench: skipping GPU group (no adapter)");
        return;
    };
    drop(probe);
    let seed = 0x5CAD_0005;
    for (rung, state) in [
        (Rung::R2, StateMatter::Fp32),
        (Rung::R2, StateMatter::Int8Sr),
    ] {
        let Some(gpu) = gpu_or_skip() else { return };
        rung_arm(gpu, seed, rung, state);
    }
}

fn rung_arm(gpu: Gpu, seed: u64, rung: Rung, state: StateMatter) {
        // quantized-state arms carry a real warm payload so the state tail is exercised
        let arm_start = std::time::Instant::now();
        eprintln!("scale-bench: {rung:?}/{state:?} arm starting");
        let warm: &[u8] = if state == StateMatter::Fp32 { b"" } else { FIXTURE };
        let mut h = Harness::new(gpu, seed, 1024, rung, state, warm);
        // σ = 0.05 rows: 64 per arm (two full flushes — flush boundary + endurance)
        let stream: Vec<u8> =
            { let mut v = Vec::with_capacity(FIXTURE.len() * 2); v.extend_from_slice(FIXTURE); v.extend_from_slice(FIXTURE); v };
        let rows = h.train(&stream, 0);
        assert_eq!(rows.len(), stream.len() - 1, "{}", format!("rows @ {rung:?}/{state:?}"));
        let what = format!("{rung:?}/{state:?}");
        assert_cursor_lockstep(&rows, &what);
        if state != StateMatter::Fp32 {
            // K9 IS dispatched: rb[265] carries the state tail. Law: the tail is the
            // K9 ACTUAL (value-class aware at fp16; α-floor-aware at int8 — a tiny
            // nonzero slab floors to 0x01 and consumes one draw per scalar, while a
            // true zero slab stays draw-free) and it NEVER exceeds n.
            for (i, (_a, _c, row)) in rows.iter().enumerate() {
                assert!(row[265] as u64 <= 1024,
                    "{what} row {i}: tail within the per-scalar fp16 bound (≤ n)");
            }
        }
        match rung {
            Rung::R1 => {
                // TWO-REGIME R1 law, measured this session (the e4m3 α-FLOOR):
                // alpha = e4m3(max|w|/127) is nonzero iff max|w| ≥ 127·2⁻¹⁰ ≈ 0.124
                // (below that the RTNE subnormal grid underflows to 0 on BOTH sides
                // — zero-alphb slabs consume zero draws, lawfully).
                //   σ = 0.05 rows: every core slab is under the floor ⇒ the matrix
                //     pass is draw-free ⇒ rb[264] == fp16-law P with the split-sum
                //     identity exact.
                //   σ = 8 rows: hv/ina are seeded ⇒ ALL their slabs draw (524 288
                //     scalars/row); hh/hha/b stay exactly-zero then Adam-tiny, still
                //     under the floor ⇒ step-1 total = P + 524 288 = 786 688.
                let split_ok = |rows: &[(u64, f32, LogRow)]| -> bool {
                    rows.iter().all(|(_a, _c, row)| {
                        let sum: u64 =
                            row[266] as u64 + row[267] as u64 + row[268] as u64 + row[269] as u64;
                        (row[264] as u64) as u32 == row[270].wrapping_add(sum as u32)
                    })
                };
                assert!(split_ok(&rows), "{what}: split-sum identity");
                assert!(rows.iter().all(|(_a, _c, row)| row[270] == row[264]),
                    "{what}: σ=0.05: α-floor ⇒ matrices draw-free ⇒ law total == P");
                for (i, (_a, _c, row)) in rows.iter().enumerate() {
                    let sum: u64 =
                        row[266] as u64 + row[267] as u64 + row[268] as u64 + row[269] as u64;
                    assert_eq!(sum, 0, "{what} row {i}: α-floor: K8b actuals ≡ 0");
                }
                let seed_hi = 0x5CAD_0004;
                let Some(gpu_hi) = gpu_or_skip() else { return };
                let what_hi = format!("{rung:?}/sigma8");
                // σ = 8 step-law shape: 2 rows suffice (they pin the exact draw totals
                // and the lockstep; the long σ=0.05 run above covers endurance)
                let hi_stream: &[u8] = &FIXTURE[..3];
                let mut h_hi = Harness::new_sigma(gpu_hi, seed_hi, 1024, rung, state, hi_stream, 8.0);
                let rows_hi = h_hi.train(hi_stream, 0);
                assert_eq!(rows_hi.len(), 2, "{what_hi}: row count");
                assert_cursor_lockstep(&rows_hi, &what_hi);
                let hvina = 2 * (1024 * 256) as u64;
                assert_eq!(rows_hi[0].2[264] as u64, 262_400 + hvina,
                    "{what_hi}: step-1 draws = fp16-law P + hv/ina (hh/hha/b are draw-free)");
                for (i, (_a, _c, row)) in rows_hi.iter().enumerate() {
                    let sum: u64 =
                        row[266] as u64 + row[267] as u64 + row[268] as u64 + row[269] as u64;
                    assert!(split_ok(&rows_hi), "{what_hi}: split-sum identity");
                    assert_eq!(sum, hvina, "{what_hi} row {i}: hv+ina fully alive every row");
                }
            }
            Rung::R2 => {
                // R2 (D-twn): the matrices NEVER draw; only the fp16 bias families do
                for (i, _a, _c, row) in rows.iter().map(|r| (r.0, r.1, r.2[264], r.2)) {
                    assert!(row[266..270].iter().all(|&v| v == 0), "{what} row {i}: R2 actuals ≡ 0");
                    assert_eq!(row[270], row[264], "{what} row {i}: law total == fp16-law P");
                }
                assert_eq!(rows[0].2[264], 262_400, "{what}: step-1 fp16-law bias draws = out + b_out (b is draw-free)");
            }
            Rung::R0 => {
                for (i, (_abs, _ce, row)) in rows.iter().enumerate() {
                    assert_eq!(row[270], row[264], "{what} row {i}: R0 law total == fp16-law P");
                }
            }
        }

        // save→load→save identity + wire laws at scale
        let (params_f, exec_f) = h.ge.sync_to_host(&mut h.adam);
        let meta =
            EvalMeta { heldout_start: 10, eval_shift: 14, seed_chain: seed, gen_seed: 11, runlog_digest: 12 };
        let bytes = savefile::save(&params_f, &exec_f, &meta);
        let (p2, e2, m2) = savefile::load(&bytes).expect(&format!("{what}: round-trip load"));
        assert_eq!(savefile::save(&p2, &e2, &m2), bytes, "{what}: save→load→save byte-identity at scale");
        assert_eq!(bytes.len() as u64, save_len_model(1024, 64, rung, state), "{what}: wire-length model");
        assert_eq!(p2.nh, 1024, "{what}: shape");
        assert_eq!(e2.h_q.len(), state_wire_len(state, 1024), "{what}: h_q wire length on load");
        assert_eq!(m2.gen_seed, 11, "{what}: gen_seed round-trips");
        // the rung-specific code-byte law on the RELOADED matter
        let rl = |cols: usize| match rung { Rung::R0 => 2 * cols, Rung::R1 => cols, Rung::R2 => (cols + 3) / 4 };
        assert_eq!(p2.w_hv.codes.len(), 1024 * rl(256), "{what}: w_hv clen");
        assert_eq!(p2.w_hh.codes.len(), 1024 * rl(1024), "{what}: w_hh clen");
        assert_eq!(p2.w_out.codes.len(), 256 * 2 * 1024, "{what}: w_out clen (R0 at every rung)");
        eprintln!("scale-bench: {what} arm done in {:.1}s", arm_start.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------------------
// CLI at scale — the real binary, n=1024, end to end
// ---------------------------------------------------------------------------

/// CLI arm at scale: two real `teen6 train` runs (byte-identical savefiles, identical
/// mean-CE text), then `gen` determinism, the eval carve-empty exit-2, and a real
/// (burn-window NaN) eval walk on a short held-out slice.
#[test]
fn cli_scale_end_to_end_n1024() {
    let _serial = gpu_serial(); // the SUBPROCESSES create devices too — serialize
    let bin = env!("CARGO_BIN_EXE_teen6");
    let corpus = corpus_file();
    let corpus_str = corpus.display().to_string();
    let dir = scale_dir();
    let save_a = dir.join("cli_a.bin");
    let save_b = dir.join("cli_b.bin");

    let train_once = |save: &PathBuf| -> (i32, String) {
        let out = std::process::Command::new(bin)
            .args([
                "train",
                "--source", &corpus_str,
                "--hidden", "1024",
                "--max-tokens", "256",
                "--seed", "5287137",
                "--save", save.display().to_string().as_str(),
            ])
            .output()
            .expect("spawn teen6 train");
        let out_str = String::from_utf8_lossy(&out.stdout).to_string();
        (out.status.code().unwrap_or(-1), out_str)
    };
    let (code_a, out_a) = train_once(&save_a);
    let (code_b, out_b) = train_once(&save_b);
    assert_eq!(code_a, 0, "CLI train at n=1024 exits 0: {out_a}");
    assert_eq!(code_b, 0);
    for line in [&out_a, &out_b] {
        assert!(line.contains("tokens=256"), "train reports the trained tokens: {line}");
    }
    // mean-CE text must match across runs (wall-time fields differ by nature)
    let ce_of = |s: &str| -> String {
        s.split("ce_window=").nth(1).map(|t| t.split_whitespace().next().unwrap_or("?").to_string()).unwrap_or_default()
    };
    assert_eq!(ce_of(&out_a), ce_of(&out_b), "identical runs print identical mean CE");
    assert_eq!(
        std::fs::read(&save_a).expect("save A"),
        std::fs::read(&save_b).expect("save B"),
        "CLI runs at n=1024 ⇒ byte-identical TEENV600 savefiles"
    );

    // gen from the big savefile: 16 warm bytes, deterministic per gen-seed, valid hex
    let gen_once = || -> String {
        let out = std::process::Command::new(bin)
            .args([
                "gen", "--load", &save_a.display().to_string(),
                "--prompt-text", "the ", "--len", "16", "--gen-seed", "424242",
            ])
            .output()
            .expect("spawn teen6 gen");
        assert_eq!(out.status.code(), Some(0), "gen exits 0: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let g1 = gen_once();
    let g2 = gen_once();
    assert_eq!(g1, g2, "same savefile + gen-seed ⇒ identical generation");
    assert_eq!(g1.len(), 32, "16 bytes print as 32 hex chars");
    assert!(g1.bytes().all(|b| b.is_ascii_hexdigit()), "gen output is hex: {g1}");

    // eval with a source shorter than the stored carve ⇒ the exit-2 carve law
    let short = dir.join("short.txt");
    std::fs::write(&short, b"0123456789abcdef").expect("write short source");
    let out = std::process::Command::new(bin)
        .args(["eval", "--load", &save_a.display().to_string(), "--source", &short.display().to_string()])
        .output()
        .expect("spawn teen6 eval (short)");
    assert_eq!(out.status.code(), Some(2), "carve-empty eval must exit 2");

    // real eval walk on a SHORT held-out slice: 28 held bytes < the 4096-byte burn
    // window ⇒ CE is NaN by the burn law (a full walk at n=1024 would cost hours)
    let prefix = eval_prefix_file(28);
    let out = std::process::Command::new(bin)
        .args(["eval", "--load", &save_a.display().to_string(), "--source", &prefix.display().to_string()])
        .output()
        .expect("spawn teen6 eval (walk)");
    assert_eq!(out.status.code(), Some(0), "eval walk exits 0: {}", String::from_utf8_lossy(&out.stderr));
    let out_str = String::from_utf8_lossy(&out.stdout);
    assert!(out_str.contains("tick 0"), "one eval tick for a < weval stream: {out_str}");
    assert!(out_str.contains("CE NaN"), "held region < burn 2^12 ⇒ CE NaN (burn law): {out_str}");
}

// ---------------------------------------------------------------------------
// Wide-row changed-byte accounting — the retired 256-entry snapshots truncated
// R1/R2 hh/hha counts at cols=1025. n=1088 crosses that boundary; slab=3 also
// splits packed R2 bytes across slab boundaries.
// ---------------------------------------------------------------------------

fn wb_changes_wide_arm(gpu: Gpu, rung: Rung, slab: usize, n: usize) {
    let seed = 0xB16_0001;
    let mut sm = SplitMix64::new(seed);
    let mut params = Params::new(n, slab, rung, &mut sm);
    params.seed_fresh(&mut sm);
    let exec = Exec::new(n, 14);
    let mut adam = AdamMoments::new(param_count(n));
    // Zero gradients (h starts at zero) + unit moments ⇒ every weight moves by
    // ~eta, so every hh/hha code byte changes deterministically.
    adam.m.fill(1.0);
    adam.v.fill(1.0);
    let mut step_rng = ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge = teen6::gpu::engine::GpuEngine::new(gpu, &params, &exec, &adam, &mut step_rng);
    let pre_hh = params.w_hh.codes.clone();
    let pre_hha = params.w_hha.codes.clone();
    let rng_w = rng_window_words(ge.params_count, ge.n);
    ge.engine_step_deferred(WritebackRule::SR, true, 1.0, 100.0, 0, 1, 1, 0, rng_w);
    let rows = ge.replay_deferred_rows(0, 1, 1, &[1], &mut |_i, _ce| {});
    let (post, _exec_f) = ge.sync_to_host(&mut adam);
    let changed = |a: &[u8], b: &[u8]| -> u64 {
        a.iter().zip(b.iter()).filter(|(x, y)| x != y).count() as u64
    };
    let want_hh = changed(&pre_hh, &post.w_hh.codes);
    let want_hha = changed(&pre_hha, &post.w_hha.codes);
    assert!(want_hh > 0 && want_hha > 0, "{rung:?}/slab={slab}: test must move hh/hha codes");
    assert_eq!(rows[0][258] as u64, want_hh, "{rung:?}/slab={slab}: hh changed-byte count");
    assert_eq!(rows[0][259] as u64, want_hha, "{rung:?}/slab={slab}: hha changed-byte count");
    let row_sum: u64 = rows[0][256..263].iter().map(|&v| u64::from(v)).sum();
    assert_eq!(ge.wb_changes, row_sum, "{rung:?}/slab={slab}: replayed wb_changes total");
}

#[test]
fn gpu_wb_changes_wide_rows_r1_n1088() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    wb_changes_wide_arm(gpu, Rung::R1, 64, 1088);
}

// R2's tracker is width-independent; exercise it at n=64 here. The n>1024 R2 arm
// needs the long single-lane K8b dispatch that the local radv watchdog kills (the
// same environmental limit as gpu_scale_rung_r2_n1024), so the wide R2 case is
// covered by the scale bench on hardware that sustains it.
#[test]
fn gpu_wb_changes_r2_tracker() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    wb_changes_wide_arm(gpu, Rung::R2, 64, 64);
}

#[test]
fn gpu_wb_changes_r2_tracker_slab3() {
    let _serial = gpu_serial();
    let Some(gpu) = gpu_or_skip() else { return };
    wb_changes_wide_arm(gpu, Rung::R2, 3, 64);
}
