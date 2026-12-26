//! Phase B1 driver: the GPU engine step (GPU_PORT_CONTRACT §4, per-token engine step
//! on device).
//!
//! HOST-MIRROR PHILOSOPHY (contract §1/§G-T10/G-T12):
//!   · The Q-code/alpha buffers + h + the changed-code counters ARE buffer-authority
//!     (the GPU owns the matter); Exec scalars/EMAs are host-authority, updated at
//!     boundaries (engine_step_gpu → sync_to_host / load_from_host).
//!   · The host ChaCha8 stream advances EXACTLY by the consumed window: the step's draw
//!     range [stream_pos, stream_pos + consumed) is generated device-side with K_rng
//!     (G-T3 bit-exact), and skip_words advances the host mirror by `consumed` (the
//!     u.rs-pinned skip law). `consumed` = the K7c/K9 kernels' law draw count (rb[264]
//!     + rb[265] readback) — the plain-loop consumption, measured, not assumed.
//!   · rule == RN: hard-rejected on the GPU path (contract §4 K8); the caller routes
//!     RN arms CPU-side via engine::engine_step. This is the documented v1 policy.

use crate::engine::{ADAM_B1, ADAM_B2, GAMMA_CAND};
use crate::matter::{Rung, WritebackRule, VOCAB};
use crate::model::{param_count, AdamMoments, Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::ChaCha8;
use crate::gpu::pack::{pack_params, unpack_param_bytes, Layout, Packed};
use crate::gpu::{EnginePipelines, Gpu};

// ---------------------------------------------------------------------------
// Buffer word-length helpers (all GPU-resident buffers are u32 words; contract §1).
// ---------------------------------------------------------------------------

/// rb buffer words: p bits [0..256], chg copy [256..263], e_state [263], wb total
/// [264], state draws [265], F4 R1/R2 actual-consumed [266..270] (the repair-f2-tail
/// slot plan). G-T13 ADDITIVE slot: [271] = the device-resident stream cursor
/// (rb[271] += rb[264] + rb[265] per step in k_cursor_log; host-rewritten at every
/// mirror-reseat seam; NEVER read by a legacy kernel — see the WGSL rb-law header).
const RB_WORDS: usize = 271 + 1;
/// G-T13: the log-slab row words (the WHOLE rb) + the U-row table words (B × 64).
pub(crate) const LOG_ROW_WORDS: usize = RB_WORDS; // 272
/// The U-row table's per-row words (one whole Uni per row).
pub(crate) const UNI_ROW_WORDS: usize = UNI_WORDS; // 64 per row
/// G-T13: the log-slab row capacity (the max batch; covers the perf sweep's 128
/// and any clamped batch — batches never exceed min(gpu_batch, boundary clamps)
/// and gpu_batch > LOG_ROWS_CAP is clamped down (documented, not an error)).
pub(crate) const LOG_ROWS_CAP: usize = 128;
/// chg buffer words: [0..7] per-family changed-code BYTE counters (F2) +
/// [8..12] the F4 R1/R2 per-family actual-consumed totals.
const CHG_WORDS: usize = 12;

/// F3 stream-ceiling law (the verification round's ranked-#1 hazard — HARD,
/// fail-fast, ALL profiles): the ChaCha8 spec draw-stream is conceptually
/// unbounded (the host mirror is u64), but the device window addressing is u32
/// (the A1 device-window law): `draw_start + want` must stay < 2^32. The WGSL
/// kernels address a window in u32 (`rngd[draw_index − draw_start]` in k_rng /
/// k_rng_folded) and the device cursor rb[271] is a u32 register advanced by a
/// WGSL u32 add — which WRAPS SILENTLY: past the ceiling the kernels would
/// generate windows at truncated block indices → wrong draws, wrong matter,
/// wrong consumed totals, NO halt. Enforced at every device-dispatch chokepoint
/// (RngPipeline::dispatch — the legacy primitive's window + every
/// sync_rng_mirror/mirror-seam caller; and the batched/deferred drivers' B-row
/// batch lookahead). This was previously only a release-SILENT debug_assert in
/// sync_rng_mirror (+ a late, inconsistent u32::try_from().expect panic a few
/// boundaries later in write_device_cursor). Unreachable by construction for
/// lawful runs: the per-step window cap ≈ 9·10^5 draws at n=512 ⇒ a 2^18-token
/// max_tokens run crosses the ceiling at ~4.7k tokens (§A.3/A1).
pub(crate) fn ensure_stream_window(draw_start: u64, want: u64) {
    // checked_add: a u64 overflow wrapping the CHECK itself must count as a
    // violation (the plain add would wrap silently — the exact bug class this
    // law exists to halt).
    if draw_start.checked_add(want).map_or(true, |sum| sum >= (1u64 << 32)) {
        panic!(
            "teen6 GPU stream ceiling (§A.3/A1 device-window law): the ChaCha8 window \
             draw_start {draw_start} + want {want} crosses u32 device addressability \
             (2^32). The spec draw-stream cannot lawfully continue on the GPU at this \
             position (a ~9·10^5 draws/step at n=512 ⇒ ~4.7k tokens max). Remedy: run \
             this budget on the CPU backend (`--backend cpu`), or split the run with \
             savefile checkpoints (§A.2) before the ceiling. (The silent WGSL u32 wrap \
             this replaces would have corrupted draws.)"
        );
    }
}

// ---------------------------------------------------------------------------
// GpuEngine: buffers + pipelines + the per-step driver.
// ---------------------------------------------------------------------------

/// The GPU engine: the A1/A2 Gpu handle, the B1 pipelines/bind group, and the
/// buffer-authority state (Q-codes, alphas, h, Adam moments, counters). The Packed
/// stream + Layout are kept for sync_to_host's unpack (G-T10/G-T12 byte law).
pub struct GpuEngine {
    pub gpu: Gpu,
    pub pipes: EnginePipelines,
    pub layout: Layout,
    /// Buffer handles (binding order = the WGSL layout, 0..=31 + uniform 32).
    pub b_codes: wgpu::Buffer,
    pub b_alpha: wgpu::Buffer,
    pub b_f_hv: wgpu::Buffer,
    pub b_f_ina: wgpu::Buffer,
    pub b_f_hh: wgpu::Buffer,
    pub b_f_hha: wgpu::Buffer,
    pub b_f_out: wgpu::Buffer,
    pub b_f_b: wgpu::Buffer,
    pub b_f_bout: wgpu::Buffer,
    pub b_m: wgpu::Buffer,
    pub b_v: wgpu::Buffer,
    pub b_h: wgpu::Buffer,
    pub b_h_prev: wgpu::Buffer,
    pub b_h_next: wgpu::Buffer,
    pub b_cand: wgpu::Buffer,
    pub b_gate: wgpu::Buffer,
    pub b_grads: wgpu::Buffer, // readout [n_out] + core [n_core] floats
    pub b_delta: wgpu::Buffer,
    pub b_gc: wgpu::Buffer,
    pub b_gg: wgpu::Buffer,
    pub b_dact: wgpu::Buffer,
    pub b_dgate: wgpu::Buffer,
    pub b_dout: wgpu::Buffer,
    pub b_zlog: wgpu::Buffer,   // 256 post-cap logits
    pub b_resid: wgpu::Buffer,  // 256 jacobian-weighted residuals
    pub b_mbuf: wgpu::Buffer,   // [0] mx, [1] zsum
    pub b_zero: wgpu::Buffer,   // shared 64-word zero buffer (fp32-state hq pad slot)
    pub b_rb: wgpu::Buffer,
    pub b_rngd: wgpu::Buffer,
    pub b_pref: wgpu::Buffer,
    pub b_hq: wgpu::Buffer,
    pub b_chg: wgpu::Buffer,
    pub b_mfreq: wgpu::Buffer,
    pub b_uni: wgpu::Buffer,
    /// G-T13 ADDITIVE buffer (binding 33): b_blog = the rung-row log slab
    /// (log_rows × 272 words; k_cursor_log copies the whole rb per batched step).
    /// (The per-step U-row TABLE lives IN b_uni — the batched route writes the
    /// B × 64-word table once per batch and dispatches ROWS via dynamic uniform
    /// offsets; no second buffer exists.)
    pub b_blog: wgpu::Buffer,
    /// Host mirrors: the Packed streams (for sync_to_host unpack) + the RNG state.
    pub packed: Packed,
    pub n: usize,
    pub params_n: usize,
    pub slab: usize,
    pub rung: Rung,
    pub state: StateMatter,
    pub params_count: u64,
    pub mv_words: usize,
    pub rb_words: usize,
    pub chg_words: usize,
    pub key: [u32; 8],
    pub stream_pos: u64,
    /// The HOST ChaCha8 mirror (the §A.3/§2 law: the host stream advances EXACTLY by
    /// the consumed window — engine_step_gpu applies skip_words(consumed) to it).
    pub rng: ChaCha8,
    // host-authority Exec scalars/trackers (synced at boundaries)
    pub h_host: Vec<f32>,
    pub dact_host: Vec<f32>,
    pub dgate_host: Vec<f32>,
    pub dout_host: Vec<f32>,
    pub e_state_ema: f32,
    pub wb_writes: u64,
    pub wb_changes: u64,
    pub mfreq_host: Vec<i32>,
    /// Phase C1 (state-stream law, the exec.load_state mirror): the hqw state stream
    /// holds a VALID state (packed at the boundary by load_from_host, or law-written by
    /// the last K9) — K0 dequants it only when true. A FRESH rung promotion
    /// (promote_state clears h_q) has no stream yet, so the next step must COPY the
    /// fp32 h authority instead (CPU law: load_state skips a non-matching h_q length).
    /// Host-authority, maintained at boundaries.
    pub state_valid: bool,
    /// Phase C1: the K_rng pipeline CACHED per engine (one module compile per
    /// GpuEngine; sync_rng_mirror previously re-compiled the module every step).
    pub rng_pipe: crate::gpu::RngPipeline,
    /// F3: the HOST-AUTHORITY eval_shift for the boundary Exec shells (the boundary
    /// Exec carries the tracker state at the live shift — Exec::new(self.n, 10)'s
    /// hardcoded 10 was a ghost-shift on any non-default --eval-every geometry).
    pub eval_shift_host: u32,
    /// G-T13: the log-slab row capacity (B_max; ≥ 1 so both additive bindings are
    /// always satisfiable) — batched mode is clamped to min(gpu_batch, …) ≤ this.
    pub log_rows: usize,
    /// D-L-3 (wave L OPT-2, verified-justified): the DEFERRED route's per-step
    /// bind-group cache. The G13 bind group's 34 resource bindings are (i) the 32
    /// storage slots = the engine's own `b_*` buffers, CREATED EXACTLY ONCE in
    /// `from_params` (construction; grep-verified: every later touch is
    /// queue.write_buffer — load_from_host/load_from_host_carrying_moments/
    /// write_moments/sync_posture all write CONTENT, never re-create a buffer),
    /// (ii) the CONSTANT b_uni uniform table buffer + (iii) the CONSTANT b_blog
    /// log slab — so the bind group is a PURE function of the buffer set and the
    /// legacy BGL, invariant across steps; the per-step `bind_with_g13()` creation
    /// re-created an identical object every deferred step (the measured 98 µs/step,
    /// ~0.18 % of the deferred wall — the wave's registered-justified cleanup).
    /// Cache law: built lazily ONCE per GpuEngine lifetime, dropped with the
    /// engine; the primitive `engine_step_gpu` path (the batch=0 route; the
    /// per-step `bind()` there predates the cache) keeps its per-step creation
    /// UNTOUCHED (this wave's scope: the deferred route ONLY; the batched route's
    /// per-BATCH bind_group_dyn is already amortized by the caller).
    /// Every future buffer re-creation site MUST invalidate/drop this cache —
    /// enforced structurally: the cache lives on the engine, `b_*` fields are
    /// pub, and the D-L-3 identity pin (tests/gpu_engine_parity.rs) re-runs the
    /// dispatchable-entry identity + the routes' byte laws.
    bind_g13_cache: std::cell::OnceCell<wgpu::BindGroup>,
}

/// The uniform word layout (Uni struct in engine.wgsl; 64 words).
const UNI_WORDS: usize = 64;
// Uni field word indices (MUST mirror the WGSL struct field order).
const U_N: usize = 0;
const U_SLAB: usize = 1;
const U_NSLAB_W: usize = 2;
const U_NSLAB_N: usize = 3;
const U_RUNG: usize = 4;
const U_STATE: usize = 5;
const U_MODE: usize = 6;
const U_SOFTCAP: usize = 7;
const U_XT: usize = 8;
const U_XT1: usize = 9;
const U_GAMMA: usize = 10;
const U_ETA_CORE: usize = 11;
const U_ETA_OUT: usize = 12;
const U_BC1: usize = 13;
const U_BC2: usize = 14;
const U_K0: usize = 15;
const U_W_HV: usize = 16;
const U_W_INA: usize = 17;
const U_W_HH: usize = 18;
const U_W_HHA: usize = 19;
const U_W_OUT: usize = 20;
const U_W_B: usize = 21;
const U_W_BOUT: usize = 22;
const U_A_HV: usize = 23;
const U_A_INA: usize = 24;
const U_A_HH: usize = 25;
const U_A_HHA: usize = 26;
const U_A_OUT: usize = 27;
const U_A_STATE: usize = 28;
const U_ROWS_WB: usize = 29;
const U_N_OUT: usize = 30;
const U_N_CORE: usize = 31;
const U_O1: usize = 32;
const U_O2: usize = 33;
const U_O3: usize = 34;
const U_O4: usize = 35;
const U_D_WB_SLOT: usize = 36;
// F8 EMA-shape slots (u[U_P4]/u[U_P5]) + the RETIRED F4 p-slots (u[U_P0..P3] — the
// R1/R2 row bases moved to K7c's rb[270] band base in repair-2; injected as ZERO for
// layout stability; the WGSL field names still mirror the layout).
const U_P0: usize = 37;
const U_P1: usize = 38;
const U_P2: usize = 39;
const U_P3: usize = 40;
const U_P4: usize = 41;
const U_P5: usize = 42;
// G-T13 additive pads: the folded-RNG count (p6), the key words (p8..p15), the
// log-slab rung row (p16). The legacy/uniform-table paths leave ALL of them at 0.
const U_P6: usize = 43;
const U_P7: usize = 44; // spacer (always 0)
const U_P8: usize = 45; // key[0] .. U_P15 = key[7]
const U_P9: usize = 46;
const U_P10: usize = 47;
const U_P11: usize = 48;
const U_P12: usize = 49;
const U_P13: usize = 50;
const U_P14: usize = 51;
const U_P15: usize = 52;
const U_P16: usize = 53; // the log-slab row (k_cursor_log; batched route only)
const U_P17: usize = 54; // spacer/retired (always 0)

impl GpuEngine {
    /// Byte length of a GPU-resident buffer for buffer creation (creation needs sizes).
    fn buf_lens(n: usize, _slab: usize, _rung: Rung, _state: StateMatter) -> BufLens {
        let pc = param_count(n) as usize;
        BufLens {
            fhv: n * VOCAB,
            fina: n * VOCAB,
            fhh: n * n,
            fhha: n * n,
            fout: VOCAB * n,
            fb: n,
            fbout: VOCAB,
            mv: pc,
            hprev: n,
            hnext: n,
            cand: n,
            gate: n,
            grads: crate::engine::OUT_LEN(n) + crate::engine::CORE_LEN(n),
            delta: n,
            gc: n,
            gg: n,
            rb: RB_WORDS,
            chg: CHG_WORDS,
            rngd: pc + n, // the consumed-window cap
            pref: 4 * n + VOCAB + 2,
            // G-T13: the log-slab row capacity (B_max = LOG_ROWS_CAP); the batched
            // driver clamps its batch size to min(gpu_batch, …) ≤ LOG_ROWS_CAP.
            log_rows: LOG_ROWS_CAP,
        }
    }

    /// Pack ALL buffers from (params, exec, adam) — the from_params construction body.
    fn from_params(gpu: Gpu, params: &Params, exec: &Exec, adam: &AdamMoments) -> GpuEngine {
        let n = params.nh;
        let state = exec.state;
        let (packed, layout) = pack_params(params, state, &exec.h_q);
        let lens = Self::buf_lens(n, params.slab, params.w_hv.rung, state);
        let pipes = EnginePipelines::new(&gpu);
        let bgl = pipes.bgl.clone();
        let _ = bgl;
        let zero_words = vec![0u32; 64];
        let mut m_words = vec![0u32; lens.mv];
        for (i, &v) in adam.m.iter().enumerate() {
            m_words[i] = v.to_bits();
        }
        let mut v_words = vec![0u32; lens.mv];
        for (i, &v) in adam.v.iter().enumerate() {
            v_words[i] = v.to_bits();
        }
        let dact_bits: Vec<u32> = exec.d_act.iter().map(|v| v.to_bits()).collect();
        let dgate_bits: Vec<u32> = exec.d_gate.iter().map(|v| v.to_bits()).collect();
        let dout_bits: Vec<u32> = exec.d_out.iter().map(|v| v.to_bits()).collect();
        let h_bits: Vec<u32> = exec.h.iter().map(|v| v.to_bits()).collect();
        let pc = param_count(n) as usize;
        let mut mfreq_words = vec![0u32; VOCAB];
        for (i, &v) in exec.m_freq.iter().enumerate() {
            mfreq_words[i] = v as i32 as u32;
        }
        let mut rngd0 = vec![0u32; lens.rngd];
        let _ = &mut rngd0;
        let mut pref0 = vec![0u32; lens.pref];
        let _ = &mut pref0;
        let ge = GpuEngine {
            b_codes: gpu.words_buffer(&packed.codes, "e.codes"),
            b_alpha: gpu.words_buffer(
                &{
                    // Phase C1: sized by the MAX state-geometry alpha (int8 region)
                    // — a §4.4 rung change never reallocates (rung-ladder law)
                    let want = max_alpha_words(n, params.slab, params.w_hv.rung);
                    let mut a = packed.alpha.clone();
                    a.resize(want, 0);
                    a
                },
                "e.alpha",
            ),
            b_f_hv: gpu.words_buffer(&vec![0u32; lens.fhv], "e.f_hv"),
            b_f_ina: gpu.words_buffer(&vec![0u32; lens.fina], "e.f_ina"),
            b_f_hh: gpu.words_buffer(&vec![0u32; lens.fhh], "e.f_hh"),
            b_f_hha: gpu.words_buffer(&vec![0u32; lens.fhha], "e.f_hha"),
            b_f_out: gpu.words_buffer(&vec![0u32; lens.fout], "e.f_out"),
            b_f_b: gpu.words_buffer(&vec![0u32; lens.fb], "e.f_b"),
            b_f_bout: gpu.words_buffer(&vec![0u32; lens.fbout], "e.f_bout"),
            b_m: gpu.words_buffer(&m_words, "e.m"),
            b_v: gpu.words_buffer(&v_words, "e.v"),
            b_h: gpu.words_buffer(&h_bits, "e.h"),
            b_h_prev: gpu.words_buffer(&vec![0u32; lens.hprev], "e.h_prev"),
            b_h_next: gpu.words_buffer(&vec![0u32; lens.hnext], "e.h_next"),
            b_cand: gpu.words_buffer(&vec![0u32; lens.cand], "e.cand"),
            b_gate: gpu.words_buffer(&vec![0u32; lens.gate], "e.gate"),
            b_grads: gpu.words_buffer(&vec![0u32; lens.grads], "e.grads"),
            b_delta: gpu.words_buffer(&vec![0u32; lens.delta], "e.delta"),
            b_gc: gpu.words_buffer(&vec![0u32; lens.gc], "e.gc"),
            b_gg: gpu.words_buffer(&vec![0u32; lens.gg], "e.gg"),
            b_dact: gpu.words_buffer(&dact_bits, "e.dact"),
            b_dgate: gpu.words_buffer(&dgate_bits, "e.dgate"),
            b_dout: gpu.words_buffer(&dout_bits, "e.dout"),
            b_zlog: gpu.words_buffer(&vec![0u32; 256], "e.zlog"),
            b_resid: gpu.words_buffer(&vec![0u32; 256], "e.resid"),
            b_mbuf: gpu.words_buffer(&vec![0u32; 2], "e.mbuf"),
            b_zero: gpu.words_buffer(&zero_words, "e.zero"),
            b_rb: gpu.words_buffer(&vec![0u32; lens.rb], "e.rb"),
            b_rngd: gpu.words_buffer(&rngd0, "e.rngd"),
            b_pref: gpu.words_buffer(&pref0, "e.pref"),
            // Phase C1 (rung-ladder buffer law): buffers sized by the MAX state
            // geometry (int8 region) — a §4.4 rung change never reallocates; the
            // stream carries the load's h_q when present, zero-padded to the max.
            b_hq: gpu.words_buffer(
                &{
                    let sw = max_state_words(n);
                    if packed.state.is_empty() {
                        vec![0u32; sw]
                    } else {
                        let mut s = packed.state.clone();
                        s.resize(sw, 0);
                        s
                    }
                },
                "e.hq",
            ),
            b_chg: gpu.words_buffer(&vec![0u32; lens.chg], "e.chg"),
            b_mfreq: gpu.words_buffer(&mfreq_words, "e.mfreq"),
            // G-T13: b_uni is sized for the batched route's ROW TABLE (LOG_ROWS_CAP
            // rows × 64 words) — the uniform buffer carries the WHOLE table; the
            // primitive path writes only row 0 (its per-step Uni, the first 256 B)
            // and dispatches with dynamic offset 0 (identical behavior).
            b_uni: gpu.uniform_words_buffer(
                &vec![0u32; LOG_ROWS_CAP * UNI_ROW_WORDS],
                "e.uni",
            ),
            // G-T13: the log slab (lens.log_rows × 272 words).
            b_blog: gpu.words_buffer(&vec![0u32; lens.log_rows * LOG_ROW_WORDS], "e.blog"),
            pipes,
            layout,
            packed,
            n,
            params_n: n,
            slab: params.slab,
            rung: params.w_hv.rung,
            state,
            params_count: pc as u64,
            mv_words: lens.mv,
            rb_words: lens.rb,
            chg_words: lens.chg,
            key: [0; 8],
            stream_pos: 0,
            rng: ChaCha8::new([0u32; 8], 0),
            h_host: exec.h.clone(),
            dact_host: exec.d_act.clone(),
            dgate_host: exec.d_gate.clone(),
            dout_host: exec.d_out.clone(),
            e_state_ema: exec.e_state_ema,
            wb_writes: exec.wb_writes,
            wb_changes: exec.wb_changes,
            mfreq_host: exec.m_freq.clone(),
            // state-stream validity at construction: the caller's exec carries a h_q
            // stream only when it stored one at the rung (§A.2 restore shape).
            state_valid: !exec.h_q.is_empty(),
            eval_shift_host: exec.eval_shift,
            log_rows: lens.log_rows,
            // D-L-3 (OPT-2): no bind group built yet (lazy; the deferred route's
            // FIRST step materializes it — one creation per engine lifetime).
            bind_g13_cache: std::cell::OnceCell::new(),
            rng_pipe: crate::gpu::RngPipeline::new(&gpu),
            gpu,
        };
        ge
    }

    /// Public constructor (system-prompt API): packs buffers from (params, exec, adam)
    /// and CLONES the rng mirror state (ChaCha8 is Copy-free but the mirror needs only
    /// (key, stream_pos); the caller keeps advancing its own host stream in lockstep
    /// via GpuEngine's skip_words application — see engine_step_gpu, which consumes
    /// the readback count from ge.rng).
    pub fn new(
        gpu: Gpu,
        params: &Params,
        exec: &Exec,
        adam: &AdamMoments,
        rng: &mut ChaCha8,
    ) -> GpuEngine {
        let mut ge = Self::from_params(gpu, params, exec, adam);
        // the mirror is EXACT-STATE copied from the caller's ChaCha8 (restore_from's
        // mid-block law, M-11): the host mirror and the caller's rng are then THE
        // SAME stream state (no draw-count arithmetic, no pos-64 offset traps).
        ge.rng = ChaCha8::new(rng.key_snapshot(), 0);
        ge.rng.restore_from(rng.key_snapshot(), rng.counter(), rng.buf_pos());
        ge.key = ge.rng.key_snapshot();
        ge.stream_pos = ge.rng.true_draws();
        ge.sync_rng_mirror();
        // G-T13 CURSOR RESEAT (fresh-init seam): the device cursor rb[271] must equal
        // the host mirror's true_draws from the FIRST step (k_zero zeroes slot 271;
        // the folded kernel reads the cursor BEFORE k_cursor_log's += — a stale
        // non-host cursor value would desync the device stream position).
        ge.write_device_cursor(ge.stream_pos);
        ge
    }

    /// G-T13: write the host mirror's stream position into the device cursor slot
    /// rb[271] (the mirror-reseat seam law — every seam that re-seats the host mirror
    /// reseats the device cursor to the SAME value).
    fn write_device_cursor(&mut self, true_draws: u64) {
        debug_assert!(
            true_draws < (1u64 << 32),
            "G13 cursor law: the device cursor is a u32 slot (the A1 stream law keeps every window < 2^32)"
        );
        self.gpu.queue.write_buffer(
            &self.b_rb,
            271 * 4,
            &u32::try_from(true_draws)
                .expect("teen6 GPU stream ceiling (§A.3/A1 device-window law): write_device_cursor's draw_start is ≥ 2^32 — enforce_stream_window must gate every window BEFORE this reseat (F3: the cursor is u32-addressable only)")
                .to_le_bytes(),
        );
    }

    /// G-T13 PUBLIC re-seat (the structural-event seam): train_stream's structural
    /// block re-seats the host mirror AFTER load_from_host (it restores the
    /// post-event stream from rng_ev) — the device cursor must follow THIS final
    /// mirror value, not load_from_host's internal (pre-event) one.
    pub fn reseat_device_cursor(&mut self) {
        self.write_device_cursor(self.rng.true_draws());
    }

    /// Regenerate the device rngd window for the NEXT step: [true_draws, true_draws +
    /// cap) where cap = param window cap + state tail cap (the kernels consume law
    /// indices into it; the host skip advances by the ACTUAL consumed count).
    fn sync_rng_mirror(&self) {
        // window words: param_count + n (state tail cap). C1-fix of B1's window
        // sizing: `cap/16 + 1` blocks ALWAYS requested one block more than b_rngd
        // holds (at cap%16==0 the request was cap+16, at cap%16!=0 up to cap+15) —
        // the rng kernel wrote slots past the buffer end on EVERY B1 step (wgpu's
        // device-level guard kept the pins green, but the request itself was out of
        // bounds; C1 drives 12288 real steps here). The kernel writes slots
        // [draw_start, draw_start+count) and law indices never exceed the buffer's
        // cap words, so requesting exactly min(nblocks*16, cap) words covers the
        // whole law range inside the buffer.
        let cap = (self.params_count + self.n as u64) as u32;
        let nblocks = cap.div_ceil(16);
        let draw_start = self.rng.true_draws();
        // F3: the draw_start + win < 2^32 ceiling is enforced by the HARD law
        // ensure_stream_window — on the shared path BELOW (RngPipeline::dispatch,
        // chokepoint (a)), NOT here: this fn generates ONLY through pipe.dispatch,
        // so a second call would be dead law. The removed debug_assert (release-
        // silent, disagreed with the hard law) is superseded by it.
        let win = min_u64(u64::from(nblocks) * 16, u64::from(cap));
        let out_buf = &self.b_rngd;
        let pipe = &self.rng_pipe;
        let key = self.key;
        pipe.dispatch(&self.gpu, &key, draw_start, win as u32, out_buf);
    }

    /// The Uni uniform words for a step (buffer bases from the layout).
    /// G-T13: `g13` optionally fills the additive pads (p6..p16): (rng_count,
    /// key[8], log_row) for the k_rng_folded + k_cursor_log kernels — the
    /// primitive path passes None and the pads stay ZERO (kZero/uni-pads law).
    #[doc(hidden)]
    pub fn uni_words(
        &self,
        softcap: bool,
        eta_core: f32,
        eta_out_factor: f32,
        bc1: f32,
        bc2: f32,
        x_t: u8,
        x_t1: u8,
        k0_load: u32,
        g13: Option<(u32, [u32; 8], u32)>,
    ) -> [u32; UNI_WORDS] {
        let n = self.n as u32;
        let slab = self.slab as u32;
        let l = &self.layout;
        let (_o0, o1, o2, o3, o4) = {
            let nn = n as usize * n as usize;
            let n256 = n as usize * VOCAB;
            (
                0u32,
                (n256) as u32,
                (n256 + nn) as u32,
                (2 * n256 + nn) as u32,
                (2 * n256 + 2 * nn) as u32,
            )
        };
        let mut u = [0u32; UNI_WORDS];
        u[U_N] = n;
        u[U_SLAB] = slab;
        u[U_NSLAB_W] = ((VOCAB as usize + self.slab - 1) / self.slab) as u32;
        u[U_NSLAB_N] = ((n as usize + self.slab - 1) / self.slab) as u32;
        u[U_RUNG] = match self.rung {
            Rung::R0 => 0,
            Rung::R1 => 1,
            Rung::R2 => 2,
        };
        u[U_STATE] = match self.state {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 1,
            StateMatter::Int8Sr => 2,
        };
        u[U_MODE] = 0;
        u[U_SOFTCAP] = if softcap { 1 } else { 0 };
        u[U_XT] = x_t as u32;
        u[U_XT1] = x_t1 as u32;
        u[U_GAMMA] = GAMMA_CAND.to_bits();
        u[U_ETA_CORE] = eta_core.to_bits();
        u[U_ETA_OUT] = (eta_core * eta_out_factor).to_bits();
        u[U_BC1] = bc1.to_bits();
        u[U_BC2] = bc2.to_bits();
        u[U_K0] = k0_load;
        u[U_W_HV] = l.fams[0].code_word_off as u32;
        u[U_W_INA] = l.fams[1].code_word_off as u32;
        u[U_W_HH] = l.fams[2].code_word_off as u32;
        u[U_W_HHA] = l.fams[3].code_word_off as u32;
        u[U_W_OUT] = l.fams[4].code_word_off as u32;
        u[U_W_B] = l.fams[5].code_word_off as u32;
        u[U_W_BOUT] = l.fams[6].code_word_off as u32;
        u[U_A_HV] = l.fams[0].alpha_byte_off as u32;
        u[U_A_INA] = l.fams[1].alpha_byte_off as u32;
        u[U_A_HH] = l.fams[2].alpha_byte_off as u32;
        u[U_A_HHA] = l.fams[3].alpha_byte_off as u32;
        u[U_A_OUT] = l.fams[4].alpha_byte_off as u32;
        u[U_A_STATE] = l.state_alpha_off as u32;
        u[U_ROWS_WB] = (4 * self.n + VOCAB + 2) as u32;
        u[U_N_OUT] = (VOCAB * self.n + VOCAB) as u32;
        u[U_N_CORE] = (crate::engine::CORE_LEN(self.n)) as u32;
        u[U_O1] = o1;
        u[U_O2] = o2;
        u[U_O3] = o3;
        u[U_O4] = o4;
        u[U_D_WB_SLOT] = 0;
        // F4 (repair-2): p0..p3 are RETIRED (the R1/R2 row bases moved to K7c's rb[270]
        // band base + cumulative caps — the WGSL's uni_row_slot; the uni slots stay
        // ZERO for layout stability).
        u[U_P0] = 0;
        u[U_P1] = 0;
        u[U_P2] = 0;
        u[U_P3] = 0;
        // F8: the K7 EMA new-weights are the CPU's COMPUTED (1−b1)/(1−b2) f32 shapes
        // injected as bits (the shader parses its 0.1/0.001 literals differently —
        // exactness law). Both k7_adam_out and k7_adam_core consume them.
        u[U_P4] = (1.0f32 - ADAM_B1).to_bits();
        u[U_P5] = (1.0f32 - ADAM_B2).to_bits();
        // G-T13 additive pads (ZERO on the primitive/legacy path — Option::None):
        // p6 = the folded rng window count, p7 = spacer, p8..p15 = key[0..8),
        // p16 = the log-slab rung row, p17 = retired spacer.
        u[U_P6] = 0;
        u[U_P7] = 0;
        for slot in [U_P8, U_P9, U_P10, U_P11, U_P12, U_P13, U_P14, U_P15] {
            u[slot] = 0;
        }
        u[U_P16] = 0;
        u[U_P17] = 0;
        if let Some((count, key, log_row)) = g13 {
            u[U_P6] = count;
            for (k, slot) in [U_P8, U_P9, U_P10, U_P11, U_P12, U_P13, U_P14, U_P15]
                .into_iter()
                .enumerate()
            {
                u[slot] = key[k];
            }
            u[U_P16] = log_row;
        }
        u
    }

    /// The 32-slot bind-group buffer list (binding order = the WGSL layout):
    /// 0 codes, 1 alpha, 2..8 the fp32 family scratches, 9 m, 10 v … 31 mfreq —
    /// see BIND_ORDER's own doc (the WGSL has SEPARATE m/v bindings, so the driver
    /// gives m and v their own buffers; ONE interleaved buffer is illegal for two
    /// bindings).
    #[doc(hidden)]
    pub fn bind(&self) -> wgpu::BindGroup {
        self.bind_with_g13()
    }

    /// G-T13: the 32 storage-slot buffer list for the +dyn batched bind group
    /// (the same BIND_ORDER the legacy bind uses — exported for the train driver).
    #[doc(hidden)]
    pub fn dyn_slot_buffers(&self) -> [&wgpu::Buffer; 32] {
        BIND_ORDER.map(|f| f(self))
    }

    /// G-T13: the bind group with the additive log-slab / U-row-table buffers
    /// (the batched/deferred path; None = the primitive path's minimum dummies).
    #[doc(hidden)]
    pub fn bind_with_g13(&self) -> wgpu::BindGroup {
        self.pipes.bind_group_extra(
            &self.gpu,
            BIND_ORDER.map(|f| f(self)),
            &self.b_uni,
            Some(&self.b_blog),
        )
    }

    /// D-L-3 (wave L OPT-2): the deferred route's CACHED bind group — identical
    /// bytes/shapes/bindings to `bind_with_g13()`, created at most ONCE per
    /// engine lifetime (the D-L-3 law in the struct doc: the 34 bindings are a
    /// pure function of the construction-time buffer set, whose identity is
    /// stable — every later touch is `queue.write_buffer`).
    /// The primitive route's `bind()` keeps its per-step creation (scope law).
    fn bind_with_g13_cached(&self) -> &wgpu::BindGroup {
        self.bind_g13_cache.get_or_init(|| self.bind_with_g13())
    }
}

/// The 32-slot binding order (binding index → buffer field), EXACTLY mirroring the
/// WGSL: 0 codes, 1 alpha, 2..8 the family scratches, 9 m, 10 v, 11 h, 12 h_prev,
/// 13 h_next, 14 cand, 15 gate, 16 grads, 17 delta, 18 gc, 19 gg, 20 dact, 21 dgate,
/// 22 dout, 23 z_log, 24 resid, 25 mbuf, 26 rb, 27 rngd, 28 pref, 29 hqw, 30 chg,
/// 31 mfreq. z_log/resid/mbuf share the 64-word zero buffer (single-lane kernels use
/// disjoint slots: z_log[0..256] IS the buffer's 0..256; resid/mbuf overlap only
/// inside kernels that don't co-read — see the WGSL note; rb is SEPARATE).
const BIND_ORDER: [fn(&GpuEngine) -> &wgpu::Buffer; 32] = [
    |g| &g.b_codes,
    |g| &g.b_alpha,
    |g| &g.b_f_hv,
    |g| &g.b_f_ina,
    |g| &g.b_f_hh,
    |g| &g.b_f_hha,
    |g| &g.b_f_out,
    |g| &g.b_f_b,
    |g| &g.b_f_bout,
    |g| &g.b_m,
    |g| &g.b_v,
    |g| &g.b_h,
    |g| &g.b_h_prev,
    |g| &g.b_h_next,
    |g| &g.b_cand,
    |g| &g.b_gate,
    |g| &g.b_grads,
    |g| &g.b_delta,
    |g| &g.b_gc,
    |g| &g.b_gg,
    |g| &g.b_dact,
    |g| &g.b_dgate,
    |g| &g.b_dout,
    |g| &g.b_zlog,
    |g| &g.b_resid,
    |g| &g.b_mbuf,
    |g| &g.b_rb,
    |g| &g.b_rngd,
    |g| &g.b_pref,
    |g| &g.b_hq,
    |g| &g.b_chg,
    |g| &g.b_mfreq,
];

/// h_q state stream word length (state bytes padded to words per the pad rule).
pub(crate) fn state_words_of(n: usize, state: StateMatter) -> usize {
    let bytes = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * n,
        StateMatter::Int8Sr => n + (n + 63) / 64,
    };
    (bytes + 3) / 4
}

/// Phase C1 (§1 repack law): the MAX state-word count over the SR rungs + the MAX
/// alpha-buffer word count over the SR state-geometries at (n, slab, rung). A fresh
/// GpuEngine sizes its b_hq + b_alpha by these so a §4.4 rung change (a CPU decision
/// at a scheduled tick) NEVER reallocates a device buffer — `sync_posture` /
/// `load_from_host` only rewrite words (the rung-ladder buffer law).
pub(crate) fn max_state_words(n: usize) -> usize {
    state_words_of(n, StateMatter::Fp16Sr)
        .max(state_words_of(n, StateMatter::Int8Sr))
        .max(1)
}

pub(crate) fn max_alpha_words(n: usize, slab: usize, rung: Rung) -> usize {
    let l = crate::gpu::pack::build_layout(n, slab, rung, StateMatter::Int8Sr, n);
    l.alpha_bytes.div_ceil(4)
}

struct BufLens {
    fhv: usize,
    fina: usize,
    fhh: usize,
    fhha: usize,
    fout: usize,
    fb: usize,
    fbout: usize,
    mv: usize,
    hprev: usize,
    hnext: usize,
    cand: usize,
    gate: usize,
    grads: usize,
    delta: usize,
    gc: usize,
    gg: usize,
    rb: usize,
    chg: usize,
    rngd: usize,
    pref: usize,
    log_rows: usize,
}

// ---------------------------------------------------------------------------
// The engine step driver: ONE command encoder per step, all kernels batched into a
// single compute pass, submit, then readbacks. Draw law: the device rngd window was
// generated for [stream_pos, stream_pos + cap); the ACTUAL consumed count is read
// back (rb[264] params + rb[265] state tail) and the host mirror skips by it.
// ---------------------------------------------------------------------------
impl GpuEngine {
    /// ONE engine step on device (system-prompt API). Returns the per-token CE —
    /// computed HOST-side from the readback p (contract §4 K5: no float atomics).
    #[allow(clippy::too_many_arguments)]
    pub fn engine_step_gpu(
        &mut self,
        rule: WritebackRule,
        softcap: bool,
        eta_core: f32,
        eta_out_factor: f32,
        x_t: u8,
        x_t1: u8,
        step_index: u64,
    ) -> f32 {
        // contract §4 K8: the GPU v1 path implements the SR law ONLY; RN routes CPU-side.
        assert!(
            rule == WritebackRule::SR,
            "gpu engine_step: rule==RN is rejected on the GPU v1 path (contract §4 K8); route the RN arm CPU-side (engine::engine_step)"
        );
        // ---- 0) regenerate the rng draw window for this step's stream position
        self.sync_rng_mirror();
        // ---- 1) uniforms (bc1/bc2 via the HOST powi — the shader has no powf)
        let t = step_index.max(1); // t = the 1-based step index (CPU law: engine passes t+1)
        let bc1 = 1.0 - ADAM_B1.powi(t as i32);
        let bc2 = 1.0 - ADAM_B2.powi(t as i32);
        // K0 law: copy fp32 h when state rung == fp32 OR the state stream is not yet
        // VALID (C1 state-stream law mirroring exec.load_state: a fresh rung promotion
        // has an EMPTY h_q — the CPU skips its dequant and uses the fp32 h; the GPU
        // must do likewise, from the h_buf fp32 authority); dequant h_q only at
        // Fp16Sr/Int8Sr with a law-length stream.
        let k0_load: u32 = match self.state {
            StateMatter::Fp32 => 0,
            _ if self.state_valid => 1,
            _ => 0, // fresh promotion: empty h_q → load_state no-op mirror (copy h_fp32)
        };
        let uni = self.uni_words(softcap, eta_core, eta_out_factor, bc1, bc2, x_t, x_t1, k0_load, None);
        self.gpu.queue
            .write_buffer(&self.b_uni, 0, &bytewise(&uni));
        // ---- 2) zero the step counters (chg 12 words, rb slots 256..271).
        // G-T13 note: the LEGACY zero law is exactly the 15 readback-law slots
        // (256..270 inclusive) — anchored with the literal so the rb[271] CURSOR
        // slot (the +1 word this file grew by) is NEVER clobbered by the legacy
        // arm (the batched route zeroes the same 15 slots in k_zero; the cursor
        // is a running register both routes treat identically).
        self.gpu.queue.write_buffer(&self.b_chg, 0, &bytewise(&vec![0u32; CHG_WORDS]));
        self.gpu.queue.write_buffer(&self.b_rb, 256 * 4, &[0u8; 15 * 4]); // slots 256..270 (the legacy law)
        // ---- 3) ONE compute pass with every kernel (batched submit; contract §4)
        let bg = self.bind();
        let n = self.n as u32;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("engine.step") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("engine.step.pass"),
                timestamp_writes: None,
            });
            let wg1 = |lanes: u32| lanes; // single-lane kernels use lanes = 1
            // K0 state load (state dequant or fp32 copy)
            if self.state == StateMatter::Int8Sr {
                self.pipes.dispatch(&mut pass, &bg, "k0_h_load_int8", 1, 1);
            } else {
                self.pipes.dispatch(&mut pass, &bg, "k0_h_load", 1, 1);
            }
            // K1 decode: dedicated lanes per family
            self.pipes.dispatch(&mut pass, &bg, "k1_decode_hv", n, 1);
            self.pipes.dispatch(&mut pass, &bg, "k1_decode_ina", n, 1);
            self.pipes.dispatch(&mut pass, &bg, "k1_decode_hh", n, 1);
            self.pipes.dispatch(&mut pass, &bg, "k1_decode_hha", n, 1);
            self.pipes.dispatch(&mut pass, &bg, "k1_decode_out", VOCAB as u32, 1);
            self.pipes.dispatch(&mut pass, &bg, "k1_decode_b", 1, 1);
            self.pipes.dispatch(&mut pass, &bg, "k1_decode_bout", 1, 1);
            // K2 cand_gate (n invocations, single-lane kernels)
            self.pipes.dispatch(&mut pass, &bg, "k2_cand_gate", n, 1);
            // K4 mix + publish
            self.pipes.dispatch(&mut pass, &bg, "k4_mix", n, 64);
            self.pipes.dispatch(&mut pass, &bg, "k4_copy", n, 64);
            // K5 readout (a → b(mx) → b(zsum) → e → c → d)
            self.pipes.dispatch(&mut pass, &bg, "k5_a_rows", VOCAB as u32, 1);
            self.pipes.dispatch(&mut pass, &bg, "k5_b_softmax", 1, 1); // mode 0: mx
            // re-dispatch K5b with mode 1 (zsum): the mode uniform is SHARED — the
            // single bind group carries ONE uniform, so the zsum pass is its own
            // kernel slot reusing the SAME uniform but a second dispatch with the
            // mode word updated between passes is impossible batched — see the
            // mode-split below (k5b_zsum is a separate kernel; documented).
            self.pipes.dispatch(&mut pass, &bg, "k5_b_zsum", 1, 1);
            self.pipes.dispatch(&mut pass, &bg, "k5_e_p", VOCAB as u32, 64);
            self.pipes.dispatch(&mut pass, &bg, "k5_c_resid", VOCAB as u32, 64);
            self.pipes.dispatch(&mut pass, &bg, "k5_d_mfreq", 1, 1);
            // K6 grad core (F1 ROW-COVERAGE LAW): max(n, 256) lanes — the kernel's
            // lanes 0..n−1 are the CORE rows (r = lane, direct routing: one lane per
            // row, the single-writer idiom) and lanes 0..255 the readout rows; the
            // reviewed constant-VOCAB=256 dispatch left core rows ≥ 256 at STALE
            // per-token gradients at n > 256 while k7_adam_core ran full CORE_LEN
            // lanes (silent mis-training at config-#1 n=512; all B1 pins ran at
            // n ≤ 32 so nothing caught it). The go branch is guarded to the
            // first-256 slots as before (G-T12's w_out pin).
            self.pipes.dispatch(&mut pass, &bg, "k6_delta", n, 1);
            self.pipes.dispatch(&mut pass, &bg, "k6_gc_gg_go", n.max(VOCAB as u32), 64);
            // K7 Adam (out then core — FULL CORE_LEN lanes; see the F1 header note)
            self.pipes.dispatch(
                &mut pass,
                &bg,
                "k7_adam_out",
                (VOCAB * self.n + VOCAB) as u32,
                64,
            );
            self.pipes.dispatch(&mut pass, &bg, "k7_adam_core", crate::engine::CORE_LEN(self.n) as u32, 64);
            // K7c draw prefix (single lane; law order; total into rb[264])
            self.pipes.dispatch(&mut pass, &bg, "k7c_draw_prefix", 1, 1);
            // K8 writeback per family (R0) or R1/R2 batch kernels
            self.dispatch_writeback(&mut pass, &bg);
            // repair-f2-tail: runs BEFORE K9 — it folds the K8b R1/R2 actual-consumed
            // totals (F4, chg[8..12]) INTO rb[264], and K9's state band base IS
            // rb[264] (the params' true consumed total: the CPU's state draws start
            // after ALL param draws — the tail makes that true on device). It also
            // copies the 7 per-family changed-BYTE counters (F2) — both K8 sets are
            // complete by now (the K9 kernels touch neither chg set). K9 then writes
            // rb[263] (e_state) + rb[265] (its own ACTUAL state-tail count).
            self.pipes.dispatch(&mut pass, &bg, "repair_f2_tail", 1, 1);
            // K9 state (only when state rung != fp32): the stream is law-filled by K9
            // itself from h_buf == h_new (k4_copy publishes h_buf ← h_next BEFORE the
            // K8/K9 tail, so K9's h_buf reads are the CPU's store_state source
            // exec.h = h_new — no host preload needed).
            match self.state {
                StateMatter::Fp32 => {}
                StateMatter::Fp16Sr => {
                    self.pipes.dispatch(&mut pass, &bg, "k9_state_f16", 1, 1);
                }
                StateMatter::Int8Sr => {
                    self.pipes.dispatch(&mut pass, &bg, "k9_state_i8", 1, 1);
                }
            }
            self.state_valid = self.state != StateMatter::Fp32;
            // K10 inst: m_freq++ is k5_d_mfreq (already dispatched); chg readback below.
            let _ = wg1;
        }
        self.gpu.queue.submit(Some(enc.finish()));
        // ---- 4) readbacks (poll(Wait) via A1's read_words)
        let rb = pollster::block_on(self.gpu.read_words(&self.b_rb, self.rb_words));
        let chg: Vec<u32> = rb[256..263].to_vec();
        let estate = f32::from_bits(rb[263]);
        let wb_total = rb[264];
        let state_draws = rb[265];
        let p_bits: Vec<u32> = rb[..256].to_vec();
        // CE HOST-side from p (contract law): ce = −ln(max(p[y], f32::EPSILON))
        let p_y = f32::from_bits(p_bits[x_t1 as usize]);
        let ce = -(p_y.max(f32::EPSILON)).ln();
        // ---- 5) host mirror bookkeeping (draw law + Exec scalars)
        let consumed = u64::from(wb_total) + u64::from(state_draws);
        // the HOST ChaCha8 mirror advances EXACTLY by the consumed window (skip_words
        // law, pinned in u::tests::skip_words_equals_plain_loop) — self.rng IS the
        // mirror the caller's rng tracks (same key, same position).
        self.rng.skip_words(consumed);
        self.stream_pos = self.rng.true_draws();
        // writeback counters (P2 instrumentation)
        let chg_sum: u64 = chg.iter().map(|&v| u64::from(v)).sum();
        self.wb_writes += self.params_count;
        self.wb_changes += chg_sum;
        // e_state EMA (0.999 decay, §4.4) — host-authority at the boundary
        let rel = if self.state == StateMatter::Fp32 { 0.0 } else { estate };
        self.e_state_ema = if step_index == 0 || self.e_state_ema.is_nan() {
            rel
        } else {
            0.999 * self.e_state_ema + 0.001 * rel
        };
        // m_freq host mirror is buffer-authority (atomicAdd device-side); read on sync.
        self.sync_host_scratch();
        ce
    }

    /// K8 dispatch plan: R0 → parallel row kernels; R1/R2 → batch SINGLE-LANE family
    /// kernels for the core matrices (b/b_out stay fp16 = row kernels ALWAYS) + out.
    fn dispatch_writeback(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup) {        let n = self.n as u32;
        match self.rung {
            Rung::R0 => {
                self.pipes.dispatch(pass, bg, "k8_wb_hv", n, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_ina", n, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_hh", n, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_hha", n, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_out", VOCAB as u32, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_b", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_bout", 1, 1);
            }
            Rung::R1 | Rung::R2 => {
                // the out family + biases stay R0/fp16 (§2.1 law)
                self.pipes.dispatch(pass, bg, "k8_wb_out", VOCAB as u32, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_b", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_bout", 1, 1);
                // F4 (repair-wave-2 fix, latent): R1 AND R2 dispatch the SAME batch
                // kernels — k8_wb_*_r1r2 carries BOTH rung branches (R1 = the
                // zero-slab/draw law; R2 = the D-twn ZERO-draw law, band slots
                // unreferenced) and the former inner `_ => unreachable!()` was a
                // real panic path on a legal --force-rung R2.
                self.pipes.dispatch(pass, bg, "k8_wb_hv_r1r2", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_ina_r1r2", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_hh_r1r2", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_hha_r1r2", 1, 1);
            }
        }
    }

    /// Read back the device-authority scalars the host mirrors (h, d buffers, m_freq).
    fn sync_host_scratch(&mut self) {
        let hw = pollster::block_on(self.gpu.read_words(&self.b_h, self.n));
        self.h_host = hw.iter().map(|&w| f32::from_bits(w)).collect();
        let dw = pollster::block_on(self.gpu.read_words(&self.b_dact, self.n));
        self.dact_host = dw.iter().map(|&w| f32::from_bits(w)).collect();
        let dw2 = pollster::block_on(self.gpu.read_words(&self.b_dgate, self.n));
        self.dgate_host = dw2.iter().map(|&w| f32::from_bits(w)).collect();
        let dw3 = pollster::block_on(self.gpu.read_words(&self.b_dout, VOCAB));
        self.dout_host = dw3.iter().map(|&w| f32::from_bits(w)).collect();
        let mf = pollster::block_on(self.gpu.read_words(&self.b_mfreq, VOCAB));
        self.mfreq_host = mf.iter().map(|&w| w as i32).collect();
    }

    // =======================================================================
    // G-T13 (batched GPU train stream): the DEFERRED + BATCHED per-step drivers.
    // The primitive engine_step_gpu above is UNTOUCHED (gpu_batch=0's exact path);
    // everything below is additive and only reached at gpu_batch ≥ 1.
    // =======================================================================

    /// The G13 batched uniform-table row for step i of a batch: the FULL Uni words
    /// of that step (U_N/U_SLAB/run state/etas/U_SOFTCAP are batch-CONSTANT — the
    /// host honestly recomputes per row anyway; U_XT/U_XT1/U_GAMMA are per-step;
    /// U_BC1/U_BC2 are per-STEP (the powi t = the step's global index, exactly the
    /// primitive's law); U_K0 re-computed per row (the boundary state_valid at row
    /// 0, K9's law-fill at rows ≥ 1 — see uni_table_words). `t_abs` = the step's
    /// 1-based global index; `log_row` = the slab row the step's rb lands in
    /// (uni.p16). (The doc header above names the frozen design's per-row plan; the
    /// batched driver realizes it via uni_table_words below, the deferred driver
    /// via its inline uni_words call.)
    #[allow(dead_code)]
    const G13_PER_ROW_UNI_DOC: () = ();

    /// The whole B×64-word Uni TABLE for a batch (written ONCE per batch into
    /// b_uni; dispatch i selects row i via the +dyn offset). Rows carry the
    /// batch-CONSTANT fields honestly recomputed + the per-step U_XT/U_XT1/
    /// U_GAMMA/U_BC1/U_BC2/U_K0 exactly as the primitive would inject them.
    #[allow(clippy::too_many_arguments)]
    pub fn uni_table_words(
        &self,
        softcap: bool,
        eta_core: f32,
        eta_out_factor: f32,
        x_tokens: &[u8],
        y_tokens: &[u8],
        first_abs: u64,
        rng_count: u32,
        key: [u32; 8],
        state_valid_at_batch_start: bool,
    ) -> Vec<u32> {
        let rows = x_tokens.len();
        let mut out = vec![0u32; rows * UNI_ROW_WORDS];
        for i in 0..rows {
            let bc1 = 1.0 - ADAM_B1.powi((first_abs + i as u64) as i32);
            let bc2 = 1.0 - ADAM_B2.powi((first_abs + i as u64) as i32);
            // K0 law PER ROW, mirroring the primitive's per-step semantics EXACTLY:
            // row 0 sees the BOUNDARY state_valid; rows ≥ 1 see K9's law-fill.
            let k0_load: u32 = match self.state {
                StateMatter::Fp32 => 0,
                _ if i == 0 => u32::from(state_valid_at_batch_start),
                _ => 1,
            };
            let row = self.uni_words(
                softcap,
                eta_core,
                eta_out_factor,
                bc1,
                bc2,
                x_tokens[i],
                y_tokens[i],
                k0_load,
                Some((rng_count, key, i as u32)),
            );
            out[i * UNI_ROW_WORDS..(i + 1) * UNI_ROW_WORDS].copy_from_slice(&row);
        }
        out
    }

    /// G13 DEFERRED per-step driver (gpu_batch == 1): the per-step encoder of the
    /// primitive (engine_step_gpu) with NO host zeroing and NO readbacks — the
    /// additive kernels do the zeroing (k_zero) and the folded rng (k_rng_folded,
    /// cursor-driven); the per-step log row (k_cursor_log) records the step's rb so
    /// the batch boundary readbacks the WHOLE 272-word row and the host replays the
    /// primitive's bookkeeping EXACTLY (the same arithmetic in the same order).
    /// The submission count is IDENTICAL to the primitive's (1/step) — the per-STEP
    /// readback storm (6 host-queue syncs) is what disappears: readbacks amortize
    /// at the batch boundary (the caller: flush_deferred every k tokens or at a
    /// boundary).
    #[allow(clippy::too_many_arguments)]
    pub fn engine_step_deferred(
        &mut self,
        rule: WritebackRule,
        softcap: bool,
        eta_core: f32,
        eta_out_factor: f32,
        x_t: u8,
        x_t1: u8,
        step_index: u64,
        log_row: u32,
        rng_count: u32,
    ) {
        assert!(
            rule == WritebackRule::SR,
            "gpu engine_step: rule==RN is rejected on the GPU v1 path (contract §4 K8); route the RN arm CPU-side (engine::engine_step)"
        );
        // F3 stream-ceiling chokepoint (c) — the folded-RNG driver's lookahead: each
        // call IS one deferred row (rows = 1; the caller's flush loop drives the
        // steps one at a time), so want = 1·cap with cap = params_count + n
        // (the per-step window cap; win = min(⌈cap/16⌉·16, cap) ≤ cap), checked
        // against the step's starting cursor (= the host mirror's true_draws,
        // rb[271] by the reseat law) — the device-cursor advance is covered by
        // construction (the step's add only moves the cursor inside the
        // already-lawful window budget).
        ensure_stream_window(self.rng.true_draws(), self.params_count + self.n as u64);
        // G13: NO self.sync_rng_mirror() — k_rng_folded IS the window generator
        // (draw_start = the device cursor rb[271]; count from uni.p6).
        // k0 law (mirrors the primitive's): fresh-promotion copy vs dequant, from the
        // BOUNDARY-authority state_valid (promotion only at boundaries).
        let k0_load: u32 = match self.state {
            StateMatter::Fp32 => 0,
            _ if self.state_valid => 1,
            _ => 0,
        };
        let uni = self.uni_words(
            softcap,
            eta_core,
            eta_out_factor,
            1.0 - ADAM_B1.powi(step_index as i32),
            1.0 - ADAM_B2.powi(step_index as i32),
            x_t,
            x_t1,
            k0_load,
            Some((rng_count, self.key, log_row)),
        );
        self.gpu.queue.write_buffer(&self.b_uni, 0, &bytewise(&uni));
        // D-L-3 (OPT-2): the CACHED bind group (one creation per engine lifetime;
        // the D-L-3 law holds — the 34 resources are the construction-time buffers,
        // written by value each step, never re-created). The step's OWN
        // `state_valid` consumption (the k0 decision above) precedes this bind;
        // the step's TAIL `state_valid` write (the K9 law-fill for the NEXT row)
        // is hoisted ABOVE the cached bind's borrow — the same value consumed by
        // the same next row (the deferred rows run in order, one row per call with
        // no mid-row state read; the write is order-invariant WITHIN the call),
        // byte-identical to the pre-wave-L sequence.
        self.state_valid = self.state != StateMatter::Fp32;
        let bg_uni = self.bind_with_g13_cached();
        let n = self.n as u32;
        let mut enc = self.gpu.device.create_command_encoder(
            &wgpu::CommandEncoderDescriptor { label: Some("engine.step.g13") },
        );
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("engine.step.g13.pass"),
                timestamp_writes: None,
            });
            // ---- G13 per-step prelude: k_zero (device zeroing; NO host writes)
            // then the folded rng (cursor-driven). The primitive's host zeroing +
            // K_rng RngPipeline submit are REPLACED by these two dispatches —
            // everything after is byte-for-byte the primitive's kernel plan.
            // k_rng_folded lanes = the window's BLOCK count (the rng.wgsl shape:
            // one invocation per 16-word block; workgroup_size(16)).
            self.pipes.dispatch(&mut pass, &bg_uni, "k_zero", 1, 1);
            let nblocks = u32::try_from(rng_count.div_ceil(16)).unwrap_or(1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k_rng_folded", nblocks, 16);
            // ---- the primitive's kernel plan (UNCHANGED order; uni is per-step)
            if self.state == StateMatter::Int8Sr {
                self.pipes.dispatch(&mut pass, &bg_uni, "k0_h_load_int8", 1, 1);
            } else {
                self.pipes.dispatch(&mut pass, &bg_uni, "k0_h_load", 1, 1);
            }
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_hv", n, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_ina", n, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_hh", n, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_hha", n, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_out", VOCAB as u32, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_b", 1, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_bout", 1, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k2_cand_gate", n, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k4_mix", n, 64);
            self.pipes.dispatch(&mut pass, &bg_uni, "k4_copy", n, 64);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_a_rows", VOCAB as u32, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_b_softmax", 1, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_b_zsum", 1, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_e_p", VOCAB as u32, 64);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_c_resid", VOCAB as u32, 64);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_d_mfreq", 1, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k6_delta", n, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k6_gc_gg_go", n.max(VOCAB as u32), 64);
            self.pipes.dispatch(
                &mut pass,
                &bg_uni,
                "k7_adam_out",
                (VOCAB * self.n + VOCAB) as u32,
                64,
            );
            self.pipes.dispatch(&mut pass, &bg_uni, "k7_adam_core", crate::engine::CORE_LEN(self.n) as u32, 64);
            self.pipes.dispatch(&mut pass, &bg_uni, "k7c_draw_prefix", 1, 1);
            self.dispatch_writeback(&mut pass, &bg_uni);
            self.pipes.dispatch(&mut pass, &bg_uni, "repair_f2_tail", 1, 1);
            match self.state {
                StateMatter::Fp32 => {}
                StateMatter::Fp16Sr => {
                    self.pipes.dispatch(&mut pass, &bg_uni, "k9_state_f16", 1, 1);
                }
                StateMatter::Int8Sr => {
                    self.pipes.dispatch(&mut pass, &bg_uni, "k9_state_i8", 1, 1);
                }
            }
            // (the tail state_valid write lives ABOVE the cached bind — the D-L-3
            // borrow discipline; the K9 law-fill value is unchanged)
            // ---- G13 postlude: the log row (the whole rb → blog row log_row) +
            // the device cursor advance (rb[271] += rb[264] + rb[265]).
            self.pipes.dispatch(&mut pass, &bg_uni, "k_cursor_log", 1, 1);
        }
        self.gpu.queue.submit(Some(enc.finish()));
        // NO readbacks — the step's instruments are the LOG ROW the boundary reads
        // (the primitive's readback law is amortized; engine_step_deferred returns
        // nothing — the caller's replay reads the row).
    }

    /// G13 BATCH boundary: ONE staging readback of the log slab rows 0..count
    /// (the whole 272-word row per step), then the host REPLAYS the primitive's
    /// exact per-step arithmetic in order: consumed → self.rng.skip_words;
    /// chg[7] → wb counters; rb[263] rel → the e_state EMA law; the CE from the
    /// p_bits row (the CALLER computes the CE from the replayed p row — here the
    /// row is returned so the caller's replay owns the order).
    ///
    /// The e_state EMA law needs each step's step_index (the `step_index == 0 or
    /// NaN` fresh-law): `first_abs` = the batch's FIRST step's 1-based global index.
    #[allow(clippy::too_many_arguments)]
    pub fn replay_deferred_rows(
        &mut self,
        start_row: usize,
        rows: usize,
        first_abs: u64,
        y_tokens: &[u8],
        online_instruments: &mut dyn FnMut(usize, f32), // per-step callback (CE)
    ) -> Vec<[u32; LOG_ROW_WORDS]> {
        // ONE persistent-backed staging readback of the used log rows (the reuse
        // path: Gpu::read_staging_words — a grow-once staging buffer kept on Gpu).
        let words = rows * LOG_ROW_WORDS;
        let flat = self
            .gpu
            .read_staging_words(&self.b_blog, (start_row * LOG_ROW_WORDS) as u64, words);
        let log: Vec<[u32; LOG_ROW_WORDS]> = (0..rows)
            .map(|i| {
                let mut r = [0u32; LOG_ROW_WORDS];
                r.copy_from_slice(&flat[i * LOG_ROW_WORDS..(i + 1) * LOG_ROW_WORDS]);
                r
            })
            .collect();
        // e_state EMA law (0.999 decay, §4.4 — the primitive's per-step host law,
        // byte-identical condition: `step_index == 0` (the primitive's exact arm
        // — never taken on the train route where the 1-based index starts at 1)
        // OR the NaN arm; replayed with the step's ABSOLUTE 1-based index):
        let mut k = 0usize;
        while k < rows {
            let row = &log[k];
            let estate = f32::from_bits(row[263]);
            let rel = if self.state == StateMatter::Fp32 { 0.0 } else { estate };
            let step_abs = first_abs + k as u64;
            self.e_state_ema = if step_abs == 0 || self.e_state_ema.is_nan() {
                rel
            } else {
                0.999 * self.e_state_ema + 0.001 * rel
            };
            // the host mirror draw law: consumed = rb[264] + rb[265] EXACTLY as the
            // primitive does per step, and in the same order (before the CE).
            let consumed = u64::from(row[264]) + u64::from(row[265]);
            self.rng.skip_words(consumed);
            self.stream_pos = self.rng.true_draws();
            // wb counters (P2): per-step chg bytes — the SAME arithmetic order.
            let chg_sum: u64 = row[256..263].iter().map(|&v| u64::from(v)).sum();
            self.wb_writes += self.params_count;
            self.wb_changes += chg_sum;
            // the CE (the caller's per-step instrument — trk.step / online series)
            let y = y_tokens[k];
            let p_y = f32::from_bits(row[y as usize]);
            let ce = -(p_y.max(f32::EPSILON)).ln();
            online_instruments(k, ce);
            k += 1;
        }
        log
    }

    /// G13 BATCHED per-step driver (gpu_batch ≥ 2): the WHOLE batch is ONE
    /// encoder/pass/submit. Per-step Uni variation rides DYNAMIC UNIFORM OFFSETS on
    /// binding 32: the caller pre-writes the B × 64-word Uni row table into b_uni
    /// (row i = the step's full Uni words) and every dispatch of step i carries the
    /// dynamic offset row·256 B — each kernel reads `uni` UNCHANGED (the wgpu CORE
    /// feature; the shader-side k_activate copy is impossible: WGSL cannot write a
    /// uniform binding — the documented, naga-clean equivalent of the frozen design's
    /// option (ii)). `pipes_dyn` (EnginePipelinesDyn) is the +dyn pipeline mirror,
    /// built once (the driver builds it lazily on the batched route).
    /// The kernel plan per step is byte-for-byte the deferred/primitive plan:
    /// k_zero → k_rng_folded → [k0 → K1 → K2 → K4 → K5 → K6 → K7 → K7c → K8 → tail
    /// → K9] → k_cursor_log — the ONLY differences from the primitive pass are
    /// (a) the additive prelude/postlude kernels and (b) the +dyn uniform offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn engine_step_batch_dyn(
        &mut self,
        rows: usize,
        rng_count: u32,
        bg: &wgpu::BindGroup,
        pd: &crate::gpu::EnginePipelinesDyn,
    ) {
        // F3 stream-ceiling chokepoint (c) — the batched driver's B-row lookahead:
        // want = rows·cap (cap = params_count + n; win ≤ cap per row) checked ONCE
        // against the batch's starting cursor (= the host mirror's true_draws,
        // rb[271] by the reseat law) BEFORE any dispatch; the per-step device-cursor
        // adds are covered by construction (inside the already-lawful budget). The
        // WGSL u32 add in k_cursor_log that would have wrapped silently is
        // unreachable by construction for lawful runs (see the WGSL k_cursor_log
        // header law).
        ensure_stream_window(
            self.rng.true_draws(),
            rows as u64 * (self.params_count + self.n as u64),
        );
        let n = self.n as u32;
        // the per-chunk submission law (see the loop comment below): passes per
        // submission capped at G13_PASSES_PER_SUBMIT; the queue-order guarantee
        // keeps cross-step sequencing exact.
        const G13_PASSES_PER_SUBMIT: usize = 16;
        let mut chunk_start = 0usize;
        while chunk_start < rows {
            let chunk_end = (chunk_start + G13_PASSES_PER_SUBMIT).min(rows);
            let mut enc = self.gpu.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor { label: Some("engine.batch.g13") },
            );
            let i0 = chunk_start;
            {
                let mut i = i0;
                while i < chunk_end {
                    // the +dyn offset is ABSOLUTE (row i · 256 B in the whole table)
                    let row_off = (i * UNI_WORDS * 4) as u32;
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("engine.batch.g13.step"),
                        timestamp_writes: None,
                    });
                    // ---- per-step prelude (the deferred path's exact shape, offset-selected)
                    pd.dispatch_dyn(&mut pass, bg, "k_zero", 1, 1, row_off);
                    let nblocks = u32::try_from(rng_count.div_ceil(16)).unwrap_or(1);
                    pd.dispatch_dyn(&mut pass, bg, "k_rng_folded", nblocks, 16, row_off);
                    // ---- the primitive's kernel plan (per-row uni via the +dyn offset)
                    if self.state == StateMatter::Int8Sr {
                        pd.dispatch_dyn(&mut pass, bg, "k0_h_load_int8", 1, 1, row_off);
                    } else {
                        pd.dispatch_dyn(&mut pass, bg, "k0_h_load", 1, 1, row_off);
                    }
                pd.dispatch_dyn(&mut pass, bg, "k1_decode_hv", n, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k1_decode_ina", n, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k1_decode_hh", n, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k1_decode_hha", n, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k1_decode_out", VOCAB as u32, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k1_decode_b", 1, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k1_decode_bout", 1, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k2_cand_gate", n, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k4_mix", n, 64, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k4_copy", n, 64, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k5_a_rows", VOCAB as u32, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k5_b_softmax", 1, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k5_b_zsum", 1, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k5_e_p", VOCAB as u32, 64, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k5_c_resid", VOCAB as u32, 64, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k5_d_mfreq", 1, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k6_delta", n, 1, row_off);
                pd.dispatch_dyn(&mut pass, bg, "k6_gc_gg_go", n.max(VOCAB as u32), 64, row_off);
                pd.dispatch_dyn(
                    &mut pass,
                    bg,
                    "k7_adam_out",
                    (VOCAB * self.n + VOCAB) as u32,
                    64,
                    row_off,
                );
                pd.dispatch_dyn(
                    &mut pass,
                    bg,
                    "k7_adam_core",
                    crate::engine::CORE_LEN(self.n) as u32,
                    64,
                    row_off,
                );
                pd.dispatch_dyn(&mut pass, bg, "k7c_draw_prefix", 1, 1, row_off);
                self.dispatch_writeback_dyn(&mut pass, bg, pd, row_off);
                pd.dispatch_dyn(&mut pass, bg, "repair_f2_tail", 1, 1, row_off);
                self.dispatch_state_tail_dyn(&mut pass, bg, pd, row_off);
                self.state_valid = self.state != StateMatter::Fp32;
                // ---- postlude: the log row + the cursor advance (row-selected)
                pd.dispatch_dyn(&mut pass, bg, "k_cursor_log", 1, 1, row_off);
                drop(pass); // END the per-step pass (the radv CS-budget law — see above)
                i += 1;
                }
                // the CHUNK's submission (queue-ordered after every prior chunk)
                self.gpu.queue.submit(Some(enc.finish()));
                chunk_start = chunk_end;
            }
        }
    }

    /// The K8 dispatch plan through the +dyn pipelines (the mirrored primitive plan).
    fn dispatch_writeback_dyn(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        pd: &crate::gpu::EnginePipelinesDyn,
        row_off: u32,
    ) {
        let n = self.n as u32;
        match self.rung {
            Rung::R0 => {
                pd.dispatch_dyn(pass, bg, "k8_wb_hv", n, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_ina", n, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_hh", n, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_hha", n, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_out", VOCAB as u32, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_b", 1, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_bout", 1, 1, row_off);
            }
            Rung::R1 | Rung::R2 => {
                pd.dispatch_dyn(pass, bg, "k8_wb_out", VOCAB as u32, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_b", 1, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_bout", 1, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_hv_r1r2", 1, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_ina_r1r2", 1, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_hh_r1r2", 1, 1, row_off);
                pd.dispatch_dyn(pass, bg, "k8_wb_hha_r1r2", 1, 1, row_off);
            }
        }
    }

    /// The K9 state-tail dispatch (the primitive plan; the driver's state match).
    fn dispatch_state_tail_dyn(
        &mut self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        pd: &crate::gpu::EnginePipelinesDyn,
        row_off: u32,
    ) {
        match self.state {
            StateMatter::Fp32 => {}
            StateMatter::Fp16Sr => {
                pd.dispatch_dyn(pass, bg, "k9_state_f16", 1, 1, row_off);
            }
            StateMatter::Int8Sr => {
                pd.dispatch_dyn(pass, bg, "k9_state_i8", 1, 1, row_off);
            }
        }
    }

    /// Read the device Adam moments as (m, v) host vectors (test/boundary path).
    pub fn read_adam(&self) -> (Vec<f32>, Vec<f32>) {
        let m = pollster::block_on(self.gpu.read_words(&self.b_m, self.mv_words));
        let v = pollster::block_on(self.gpu.read_words(&self.b_v, self.mv_words));
        (
            m.iter().map(|&w| f32::from_bits(w)).collect(),
            v.iter().map(|&w| f32::from_bits(w)).collect(),
        )
    }

    /// Read the raw codes/alpha/state words (tests + sync_to_host).
    pub async fn read_packed_words(&self) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let codes = self.gpu.read_words(&self.b_codes, self.layout.codes_words).await;
        let alpha = self
            .gpu
            .read_words(&self.b_alpha, (self.layout.alpha_bytes + 3) / 4)
            .await;
        let sw = state_words_of(self.n, self.state);
        let state = if sw == 0 {
            Vec::new()
        } else {
            self.gpu.read_words(&self.b_hq, sw).await
        };
        (codes, alpha, state)
    }

    /// Phase C1 (G-T12 event-seam law): load_from_host WITH live moments — a
    /// structural event is train.rs law: the moments CARRY across it (only a
    /// SAVEFILE load zeroes them, §A.2). Restores m/v device-side + mirrors them.
    pub fn load_from_host_carrying_moments(
        &mut self,
        params: &Params,
        exec: &Exec,
        adam: &mut AdamMoments,
    ) {
        self.load_from_host(params, exec, adam);
        self.write_moments(&adam.m, &adam.v);
    }

    /// Phase C1 (G-T10b eval-pause law): RESTORE the in-memory device-authority Adam
    /// moments after a load_from_host (which §A.2-zeroes them for a SAVEFILE load).
    /// An eval pause is load-free: the moments carry across the pause and the paused
    /// stream resumes with them — the §6.2 snapshot semantics on the device side.
    pub fn write_moments(&mut self, m: &[f32], v: &[f32]) {
        debug_assert!(m.len() <= self.mv_words && v.len() <= self.mv_words);
        let mut mw = vec![0u32; self.mv_words];
        for (i, &x) in m.iter().enumerate() {
            mw[i] = x.to_bits();
        }
        let mut vw = vec![0u32; self.mv_words];
        for (i, &x) in v.iter().enumerate() {
            vw[i] = x.to_bits();
        }
        self.gpu.queue.write_buffer(&self.b_m, 0, &bytewise(&mw));
        self.gpu.queue.write_buffer(&self.b_v, 0, &bytewise(&vw));
    }
}

/// u32 words → LE bytes (queue.write_buffer payload).
pub fn bytewise(words: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(words.len() * 4);
    for w in words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

fn min_u64(a: u64, b: u64) -> u64 {
    if a < b {
        a
    } else {
        b
    }
}
// ---------------------------------------------------------------------------
// sync_to_host / load_from_host (G-T10/G-T12 byte law) + the WTensor rehydrate.
// ---------------------------------------------------------------------------

/// Rehydrate ONE WTensor row from its CPU byte stream slice (codes + alpha bytes at
/// the rung's byte geometry) — THE GPU_PORT_CONTRACT §1 law: the unpack byte streams
/// ARE the CPU streams; matter codes/alpha are set DIRECTLY (no fp32 detour).
fn rehydrate_wtensor(
    t: &mut crate::matter::WTensor,
    codes_bytes: &[u8],
    alpha_bytes: &[u8],
    codes_at: &mut usize,
    alpha_at: &mut usize,
) {
    let rl = t.row_code_len();
    for r in 0..t.rows {
        t.codes[r * rl..(r + 1) * rl].copy_from_slice(&codes_bytes[*codes_at + r * rl..*codes_at + (r + 1) * rl]);
    }
    *codes_at += t.rows * rl;
    let nslab = t.nslab;
    for r in 0..t.rows {
        t.alpha[r * nslab..(r + 1) * nslab]
            .copy_from_slice(&alpha_bytes[*alpha_at + r * nslab..*alpha_at + (r + 1) * nslab]);
    }
    *alpha_at += t.rows * nslab;
}

impl GpuEngine {
    /// Unpack → Params + Exec rehydration at the boundary (buffer authority → host).
    /// The unpack byte streams are the CPU streams (pack.rs law): codes go DIRECTLY
    /// into the tensors' code/alpha lattices, NOT through any fp32 writeback.
    pub fn sync_to_host(&mut self, adam: &mut AdamMoments) -> (Params, Exec) {
        // ensure device→host mirrors are fresh (h/d readbacks)
        self.sync_host_scratch();
        // Adam moments (buffer authority; m/v are GPU-resident, read at the boundary)
        let (m, v) = self.read_adam();
        adam.m = m;
        adam.v = v;
        // Q-codes: readback + unpack + rehydrate
        let (codes_w, alpha_w, state_w) =
            pollster::block_on(self.read_packed_words());
        let (codes_bytes, alpha_bytes, state_bytes) = unpack_param_bytes(
            &self.layout,
            &codes_w,
            &alpha_w,
            self.state,
            &state_w,
            self.n,
        );
        let mut params = self.make_params_shells();
        let mut ca = 0usize;
        let mut aa = 0usize;
        rehydrate_wtensor(&mut params.w_hv, &codes_bytes, &alpha_bytes, &mut ca, &mut aa);
        rehydrate_wtensor(&mut params.w_ina, &codes_bytes, &alpha_bytes, &mut ca, &mut aa);
        rehydrate_wtensor(&mut params.w_hh, &codes_bytes, &alpha_bytes, &mut ca, &mut aa);
        rehydrate_wtensor(&mut params.w_hha, &codes_bytes, &alpha_bytes, &mut ca, &mut aa);
        rehydrate_wtensor(&mut params.w_out, &codes_bytes, &alpha_bytes, &mut ca, &mut aa);
        // b (n) then b_out (256) fp16 streams (2 B LE per code → u16s)
        let b_codes = &codes_bytes[ca..ca + self.n * 2];
        for (i, c) in b_codes.chunks(2).enumerate() {
            params.b[i] = u16::from_le_bytes([c[0], c[1]]);
        }
        ca += self.n * 2;
        let bo_codes = &codes_bytes[ca..ca + VOCAB * 2];
        for (i, c) in bo_codes.chunks(2).enumerate() {
            params.b_out[i] = u16::from_le_bytes([c[0], c[1]]);
        }
        // exec: h (fp32 mirror), h_q (state bytes, CPU stream — unpacked exactly)
        let mut exec = self.make_exec_shells();
        exec.h = self.h_host.clone();
        exec.h_q = state_bytes;
        exec.d_act = self.dact_host.clone();
        exec.d_gate = self.dgate_host.clone();
        exec.d_out = self.dout_host.clone();
        exec.e_state_ema = self.e_state_ema;
        exec.wb_writes = self.wb_writes;
        exec.wb_changes = self.wb_changes;
        exec.m_freq = self.mfreq_host.clone();
        (params, exec)
    }

    /// Restore path (§A.2 contract): params/exec (incl. h_q + EMAs) → device buffers.
    /// Moments are NOT persisted: m = v = 0 (load_moments_are_zeroed law).
    pub fn load_from_host(&mut self, params: &Params, exec: &Exec, adam: &mut AdamMoments) {
        debug_assert_eq!(params.nh, self.n, "load: model geometry must match the device state");
        debug_assert_eq!(exec.state, self.state, "load: state rung must match (run transitions CPU-side at the boundary)");
        let (packed, layout) = pack_params(params, exec.state, &exec.h_q);
        self.packed = packed.clone();
        self.layout = layout;
        // rewrite the matter buffers directly from the packed words
        self.gpu.queue.write_buffer(&self.b_codes, 0, &bytewise(&packed.codes));
        self.gpu.queue.write_buffer(&self.b_alpha, 0, &bytewise(&packed.alpha));
        if !packed.state.is_empty() {
            // the load's state stream ALWAYS fits the device hqw buffer: state_words_of
            // sizes the buffer by the STATE RUNG geometry, and load's rung must equal
            // self.state (the debug_assert above; a rung change is a CPU-side
            // transition handled through promote/demote + the rung-change repack in
            // apply_posture/step_at — never a raw load of a foreign stream).
            debug_assert!(
                packed.state.len() <= self.b_hq.size() as usize / 4,
                "load: state stream must fit the device hqw buffer"
            );
            self.gpu.queue.write_buffer(&self.b_hq, 0, &bytewise(&packed.state));
        }
        // h fp32 + d buffers + counters
        let h_bits: Vec<u32> = exec.h.iter().map(|v| v.to_bits()).collect();
        self.gpu.queue.write_buffer(&self.b_h, 0, &bytewise(&h_bits));
        let da: Vec<u32> = exec.d_act.iter().map(|v| v.to_bits()).collect();
        let dg: Vec<u32> = exec.d_gate.iter().map(|v| v.to_bits()).collect();
        let doto: Vec<u32> = exec.d_out.iter().map(|v| v.to_bits()).collect();
        self.gpu.queue.write_buffer(&self.b_dact, 0, &bytewise(&da));
        self.gpu.queue.write_buffer(&self.b_dgate, 0, &bytewise(&dg));
        self.gpu.queue.write_buffer(&self.b_dout, 0, &bytewise(&doto));
        let mf: Vec<u32> = exec.m_freq.iter().map(|&v| v as i32 as u32).collect();
        self.gpu.queue.write_buffer(&self.b_mfreq, 0, &bytewise(&mf));
        // F2: zero the WHOLE 12-word counter buffer (changed-BYTE + actual-consumed)
        self.gpu.queue.write_buffer(&self.b_chg, 0, &bytewise(&vec![0u32; CHG_WORDS]));
        // moments m = v = 0 (§A.2: never persisted)
        let zero_m = vec![0u32; self.mv_words];
        self.gpu.queue.write_buffer(&self.b_m, 0, &bytewise(&zero_m));
        self.gpu.queue.write_buffer(&self.b_v, 0, &bytewise(&zero_m));
        adam.m = vec![0.0; adam.m.len()];
        adam.v = vec![0.0; adam.v.len()];
        // host mirrors
        self.h_host = exec.h.clone();
        self.dact_host = exec.d_act.clone();
        self.dgate_host = exec.d_gate.clone();
        self.dout_host = exec.d_out.clone();
        self.e_state_ema = exec.e_state_ema;
        self.wb_writes = exec.wb_writes;
        self.wb_changes = exec.wb_changes;
        self.mfreq_host = exec.m_freq.clone();
        // Phase C1 state-stream validity mirror: the boundary load carries an h_q
        // stream exactly when the CPU run stored one at the rung (promote_state
        // clears h_q; store_state fills it) — K0's fresh-promotion copy law reads it.
        self.state_valid = !exec.h_q.is_empty();
        // G-T13 CURSOR RESEAT (the structural-event seam + every load path):
        // load_from_host is called from the train loop right after the mirror is
        // re-seated from the post-event stream (train_stream's `ge.rng = …
        // restore_from(ev_key, rng_ev.*)` block) — the device cursor must equal the
        // host mirror's true_draws (the post-event learning position), or the next
        // batched step's folded rng continues the stream from a stale position.
        self.write_device_cursor(self.rng.true_draws());
    }

    /// RNG mirror seeding for load/restore paths (§A.2: the ChaCha8 state is host-side
    /// by law; the GpuEngine mirror is restorable from the caller's snapshot state —
    /// (key, stream_pos) with stream_pos = the TRUE draw count (u::true_draws law)).
    pub fn set_rng_mirror(&mut self, key: [u32; 8], stream_pos: u64) {
        self.key = key;
        self.stream_pos = stream_pos;
        self.rng = ChaCha8::new(key, 0);
        self.rng.skip_words(stream_pos);
        self.sync_rng_mirror();
        // G-T13 CURSOR RESEAT (the eval GpuBoundarySnap restore seam — this fn is
        // that seam's mirror re-seat): the device cursor follows the host mirror.
        self.write_device_cursor(self.rng.true_draws());
    }

    fn make_params_shells(&self) -> Params {
        let n = self.n;
        Params {
            nh: n,
            slab: self.slab,
            w_hv: crate::matter::WTensor::new(n, VOCAB, self.slab, self.rung),
            w_hh: crate::matter::WTensor::new(n, n, self.slab, self.rung),
            w_ina: crate::matter::WTensor::new(n, VOCAB, self.slab, self.rung),
            w_hha: crate::matter::WTensor::new(n, n, self.slab, self.rung),
            w_out: crate::matter::WTensor::new(VOCAB, n, self.slab, Rung::R0),
            b: vec![0u16; n],
            b_out: vec![0u16; VOCAB],
            young: None, // §5.4 (wave H2): the GPU shells never arm the young law (D-VY-11)
        }
    }

    fn make_exec_shells(&self) -> Exec {
        // F3 (review major): the boundary Exec carries the HOST-AUTHORITY structural
        // trackers (age/cooldown/mask_h/interrupts + eval_shift) — TrackExec::merge
        // restores them into the boundary sync output (gpu/train.rs law); the fresh
        // shells carry them UNTIL merge overwrites, and a DEFAULT shell is a
        // ZERO-TRACKER state (age 0 ⇒ A_MIN never satisfiable; mask all-true) that
        // the merge MUST overwrite before the shells are used.
        let mut e = Exec::new(self.n, self.eval_shift_host);
        e.state = self.state;
        e
    }
}
// ---------------------------------------------------------------------------
// Phase B1 tests (contract §5): always-on pins + adapter-bound parity pins.
// All GPU tests skip-graceful adapterless; TEEN6_REQUIRE_GPU=1 turns skip → fail.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::Rung;
    use crate::model::{AdamMoments, Exec, Params};
    use crate::u::{ChaCha8, SplitMix64};

    /// Adapterless skip helper (contract §5; teen5 precedent): TEEN6_REQUIRE_GPU=1
    /// turns the skip into a HARD failure.
    pub(crate) fn gpu_or_skip() -> Option<Gpu> {
        match pollster::block_on(Gpu::try_new()) {
            Some(g) => Some(g),
            None => {
                if std::env::var("TEEN6_REQUIRE_GPU").is_ok() {
                    panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5)");
                }
                eprintln!("gpu: no adapter; skipping (contract §5 skip path)");
                None
            }
        }
    }

    /// ALWAYS-ON (CPU-side): the COMPONENT draw laws the device K7c/K9 must mirror —
    /// (a) R2 zero-draw (D-twn), (b) R1 per-scalar slab law (value-blind over
    /// nonzero-alpha slabs), (c) the fp16 exit classes (±0/NaN/±Inf/|w| ≥ 2^16 draw
    /// nothing), (d) the state tail (exactly n draws for an all-nonzero vector;
    /// zero for all-zero). The FULL-step lockstep is asserted GPU-side (G-T2/G-T11).
    #[test]
    fn draws_per_step_cpu_law_table() {
        use crate::matter::WTensor;
        let n = 16usize;
        // (a) R2 TWN: a writeback_row of a LIVE row consumes ZERO draws (D-twn).
        let mut t2 = WTensor::new(2, 64, 8, Rung::R2);
        let w: Vec<f32> = (0..64).map(|j| ((j * 7) % 13) as f32 / 30.0 - 0.2).collect();
        let mut rng = ChaCha8::from_u64_seed(0xD9A7);
        let pos0 = rng.stream_pos();
        t2.writeback_row(0, &w, &mut rng, WritebackRule::SR);
        assert_eq!(rng.stream_pos() - pos0, 0, "R2 TWN law: ZERO draws per row (D-twn)");
        // (b) R1: alpha ≠ 0 slab ⇒ every scalar draws; alpha == 0 slab ⇒ none.
        let mut t1 = WTensor::new(2, 64, 8, Rung::R1);
        let pos1 = rng.stream_pos();
        t1.writeback_row(0, &w, &mut rng, WritebackRule::SR);
        assert_eq!(rng.stream_pos() - pos1, 64, "R1 slab law: alpha ≠ 0 ⇒ 64 scalars draw");
        let mut t1z = WTensor::new(2, 64, 8, Rung::R1);
        let pos1z = rng.stream_pos();
        t1z.writeback_row(0, &vec![0.0f32; 64], &mut rng, WritebackRule::SR);
        assert_eq!(rng.stream_pos() - pos1z, 0, "R1 all-zero slab law: alpha 0 ⇒ no draws");
        // (c) the fp16 exit classes through writeback_vec_f16 (the bias law):
        // all-zero values ⇒ ZERO draws; live values ⇒ one draw per scalar.
        let zeros = vec![0.0f32; 8];
        let mut b1 = vec![0u16; 8];
        let pos2 = rng.stream_pos();
        crate::matter::writeback_vec_f16(&mut b1, &zeros, &mut rng, WritebackRule::SR);
        assert_eq!(rng.stream_pos() - pos2, 0, "fp16 exit class: ±0 consumes no draw");
        let live: Vec<f32> = (0..8).map(|i| 0.001 * (i as f32 + 1.0)).collect();
        let pos3 = rng.stream_pos();
        crate::matter::writeback_vec_f16(&mut b1, &live, &mut rng, WritebackRule::SR);
        assert_eq!(rng.stream_pos() - pos3, 8, "fp16 live class: one draw per scalar");
        // (d) the state tail: an all-nonzero h consumes EXACTLY n draws at Fp16Sr;
        // an all-zero h consumes 0.
        let h_nz: Vec<f32> = (0..n).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let pos4 = rng.stream_pos();
        let _ = crate::state_matter::state_writeback(&h_nz, StateMatter::Fp16Sr, &mut rng);
        assert_eq!(
            rng.stream_pos() - pos4,
            n as u64,
            "state tail law (Fp16Sr): exactly n draws for an all-nonzero h"
        );
        let pos5 = rng.stream_pos();
        let _ = crate::state_matter::state_writeback(&vec![0.0f32; n], StateMatter::Fp16Sr, &mut rng);
        assert_eq!(rng.stream_pos() - pos5, 0, "state tail law: all-zero h consumes 0");
        // int8 state tail: alpha = e4m3(max/127) per slab + floor+Bernoulli per scalar
        // (one draw per scalar over nonzero-alpha slabs — exactly n for the live h).
        let pos6 = rng.stream_pos();
        let _ = crate::state_matter::state_writeback(&h_nz, StateMatter::Int8Sr, &mut rng);
        assert_eq!(
            rng.stream_pos() - pos6,
            n as u64,
            "state tail law (Int8Sr): exactly n draws for an all-nonzero h"
        );
        // (e) sanity: int8/2n byte shapes survive the same stream (existing pins).
    }

    /// G-T1-shaped module smoke (adapter-bound; skip-graceful): the FULL engine
    /// module (codec_lib + engine) compiles AND one engine step drives end-to-end
    /// on the live device (the 37-pipeline construction is the fail-fast compile).
    #[test]
    fn gpu_engine_module_and_step_smoke() {
        let Some(gpu) = gpu_or_skip() else { return };
        let n = 8usize;
        let mut smk = SplitMix64::new(0x570_113);
        let mut p = Params::new(n, 4, Rung::R0, &mut smk);
        p.seed_input_rows(&mut smk, 0.05);
        let e = Exec::new(n, 10);
        let a = AdamMoments::new(crate::model::param_count(n));
        let mut rng = ChaCha8::from_u64_seed(0x1);
        let mut ge = GpuEngine::new(gpu, &p, &e, &a, &mut rng);
        let ce = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 3, 5, 1);
        // sanity: the step's CE must be a sane softmax CE (non-NaN, positive, bounded)
        assert!(ce.is_finite() && ce > 0.0 && ce <= 20.0, "step smoke CE {ce}");
        assert!(ge.rng.true_draws() > 0, "the step consumed draws");
    }

    // -----------------------------------------------------------------------
    // F1 falsifier-turned-pin (review blocker, 2026-12-20): core-gradient ROW
    // COVERAGE at n > 256. The reviewed k6 wrote core outputs ONLY in the
    // `k < uni.n` branch while the driver dispatched VOCAB=256 lanes — at
    // n = 304 the core rows 256..303 kept their STALE per-token gradients and
    // k7_adam_core (full CORE_LEN lanes) consumed them (silent mis-training).
    // Non-vacuity logic (why the pin catches exactly that defect): the pin writes
    // NONZERO w_out codes into the model BEFORE the run (zero-init W_out would give
    // delta ≡ 0 and the stale rows' grads would be 0 = their fresh values — the
    // defect would be invisible), runs at n = 304 > 256, and asserts Adam's core
    // m/v for a row ≥ 256 is NOT the stale-state value: the covered-kernel's
    // fresh grads move m/v within the G-T2 1e-4 tolerance of the CPU's — a
    // stale-grad kernel m/v differs by exactly the two-step Δm/Δv (≫ 1e-4 here).
    // A SECOND step (token pair change) refreshes the grads (the stale rows'
    // m/v must track the NEW grads both steps).
    #[test]
    fn repair_f1_core_grad_row_coverage_n305_two_steps() {
        let Some(gpu) = gpu_or_skip() else { return };
        let n = 305usize; // > 256: the starved-region shape (rows 256..304)
        let mk_params = |seed: u64| -> Params {
            let mut sm = SplitMix64::new(seed);
            let mut p = Params::new(n, 8, Rung::R0, &mut sm);
            p.seed_input_rows(&mut sm, 0.05);
            p
        };
        let (mut params_c, mut params_g) = (mk_params(0xD9A9), mk_params(0xD9A9));
        // F1 non-vacuity: NONZERO w_out both arms — set_f16 RN codes over rows 0..n
        // (row 258 = a STALE REGION row gets a nonzero row; zero-init W_out would
        // make delta ≡ 0 and the stale-row defect undetectable).
        let mut wr = ChaCha8::from_u64_seed(0xF10);
        let mut row = vec![0.0f32; n];
        for r in 0..crate::matter::VOCAB {
            for (j, w) in row.iter_mut().enumerate() {
                *w = ((r * 31 + j * 17) % 61) as f32 / 480.0 - 0.05;
            }
            params_c.w_out.quantize_row(r, &row);
            params_g.w_out.quantize_row(r, &row);
        }
        let _ = &mut wr;
        let rule = WritebackRule::SR;
        let (x1t, x1t1, x2t, x2t1) = (7u8, 11u8, 11u8, 7u8);
        // ---- CPU arm (two steps, fresh Adam both arms at t=1 and t=2)
        let mut exec_c = Exec::new(n, 10);
        let mut adam_c = AdamMoments::new(param_count(n));
        let mut rng_c = ChaCha8::from_u64_seed(0xBEEF);
        let cpu1 = crate::engine::engine_step(
            &mut params_c, &mut exec_c, &mut adam_c, rule, true, 1e-4, 100.0, x1t, x1t1, 1, &mut rng_c,
        );
        let cpu2 = crate::engine::engine_step(
            &mut params_c, &mut exec_c, &mut adam_c, rule, true, 1e-4, 100.0, x2t, x2t1, 2, &mut rng_c,
        );
        let (m1_c, v1_c) = (adam_c.m.clone(), adam_c.v.clone());
        // ---- GPU arm (same two steps)
        let exec_g = Exec::new(n, 10);
        let adam_g = AdamMoments::new(param_count(n));
        let mut rng_key = ChaCha8::from_u64_seed(0xBEEF);
        let mut ge = GpuEngine::new(gpu, &params_g, &exec_g, &adam_g, &mut rng_key);
        let gpu1 = ge.engine_step_gpu(rule, true, 1e-4, 100.0, x1t, x1t1, 1);
        let gpu2 = ge.engine_step_gpu(rule, true, 1e-4, 100.0, x2t, x2t1, 2);
        // CE parity: STEP 1 is the cold G-T2 law (≤ 1e-5 rel); STEP 2 rides the
        // step-1's ≤ 1-local-ulp SR-lattice residuals through the forward (the
        // documented compounding) — assert step 1 at the G-T2 bound and step 2 at a
        // loose sanity bound (its content is asserted precisely by the m/v parity
        // below, the F1 contract-required check).
        for (gpu, cpu, step) in [(gpu1, cpu1, 1usize), (gpu2, cpu2, 2usize)] {
            let rel = (gpu - cpu).abs() / cpu.abs().max(1e-30);
            if step == 1 {
                assert!(rel <= 1e-5, "F1 step-1 CE (G-T2 cold law): gpu={gpu} cpu={cpu} rel={rel:e}");
            } else {
                assert!(rel <= 2e-3, "F1 step-2 CE (compounded-residual sanity): gpu={gpu} cpu={cpu} rel={rel:e}");
            }
        }
        let (m_g, v_g) = ge.read_adam();
        // G-T2 tolerance (max(abs ≤ 1e-4, rel ≤ 1e-4) — the contract's shape)
        let close = |a: f32, b: f32| -> bool {
            let abs = (a - b).abs();
            abs <= 1e-4 || abs / a.abs().max(b.abs()).max(1e-30) <= 1e-4
        };
        // core m/v parity at the STALE-REGION rows (≥ 256) AND a covered row (< 256):
        // engine.rs AdamMoments layout = readout group FIRST, core group AT n_out +
        let n_out = crate::engine::OUT_LEN(n);
        let n256 = n * crate::matter::VOCAB;
        let (o_hv, o_hh, o_ina, o_hha, o_b) =
            (0usize, n256, 2 * n256 + n * n, n256 + n * n, 2 * n256 + 2 * n * n);
        // F8 (review minor): the (1−b1)/(1−b2) EXACT-shape injection — the host
        // injects the CPU's computed (1.0−0.9)/(1.0−0.999) f32 bits via Uni p4/p5 and
        // BOTH k7 kernels consume them (no parse-divergent shader literals). Assert
        // the injected bits vs the CPU-law computed constants AND that the shapes are
        // NOT the nearest-f32 parses of the decimal literals (the 3-ulp delta that
        // motivated F8).
        {
            let uni_words = pollster::block_on(ge.gpu.read_words(&ge.b_uni, crate::gpu::engine::UNI_WORDS));
            let want_b1 = (1.0f32 - 0.9f32).to_bits();
            let want_b2 = (1.0f32 - 0.999f32).to_bits();
            assert_eq!(uni_words[41], want_b1, "F8: Uni.p4 == the CPU-law computed (1−b1) bits");
            assert_eq!(uni_words[42], want_b2, "F8: Uni.p5 == the CPU-law computed (1−b2) bits");
            // the F8 defect shape documented: the parse of "0.1" is NOT the computed shape
            eprintln!(
                "[F8] (1.0−0.9).to_bits = {want_b1}; parse(0.1f32).to_bits = {}; (1.0−0.999).to_bits = {want_b2}; parse(0.001f32).to_bits = {}",
                0.1f32.to_bits(),
                0.001f32.to_bits()
            );
            assert_ne!(want_b1, 0.1f32.to_bits(), "F8 non-vacuity: the parse literal diverges from the computed shape (b1)");
        }
        for &r in [0usize, 64usize, 255usize, 256usize, 258usize, 300usize, 304usize].iter() {
            for (fam_base, fam_col, ri, label) in [
                (o_hv, r * crate::matter::VOCAB, r, "hv"),
                (o_hh, n256 + r * n, r, "hh"),
                (o_ina, 2 * n256 + r * crate::matter::VOCAB, r, "ina"),
                (o_hha, n256 + n * n + r * n, r, "hha"),
            ] {
                let _ = (fam_base, fam_col, ri);
                let slot = n_out + fam_col;
                assert!(
                    close(m_g[slot], m1_c[slot]) && close(v_g[slot], v1_c[slot]),
                    "F1 step-2 core m/v parity [{} @ slot {}]: gpu=({},{}) cpu=({},{})",
                    label, slot, m_g[slot], v_g[slot], m1_c[slot], v1_c[slot]
                );
            }
            // b slot
            let slot = n_out + o_b + r;
            assert!(
                close(m_g[slot], m1_c[slot]) && close(v_g[slot], v1_c[slot]),
                "F1 step-2 core m/v parity [b @ slot {}]: gpu=({},{}) cpu=({},{})",
                slot, m_g[slot], v_g[slot], m1_c[slot], v1_c[slot]
            );
        }
        // the STALE-GRAD non-vacuity: a stale-grad kernel would leave row 256's m/v at
        // the step-1 state (which differs from the CPU's step-2 state by ≫ 1e-4) —
        // the parity asserts above ALREADY exclude it; also assert the w_out (readout)
        // group stayed parity-covered (the G-T12 regression check).
        let gslot = crate::matter::VOCAB * n + 258;
        assert!(close(m_g[gslot], m1_c[gslot]), "F1 readout m parity @ 258 preserved");
    }
}
