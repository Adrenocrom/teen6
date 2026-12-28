use crate::config::{ADAM_B1, ADAM_B2, GAMMA_CAND};
use crate::gpu::pack::{pack_params, unpack_param_bytes, Layout, Packed};
use crate::gpu::{EnginePipelines, Gpu};
use crate::matter::{Rung, WritebackRule, VOCAB};
use crate::model::{param_count, AdamMoments, Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::ChaCha8;

const RB_WORDS: usize = 271 + 1;
pub(crate) const LOG_ROW_WORDS: usize = RB_WORDS;
pub(crate) const UNI_ROW_WORDS: usize = UNI_WORDS;
pub(crate) const LOG_ROWS_CAP: usize = 128;
const CHG_WORDS: usize = 12;

pub fn ensure_stream_window(draw_start: u64, want: u64) {
    if draw_start
        .checked_add(want)
        .map_or(true, |sum| sum >= (1u64 << 32))
    {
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

/// m.1 THE BIAS-CORRECTION SATURATION: `powi` takes an i32 exponent, and a lawful
/// run's step index is unbounded (resume restores t; only the DRAW stream reseats
/// at 2^32). Past 2^31 the bare `as i32` cast wrapped negative and flipped
/// bc1/bc2's sign. Saturating is bit-exact: 0.9^k / 0.999^k underflow to 0.0 in
/// f32 long before i32::MAX, so every lawful value is unchanged.
#[doc(hidden)]
pub fn adam_bias_corrections(step_index: u64) -> (f32, f32) {
    let bc_step = step_index.min(i32::MAX as u64) as i32;
    (1.0 - ADAM_B1.powi(bc_step), 1.0 - ADAM_B2.powi(bc_step))
}

pub struct GpuEngine {
    pub gpu: Gpu,
    pub pipes: EnginePipelines,
    pub layout: Layout,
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
    pub b_grads: wgpu::Buffer,
    pub b_delta: wgpu::Buffer,
    pub b_gc: wgpu::Buffer,
    pub b_gg: wgpu::Buffer,
    pub b_dact: wgpu::Buffer,
    pub b_dgate: wgpu::Buffer,
    pub b_dout: wgpu::Buffer,
    pub b_zlog: wgpu::Buffer,
    pub b_resid: wgpu::Buffer,
    pub b_mbuf: wgpu::Buffer,
    pub b_zero: wgpu::Buffer,
    pub b_rb: wgpu::Buffer,
    pub b_rngd: wgpu::Buffer,
    pub b_pref: wgpu::Buffer,
    pub b_hq: wgpu::Buffer,
    pub b_chg: wgpu::Buffer,
    pub b_mfreq: wgpu::Buffer,
    pub b_uni: wgpu::Buffer,
    pub b_blog: wgpu::Buffer,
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
    pub rng: ChaCha8,
    pub h_host: Vec<f32>,
    pub dact_host: Vec<f32>,
    pub dgate_host: Vec<f32>,
    pub dout_host: Vec<f32>,
    pub e_state_ema: f32,
    pub wb_writes: u64,
    pub wb_changes: u64,
    pub mfreq_host: Vec<i32>,
    pub state_valid: bool,
    pub rng_pipe: crate::gpu::RngPipeline,
    pub eval_shift_host: u32,
    pub log_rows: usize,
    bind_g13_cache: std::cell::OnceCell<wgpu::BindGroup>,
}

const UNI_WORDS: usize = 64;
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
const U_P0: usize = 37;
const U_P1: usize = 38;
const U_P2: usize = 39;
const U_P3: usize = 40;
const U_P4: usize = 41;
const U_P5: usize = 42;
const U_P6: usize = 43;
const U_P7: usize = 44;
const U_P8: usize = 45;
const U_P9: usize = 46;
const U_P10: usize = 47;
const U_P11: usize = 48;
const U_P12: usize = 49;
const U_P13: usize = 50;
const U_P14: usize = 51;
const U_P15: usize = 52;
const U_P16: usize = 53;
const U_P17: usize = 54;

impl GpuEngine {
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
            grads: crate::config::OUT_LEN(n) + crate::config::CORE_LEN(n),
            delta: n,
            gc: n,
            gg: n,
            rb: RB_WORDS,
            chg: CHG_WORDS,
            rngd: pc + n,
            pref: 4 * n + VOCAB + 2,
            log_rows: LOG_ROWS_CAP,
        }
    }

    fn from_params(gpu: Gpu, params: &Params, exec: &Exec, adam: &AdamMoments) -> GpuEngine {
        assert!(
            adam.q8.is_none(),
            "legacy GpuEngine requires fp32 Adam moments (q8 is deep-stack only)"
        );
        let n = params.nh;
        let state = exec.state;
        let (packed, layout) = pack_params(params, state, &exec.h_q);
        let lens = Self::buf_lens(n, params.slab, params.w_hv.rung, state);
        let pipes = EnginePipelines::new(&gpu);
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
        let rngd0 = vec![0u32; lens.rngd];
        let pref0 = vec![0u32; lens.pref];
        let ge = GpuEngine {
            b_codes: gpu.words_buffer(&packed.codes, "e.codes"),
            b_alpha: gpu.words_buffer(
                &{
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
            b_uni: gpu.uniform_words_buffer(&vec![0u32; LOG_ROWS_CAP * UNI_ROW_WORDS], "e.uni"),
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
            state_valid: !exec.h_q.is_empty(),
            eval_shift_host: exec.eval_shift,
            log_rows: lens.log_rows,
            bind_g13_cache: std::cell::OnceCell::new(),
            rng_pipe: crate::gpu::RngPipeline::new(&gpu),
            gpu,
        };
        ge
    }

    pub fn new(
        gpu: Gpu,
        params: &Params,
        exec: &Exec,
        adam: &AdamMoments,
        rng: &mut ChaCha8,
    ) -> GpuEngine {
        let mut ge = Self::from_params(gpu, params, exec, adam);
        ge.rng = ChaCha8::new(rng.key_snapshot(), 0);
        ge.rng
            .restore_from(rng.key_snapshot(), rng.counter(), rng.buf_pos());
        ge.key = ge.rng.key_snapshot();
        ge.stream_pos = ge.rng.true_draws();
        ge.sync_rng_mirror();
        ge.write_device_cursor(ge.stream_pos);
        ge
    }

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

    fn sync_rng_mirror(&self) {
        let cap = (self.params_count + self.n as u64) as u32;
        let nblocks = cap.div_ceil(16);
        let draw_start = self.rng.true_draws();
        let win = (u64::from(nblocks) * 16).min(u64::from(cap));
        let out_buf = &self.b_rngd;
        let pipe = &self.rng_pipe;
        let key = self.key;
        pipe.dispatch(&self.gpu, &key, draw_start, win as u32, out_buf);
    }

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
        // SLICE-SPAN LAW (device-derived, host-checked): per-dispatch workgroups-per-slice
        // S ≤ M where M = the DEVICE's max_compute_workgroups_per_dimension (65 535 on
        // every conformant backend — the CORE-V minimum; no adapter may exceed it). The
        // kernels loop over p1·64 lanes (k7_adam_out/core) / p3·16 blocks (k_rng_folded)
        // per chunk-pass, so n is UNBOUNDED by the dispatch count. S ≤ M+M is lawfully
        // unreachable (M ≥ 65 535). The u32 fit is NOT an `n ≤ 2^29` claim (n = 2^29
        // would make CORE_LEN ≈ 2^59): it rests on the WIDTH GATES (CLI, pre-gate and
        // loader all refuse n > MAX_LAWFUL_NH = 46148) plus the per-pass span bound
        // p1 ≤ M, i.e. span_lanes = p1·64 ≤ 4,194,240. At the frontier
        // n_core = CORE_LEN(46148) = 4,282,949,732, so the loop's first
        // out-of-range u32 index stays below n_core + span_lanes = 4,287,143,972 <
        // 2^32 (a 7,823,324-word margin). At the reviewed scales (n ≤ 1024) the
        // spans equal the old full-width counts — BIT-IDENTICAL lane→scalar mappings.
        let m = self
            .gpu
            .device
            .limits()
            .max_compute_workgroups_per_dimension as u64;
        let n_len = crate::config::CORE_LEN(self.n) as u64;
        let s_adam: u32 = m.min(n_len.div_ceil(64)).max(1) as u32;
        let rng_count = u64::from(g13.map_or(0, |(c, _k, _r)| c));
        let cap_words = self.params_count + self.n as u64;
        // The window's block count: ceil(min(rng_count, cap)/16) — windows ≤ cap (§2 law).
        let window_words = rng_count.min(cap_words);
        let s_rng: u32 = m.min(window_words.div_ceil(16)).max(1) as u32;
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
        u[U_N_CORE] = (crate::config::CORE_LEN(self.n)) as u32;
        u[U_O1] = o1;
        u[U_O2] = o2;
        u[U_O3] = o3;
        u[U_O4] = o4;
        u[U_D_WB_SLOT] = 0;
        u[U_P0] = 0;
        // SLICE-SPAN LAW: p1 = workgroups-per-slice for k7_adam_out/k7_adam_core
        // (span p1·64 LANES — lanes, not workgroups); p3 = the same for k_rng_folded
        // (span p3·16 BLOCKS); p2 stays the retired 0.
        u[U_P1] = s_adam;
        u[U_P2] = 0;
        u[U_P3] = s_rng;
        u[U_P4] = (1.0f32 - ADAM_B1).to_bits();
        u[U_P5] = (1.0f32 - ADAM_B2).to_bits();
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

    #[doc(hidden)]
    pub fn bind_with_g13(&self) -> wgpu::BindGroup {
        self.pipes.bind_group_extra(
            &self.gpu,
            BIND_ORDER.map(|f| f(self)),
            &self.b_uni,
            Some(&self.b_blog),
        )
    }

    fn bind_with_g13_cached(&self) -> &wgpu::BindGroup {
        self.bind_g13_cache.get_or_init(|| self.bind_with_g13())
    }
}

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

pub(crate) fn state_words_of(n: usize, state: StateMatter) -> usize {
    let bytes = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * n,
        StateMatter::Int8Sr => n + (n + 63) / 64,
    };
    (bytes + 3) / 4
}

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

impl GpuEngine {
    fn dispatch_writeback(&self, pass: &mut wgpu::ComputePass<'_>, bg: &wgpu::BindGroup) {
        let n = self.n as u32;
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
                self.pipes.dispatch(pass, bg, "k8_wb_out", VOCAB as u32, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_b", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_bout", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_hv_r1r2", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_ina_r1r2", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_hh_r1r2", 1, 1);
                self.pipes.dispatch(pass, bg, "k8_wb_hha_r1r2", 1, 1);
            }
        }
    }

    fn sync_host_scratch(&mut self) {
        // F-4 batch: 5 sequential readback submit+poll(Wait) round trips → ONE
        // `read_ranges` call (1 encoder/1 submit/1 poll). The vecs are resized
        // and word-filled by the callee; the f32::from_bits / i32 casts after are
        // exactly the old host math (bit-identity).
        let mut h_w: Vec<u32> = Vec::new();
        let mut dact_w: Vec<u32> = Vec::new();
        let mut dgate_w: Vec<u32> = Vec::new();
        let mut dout_w: Vec<u32> = Vec::new();
        let mut mf_w: Vec<u32> = Vec::new();
        self.gpu.read_ranges(&mut [
            (&self.b_h, 0, self.n, &mut h_w),
            (&self.b_dact, 0, self.n, &mut dact_w),
            (&self.b_dgate, 0, self.n, &mut dgate_w),
            (&self.b_dout, 0, VOCAB, &mut dout_w),
            (&self.b_mfreq, 0, VOCAB, &mut mf_w),
        ]);
        self.h_host = h_w.iter().map(|&w| f32::from_bits(w)).collect();
        self.dact_host = dact_w.iter().map(|&w| f32::from_bits(w)).collect();
        self.dgate_host = dgate_w.iter().map(|&w| f32::from_bits(w)).collect();
        self.dout_host = dout_w.iter().map(|&w| f32::from_bits(w)).collect();
        self.mfreq_host = mf_w.iter().map(|&w| w as i32).collect();
    }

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
        ensure_stream_window(self.rng.true_draws(), self.params_count + self.n as u64);
        let k0_load: u32 = match self.state {
            StateMatter::Fp32 => 0,
            _ if self.state_valid => 1,
            _ => 0,
        };
        // m.1 THE BIAS-CORRECTION SATURATION (see adam_bias_corrections): the exponent
        // is clamped before the i32 cast, so a lawful run past 2^31 steps cannot
        // flip bc1/bc2's sign.
        let (bc1, bc2) = adam_bias_corrections(step_index);
        let uni = self.uni_words(
            softcap,
            eta_core,
            eta_out_factor,
            bc1,
            bc2,
            x_t,
            x_t1,
            k0_load,
            Some((rng_count, self.key, log_row)),
        );
        self.gpu.queue.write_buffer(&self.b_uni, 0, &bytewise(&uni));
        self.state_valid = self.state != StateMatter::Fp32;
        let bg_uni = self.bind_with_g13_cached();
        let n = self.n as u32;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine.step.g13"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("engine.step.g13.pass"),
                timestamp_writes: None,
            });
            self.pipes.dispatch(&mut pass, &bg_uni, "k_zero", 1, 1);
            // SLICE-SPAN LAW: the fold's dispatch IS the kernel's own loop — exactly
            // s_rng workgroups × 16 lanes (workgroup_size(16) as today); the window's
            // block count spans chunk-passes INSIDE the kernel (unbounded n).
            let nblocks = u32::try_from(u64::from(rng_count).div_ceil(16)).unwrap_or(1);
            let s_rng = uni[U_P3];
            debug_assert_eq!(
                u64::from(s_rng),
                (nblocks as u64).min(
                    self.gpu.device.limits().max_compute_workgroups_per_dimension as u64
                ).max(1),
                "SLICE-SPAN law: the folded rng's workgroups-per-slice must be the lawful min(M, nblocks) (uni.p3, set in uni_words)"
            );
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k_rng_folded", s_rng * 16, 16);
            if self.state == StateMatter::Int8Sr {
                self.pipes
                    .dispatch(&mut pass, &bg_uni, "k0_h_load_int8", 1, 1);
            } else {
                self.pipes.dispatch(&mut pass, &bg_uni, "k0_h_load", 1, 1);
            }
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k1_decode_hv", n, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k1_decode_ina", n, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k1_decode_hh", n, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k1_decode_hha", n, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k1_decode_out", VOCAB as u32, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k1_decode_b", 1, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k1_decode_bout", 1, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k2_cand_gate", n, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k4_mix", n, 64);
            self.pipes.dispatch(&mut pass, &bg_uni, "k4_copy", n, 64);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k5_a_rows", VOCAB as u32, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k5_b_softmax", 1, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_b_zsum", 1, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k5_e_p", VOCAB as u32, 64);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k5_c_resid", VOCAB as u32, 64);
            self.pipes.dispatch(&mut pass, &bg_uni, "k5_d_mfreq", 1, 1);
            self.pipes.dispatch(&mut pass, &bg_uni, "k6_delta", n, 1);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k6_gc_gg_go", n.max(VOCAB as u32), 64);
            self.pipes.dispatch(
                &mut pass,
                &bg_uni,
                "k7_adam_out",
                (uni[U_P1] as u32) * 64,
                64,
            );
            // SLICE-SPAN LAW (the k7 kernels loop over chunk-passes of S_adam·64 lanes;
            // exactly S_adam = uni.p1 workgroups are dispatched — UNBOUNDED n, wgs = p1
            // ≤ M always). The m/v slot uni.n_out + i is derived from each kernel lane's
            // own i (F1 law holds); at the reviewed scales the first pass covers
            // everything — the OLD dispatch width == S_adam exactly (bit-identity).
            self.pipes.dispatch(
                &mut pass,
                &bg_uni,
                "k7_adam_core",
                (uni[U_P1] as u32) * 64,
                64,
            );
            // F-1 SPLIT (W5): k7c_counts runs ONE lane per pref slot (4n + 258 lanes, 64-wide
            // workgroups) — the per-row count math goes parallel; k7c_prefix keeps the single
            // lane for the law-order inclusive prefix (the pinned serialization). Cross-dispatch
            // storage visibility inside the pass is the established wgpu guarantee this chain
            // already relies on (k7's fresh f_out/f_* writes are read by K7c/K1 next).
            self.pipes.dispatch(
                &mut pass,
                &bg_uni,
                "k7c_counts",
                4 * n + VOCAB as u32 + 2,
                64,
            );
            self.pipes.dispatch(&mut pass, &bg_uni, "k7c_prefix", 1, 1);
            self.dispatch_writeback(&mut pass, &bg_uni);
            self.pipes
                .dispatch(&mut pass, &bg_uni, "repair_f2_tail", 1, 1);
            match self.state {
                StateMatter::Fp32 => {}
                StateMatter::Fp16Sr => {
                    self.pipes
                        .dispatch(&mut pass, &bg_uni, "k9_state_f16", 1, 1);
                }
                StateMatter::Int8Sr => {
                    self.pipes.dispatch(&mut pass, &bg_uni, "k9_state_i8", 1, 1);
                }
            }
            self.pipes
                .dispatch(&mut pass, &bg_uni, "k_cursor_log", 1, 1);
        }
        self.gpu.queue.submit(Some(enc.finish()));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn replay_deferred_rows(
        &mut self,
        start_row: usize,
        rows: usize,
        first_abs: u64,
        y_tokens: &[u8],
        online_instruments: &mut dyn FnMut(usize, f32),
    ) -> Vec<[u32; LOG_ROW_WORDS]> {
        let words = rows * LOG_ROW_WORDS;
        let flat =
            self.gpu
                .read_staging_words(&self.b_blog, (start_row * LOG_ROW_WORDS) as u64, words);
        let log: Vec<[u32; LOG_ROW_WORDS]> = (0..rows)
            .map(|i| {
                let mut r = [0u32; LOG_ROW_WORDS];
                r.copy_from_slice(&flat[i * LOG_ROW_WORDS..(i + 1) * LOG_ROW_WORDS]);
                r
            })
            .collect();
        let mut k = 0usize;
        while k < rows {
            let row = &log[k];
            let estate = f32::from_bits(row[263]);
            let rel = if self.state == StateMatter::Fp32 {
                0.0
            } else {
                estate
            };
            let step_abs = first_abs + k as u64;
            self.e_state_ema = if step_abs == 0 || self.e_state_ema.is_nan() {
                rel
            } else {
                0.999 * self.e_state_ema + 0.001 * rel
            };
            let consumed = u64::from(row[264]) + u64::from(row[265]);
            self.rng.skip_words(consumed);
            self.stream_pos = self.rng.true_draws();
            let chg_sum: u64 = row[256..263].iter().map(|&v| u64::from(v)).sum();
            self.wb_writes += self.params_count;
            self.wb_changes += chg_sum;
            let y = y_tokens[k];
            let p_y = f32::from_bits(row[y as usize]);
            let ce = -(p_y.max(f32::EPSILON)).ln();
            online_instruments(k, ce);
            k += 1;
        }
        log
    }

    pub fn read_adam(&self) -> (Vec<f32>, Vec<f32>) {
        // F-8 chunked batch: m and v (2×mv_words today ≈ 2.2 GiB staging peak
        // next to the resident engine at the frontier) read through ONE
        // `read_ranges` call — internally ≤64 MiB passes over the persistent
        // staging (first-save OOM coin-flip removed); then the identical
        // f32::from_bits host math.
        let mut m_w: Vec<u32> = Vec::new();
        let mut v_w: Vec<u32> = Vec::new();
        self.gpu.read_ranges(&mut [
            (&self.b_m, 0, self.mv_words, &mut m_w),
            (&self.b_v, 0, self.mv_words, &mut v_w),
        ]);
        (
            m_w.iter().map(|&w| f32::from_bits(w)).collect(),
            v_w.iter().map(|&w| f32::from_bits(w)).collect(),
        )
    }

    /// F-4/F-9 — public-API readback for the save path; the async signature is
    /// kept (callers `pollster::block_on` it), the body never awaits: all three
    /// sections ride ONE sync `read_ranges` call (1 encoder/1 submit/1 poll per
    /// pass), identical LE words. `unused_async` pins the now-synchronous body.
    #[allow(clippy::unused_async)]
    pub async fn read_packed_words(&self) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let mut codes_w: Vec<u32> = Vec::new();
        let mut alpha_w: Vec<u32> = Vec::new();
        let mut state_w: Vec<u32> = Vec::new();
        let sw = state_words_of(self.n, self.state);
        self.gpu.read_ranges(&mut [
            (&self.b_codes, 0, self.layout.codes_words, &mut codes_w),
            (
                &self.b_alpha,
                0,
                (self.layout.alpha_bytes + 3) / 4,
                &mut alpha_w,
            ),
            (&self.b_hq, 0, sw, &mut state_w),
        ]);
        (codes_w, alpha_w, state_w)
    }
}

pub fn bytewise(words: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(words.len() * 4);
    for w in words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

fn rehydrate_wtensor(
    t: &mut crate::matter::WTensor,
    codes_bytes: &[u8],
    alpha_bytes: &[u8],
    codes_at: &mut usize,
    alpha_at: &mut usize,
) {
    let rl = t.row_code_len();
    for r in 0..t.rows {
        t.codes[r * rl..(r + 1) * rl]
            .copy_from_slice(&codes_bytes[*codes_at + r * rl..*codes_at + (r + 1) * rl]);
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
    pub fn sync_to_host(&mut self, adam: &mut AdamMoments) -> (Params, Exec) {
        self.sync_host_scratch();
        let (m, v) = self.read_adam();
        adam.m = m;
        adam.v = v;
        adam.q8 = None;
        let (codes_w, alpha_w, state_w) = pollster::block_on(self.read_packed_words());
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
        rehydrate_wtensor(
            &mut params.w_hv,
            &codes_bytes,
            &alpha_bytes,
            &mut ca,
            &mut aa,
        );
        rehydrate_wtensor(
            &mut params.w_ina,
            &codes_bytes,
            &alpha_bytes,
            &mut ca,
            &mut aa,
        );
        rehydrate_wtensor(
            &mut params.w_hh,
            &codes_bytes,
            &alpha_bytes,
            &mut ca,
            &mut aa,
        );
        rehydrate_wtensor(
            &mut params.w_hha,
            &codes_bytes,
            &alpha_bytes,
            &mut ca,
            &mut aa,
        );
        rehydrate_wtensor(
            &mut params.w_out,
            &codes_bytes,
            &alpha_bytes,
            &mut ca,
            &mut aa,
        );
        let b_codes = &codes_bytes[ca..ca + self.n * 2];
        for (i, c) in b_codes.chunks(2).enumerate() {
            params.b[i] = u16::from_le_bytes([c[0], c[1]]);
        }
        ca += self.n * 2;
        let bo_codes = &codes_bytes[ca..ca + VOCAB * 2];
        for (i, c) in bo_codes.chunks(2).enumerate() {
            params.b_out[i] = u16::from_le_bytes([c[0], c[1]]);
        }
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

    pub fn set_rng_mirror(&mut self, key: [u32; 8], stream_pos: u64) {
        self.key = key;
        self.stream_pos = stream_pos;
        self.rng = ChaCha8::new(key, 0);
        self.rng.skip_words(stream_pos);
        self.sync_rng_mirror();
        self.write_device_cursor(self.rng.true_draws());
    }

    fn make_params_shells(&self) -> Params {
        let n = self.n;
        Params {
            nh: n,
            slab: self.slab,
            layers: 1,
            mixed_rungs: false,
            deep: None,
            w_hv: crate::matter::WTensor::new(n, VOCAB, self.slab, self.rung),
            w_hh: crate::matter::WTensor::new(n, n, self.slab, self.rung),
            w_ina: crate::matter::WTensor::new(n, VOCAB, self.slab, self.rung),
            w_hha: crate::matter::WTensor::new(n, n, self.slab, self.rung),
            w_out: crate::matter::WTensor::new(VOCAB, n, self.slab, Rung::R0),
            b: vec![0u16; n],
            b_out: vec![0u16; VOCAB],
        }
    }

    fn make_exec_shells(&self) -> Exec {
        let mut e = Exec::new(self.n, self.eval_shift_host);
        e.state = self.state;
        e
    }
}
