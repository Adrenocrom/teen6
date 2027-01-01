use crate::config::{AdamFormat, ADAM_B1, ADAM_B2, GAMMA_CAND};
use crate::gpu::deep_pack::{self, DeepLayout, DESC_WORDS};
use crate::gpu::{Gpu, RngPipeline};
use crate::matter::VOCAB;
use crate::model::{AdamMoments, DeepParams, Exec, Params, Q8AdamMoments, ADAM_Q8_BLOCK};
use crate::state_matter::StateMatter;
use crate::u::ChaCha8;

pub const DEEP_STORAGE_BUFFERS: u32 = 29;
// LAW (uni budget). 68 words = 0..45 named shared/ssd scalars + 46..66 the
// ssd workspace chain (21 live ssd words: M/G/A/a_t/B/C/X/dD/scratch/S/dY/
// rdb/rdc/rdp/dza + ds-traj + rdx + dzss + dnm + din + dxc) + 67 = the
// item-2 T₀ mirror (cur_chunk_base). Wave B first landed a separate
// conv-backward staging slot, then removed it: k_ssd_bwd_conv re-stages
// dx_normed into the PRE-EXISTING dnm region (the norm consumers' input) —
// zero new backward words, no re-association, the dispatch insert point per
// the item-2 law. The per-head wave
// re-uses rdp for the per-(t,l,i) da-stage and added dza; the trailing slots
// shifted by +1 vs the scalar-gate spine. The static b_ssd buffer is RETIRED:
// slot 4 (b_ssd_a) is a real packed tensor, so the uniform sits at binding 29
// again. Growing further means bumping THIS
// and the uniform min_binding_size (which derives from UNI_WORDS·4) together.
const UNI_WORDS: usize = 68;
const CUR_WORDS: usize = 16;
const STEP_WORDS: usize = 8;

pub struct DeepPipelines {
    pub pipes: Vec<wgpu::ComputePipeline>,
    index: std::collections::HashMap<&'static str, usize>,
    pub bgl: wgpu::BindGroupLayout,
}

impl DeepPipelines {
    pub const ENTRY_POINTS: [&'static str; 80] = [
        "k_init_fwd",
        "k_init_bwd",
        "k_set_step",
        "k_set_step_back",
        "k_set_layer_fwd",
        "k_set_layer_bwd",
        "k_zero",
        "k_decode",
        "k_embed",
        "k_rmsnorm_fwd",
        "k_cell_fwd",
        "k_final_norm",
        "k_logits",
        "k_softmax",
        "k_load_bwd",
        "k_bwd_out",
        "k_bwd_final_norm",
        "k_bwd_cell",
        "k_bwd_grads",
        "k_bwd_dnorm",
        "k_bwd_hstate",
        "k_bwd_norm",
        "k_adam",
        "k_adam_q8",
        "k_writeback",
        "k_state_wb",
        "k_scan_embed",
        "k_scan_norm",
        "k_scan_coeffs",
        "k_scan_set_d",
        "k_scan_step",
        "k_scan_emit",
        "k_scan_commit_state",
        "k_scan_final_norm",
        "k_scan_logits",
        "k_scan_softmax",
        "k_scan_bwd_out",
        "k_scan_bwd_final_norm",
        "k_scan_grad_out_norm",
        "k_scan_grad_wout",
        "k_scan_grad_bout",
        "k_scan_bwd_init",
        "k_scan_bwd_dnorm",
        "k_scan_ds_dq_cache",
        "k_scan_bwd_norm",
        "k_scan_grads",
        "k_scan_grad_bias",
        "k_scan_grad_norm",
        "k_scan_grad_embed",
        "k_ssd_proj_bc",
        "k_ssd_proj_x",
        "k_ssd_proj_a",
        "k_ssd_scan_init",
        "k_ssd_scan_step",
        "k_ssd_scan_emit",
        "k_ssd_g",
        "k_ssd_state_traj",
        "k_ssd_y",
        "k_ssd_layer_next",
        "k_ssd_commit_layer",
        "k_ssd_seed_dy",
        "k_ssd_stash_dy",
        "k_ssd_bwd_layer_init",
        "k_ssd_layer_bwd_next",
        "k_ssd_bwd_ds_traj",
        "k_ssd_bwd_rowsums",
        "k_ssd_bwd_dval",
        "k_ssd_bwd_proj_bc",
        "k_ssd_grad_dwa",
        "k_ssd_grad_dba",
        "k_ssd_bwd_gwbc",
        "k_ssd_bwd_proj_x",
        "k_ssd_bwd_dx",
        "k_ssd_bwd_conv",
        "k_ssd_conv",
        "k_ssd_grad_wconv",
        "k_ssd_ring_commit",
        "k_ssd_bwd_norm",
        "k_ssd_bwd_gnorm",
        "k_ssd_grad_dskip",
    ];

    pub fn new(gpu: &Gpu) -> DeepPipelines {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("deep.module (codec_lib + deep.wgsl)"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                    crate::gpu::shaders::DEEP_MODULE_WGSL,
                )),
            });
        let mut entries = Vec::with_capacity(DEEP_STORAGE_BUFFERS as usize + 1);
        for b in 0..DEEP_STORAGE_BUFFERS {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(4),
                },
                count: None,
            });
        }
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: DEEP_STORAGE_BUFFERS,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new((UNI_WORDS * 4) as u64),
            },
            count: None,
        });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("deep.bgl"),
                entries: &entries,
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("deep.pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let mut pipes = Vec::with_capacity(Self::ENTRY_POINTS.len());
        let mut index = std::collections::HashMap::with_capacity(Self::ENTRY_POINTS.len());
        for entry in Self::ENTRY_POINTS {
            let pipe = gpu
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&layout),
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let prev = index.insert(entry, pipes.len());
            assert!(prev.is_none(), "deep: duplicate ENTRY_POINTS entry {entry}");
            pipes.push(pipe);
        }
        DeepPipelines { pipes, index, bgl }
    }

    pub fn bind_group(
        &self,
        gpu: &Gpu,
        bufs: &[&wgpu::Buffer; DEEP_STORAGE_BUFFERS as usize],
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let mut entries = Vec::with_capacity(DEEP_STORAGE_BUFFERS as usize + 1);
        for (b, buf) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: b as u32,
                resource: buf.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: DEEP_STORAGE_BUFFERS,
            resource: uni.as_entire_binding(),
        });
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("deep.bg"),
            layout: &self.bgl,
            entries: &entries,
        })
    }

    pub fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        name: &str,
        lanes: u32,
        wg: u32,
    ) {
        let idx = match self.index.get(name) {
            Some(&i) => i,
            None => panic!("deep: unknown kernel {name}"),
        };
        pass.set_pipeline(&self.pipes[idx]);
        pass.set_bind_group(0, bg, &[]);
        let wgs = lanes.div_ceil(wg.max(1)).max(1);
        let x = wgs.min(65535);
        let y = wgs.div_ceil(65535);
        pass.dispatch_workgroups(x, y, 1);
    }

    pub fn dispatch_blocks(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        name: &str,
        blocks: u32,
    ) {
        let idx = match self.index.get(name) {
            Some(&i) => i,
            None => panic!("deep: unknown kernel {name}"),
        };
        pass.set_pipeline(&self.pipes[idx]);
        pass.set_bind_group(0, bg, &[]);
        let x = blocks.clamp(1, 65535);
        let y = blocks.div_ceil(65535).max(1);
        pass.dispatch_workgroups(x, y, 1);
    }
}

pub struct DeepGpuEngine {
    pub gpu: Gpu,
    pub pipes: DeepPipelines,
    pub layout: DeepLayout,
    pub b_codes: wgpu::Buffer,
    pub b_alpha: wgpu::Buffer,
    pub b_w: wgpu::Buffer,
    pub b_g: wgpu::Buffer,
    pub b_m: wgpu::Buffer,
    pub b_v: wgpu::Buffer,
    pub b_q8_m: wgpu::Buffer,
    pub b_q8_v: wgpu::Buffer,
    pub b_h_state: wgpu::Buffer,
    pub b_d_hstate: wgpu::Buffer,
    pub b_scratch: wgpu::Buffer,
    pub b_dacts: wgpu::Buffer,
    pub b_acts: wgpu::Buffer,
    pub b_acts2: wgpu::Buffer,
    pub b_out: wgpu::Buffer,
    pub b_rngd: wgpu::Buffer,
    pub b_draw_cursor: wgpu::Buffer,
    pub b_desc: wgpu::Buffer,
    pub b_row_map: wgpu::Buffer,
    pub b_layer_tensors: wgpu::Buffer,
    pub b_misc: wgpu::Buffer,
    pub b_cur: wgpu::Buffer,
    pub b_step_info: wgpu::Buffer,
    pub b_hq: wgpu::Buffer,
    pub b_param_lr: wgpu::Buffer,
    pub b_uni: wgpu::Buffer,
    pub b_scan0: wgpu::Buffer,
    pub b_scan1: wgpu::Buffer,
    pub b_aux: wgpu::Buffer,
    pub b_ssd_ws: wgpu::Buffer,
    pub n: usize,
    pub layers: usize,
    pub chunk: usize,
    pub scan: bool,
    pub ssd: bool,
    pub dstate: usize,
    pub param_count: u64,
    pub adam_format: AdamFormat,
    pub q8_nblocks: usize,
    pub state: StateMatter,
    pub key: [u32; 8],
    pub stream_pos: u64,
    pub rng: ChaCha8,
    pub updates: u64,
    pub e_state_ema: f32,
    pub wb_writes: u64,
    pub wb_changes: u64,
    pub eval_shift_host: u32,
    pub template: DeepParams,
    // item-2: the GLOBAL first-token index T₀ of the next engine chunk
    // (mirrored into uni[67] for the ssd conv/carry kernels; the engine
    // bumps it after every committed chunk).
    cur_chunk_base: u64,
    bind_group: wgpu::BindGroup,
    bind_group_swap: wgpu::BindGroup,
    rng_pipe: RngPipeline,
    rng_key_buf: wgpu::Buffer,
    rng_uni_buf: wgpu::Buffer,
    rng_bg: wgpu::BindGroup,
    rng_wgs: u32,
    pending_ces: Option<Vec<f32>>,
    deferred_c: usize,
}

pub fn state_words_per_layer(spd: bool, n: usize, p: usize) -> usize {
    // LAW (ssd state row, item 2): the per-layer state row is
    // [S (p·n), ring (3·n)] — the last three normed inputs ride the row
    // (savefile::deep_state_words mirrors this). Non-ssd spines stay n.
    if spd {
        p * n + 3 * n
    } else {
        n
    }
}

fn state_words_of(words: usize, state: StateMatter) -> usize {
    let bytes = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * words,
        StateMatter::Int8Sr => words + (words + 63) / 64,
    };
    (bytes + 3) / 4
}

fn state_bytes_of(words: usize, state: StateMatter) -> usize {
    match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * words,
        StateMatter::Int8Sr => words + (words + 63) / 64,
    }
}

fn bytewise(words: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(words.len() * 4);
    for w in words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

/// (Law note) The per-head gate biases are a REAL GPU slot-4 tensor since the
/// resume-identity fix wave: they pack/unpack with deep_pack exactly like
/// d_skip and train through k_decode → k_adam → k_writeback — no separate
/// words snapshot exists anymore (the old BiasWords/layer_bias_words static
/// buffer and the uni-mirror are gone; the uniform sits at binding 29 again).
fn q8_moment_words(scales: &[f32], codes: &[u8], nb: usize) -> Vec<u32> {
    let mut out = vec![0u32; nb * 17];
    for (b, slot) in out.iter_mut().enumerate().take(nb) {
        *slot = scales.get(b).copied().unwrap_or(0.0).to_bits();
    }
    for b in 0..nb {
        for w in 0..16 {
            let mut word = 0u32;
            for j in 0..4 {
                let idx = b * ADAM_Q8_BLOCK + w * 4 + j;
                word |= u32::from(codes.get(idx).copied().unwrap_or(0)) << (8 * j);
            }
            out[nb + b * 16 + w] = word;
        }
    }
    out
}

impl DeepGpuEngine {
    #[allow(clippy::too_many_arguments)]
    fn uni_words(
        &self,
        chunk_now: usize,
        softcap: bool,
        eta_core: f32,
        eta_out: f32,
        bc1: f32,
        bc2: f32,
    ) -> [u32; UNI_WORDS] {
        let n = self.n as u32;
        let l = self.layers as u32;
        let c = chunk_now as u32;
        let cln = c * l * n;
        let mut u = [0u32; UNI_WORDS];
        u[0] = n;
        u[1] = l;
        u[2] = c;
        u[3] = self.param_count as u32;
        u[4] = match self.state {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 1,
            StateMatter::Int8Sr => 2,
        };
        u[5] = softcap as u32;
        u[6] = GAMMA_CAND.to_bits();
        u[7] = crate::eval::DEEP_RMS_EPS.to_bits();
        u[8] = bc1.to_bits();
        u[9] = bc2.to_bits();
        u[10] = eta_core.to_bits();
        u[11] = eta_out.to_bits();
        u[12] = 0;
        u[13] = n;
        u[14] = 2 * n;
        u[15] = 3 * n;
        u[16] = 0;
        u[17] = l * n;
        u[18] = (l + 1) * n;
        u[19] = (l + 2) * n;
        u[20] = (l + 3) * n;
        u[21] = (l + 4) * n;
        u[22] = 0;
        u[23] = cln;
        u[24] = 2 * cln;
        u[25] = 3 * cln;
        u[26] = 4 * cln;
        u[27] = 5 * cln;
        u[28] = 0;
        u[29] = c * l;
        u[30] = c * l + c * n;
        u[31] = c * l + c * n + c;
        u[32] = 0;
        u[33] = 256;
        u[34] = 512;
        u[35] = 768;
        u[36] = state_bytes_of(self.state_words(), self.state) as u32;
        u[37] = self.param_count as u32;
        u[38] = STEP_WORDS as u32;
        u[39] = DESC_WORDS as u32;
        u[40] = (1.0f32 - ADAM_B1).to_bits();
        u[41] = (1.0f32 - ADAM_B2).to_bits();
        u[42] = self.q8_nblocks as u32;
        let p = self.dstate as u32;
        let sw = self.state_words() as u32;
        u[43] = if self.ssd { p } else { 0 };
        u[44] = sw;
        // u[45]: layer_tensors stride (6 on 26/27, 9 on 28 — slot 4 is the
        // b_ssd_a bias tensor and slot 8 the item-2 w_conv tap tensor on the
        // stride-9 per-head map).
        u[45] = if self.ssd { 9 } else { 6 };
        if self.ssd {
            let cc = c * c;
            let clp = c * l * p;
            let cln = c * l * n;
            let ln = l * n;
            let scr = p * n + n + 3 * p + 2;
            // LAW (uni chain fill). The WGSL accessors define the truth —
            // k_ssd_g writes `ssd_off_g` (slot 47: G Gram), k_ssd_scan_emit
            // writes `ssd_off_aa` (48: A_t head-0 staging), `ssd_a_at` reads
            // `ssd_off_a` (49: per-head a_t cache), `ssd_b_at`→50 (B),
            // `ssd_c_at`→51 (C), `ssd_x_at`→52 (X), `dd`→53, `scr`→54,
            // `ssd_s_at`→55 (S traj), `ssd_dy_at`→56 (dY), rdb(57), rdc(58),
            // rdp(59), dza(60), ds(61), rdx(62), dzss(63), dnm(64), din(65).
            // `ssd_off_m` (46) is RETIRED (no M staging on the per-head spine
            // — the recompute-per-head law) and stays 0. Sizes: G(c²),
            // A(c), a_t/B/C(3·clp), X(cln), dD(ln), scr(pn+n+3p+2), S(clp·n),
            // dY(cln), rdb/rdc/rdp/dza(4·clp), ds(clp·n), rdx(cln),
            // dzss(2cl), dnm(cln), din(cln).
            u[46] = 0;                                 // retired M slot
            u[47] = 0;                                 // G (c²)
            u[48] = cc;                                // A_t staging (c)
            u[49] = cc + c;                            // a_t (clp)
            u[50] = cc + c + clp;                      // B (clp)
            u[51] = cc + c + 2 * clp;                  // C (clp)
            u[52] = cc + c + 3 * clp;                  // X (cln)
            u[53] = cc + c + 3 * clp + cln;            // dD (ln)
            u[54] = cc + c + 3 * clp + cln + ln;       // scratch
            u[55] = cc + c + 3 * clp + cln + ln + scr; // S traj (clp·n)
            u[56] = u[55] + clp * n;                   // dY (cln)
            u[57] = u[56] + cln;                       // rdb
            u[58] = u[57] + clp;                       // rdc
            u[59] = u[58] + clp;                       // rdp
            u[60] = u[59] + clp;                       // dza
            u[61] = u[60] + clp;                       // ds (clp·n)
            u[62] = u[61] + clp * n;                   // rdx
            u[63] = u[62] + cln;                       // dzss
            u[64] = u[63] + 2 * c * l;                 // dnm
            u[65] = u[64] + cln;                       // din
            // item-2 conv staging (wave B): x̃ cache (u[66], dxc) — c·l·n
            // words, written by k_ssd_conv and read by the projections,
            // gate, weight-grad accumulators and k_ssd_bwd_conv.
            u[66] = u[65] + cln;                       // dxc (cln)
            // item-2 (wave B): T₀ global-first-token mirror of the chunk
            // (the engine keeps cur[4] — the ssd chunk-base slot — synced
            // from this value; k_ssd_conv's ring reads and
            // k_ssd_grad_wconv's pair-count bookkeeping index with it).
            u[67] = self.cur_chunk_base as u32;
        }
        u
    }

    pub fn state_words(&self) -> usize {
        state_words_per_layer(self.ssd, self.n, self.dstate)
    }

    pub fn total_state_words(&self) -> usize {
        self.layers * self.state_words()
    }

    pub fn rng_cap(&self) -> u64 {
        self.param_count + self.total_state_words() as u64
    }

    pub fn new(
        gpu: Gpu,
        params: &Params,
        exec: &Exec,
        adam: &AdamMoments,
        rng: &mut ChaCha8,
        chunk: usize,
        updates: u64,
    ) -> DeepGpuEngine {
        let deep = &params.deep;
        let n = deep.nh;
        let layers = deep.layers;
        let scan = deep.scan;
        let ssd = deep.ssd;
        let dstate = deep.dstate;
        let chunk = chunk.max(1);
        let (packed, layout): (deep_pack::PackedDeep, DeepLayout) =
            deep_pack::pack_params(deep, exec.state, &exec.h_q_layers);
        let pc = layout.param_count;
        let sw = state_words_per_layer(ssd, n, dstate);
        let state_words = state_words_of(sw, exec.state);
        let adam_format = adam.format();
        let q8_nblocks = Q8AdamMoments::nblocks(pc);
        let (m_words, v_words, q8_m_words, q8_v_words) = match adam_format {
            AdamFormat::Fp32 => {
                let mut m_words = vec![0u32; pc];
                for (i, &v) in adam.m.iter().enumerate().take(pc) {
                    m_words[i] = v.to_bits();
                }
                let mut v_words = vec![0u32; pc];
                for (i, &v) in adam.v.iter().enumerate().take(pc) {
                    v_words[i] = v.to_bits();
                }
                (m_words, v_words, vec![0u32; 1], vec![0u32; 1])
            }
            AdamFormat::Int8 => {
                let (qm, qv) = match &adam.q8 {
                    Some(q8) => (
                        q8_moment_words(&q8.m_scales, &q8.m_codes, q8_nblocks),
                        q8_moment_words(&q8.v_scales, &q8.v_codes, q8_nblocks),
                    ),
                    None => (vec![0u32; q8_nblocks * 17], vec![0u32; q8_nblocks * 17]),
                };
                (vec![0u32; 1], vec![0u32; 1], qm, qv)
            }
        };
        let mut h_state = vec![0.0f32; layers * sw];
        for l in 0..layers {
            if let Some(h) = exec.h_layers.get(l) {
                h_state[l * sw..(l + 1) * sw].copy_from_slice(&h[..sw]);
            }
        }
        let mut param_lr = vec![0u32; pc];
        for t in &layout.tensors {
            if t.lr_out {
                for slot in param_lr
                    .iter_mut()
                    .skip(t.scratch_off)
                    .take(t.rows * t.cols)
                {
                    *slot = 1;
                }
            }
        }
        let mut layer_tensors = Vec::with_capacity(layers * 9);
        for ids in &layout.layer_tensors {
            for &id in ids {
                layer_tensors.push(id as u32);
            }
        }
        // Per-head gate biases ride INSIDE the packed codes blob now (slot 4,
        // a real 1·p R0 tensor): k_decode dequantizes them into the w staging
        // and k_adam/k_writeback train them through the ordinary Adam+SR path.
        // No separate static bias snapshot exists.
        let misc = vec![
            layout.embed_tid as u32,
            layout.out_norm_tid as u32,
            layout.w_out_tid as u32,
            layout.b_out_tid as u32,
        ];
        let pipes = DeepPipelines::new(&gpu);
        let rng_pipe = RngPipeline::new(&gpu);
        let b_codes = gpu.words_buffer(&packed.codes, "d.codes");
        let b_alpha = gpu.words_buffer(&packed.alpha, "d.alpha");
        let b_w = gpu.words_buffer(&vec![0u32; pc], "d.w");
        let b_g = gpu.words_buffer(&vec![0u32; pc], "d.g");
        let b_m = gpu.words_buffer(&m_words, "d.m");
        let b_v = gpu.words_buffer(&v_words, "d.v");
        let b_q8_m = gpu.words_buffer(&q8_m_words, "d.q8_m");
        let b_q8_v = gpu.words_buffer(&q8_v_words, "d.q8_v");
        let b_h_state = gpu.words_buffer(
            &h_state.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "d.h_state",
        );
        let b_d_hstate = gpu.words_buffer(&vec![0u32; layers * sw], "d.d_hstate");
        let b_scratch = gpu.words_buffer(&vec![0u32; 4 * n], "d.scratch");
        let b_dacts = gpu.words_buffer(&vec![0u32; (layers + 5) * n], "d.dacts");
        let b_acts = gpu.words_buffer(&vec![0u32; 6 * chunk * layers * n], "d.acts");
        let b_acts2 = gpu.words_buffer(
            &vec![0u32; chunk * layers + chunk * n + chunk + chunk * VOCAB],
            "d.acts2",
        );
        let b_out = gpu.words_buffer(&vec![0u32; 3 * VOCAB + chunk], "d.out");
        let b_rngd = gpu.words_buffer(&vec![0u32; pc + layers * sw], "d.rngd");
        let b_draw_cursor = gpu.words_buffer(&vec![0u32; 1], "d.draw_cursor");
        let b_desc = gpu.words_buffer(&deep_pack::desc_words(&layout), "d.desc");
        let b_row_map = gpu.words_buffer(&layout.row_map, "d.row_map");
        let b_layer_tensors = gpu.words_buffer(&layer_tensors, "d.layer_tensors");
        let b_misc = gpu.words_buffer(&misc, "d.misc");
        let b_cur = gpu.words_buffer(&vec![0u32; CUR_WORDS], "d.cur");
        let b_step_info = gpu.words_buffer(&vec![0u32; chunk * STEP_WORDS], "d.step_info");
        let b_hq = gpu.words_buffer(
            &{
                let mut s = packed.state.clone();
                s.resize((layers * state_words).max(1), 0);
                s
            },
            "d.hq",
        );
        let b_param_lr = gpu.words_buffer(&param_lr, "d.param_lr");
        let b_uni = gpu.uniform_words_buffer(&vec![0u32; UNI_WORDS], "d.uni");
        let (scan_words, aux_words) = if scan || ssd {
            (4 * chunk * n, chunk * n + chunk * VOCAB)
        } else {
            (1, 1)
        };
        let b_scan0 = gpu.words_buffer(&vec![0u32; scan_words], "d.scan0");
        let b_scan1 = gpu.words_buffer(&vec![0u32; scan_words], "d.scan1");
        let b_aux = gpu.words_buffer(&vec![0u32; aux_words], "d.aux");
        let ssd_ws_words = if ssd {
            let p = dstate;
            let cc = chunk * chunk;
            let clp = chunk * layers * p;
            let cln = chunk * layers * n;
            // ssd workspace (deep_driver pregate mirrors this budget): G(c²)
            // + A_t(c) + a_t/B/C(clp·3) + X(cln) + dD(ln) + scr + 
            // S(clp·n) + dY(cln) + rdb/rdc/rdp/dza(clp·4) + ds(clp·n) +
            // rdx(cln) + dzss(2cl) + dnm(cln) + din(cln) + dxc the item-2 x̃
            // staging (cln) — the recompute-per-head law (no M staging at all;
            // the conv backward re-stages into dnm, so dxc is the one new
            // cln region).
            cc + chunk
                + clp * 7
                + cln * 6
                + chunk * layers * 2
                + layers * n
                + (p * n + n + 3 * p + 2)
                + chunk * layers * p * n * 2
        } else {
            1
        };
        let b_ssd_ws = gpu.words_buffer(&vec![0u32; ssd_ws_words], "d.ssd_ws");
        let bufs: [&wgpu::Buffer; DEEP_STORAGE_BUFFERS as usize] = [
            &b_codes,
            &b_alpha,
            &b_w,
            &b_g,
            &b_m,
            &b_v,
            &b_h_state,
            &b_d_hstate,
            &b_scratch,
            &b_dacts,
            &b_acts,
            &b_acts2,
            &b_out,
            &b_rngd,
            &b_draw_cursor,
            &b_desc,
            &b_row_map,
            &b_layer_tensors,
            &b_misc,
            &b_cur,
            &b_step_info,
            &b_hq,
            &b_param_lr,
            &b_q8_m,
            &b_q8_v,
            &b_scan0,
            &b_scan1,
            &b_aux,
            &b_ssd_ws,
        ];
        let bind_group_bg = pipes.bind_group(&gpu, &bufs, &b_uni);
        let bufs_swap: [&wgpu::Buffer; DEEP_STORAGE_BUFFERS as usize] = [
            &b_codes,
            &b_alpha,
            &b_w,
            &b_g,
            &b_m,
            &b_v,
            &b_h_state,
            &b_d_hstate,
            &b_scratch,
            &b_dacts,
            &b_acts,
            &b_acts2,
            &b_out,
            &b_rngd,
            &b_draw_cursor,
            &b_desc,
            &b_row_map,
            &b_layer_tensors,
            &b_misc,
            &b_cur,
            &b_step_info,
            &b_hq,
            &b_param_lr,
            &b_q8_m,
            &b_q8_v,
            &b_scan1,
            &b_scan0,
            &b_aux,
            &b_ssd_ws,
        ];
        let bind_group_swap = pipes.bind_group(&gpu, &bufs_swap, &b_uni);
        let rng_key_buf = gpu.words_buffer(&vec![0u32; 16], "d.rng_session.key");
        let rng_uni_buf = gpu.uniform_words_buffer(&[0u32; 4], "d.rng_session.uni");
        let rng_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("d.rng_session.bg"),
            layout: &rng_pipe.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: rng_key_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: b_rngd.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rng_uni_buf.as_entire_binding(),
                },
            ],
        });
        let mut ge = DeepGpuEngine {
            gpu,
            pipes,
            layout,
            b_codes,
            b_alpha,
            b_w,
            b_g,
            b_m,
            b_v,
            b_q8_m,
            b_q8_v,
            b_h_state,
            b_d_hstate,
            b_scratch,
            b_dacts,
            b_acts,
            b_acts2,
            b_out,
            b_rngd,
            b_draw_cursor,
            b_desc,
            b_row_map,
            b_layer_tensors,
            b_misc,
            b_cur,
            b_step_info,
            b_hq,
            b_param_lr,
            b_uni,
            b_scan0,
            b_scan1,
            b_aux,
            b_ssd_ws,
            rng_key_buf,
            rng_uni_buf,
            rng_bg,
            rng_wgs: 1,
            n,
            layers,
            chunk,
            scan,
            ssd,
            dstate,
            param_count: pc as u64,
            adam_format,
            q8_nblocks,
            state: exec.state,
            key: [0; 8],
            stream_pos: 0,
            rng: ChaCha8::new([0u32; 8], 0),
            updates,
            e_state_ema: exec.e_state_ema,
            wb_writes: exec.wb_writes,
            wb_changes: exec.wb_changes,
            eval_shift_host: exec.eval_shift,
            template: deep.clone(),
            // item-2: the rings' global token count at construction = the
            // total tokens the checkpoint has consumed (exec.n_tokens); a
            // resume continues the taps at the right global index.
            cur_chunk_base: exec.n_tokens,
            bind_group: bind_group_bg,
            bind_group_swap,
            rng_pipe,
            pending_ces: None,
            deferred_c: 0,
        };
        ge.rng = ChaCha8::new(rng.key_snapshot(), 0);
        ge.rng
            .restore_from(rng.key_snapshot(), rng.counter(), rng.buf_pos());
        ge.key = ge.rng.key_snapshot();
        ge.stream_pos = ge.rng.true_draws();
        ge.write_key_into_session();
        ge.prep_rng_window();
        ge
    }

    fn write_key_into_session(&self) {
        let mut kb = [0u32; 16];
        kb[..8].copy_from_slice(&self.key);
        self.gpu
            .queue
            .write_buffer(&self.rng_key_buf, 0, &bytewise(&kb));
    }

    fn prep_rng_window(&mut self) {
        let cap = self.rng_cap();
        let nblocks = cap.div_ceil(16);
        let draw_start = self.rng.true_draws();
        let win = (u64::from(nblocks) * 16).min(cap);
        crate::gpu::util::ensure_stream_window(draw_start, win);
        let m = self.gpu.device.limits().max_compute_workgroups_per_dimension as u64;
        let s: u32 = m.min(u64::from(nblocks).div_ceil(16)).max(1) as u32;
        let ub = [draw_start as u32, win as u32, s, 0u32]; // uni.w2 = s (the SLICE-SPAN law)
        self.gpu
            .queue
            .write_buffer(&self.rng_uni_buf, 0, &bytewise(&ub));
        self.rng_wgs = s;
    }

    pub fn set_rng_mirror(&mut self, key: [u32; 8], stream_pos: u64) {
        self.key = key;
        self.stream_pos = stream_pos;
        self.rng = ChaCha8::new(key, 0);
        self.rng.skip_words(stream_pos);
        self.write_key_into_session();
        self.prep_rng_window();
    }

    pub fn rng_true_draws(&self) -> u64 {
        self.rng.true_draws()
    }

    fn consume_deferred_bookkeeping(&mut self) {
        if !self.gpu.has_deferred() {
            return;
        }
        let outs = self.gpu.flush_deferred();
        assert_eq!(
            outs.len(),
            2,
            "deep engine: deferred readback must carry exactly two records (CE block, draw cursor)"
        );
        assert_eq!(
            outs[0].len(),
            self.deferred_c,
            "deep engine: deferred CE block length != deferred_c (stale engine state)"
        );
        assert_eq!(outs[1].len(), 1, "deep engine: deferred cursor is one word");
        let consumed = u64::from(outs[1][0]);
        self.rng.skip_words(consumed);
        self.stream_pos = self.rng.true_draws();
        self.wb_writes += self.param_count;
        self.pending_ces = Some(outs[0].iter().map(|&w| f32::from_bits(w)).collect());
        let committed_c = self.deferred_c;
        self.deferred_c = 0;
        // item-2 (wave B): the ssd rings just consumed this chunk's c = 
        // deferred_c tokens (k_ssd_ring_commit rolled them at every layer
        // inside the pass) — the rings' GLOBAL chunk base advances by the
        // CHUNK LENGTH T (c; the final partial chunk is smaller than
        // self.chunk). consume fires exactly once per committed chunk (a
        // step_chunk whose pass failed leaves deferred_c == 0: no bump).
        if self.ssd {
            self.cur_chunk_base += committed_c as u64;
        }
    }

    pub fn sync_rng_bookkeeping(&mut self) {
        self.consume_deferred_bookkeeping();
    }

    pub fn take_chunk_ces(&mut self) -> Vec<f32> {
        self.pending_ces.take().unwrap_or_default()
    }

    pub fn step_chunk(
        &mut self,
        xys: &[(u8, u8)],
        eta_core: f32,
        eta_out_factor: f32,
        softcap: bool,
        _step_index: u64,
    ) -> Vec<f32> {
        if self.ssd {
            return self.step_chunk_ssd(xys, eta_core, eta_out_factor, softcap, _step_index);
        }
        if self.scan {
            return self.step_chunk_scan(xys, eta_core, eta_out_factor, softcap, _step_index);
        }
        self.sync_rng_bookkeeping();
        let out_ces = self.take_chunk_ces();
        let c = xys.len();
        assert!(c >= 1 && c <= self.chunk, "deep chunk size");
        self.updates += 1;
        let update_index = self.updates;
        let cap = self.rng_cap();
        crate::gpu::util::ensure_stream_window(self.rng.true_draws(), cap);
        self.prep_rng_window();
        let mut step_words = vec![0u32; c * STEP_WORDS];
        for (t, &(x_t, x_t1)) in xys.iter().enumerate() {
            let b = t * STEP_WORDS;
            step_words[b] = x_t as u32;
            step_words[b + 1] = x_t1 as u32;
            step_words[b + 2] = softcap as u32;
        }
        self.gpu
            .queue
            .write_buffer(&self.b_step_info, 0, &bytewise(&step_words));
        let (bc1, bc2) = crate::gpu::util::adam_bias_corrections(update_index);
        let uni = self.uni_words(c, softcap, eta_core, eta_core * eta_out_factor, bc1, bc2);
        self.gpu.queue.write_buffer(&self.b_uni, 0, &bytewise(&uni));
        let bg = &self.bind_group;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("deep.chunk"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("deep.chunk.pass"),
                timestamp_writes: None,
            });
            self.rng_pipe.dispatch_into(&mut pass, &self.rng_bg, self.rng_wgs);
            let pc_lanes = (self.param_count as u32).max(self.total_state_words() as u32);
            self.pipes.dispatch(&mut pass, bg, "k_zero", pc_lanes, 64);
            let total_rows = (self.layout.row_map.len() / 2) as u32;
            self.pipes
                .dispatch(&mut pass, bg, "k_decode", total_rows, 64);
            self.pipes.dispatch(&mut pass, bg, "k_init_fwd", 1, 1);
            for _ in 0..c {
                self.pipes.dispatch(&mut pass, bg, "k_set_step", 1, 1);
                self.pipes
                    .dispatch(&mut pass, bg, "k_embed", self.n as u32, 64);
                for _ in 0..self.layers {
                    self.pipes.dispatch(&mut pass, bg, "k_set_layer_fwd", 1, 1);
                    self.pipes.dispatch(&mut pass, bg, "k_rmsnorm_fwd", self.n as u32, 64);
                    self.pipes
                        .dispatch(&mut pass, bg, "k_cell_fwd", self.n as u32, 64);
                }
                self.pipes.dispatch(&mut pass, bg, "k_final_norm", self.n as u32, 64);
                self.pipes
                    .dispatch(&mut pass, bg, "k_logits", VOCAB as u32, 64);
                self.pipes.dispatch(&mut pass, bg, "k_softmax", VOCAB as u32, 64);
            }
            self.pipes.dispatch(&mut pass, bg, "k_init_bwd", 1, 1);
            for _ in 0..c {
                self.pipes.dispatch(&mut pass, bg, "k_set_step_back", 1, 1);
                self.pipes
                    .dispatch(&mut pass, bg, "k_load_bwd", VOCAB as u32, 64);
                self.pipes.dispatch(
                    &mut pass,
                    bg,
                    "k_bwd_out",
                    (self.n as u32).max(VOCAB as u32),
                    64,
                );
                self.pipes
                    .dispatch(&mut pass, bg, "k_bwd_final_norm", self.n as u32, 64);
                for _ in 0..self.layers {
                    self.pipes.dispatch(&mut pass, bg, "k_set_layer_bwd", 1, 1);
                    self.pipes
                        .dispatch(&mut pass, bg, "k_bwd_cell", self.n as u32, 64);
                    self.pipes
                        .dispatch(&mut pass, bg, "k_bwd_grads", self.n as u32, 64);
                    self.pipes
                        .dispatch(&mut pass, bg, "k_bwd_dnorm", self.n as u32, 64);
                    self.pipes
                        .dispatch(&mut pass, bg, "k_bwd_hstate", self.n as u32, 64);
                    self.pipes
                        .dispatch(&mut pass, bg, "k_bwd_norm", self.n as u32, 64);
                }
            }
            if self.adam_format == AdamFormat::Int8 {
                self.pipes
                    .dispatch_blocks(&mut pass, bg, "k_adam_q8", self.q8_nblocks as u32);
            } else {
                self.pipes
                    .dispatch(&mut pass, bg, "k_adam", self.param_count as u32, 64);
            }
            self.pipes
                .dispatch(&mut pass, bg, "k_writeback", total_rows, 64);
            self.pipes
                .dispatch(&mut pass, bg, "k_state_wb", self.layers as u32, 64);
        }
        self.gpu.defer_copy(&mut enc, &self.b_out, 768, c);
        self.gpu.defer_copy(&mut enc, &self.b_draw_cursor, 0, 1);
        self.deferred_c = c;
        self.gpu.queue.submit(Some(enc.finish()));
        out_ces
    }

    fn step_chunk_scan(
        &mut self,
        xys: &[(u8, u8)],
        eta_core: f32,
        eta_out_factor: f32,
        softcap: bool,
        _step_index: u64,
    ) -> Vec<f32> {
        self.sync_rng_bookkeeping();
        let out_ces = self.take_chunk_ces();
        let c = xys.len();
        assert!(c >= 1 && c <= self.chunk, "deep chunk size");
        self.updates += 1;
        let update_index = self.updates;
        let cap = self.rng_cap();
        crate::gpu::util::ensure_stream_window(self.rng.true_draws(), cap);
        self.prep_rng_window();
        let mut step_words = vec![0u32; c * STEP_WORDS];
        for (t, &(x_t, x_t1)) in xys.iter().enumerate() {
            let b = t * STEP_WORDS;
            step_words[b] = x_t as u32;
            step_words[b + 1] = x_t1 as u32;
            step_words[b + 2] = softcap as u32;
        }
        self.gpu
            .queue
            .write_buffer(&self.b_step_info, 0, &bytewise(&step_words));
        let (bc1, bc2) = crate::gpu::util::adam_bias_corrections(update_index);
        let uni = self.uni_words(c, softcap, eta_core, eta_core * eta_out_factor, bc1, bc2);
        self.gpu.queue.write_buffer(&self.b_uni, 0, &bytewise(&uni));
        let bg0 = &self.bind_group;
        let bg1 = &self.bind_group_swap;
        let mut steps = 0u32;
        while (1usize << steps) < c {
            steps += 1;
        }
        let n = self.n as u32;
        let c_u = c as u32;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("deep.scan.chunk"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("deep.scan.chunk.pass"),
                timestamp_writes: None,
            });
            self.rng_pipe.dispatch_into(&mut pass, &self.rng_bg, self.rng_wgs);
            let pc_lanes = (self.param_count as u32).max(self.total_state_words() as u32);
            self.pipes.dispatch(&mut pass, bg0, "k_zero", pc_lanes, 64);
            let total_rows = (self.layout.row_map.len() / 2) as u32;
            self.pipes
                .dispatch(&mut pass, bg0, "k_decode", total_rows, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_embed", c_u * n, 64);
            for _ in 0..self.layers {
                self.pipes.dispatch(&mut pass, bg0, "k_scan_norm", c_u, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_scan_coeffs", c_u * n, 64);
                let mut swapped = false;
                for _ in 0..steps {
                    self.pipes.dispatch(&mut pass, bg0, "k_scan_set_d", 1, 1);
                    let bg_cur = if swapped { bg1 } else { bg0 };
                    self.pipes
                        .dispatch(&mut pass, bg_cur, "k_scan_step", c_u * n, 64);
                    swapped = !swapped;
                }
                let bg_cur = if swapped { bg1 } else { bg0 };
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_scan_emit", c_u * n, 64);
            }
            self.pipes.dispatch(
                &mut pass,
                bg0,
                "k_scan_commit_state",
                self.layers as u32 * n,
                64,
            );
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_final_norm", c_u, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_logits", c_u * VOCAB as u32, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_softmax", c_u, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_bwd_out", c_u * n, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_bwd_final_norm", c_u, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_grad_out_norm", n, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_grad_wout", VOCAB as u32 * n, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_grad_bout", VOCAB as u32, 64);
            for l in (0..self.layers).rev() {
                self.pipes
                    .dispatch(&mut pass, bg0, "k_scan_bwd_init", c_u * n, 64);
                let mut swapped = false;
                for _ in 0..steps {
                    self.pipes.dispatch(&mut pass, bg0, "k_scan_set_d", 1, 1);
                    let bg_cur = if swapped { bg1 } else { bg0 };
                    self.pipes
                        .dispatch(&mut pass, bg_cur, "k_scan_step", c_u * n, 64);
                    swapped = !swapped;
                }
                let bg_cur = if swapped { bg1 } else { bg0 };
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_scan_ds_dq_cache", c_u * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_scan_bwd_dnorm", c_u * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_scan_bwd_norm", c_u, 64);
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_scan_grads", n * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_scan_grad_bias", n, 64);
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_scan_grad_norm", n, 64);
                if l == 0 {
                    self.pipes
                        .dispatch(&mut pass, bg_cur, "k_scan_grad_embed", n, 64);
                }
            }
            if self.adam_format == AdamFormat::Int8 {
                self.pipes
                    .dispatch_blocks(&mut pass, bg0, "k_adam_q8", self.q8_nblocks as u32);
            } else {
                self.pipes
                    .dispatch(&mut pass, bg0, "k_adam", self.param_count as u32, 64);
            }
            self.pipes
                .dispatch(&mut pass, bg0, "k_writeback", total_rows, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_state_wb", self.layers as u32, 64);
        }
        self.gpu.defer_copy(&mut enc, &self.b_out, 768, c);
        self.gpu.defer_copy(&mut enc, &self.b_draw_cursor, 0, 1);
        self.deferred_c = c;
        self.gpu.queue.submit(Some(enc.finish()));
        out_ces
    }

    fn step_chunk_ssd(
        &mut self,
        xys: &[(u8, u8)],
        eta_core: f32,
        eta_out_factor: f32,
        softcap: bool,
        _step_index: u64,
    ) -> Vec<f32> {
        self.sync_rng_bookkeeping();
        let out_ces = self.take_chunk_ces();
        let c = xys.len();
        assert!(c >= 1 && c <= self.chunk, "deep chunk size");
        self.updates += 1;
        let update_index = self.updates;
        let cap = self.rng_cap();
        crate::gpu::util::ensure_stream_window(self.rng.true_draws(), cap);
        self.prep_rng_window();
        let mut step_words = vec![0u32; c * STEP_WORDS];
        for (t, &(x_t, x_t1)) in xys.iter().enumerate() {
            let b = t * STEP_WORDS;
            step_words[b] = x_t as u32;
            step_words[b + 1] = x_t1 as u32;
            step_words[b + 2] = softcap as u32;
        }
        self.gpu
            .queue
            .write_buffer(&self.b_step_info, 0, &bytewise(&step_words));
        let (bc1, bc2) = crate::gpu::util::adam_bias_corrections(update_index);
        let uni = self.uni_words(c, softcap, eta_core, eta_core * eta_out_factor, bc1, bc2);
        self.gpu.queue.write_buffer(&self.b_uni, 0, &bytewise(&uni));
        let bg0 = &self.bind_group;
        let bg1 = &self.bind_group_swap;
        let mut steps = 0u32;
        while (1usize << steps) < c {
            steps += 1;
        }
        let n = self.n as u32;
        let p = self.dstate as u32;
        let c_u = c as u32;
        let pn = p * n;
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("deep.ssd.chunk"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("deep.ssd.chunk.pass"),
                timestamp_writes: None,
            });
            self.rng_pipe.dispatch_into(&mut pass, &self.rng_bg, self.rng_wgs);
            let pc_lanes = (self.param_count as u32).max(self.total_state_words() as u32);
            self.pipes.dispatch(&mut pass, bg0, "k_zero", pc_lanes, 64);
            let total_rows = (self.layout.row_map.len() / 2) as u32;
            self.pipes
                .dispatch(&mut pass, bg0, "k_decode", total_rows, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_embed", c_u * n, 64);
            for _ in 0..self.layers {
                self.pipes.dispatch(&mut pass, bg0, "k_scan_norm", c_u, 64);
                // item-2 conv (x̃ staging) must precede every projection/gate
                // read of it; k_scan_norm also synced cur[4] (= uni T₀) for
                // this layer's ring read.
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_conv", c_u * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_proj_bc", c_u * p, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_proj_x", c_u * n, 64);
                // per-head gate: one lane per (t, head) (uni bias window
                // uploaded before the pass — see uni_words)
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_proj_a", c_u * p, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_scan_init", c_u, 64);
                let mut swapped = false;
                for _ in 0..steps {
                    self.pipes.dispatch(&mut pass, bg0, "k_scan_set_d", 1, 1);
                    let bg_cur = if swapped { bg1 } else { bg0 };
                    self.pipes
                        .dispatch(&mut pass, bg_cur, "k_ssd_scan_step", c_u, 64);
                    swapped = !swapped;
                }
                let bg_cur = if swapped { bg1 } else { bg0 };
                self.pipes
                    .dispatch(&mut pass, bg_cur, "k_ssd_scan_emit", c_u, 64);
                // shared Gram G[t,s] = dot(C_t, B_s) — stays cross-head
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_g", c_u * c_u, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_state_traj", pn, 64);
                // k_ssd_y recomputes the per-head running products by
                // multiplication (no M staging — the recompute-per-head law)
                self.pipes.dispatch(&mut pass, bg0, "k_ssd_y", c_u * n, 64);
                // LAW (commit timing, item 2): NO commit here — h_state's S
                // (S₀) is read by this chunk's BACKWARD (k_ssd_bwd_rowsums's
                // t=0 s_prev) and the chunk-end S + ring roll are committed
                // at the END of each layer's BACKWARD (k_ssd_commit_layer +
                // k_ssd_ring_commit below); the next chunk's k_ssd_conv then
                // reads the committed ring with its bumped T₀.
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_layer_next", 1, 1);
            }
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_final_norm", c_u, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_logits", c_u * VOCAB as u32, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_softmax", c_u, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_bwd_out", c_u * n, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_bwd_final_norm", c_u, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_grad_out_norm", n, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_grad_wout", VOCAB as u32 * n, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_scan_grad_bout", VOCAB as u32, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_ssd_seed_dy", c_u * n, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_ssd_bwd_layer_init", 1, 1);
            for _li in 0..self.layers {
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_ds_traj", pn, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_rowsums", c_u * p, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_dval", c_u * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_proj_bc", c_u * p, 64);
                // LAW (dW_a/dbias dispatch order). k_ssd_grad_dwa writes the
                // g[·a] rows and k_ssd_grad_dba writes the g[slot-4] biases;
                // both MUST run after k_ssd_bwd_gwbc (which overwrote the
                // g[·b/·c] words) and before k_ssd_bwd_dx, whose d_in path is
                // the only remaining reader of the untouched a-row w values.
                // dbias has NO x-path into d_in (the gate bias gradient carries
                // no weight column: dbias_i = Σ_t dz_{t,i}; no read of w at
                // all). Moving either breaks the per-head gate gradients —
                // pinned.
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_gwbc", p * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_grad_dwa", p * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_grad_dba", p, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_proj_x", n * n + n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_dx", c_u * n + n, 64);
                // item-2 conv backward (chunk-truncated BPTT — d_hstate is
                // zeroed every chunk step, ds_traj's carry starts at 0, so
                // NO future dX̃ carry exists and the conv backward is purely
                // within-chunk): k_ssd_bwd_conv maps dX̃ (dxc) → dx_normed
                // (rds staging), then k_ssd_bwd_norm consumes ds. Insert
                // point per the item-2 law: BETWEEN contributor staging
                // (bwd_dx) and the norm consumer.
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_conv", c_u * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_norm", c_u * 64, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_bwd_gnorm", 2 * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_grad_dskip", n, 64);
                // k_ssd_commit_layer's lanes keep their dispatch budget (the
                // ring commit kernel k_ssd_ring_commit rolls the ring below).
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_commit_layer", pn, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_ring_commit", 3u32 * n, 192);
                // item-2 weight grad: per-(j,r) accumulator, lanes 4n,
                // staged in the same reverse-walk as the other grad
                // kernels — LAST in the layer's backward chain before the
                // layer-next counter (reads dxc + the raw normed x cache).
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_grad_wconv", 4u32 * n, 64);
                self.pipes
                    .dispatch(&mut pass, bg0, "k_ssd_layer_bwd_next", 1, 1);
            }
            if self.adam_format == AdamFormat::Int8 {
                self.pipes
                    .dispatch_blocks(&mut pass, bg0, "k_adam_q8", self.q8_nblocks as u32);
            } else {
                self.pipes
                    .dispatch(&mut pass, bg0, "k_adam", self.param_count as u32, 64);
            }
            self.pipes
                .dispatch(&mut pass, bg0, "k_writeback", total_rows, 64);
            self.pipes
                .dispatch(&mut pass, bg0, "k_state_wb", self.layers as u32, 64);
        }
        self.gpu.defer_copy(&mut enc, &self.b_out, 768, c);
        self.gpu.defer_copy(&mut enc, &self.b_draw_cursor, 0, 1);
        self.deferred_c = c;
        self.gpu.queue.submit(Some(enc.finish()));
        out_ces
    }

    pub fn read_adam_q8(&mut self) -> Q8AdamMoments {
        self.sync_rng_bookkeeping();
        let nb = self.q8_nblocks;
        let words = nb * 17;
        let mut m_w = Vec::new();
        let mut v_w = Vec::new();
        self.gpu.read_ranges(&mut [
            (&self.b_q8_m, 0, words, &mut m_w),
            (&self.b_q8_v, 0, words, &mut v_w),
        ]);
        let mut q8 = Q8AdamMoments::zeros(self.param_count as usize);
        for b in 0..nb {
            q8.m_scales[b] = f32::from_bits(m_w[b]);
            q8.v_scales[b] = f32::from_bits(v_w[b]);
        }
        for b in 0..nb {
            for w in 0..16 {
                let mw = m_w[nb + b * 16 + w];
                let vw = v_w[nb + b * 16 + w];
                for j in 0..4 {
                    q8.m_codes[b * ADAM_Q8_BLOCK + w * 4 + j] = ((mw >> (8 * j)) & 0xFF) as u8;
                    q8.v_codes[b * ADAM_Q8_BLOCK + w * 4 + j] = ((vw >> (8 * j)) & 0xFF) as u8;
                }
            }
        }
        q8
    }

    pub fn read_adam(&mut self) -> (Vec<f32>, Vec<f32>) {
        if self.adam_format == AdamFormat::Int8 {
            return self.read_adam_q8().dequantize();
        }
        self.sync_rng_bookkeeping();
        let mut m_w = Vec::new();
        let mut v_w = Vec::new();
        self.gpu.read_ranges(&mut [
            (&self.b_m, 0, self.param_count as usize, &mut m_w),
            (&self.b_v, 0, self.param_count as usize, &mut v_w),
        ]);
        (
            m_w.iter().map(|&w| f32::from_bits(w)).collect(),
            v_w.iter().map(|&w| f32::from_bits(w)).collect(),
        )
    }

    pub fn sync_to_host(&mut self, adam: &mut AdamMoments) -> (Params, Exec) {
        self.sync_rng_bookkeeping();
        if self.adam_format == AdamFormat::Int8 {
            adam.q8 = Some(self.read_adam_q8());
            adam.m.clear();
            adam.v.clear();
        } else {
            let (m, v) = self.read_adam();
            adam.m = m;
            adam.v = v;
            adam.q8 = None;
        }
        let mut codes_w = Vec::new();
        let mut alpha_w = Vec::new();
        let mut state_w = Vec::new();
        let mut h_w = Vec::new();
        let sw = self.state_words();
        let state_words = state_words_of(sw, self.state);
        self.gpu.read_ranges(&mut [
            (&self.b_codes, 0, self.layout.codes_words, &mut codes_w),
            (
                &self.b_alpha,
                0,
                self.layout.alpha_bytes.div_ceil(4),
                &mut alpha_w,
            ),
            (&self.b_hq, 0, self.layers * state_words, &mut state_w),
            (&self.b_h_state, 0, self.layers * sw, &mut h_w),
        ]);
        let (deep, h_q_layers) = deep_pack::unpack_params(
            &self.layout,
            &codes_w,
            &alpha_w,
            self.state,
            &state_w,
            &self.template,
        );
        let mut h_layers = Vec::with_capacity(self.layers);
        for l in 0..self.layers {
            h_layers.push(
                h_w[l * sw..(l + 1) * sw]
                    .iter()
                    .map(|&w| f32::from_bits(w))
                    .collect::<Vec<f32>>(),
            );
        }
        let mut exec = Exec::new(self.n, self.eval_shift_host);
        exec.state = self.state;
        exec.h_layers = h_layers;
        exec.h_q_layers = h_q_layers;
        exec.e_state_ema = self.e_state_ema;
        exec.wb_writes = self.wb_writes;
        exec.wb_changes = self.wb_changes;
        // item-2 (note): the ring's global position rides h_state's ring
        // region; a LATER engine construction (resume/next session) derives
        // its T₀ from exec.n_tokens — the exact count of tokens the rings
        // have consumed — so no Exec field was needed (model.rs is wave-A
        // owned).
        let params = Params {
            nh: self.n,
            slab: self.layout.slab,
            layers: self.layers,
            mixed_rungs: deep.mixed_rungs,
            deep,
        };
        (params, exec)
    }
}
