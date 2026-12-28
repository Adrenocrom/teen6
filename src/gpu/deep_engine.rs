//! Deep-stack GPU training engine (more_depth.md).
//!
//! One descriptor-driven WGSL module (deep.wgsl) implements the whole stack:
//! pre-RMSNorm residual minGRU blocks, chunked BPTT, mixed rungs and one
//! Adam/SR-writeback per chunk. The legacy one-layer engine is untouched; the
//! driver selects this engine when `params.layers > 1`.

use crate::config::{AdamFormat, ADAM_B1, ADAM_B2, GAMMA_CAND};
use crate::gpu::deep_pack::{self, DeepLayout, DESC_WORDS};
use crate::gpu::{Gpu, RngPipeline};
use crate::matter::{Rung, VOCAB};
use crate::model::{AdamMoments, DeepParams, Exec, Params, Q8AdamMoments, ADAM_Q8_BLOCK};
use crate::state_matter::StateMatter;
use crate::u::ChaCha8;

pub const DEEP_STORAGE_BUFFERS: u32 = 28;
const UNI_WORDS: usize = 65;
const CUR_WORDS: usize = 16;
const STEP_WORDS: usize = 8;

pub struct DeepPipelines {
    pub pipes: Vec<wgpu::ComputePipeline>,
    index: std::collections::HashMap<&'static str, usize>,
    pub bgl: wgpu::BindGroupLayout,
}

impl DeepPipelines {
    pub const ENTRY_POINTS: [&'static str; 48] = [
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
        "k_scan_bwd_norm",
        "k_scan_grads",
        "k_scan_grad_bias",
        "k_scan_grad_norm",
        "k_scan_grad_embed",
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
        // WebGPU guarantees at least 65535 workgroups per dimension. Large
        // parameter tensors (k_zero/k_adam) can need more, so fold the overflow
        // into y; deep.wgsl's lid() reconstructs the linear lane id.
        let x = wgs.min(65535);
        let y = wgs.div_ceil(65535);
        pass.dispatch_workgroups(x, y, 1);
    }

    /// Direct workgroup-count dispatch for kernels whose grid is already a
    /// block count (one workgroup per 64-parameter q8 block). The 2-D fold
    /// mirrors `dispatch`: x is clamped to the WebGPU 65535 minimum and y
    /// carries the overflow; the kernel reconstructs the linear block id as
    /// `wgid.x + wgid.y * 65535`.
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
    /// Scan-mode ping-pong prefix buffers (2*chunk*n f32 words each) and the
    /// direct/logits scratch (chunk*n + chunk*VOCAB words). In non-scan mode
    /// these are 1-word dummies so the bind group stays valid.
    pub b_scan0: wgpu::Buffer,
    pub b_scan1: wgpu::Buffer,
    pub b_aux: wgpu::Buffer,
    pub n: usize,
    pub layers: usize,
    pub chunk: usize,
    /// Opt-in scan-compatible architecture (input-only candidate/gate).
    pub scan: bool,
    pub param_count: u64,
    /// Active Adam moment representation. `Fp32` uses b_m/b_v; `Int8` uses
    /// the block-scaled q8 buffers b_q8_m/b_q8_v (b_m/b_v are 1-word dummies).
    pub adam_format: AdamFormat,
    /// Number of 64-parameter q8 blocks covering `param_count`.
    pub q8_nblocks: usize,
    pub state: StateMatter,
    pub key: [u32; 8],
    pub stream_pos: u64,
    pub rng: ChaCha8,
    /// Number of Adam updates already performed. Bias correction is a function
    /// of the update count, not the token position: with chunked BPTT one
    /// update covers `chunk` bytes, so token-based correction would make the
    /// effective learning rate chunk-size dependent.
    pub updates: u64,
    pub h_host: Vec<Vec<f32>>,
    pub hq_host: Vec<Vec<u8>>,
    pub e_state_ema: f32,
    pub wb_writes: u64,
    pub wb_changes: u64,
    pub eval_shift_host: u32,
    pub template: DeepParams,
    bind_group: wgpu::BindGroup,
    bind_group_swap: wgpu::BindGroup,
    rng_pipe: RngPipeline,
}

fn state_words_of(n: usize, state: StateMatter) -> usize {
    let bytes = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * n,
        StateMatter::Int8Sr => n + (n + 63) / 64,
    };
    (bytes + 3) / 4
}

fn state_bytes_of(n: usize, state: StateMatter) -> usize {
    match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * n,
        StateMatter::Int8Sr => n + (n + 63) / 64,
    }
}

fn bytewise(words: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(words.len() * 4);
    for w in words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

/// Pack one q8 moment into the device layout: `nb` f32 scale words followed by
/// `nb * 16` code words (4 bytes per word, 16 words per 64-code block).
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
        // scratch offsets (8n)
        u[12] = 0;
        u[13] = n;
        u[14] = 2 * n;
        u[15] = 3 * n;
        u[16] = 4 * n;
        u[17] = 5 * n;
        u[18] = 6 * n;
        u[19] = 7 * n;
        // dacts offsets
        u[20] = 0;
        u[21] = l * n;
        u[22] = (l + 1) * n;
        u[23] = (l + 2) * n;
        u[24] = (l + 3) * n;
        u[25] = (l + 4) * n;
        // acts offsets
        u[26] = 0;
        u[27] = cln;
        u[28] = 2 * cln;
        u[29] = 3 * cln;
        u[30] = 4 * cln;
        u[31] = 5 * cln;
        // acts2 offsets
        u[32] = 0;
        u[33] = c * l;
        u[34] = c * l + c * n;
        u[35] = c * l + c * n + c;
        // out offsets
        u[36] = 0;
        u[37] = 256;
        u[38] = 512;
        u[39] = 768;
        u[40] = state_words_of(self.n, self.state) as u32;
        u[41] = state_bytes_of(self.n, self.state) as u32;
        u[42] = self.param_count as u32;
        u[43] = STEP_WORDS as u32;
        u[44] = DESC_WORDS as u32;
        u[45] = (1.0f32 - ADAM_B1).to_bits();
        u[46] = (1.0f32 - ADAM_B2).to_bits();
        u[47] = match self.adam_format {
            AdamFormat::Fp32 => 0,
            AdamFormat::Int8 => 1,
        };
        u[48] = ADAM_Q8_BLOCK as u32;
        u[49] = self.q8_nblocks as u32;
        u[50] = self.scan as u32;
        u
    }

    pub fn new(
        gpu: Gpu,
        params: &Params,
        exec: &Exec,
        adam: &AdamMoments,
        rng: &mut ChaCha8,
        chunk: usize,
    ) -> DeepGpuEngine {
        let deep = params
            .deep
            .as_ref()
            .expect("deep engine requires deep params");
        let n = deep.nh;
        let layers = deep.layers;
        let scan = deep.scan;
        let chunk = chunk.max(1);
        let (packed, layout): (deep_pack::PackedDeep, DeepLayout) =
            deep_pack::pack_params(deep, exec.state, &exec.h_q_layers);
        let pc = layout.param_count;
        let state_words = state_words_of(n, exec.state);
        let adam_format = adam.format();
        let q8_nblocks = Q8AdamMoments::nblocks(pc);
        // Exactly one representation is resident: fp32 m/v OR the q8 pair.
        // The inactive buffers are 1-word dummies so the bind group stays
        // valid without allocating both full copies.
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
        let mut h_state = vec![0.0f32; layers * n];
        for l in 0..layers {
            if let Some(h) = exec.h_layers.get(l) {
                h_state[l * n..(l + 1) * n].copy_from_slice(&h[..n]);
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
        let mut layer_tensors = Vec::with_capacity(layers * 6);
        for ids in &layout.layer_tensors {
            for &id in ids {
                layer_tensors.push(id as u32);
            }
        }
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
        let b_d_hstate = gpu.words_buffer(&vec![0u32; layers * n], "d.d_hstate");
        let b_scratch = gpu.words_buffer(&vec![0u32; 8 * n], "d.scratch");
        let b_dacts = gpu.words_buffer(&vec![0u32; (layers + 5) * n], "d.dacts");
        let b_acts = gpu.words_buffer(&vec![0u32; 6 * chunk * layers * n], "d.acts");
        let b_acts2 = gpu.words_buffer(
            &vec![0u32; chunk * layers + chunk * n + chunk + chunk * VOCAB],
            "d.acts2",
        );
        let b_out = gpu.words_buffer(&vec![0u32; 3 * VOCAB + chunk], "d.out");
        let b_rngd = gpu.words_buffer(&vec![0u32; pc + layers * n], "d.rngd");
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
        // Scan workspace: two ping-pong affine-pair buffers and the direct /
        // logits scratch. Non-scan runs keep 1-word dummies so the bind group
        // layout stays valid without paying for the scan workspace.
        let (scan_words, aux_words) = if scan {
            (2 * chunk * n, chunk * n + chunk * VOCAB)
        } else {
            (1, 1)
        };
        let b_scan0 = gpu.words_buffer(&vec![0u32; scan_words], "d.scan0");
        let b_scan1 = gpu.words_buffer(&vec![0u32; scan_words], "d.scan1");
        let b_aux = gpu.words_buffer(&vec![0u32; aux_words], "d.aux");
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
        ];
        let bind_group = pipes.bind_group(&gpu, &bufs, &b_uni);
        // Swapped ping-pong view: scan1 is scan_src, scan0 is scan_dst.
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
        ];
        let bind_group_swap = pipes.bind_group(&gpu, &bufs_swap, &b_uni);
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
            n,
            layers,
            chunk,
            scan,
            param_count: pc as u64,
            adam_format,
            q8_nblocks,
            state: exec.state,
            key: [0; 8],
            stream_pos: 0,
            rng: ChaCha8::new([0u32; 8], 0),
            // Adam bias correction counts updates, not bytes. A checkpoint written
            // by the same chunk geometry has performed ceil(n_tokens / chunk)
            // updates; restore that counter so resume continues the same curve.
            updates: exec.n_tokens.div_ceil(chunk as u64),
            h_host: exec.h_layers.clone(),
            hq_host: exec.h_q_layers.clone(),
            e_state_ema: exec.e_state_ema,
            wb_writes: exec.wb_writes,
            wb_changes: exec.wb_changes,
            eval_shift_host: exec.eval_shift,
            template: deep.clone(),
            bind_group,
            bind_group_swap,
            rng_pipe,
        };
        ge.rng = ChaCha8::new(rng.key_snapshot(), 0);
        ge.rng
            .restore_from(rng.key_snapshot(), rng.counter(), rng.buf_pos());
        ge.key = ge.rng.key_snapshot();
        ge.stream_pos = ge.rng.true_draws();
        ge.sync_rng_mirror();
        ge
    }

    fn sync_rng_mirror(&self) {
        let cap = self.param_count + (self.layers * self.n) as u64;
        let nblocks = cap.div_ceil(16);
        let draw_start = self.rng.true_draws();
        let win = (u64::from(nblocks) * 16).min(cap);
        self.rng_pipe
            .dispatch(&self.gpu, &self.key, draw_start, win as u32, &self.b_rngd);
    }

    pub fn set_rng_mirror(&mut self, key: [u32; 8], stream_pos: u64) {
        self.key = key;
        self.stream_pos = stream_pos;
        self.rng = ChaCha8::new(key, 0);
        self.rng.skip_words(stream_pos);
        self.sync_rng_mirror();
    }

    pub fn rng_true_draws(&self) -> u64 {
        self.rng.true_draws()
    }

    /// Run one BPTT chunk. `xys` holds the (input, target) byte pairs; the
    /// returned vector is the per-byte cross-entropy in chunk order.
    pub fn step_chunk(
        &mut self,
        xys: &[(u8, u8)],
        eta_core: f32,
        eta_out_factor: f32,
        softcap: bool,
        _step_index: u64,
    ) -> Vec<f32> {
        if self.scan {
            return self.step_chunk_scan(xys, eta_core, eta_out_factor, softcap, _step_index);
        }
        let c = xys.len();
        assert!(c >= 1 && c <= self.chunk, "deep chunk size");
        // Adam bias correction counts UPDATES, not bytes. One chunk is one
        // update, so the token position would make the effective LR depend on
        // the chunk size (the deep contract's chunk-size-independent LR law).
        self.updates += 1;
        let update_index = self.updates;
        let cap = self.param_count + (self.layers * self.n) as u64;
        crate::gpu::engine::ensure_stream_window(self.rng.true_draws(), cap);
        // The window is regenerated from the current stream position each chunk.
        self.sync_rng_mirror();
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
        let (bc1, bc2) = crate::gpu::engine::adam_bias_corrections(update_index);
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
            let pc_lanes = (self.param_count as u32).max((self.layers * self.n) as u32);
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
                    self.pipes.dispatch(&mut pass, bg, "k_rmsnorm_fwd", 1, 1);
                    self.pipes
                        .dispatch(&mut pass, bg, "k_cell_fwd", self.n as u32, 64);
                }
                self.pipes.dispatch(&mut pass, bg, "k_final_norm", 1, 1);
                self.pipes
                    .dispatch(&mut pass, bg, "k_logits", VOCAB as u32, 64);
                self.pipes.dispatch(&mut pass, bg, "k_softmax", 1, 1);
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
                self.pipes.dispatch(&mut pass, bg, "k_bwd_final_norm", 1, 1);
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
                    self.pipes.dispatch(&mut pass, bg, "k_bwd_norm", 1, 1);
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
        self.gpu.queue.submit(Some(enc.finish()));
        let mut ce_w = Vec::new();
        let mut cur_w = Vec::new();
        self.gpu.read_ranges(&mut [
            (&self.b_out, 768, c, &mut ce_w),
            (&self.b_draw_cursor, 0, 1, &mut cur_w),
        ]);
        let consumed = u64::from(cur_w[0]);
        self.rng.skip_words(consumed);
        self.stream_pos = self.rng.true_draws();
        self.wb_writes += self.param_count;
        ce_w.iter().map(|&w| f32::from_bits(w)).collect()
    }

    /// Scan-mode chunk: exact parallel prefix scan over the input-only
    /// candidate/gate recurrence. Forward and reverse scans ping-pong between
    /// scan0/scan1 via the two bind groups; the layer index rides the cur[1] /
    /// cur[10] ping-pong (see deep.wgsl) so no host writes are needed inside the
    /// single compute pass.
    fn step_chunk_scan(
        &mut self,
        xys: &[(u8, u8)],
        eta_core: f32,
        eta_out_factor: f32,
        softcap: bool,
        _step_index: u64,
    ) -> Vec<f32> {
        let c = xys.len();
        assert!(c >= 1 && c <= self.chunk, "deep chunk size");
        self.updates += 1;
        let update_index = self.updates;
        let cap = self.param_count + (self.layers * self.n) as u64;
        crate::gpu::engine::ensure_stream_window(self.rng.true_draws(), cap);
        self.sync_rng_mirror();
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
        let (bc1, bc2) = crate::gpu::engine::adam_bias_corrections(update_index);
        let uni = self.uni_words(c, softcap, eta_core, eta_core * eta_out_factor, bc1, bc2);
        self.gpu.queue.write_buffer(&self.b_uni, 0, &bytewise(&uni));
        let bg0 = &self.bind_group;
        let bg1 = &self.bind_group_swap;
        // Hillis-Steele needs ceil(log2(c)) doubling steps.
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
            let pc_lanes = (self.param_count as u32).max((self.layers * self.n) as u32);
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
        self.gpu.queue.submit(Some(enc.finish()));
        let mut ce_w = Vec::new();
        let mut cur_w = Vec::new();
        self.gpu.read_ranges(&mut [
            (&self.b_out, 768, c, &mut ce_w),
            (&self.b_draw_cursor, 0, 1, &mut cur_w),
        ]);
        let consumed = u64::from(cur_w[0]);
        self.rng.skip_words(consumed);
        self.stream_pos = self.rng.true_draws();
        self.wb_writes += self.param_count;
        ce_w.iter().map(|&w| f32::from_bits(w)).collect()
    }

    /// Read the exact q8 representation (scales + packed codes) from the device.
    /// The returned vectors cover all `q8_nblocks * 64` code slots, including
    /// the zero-padded tail of the final partial block.
    pub fn read_adam_q8(&self) -> Q8AdamMoments {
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

    pub fn read_adam(&self) -> (Vec<f32>, Vec<f32>) {
        if self.adam_format == AdamFormat::Int8 {
            return self.read_adam_q8().dequantize();
        }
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
        let state_words = state_words_of(self.n, self.state);
        self.gpu.read_ranges(&mut [
            (&self.b_codes, 0, self.layout.codes_words, &mut codes_w),
            (
                &self.b_alpha,
                0,
                self.layout.alpha_bytes.div_ceil(4),
                &mut alpha_w,
            ),
            (&self.b_hq, 0, self.layers * state_words, &mut state_w),
            (&self.b_h_state, 0, self.layers * self.n, &mut h_w),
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
                h_w[l * self.n..(l + 1) * self.n]
                    .iter()
                    .map(|&w| f32::from_bits(w))
                    .collect::<Vec<f32>>(),
            );
        }
        self.h_host = h_layers.clone();
        self.hq_host = h_q_layers.clone();
        let mut exec = Exec::new(self.n, self.eval_shift_host);
        exec.state = self.state;
        exec.h_layers = h_layers;
        exec.h_q_layers = h_q_layers;
        if let Some(last) = exec.h_layers.last() {
            exec.h = last.clone();
        }
        if let Some(last) = exec.h_q_layers.last() {
            exec.h_q = last.clone();
        }
        exec.e_state_ema = self.e_state_ema;
        exec.wb_writes = self.wb_writes;
        exec.wb_changes = self.wb_changes;
        let params = Params {
            nh: self.n,
            slab: self.layout.slab,
            layers: self.layers,
            mixed_rungs: deep.mixed_rungs,
            deep: Some(deep),
            w_hv: crate::matter::WTensor::new(0, 0, self.layout.slab, Rung::R0),
            w_hh: crate::matter::WTensor::new(0, 0, self.layout.slab, Rung::R0),
            w_ina: crate::matter::WTensor::new(0, 0, self.layout.slab, Rung::R0),
            w_hha: crate::matter::WTensor::new(0, 0, self.layout.slab, Rung::R0),
            w_out: crate::matter::WTensor::new(0, 0, self.layout.slab, Rung::R0),
            b: Vec::new(),
            b_out: Vec::new(),
        };
        (params, exec)
    }
}
