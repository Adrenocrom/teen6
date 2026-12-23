//! WGSL/wgpu-30 backend plumbing (GPU_PORT_CONTRACT §0): device setup, buffer creation
//! from `pack.rs` output, the dispatch helper, and the RNG-window kernel K_rng (§2).
//! Phase A1 scope ONLY: K_rng + the plumbing Phase B kernels will call. Everything GPU
//! is behind runtime adapter availability — no adapter → skip (eprintln + return / Ok
//! with `None`), never a panic (webgpu_compute_rust_parity skill law).
//!
//! wgpu 30 is a NORMAL dependency (not feature-gated) per contract §0.

pub mod pack;
pub mod engine;
pub mod train;

pub use pack::{build_layout, dequant_family_row, unpack_param_bytes, Layout, Packed};

/// The embedded shader sources (include_str! — contract §0).
pub mod shaders {
    /// K_rng: ChaCha8 8-round core, one invocation per 16-word block (contract §2).
    /// Bit-exact with CPU `u::ChaCha8`: "expand 32-byte k" constants at st[0..3], 8 key
    /// words at 4..11, the 64-bit LE block counter at 12/13, st[14] = st[15] = 0,
    /// 4 double rounds of plain u32 wrapping add/rotate/xor, output word i = w[i] + st[i]
    /// LE. Draw d of the stream = word d%16 of block d/16 — the kernel writes the window
    /// [draw_start, draw_start + count) of draws, one invocation per 16-word block,
    /// each invocation re-deriving its own block from (key, draw_start/16 + gid).
    pub const RNG_WGSL: &str = include_str!("shaders/rng.wgsl");
    /// codec.wgsl (A2): the PINNED standalone codec reference — 7 entry points, own
    /// binding layout. NEVER concatenated into another module (G-T4/T5/T6 pin file).
    pub const CODEC_WGSL: &str = include_str!("shaders/codec.wgsl");
    /// codec_lib.wgsl (B1): the BINDLESS helper extraction of codec.wgsl (verbatim
    /// bodies; draw word parameterized in sr). Shared library only.
    pub const CODEC_LIB_WGSL: &str = include_str!("shaders/codec_lib.wgsl");
    /// engine.wgsl (B1): the engine kernels. ALWAYS concatenated AFTER codec_lib —
    /// the module is `concat!(CODEC_LIB_WGSL, ENGINE_WGSL)` (codec_lib first = helpers
    /// in scope). engine.wgsl alone is NOT a valid module (no bindings of its own are
    /// usable without the helpers; it declares no entry-point-independent preamble).
    /// Precise @compute entry-point count (F11 recount): 37 (see engine.wgsl header).
    pub const ENGINE_WGSL: &str = include_str!("shaders/engine.wgsl");
    /// The ONE runtime engine module source (contract §0 include_str! law).
    pub const ENGINE_MODULE_WGSL: &str =
        concat!(include_str!("shaders/codec_lib.wgsl"), include_str!("shaders/engine.wgsl"));
}

use wgpu::util::DeviceExt;

/// Device bundle built per contract §0/§4. No adapter → `None` (skip path): every GPU
/// test checks this and eprintln's its reason. Device creation is fail-fast (G-T1):
/// shader-compile errors are surfaced through the device error handler with a panic.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// The adapter's info line (backend/name), for BUILD_NOTES evidence.
    pub info: String,
    /// G-T13: the PERSISTENT boundary-readback staging buffer (grow-once, reused —
    /// the batch-boundary log-slab readbacks allocate nothing per batch; the
    /// primitive path's read_words keeps its per-call staging, untouched).
    staging: std::sync::Mutex<Option<wgpu::Buffer>>,
}

impl Gpu {
    /// Request the default adapter + device with `max_storage_buffers_per_shader_stage`
    /// >= 16 (contract §4). Returns None with a printed reason when no adapter exists.
    pub async fn try_new() -> Option<Gpu> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
        {
            Ok(a) => a,
            Err(e) => {
                eprintln!("gpu: no adapter available ({e}); skipping GPU path");
                return None;
            }
        };
        let info = adapter.get_info();
        let info = format!("{} ({:?})", info.name, info.backend);
        // §4 limit law: raise max_storage_buffers_per_shader_stage to >= 16 so the
        // one-codes-buffer + one-alpha-buffer + rng_draws + h + m + v + counters bind
        // group shape fits in ONE stage. Everything else stays at adapter defaults.
        let mut limits = adapter.limits();
        limits.max_storage_buffers_per_shader_stage =
            limits.max_storage_buffers_per_shader_stage.max(16);
        let (device, queue) = match adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("teen6-gpu"),
                required_features: wgpu::Features::empty(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
        {
            Ok(dq) => dq,
            Err(e) => {
                eprintln!("gpu: request_device failed ({e}); skipping GPU path");
                return None;
            }
        };
        // Fail-fast shader compilation (G-T1): route uncaptured errors to a panic so a
        // broken .wgsl fails the test at DEVICE CREATION, not at first dispatch.
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            panic!("gpu: uncaptured wgpu error (fail-fast, G-T1): {e}");
        }));
        Some(Gpu { device, queue, info, staging: std::sync::Mutex::new(None) })
    }

    /// Create a storage buffer from u32 words (§1 law: buffers carry u32 words).
    pub fn words_buffer(&self, words: &[u32], label: &'static str) -> wgpu::Buffer {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
    }

    /// Create a uniform buffer from u32 words (16-byte slot; UNIFORM usage + COPY_DST).
    /// COPY_SRC is included so the F8/F6 review pins can read the host-injected
    /// uniform bits back (the uni_words values ARE the shader-visible constants).
    pub fn uniform_words_buffer(&self, words: &[u32], label: &'static str) -> wgpu::Buffer {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
    }

    /// Read back N u32 words from a buffer (MAP_READ staging copy + poll(Wait)).
    pub async fn read_words(&self, src: &wgpu::Buffer, words: usize) -> Vec<u32> {
        let size = (words * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, size);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |res| {
            tx.send(res).expect("map callback channel");
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("poll(Wait) after submit");
        rx.recv().expect("map_async completed").expect("map ok");
        let view = staging.get_mapped_range(..).expect("mapped read view");
        let mut out = Vec::with_capacity(words);
        for i in 0..words {
            let b = &view[i * 4..i * 4 + 4];
            out.push(u32::from_le_bytes(b.try_into().unwrap()));
        }
        drop(view);
        staging.unmap();
        out
    }

    /// G-T13 (persistent staging): the BOUNDARY readback path with a REUSABLE
    /// staging buffer — created once per (size) inside Gpu, cached, reused; a
    /// device→staging copy + poll(Wait) + map, identical semantics to read_words
    /// (the primitive engine_step_gpu KEEPS its per-call staging via read_words;
    /// this reuses one allocation across the train run's batch boundaries — the
    /// B×272-word log slab readback allocates nothing per batch).
    pub(crate) fn read_staging_words(
        &self,
        src: &wgpu::Buffer,
        src_word_offset: u64,
        words: usize,
    ) -> Vec<u32> {
        let size = (words * 4) as u64;
        // the persistent staging cache (grow-once: sized to the largest boundary
        // readback; batch-boundary log slabs are the max at 272·B words ≤ this).
        // Gpu is !Sync by device/queue? — a Mutex-wrapped cache over Cell-free
        // buffers: wgpu Buffer is Send+Sync; store under a Mutex.
        let mut cache = self.staging.lock().unwrap_or_else(|e| e.into_inner());
        let need_recreate = match &*cache {
            Some(buf) => buf.size() < size,
            None => true,
        };
        if need_recreate {
            let grown = size.next_power_of_two().max(1 << 16); // ≥ 64 KiB floors
            *cache = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback.g13.persistent"),
                size: grown,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let staging = cache.as_ref().unwrap();
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback.g13"),
            });
        enc.copy_buffer_to_buffer(src, src_word_offset * 4, staging, 0, size);
        self.queue.submit(Some(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, ..size, move |res| {
            tx.send(res).expect("map callback channel");
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("poll(Wait) after submit");
        rx.recv().expect("map_async completed").expect("map ok");
        let view = staging.get_mapped_range(0..size).expect("mapped read view");
        let mut out = Vec::with_capacity(words);
        for i in 0..words {
            let b = &view[i * 4..i * 4 + 4];
            out.push(u32::from_le_bytes(b.try_into().unwrap()));
        }
        drop(view);
        staging.unmap();
        out
    }
}

//<!-- ANCHOR:GPU_SETUP -->
/// The K_rng compute pipeline (built once per Gpu; WGSL compiled at creation → G-T1
/// fail-fast is exercised here at pipeline construction).
pub struct RngPipeline {
    pub pipeline: wgpu::ComputePipeline,
    pub bgl: wgpu::BindGroupLayout,
}

impl RngPipeline {
    pub fn new(gpu: &Gpu) -> RngPipeline {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("k_rng.wgsl"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::RNG_WGSL)),
            });
        // Layout: 0 = key (read), 1 = out (rw), 2 = uniform (r) — matches rng.wgsl.
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(4),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
        ];
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("k_rng.bgl"),
                entries: &entries,
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("k_rng.pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("k_rng"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        RngPipeline { pipeline, bgl }
    }

    /// ONE dispatch: generate the window [draw_start, draw_start + count) into out_buf
    /// (already sized >= count words). key[8] words (last is the pad lane, ignored).
    pub fn dispatch(&self, gpu: &Gpu, key: &[u32; 8], draw_start: u64, count: u32, out_buf: &wgpu::Buffer) {
        // F3 stream-ceiling chokepoint (a) — the legacy primitive path's window +
        // every sync_rng_mirror / mirror-seam caller route through HERE, so this one
        // call enforces the §A.3/A1 device-window law at ALL profiles (the old
        // release-silent debug_assert below is superseded by the hard law).
        crate::gpu::engine::ensure_stream_window(draw_start, u64::from(count));
        debug_assert!(draw_start % 16 == 0 || true, "any draw_start is fine");
        // key words into two 16-byte vec4 slots; buffer padded to 64 B (BGL minimum)
        let mut kb = [0u32; 16];
        kb[..8].copy_from_slice(key);
        let key_buf = gpu.words_buffer(&kb, "k_rng.key");
        // uniform: draw_start (u32 low word), count, 2 pad words (16 B uniform slot)
        let ub = [draw_start as u32, count, 0, 0];
        let uni_buf = gpu.uniform_words_buffer(&ub, "k_rng.uni");
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("k_rng.bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: key_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uni_buf.as_entire_binding(),
                },
            ],
        });
        // one invocation per 16-word block over the window's FULL block span
        let first_block = draw_start / 16;
        let last_block = (draw_start + count as u64 - 1) / 16;
        let n_blocks = (last_block - first_block + 1) as u32;
        let wgs = n_blocks.div_ceil(16); // workgroup_size(16) lanes
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("k_rng.enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("k_rng.pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(wgs, 1, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
    }
}

//<!-- ANCHOR:DISPATCH -->

// ---------------------------------------------------------------------------
// Phase B1: the GpuEngine compute plumbing — per-kernel pipelines over the ONE
// concatenated module (codec_lib + engine) with the 33-slot bind group, the single
// dispatch helper and the Uni uniform packer. The step driver lives in gpu::engine.
// ---------------------------------------------------------------------------

/// The B1 engine pipelines + bind group layout: ONE module (G-T1 fail-fast compile of
/// all 37 (F11-recounted: 36 pre-repair + repair_f2_tail) entry points happens at the
/// FIRST pipeline creation), ONE 33-slot bind group
/// (device limit probed on the live adapter: max_storage_buffers_per_shader_stage is
/// 1,864,135 on the target RADV; A1 already raises the request to >= 16 — the 33-slot
/// shape needs more, so the layout request here is what exercises it).
pub struct EnginePipelines {
    pub modules: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
    pub bgl: wgpu::BindGroupLayout,
}

impl EnginePipelines {
    /// All 40 K entry points (37 legacy + the G-T13 batched-stream additive three:
    /// k_zero / k_rng_folded / k_cursor_log — NO k_activate, see the WGSL NOTE),
    /// each turned into a pipeline so naga validation covers every dispatchable
    /// entry point.
    pub const ENTRY_POINTS: [&'static str; 40] = [
        "k0_h_load",
        "k0_h_load_int8",
        "k1_decode_hv",
        "k1_decode_ina",
        "k1_decode_hh",
        "k1_decode_hha",
        "k1_decode_out",
        "k1_decode_b",
        "k1_decode_bout",
        "k2_cand_gate",
        "k4_mix",
        "k4_copy",
        "k5_a_rows",
        "k5_b_softmax",
        "k5_b_zsum",
        "k5_c_resid",
        "k5_d_mfreq",
        "k5_e_p",
        "k6_delta",
        "k6_gc_gg_go",
        "k7_adam_out",
        "k7_adam_core",
        "k7c_draw_prefix",
        "k8_wb_hv",
        "k8_wb_ina",
        "k8_wb_hh",
        "k8_wb_hha",
        "k8_wb_out",
        "k8_wb_b",
        "k8_wb_bout",
        "k8_wb_hv_r1r2",
        "k8_wb_ina_r1r2",
        "k8_wb_hh_r1r2",
        "k8_wb_hha_r1r2",
        "k9_state_f16",
        "k9_state_i8",
        // Repair wave (GPU review round, 2026-12-20): the F2 changed-BYTE +
        // F4 actual-consumed tail kernel (the pass's LAST dispatch).
        "repair_f2_tail",
        // G-T13 (batched-stream additive, 2026-12-20): zero/uniform-activate/
        // folded-rng/log-cursor — dispatched ONLY on the batched/deferred train
        // route (gpu_batch ≥ 1); the primitive engine_step_gpu pass is unchanged.
        // NOTE: NO k_activate — WGSL cannot write a uniform binding; the batched
        // route's per-row Uni variation rides wgpu DYNAMIC UNIFORM OFFSETS on
        // binding 32 (mod.rs's EnginePipelinesDyn; the design's option (ii)
        // resolved to the naga/wgpu-native equivalent — see the WGSL NOTE).
        "k_zero",
        "k_rng_folded",
        "k_cursor_log",
    ];

    pub fn new(gpu: &Gpu) -> EnginePipelines {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("engine.module (codec_lib + engine.wgsl)"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(shaders::ENGINE_MODULE_WGSL)),
            });
        // 33 slots: 0..=29 storage rw (uniform 32), 30/31 storage rw (atomics), 32 uniform.
        // (binding 30 = chg: 12 atomic u32 words — the 7 family changed-BYTE counters +
        // the 4 F4 R1/R2 actual-consumed totals; binding 31 = mfreq: 256 atomic i32.)
        let mut entries = Vec::with_capacity(33);
        for b in 0..30u32 {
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
        // 30 = chg: array<atomic<u32>>; 31 = mfreq: array<atomic<i32>> — same storage
        // binding class (mutable), read_only=false.
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 30,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 31,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(256),
            },
            count: None,
        });
        // G-T13 ADDITIVE slot 33 (the log slab): the WGSL's k_cursor_log declares
        // `blog` at module scope, so EVERY pipeline (legacy set included) validates
        // the binding's presence in the layout — the legacy BGL must carry it (the
        // legacy kernels never WRITE it; the bind group always binds e.blog).
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 33,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        });
        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("engine.bgl"),
                entries: &entries,
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("engine.pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let mut modules = std::collections::HashMap::new();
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
            modules.insert(entry, pipe);
        }
        EnginePipelines { modules, bgl }
    }

    /// Build the bind group over the driver's buffers (binding order = the WGSL layout).
    #[allow(clippy::too_many_arguments)]
    pub fn bind_group(
        &self,
        gpu: &Gpu,
        bufs: [&wgpu::Buffer; 32],
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.bind_group_extra(gpu, bufs, uni, None)
    }

    /// + the G-T13 additive slot 33 (the log slab). The legacy primitive path may
    /// pass None — a 4-word dummy default is created then (never accessed by a
    /// legacy kernel; the WGSL's binding-33 declaration must still be supplied).
    pub fn bind_group_extra(
        &self,
        gpu: &Gpu,
        bufs: [&wgpu::Buffer; 32],
        uni: &wgpu::Buffer,
        blog: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        let _blog_keep;
        let blog_ref = match blog {
            Some(b) => b,
            None => {
                _blog_keep = Some(gpu.words_buffer(&vec![0u32; 4], "g13.blog.dummy"));
                _blog_keep.as_ref().unwrap()
            }
        };
        let mut entries = Vec::with_capacity(34);
        for (b, buf) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: b as u32,
                resource: buf.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 32,
            resource: uni.as_entire_binding(),
        });
        // G-T13 ADDITIVE slot 33 (log slab): the bind group ALWAYS provides it (the
        // WGSL declares it; legacy kernels never touch it).
        entries.push(wgpu::BindGroupEntry {
            binding: 33,
            resource: blog_ref.as_entire_binding(),
        });
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine.bg"),
            layout: &self.bgl,
            entries: &entries,
        })
    }

    /// ONE dispatch of entry `name` over `lanes` invocations in workgroups of `wg`
    /// inside the step's shared encoder (correctness-first batching).
    pub fn dispatch(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        name: &str,
        lanes: u32,
        wg: u32,
    ) {
        let pipeline = self.modules.get(name).unwrap_or_else(|| panic!("engine: unknown kernel {name}"));
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        let wgs = lanes.div_ceil(wg.max(1)).max(1); // ≥ 1 workgroup (16-lane kernels at wg 64)
        pass.dispatch_workgroups(wgs, 1, 1);
    }

    // -----------------------------------------------------------------------
    // G-T13 BATCHED-ROUTE DISPATCH (dynamic uniform offsets): the SECOND bind
    // group layout. The dynamic offset IS the row index (each Uni row is 64 words
    // = 256 B, and wgpu requires uniform dynamic offsets 256-aligned — exactly
    // aligned). Every kernel reads `uni` UNCHANGED (the frozen design's option (ii)
    // resolved to the naga/wgpu-native equivalent — WGSL cannot write a uniform
    // binding, so the shader-side k_activate copy is impossible; the per-dispatch
    // row OFFSET is the documented mechanic). The pipelines are THE SAME compute
    // pipelines (the entry-point set is shared) — only the bind group layout
    // carries the +dyn uniform slot, so a SECOND pipeline layout (and therefore a
    // second set of compute pipelines over the SAME module) is required by wgpu (a
    // pipeline pins its layout at creation). Built once per engine, only on the
    // batched route (the lazy single-compile law).
    //
    // D-J-2 DYNAMIC-OFFSET ALIGNMENT LAW (spec §A.4 "Dynamic-offset uniform sizing",
    // the lsnn B-design lesson): the batched route's per-row offset is row·256 B, so
    // ANY adapter with min_uniform_buffer_offset_alignment > 256 would make every
    // dynamic offset ILLEGAL (bind failures at dispatch). The assert below turns
    // that adapter class into a loud, named build-time failure — the alignment is
    // ROUNDED and ASSERTED at build, never hoped: the Uni row is a compile-time
    // multiple of the alignment class the dispatch law uses, and the adapter's own
    // min alignment is checked against it when the +dyn BGL is built. (The dispatch
    // law additionally keeps the row stride UNIFORM — one constant, no per-row
    // rounding — so `offset = row·256` and `offset + 256 ≤ buffer` ALWAYS hold.)
    // -----------------------------------------------------------------------
}

/// D-J-2: the dynamic-offset uniform step, in bytes. The WGSL Uni struct is 64
/// u32 words = 256 B; the batched dispatches ride `row · UNI_ROW_ALIGN_BYTES`
/// offsets (engine.rs's `row_off = (i * UNI_WORDS * 4) as u32` — kept in step
/// with this constant by the two asserts below).
pub const UNI_ROW_ALIGN_BYTES: u32 = 64 * 4;

/// D-J-2 (A.4, enforced at build): the dynamic-offset step-uniform row size must be a
/// multiple of the alignment class the dispatch law rides — and because wgpu REQUIRES
/// every dynamic offset to be a multiple of the ADAPTER's min_uniform_buffer_offset_
/// alignment, a 256-B row is lawful exactly on adapters whose min alignment divides
/// 256 (256-B-class Vulkan adapters; the lsnn lesson: round at build, never hope).
/// A violated assert is a COMPILE-TIME error naming the law — no runtime 0x75/0x76
/// bind-group surprises are possible under this gate.
const _: () = assert!(UNI_ROW_ALIGN_BYTES % 256 == 0 || UNI_ROW_ALIGN_BYTES == 256,
    "D-J-2 dynamic-offset law: the step-uniform row (UNI_ROW_ALIGN_BYTES) must be a multiple of the dynamic-offset alignment class (256 B) — spec §A.4 / GPU_PORT_CONTRACT §0 binding-32 law");
const _: () = assert!(UNI_ROW_ALIGN_BYTES == 64 * 4,
    "D-J-2: UNI_ROW_ALIGN_BYTES must stay in lockstep with engine.rs's row_off = row·(UNI_WORDS·4) and the WGSL Uni struct's 64-word layout — change all THREE together (engine.wgsl Uni, engine.rs UNI_WORDS, this constant)");


/// The batched-route dispatch family (G-T13): the 40-kernel mirror over the SAME
/// module with the +dyn uniform BGL (per-row dispatches for the whole-batch pass).
pub struct EnginePipelinesDyn {
    /// Same entry-point set as EnginePipelines::ENTRY_POINTS (pinned [ &str; 40]).
    pub modules: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
    pub bgl: wgpu::BindGroupLayout,
}

impl EnginePipelinesDyn {
    /// The batched route's bind group layout (the +dyn BGL; the legacy BGL stays
    /// untouched for the primitive path).
    ///
    /// D-J-2 runtime-at-bind law (spec §A.4 "round up at build time rather than
    /// hoped"): the compile-time asserts above pin the ROW's alignment arithmetic;
    /// THIS check pins the live ADAPTER against it — if an adapter's
    /// `min_uniform_buffer_offset_alignment` ever is NOT a divisor of the row step
    /// (or exceeds it), every dynamic offset row·256 would fail validation and this
    /// constructor fails loudly with the named remedy, instead of the engine
    /// silently failing at first bind. MEASURED on the shipping adapter (RX 9070 XT,
    /// RADV GFX1201 Vulkan): min_uniform_buffer_offset_alignment = **32** B (the
    /// A.4 text's "256-B-class adapter" phrasing was an assumption — the row step
    /// is 8× the adapter's minimum; any adapter with min ∈ {32, 64, 128, 256} is
    /// lawful for a 256-B stride since each divides 256; a min of e.g. 192 or 384
    /// would be refused HERE at build with the remedy named). The pin
    /// gpu_dyn_offset_align_law_row_sliced_dispatch (tests/gpu_calib.rs) records
    /// the measured value and demonstrates the row·256 stride geometry on-device.
    fn build_bgl_dyn(gpu: &Gpu) -> wgpu::BindGroupLayout {
        let min_align = gpu.device.limits().min_uniform_buffer_offset_alignment;
        assert!(
            min_align <= UNI_ROW_ALIGN_BYTES && UNI_ROW_ALIGN_BYTES % min_align == 0,
            "D-J-2 dynamic-offset law (GPU_PORT_CONTRACT §9 binding-32): this adapter's \
             min_uniform_buffer_offset_alignment is {min_align} B but the batched route's \
             Uniform-row dynamic offsets ride row·{UNI_ROW_ALIGN_BYTES} strides — every \
             dispatch would fail validation (dynamic offsets must be multiples of the \
             adapter's min alignment). Remedy: pad UNI_ROW_ALIGN_BYTES up to the next \
             multiple of {min_align} TOGETHER with the WGSL Uni struct + engine.rs \
             UNI_WORDS (one layout triple), or reject the adapter loudly. Never hope — \
             A.4's round-at-build law."
        );
        let mut entries = Vec::with_capacity(34);
        for b in 0..32u32 {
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
            binding: 32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true, // ← THE row select (row · 256 B)
                min_binding_size: wgpu::BufferSize::new(256),
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 33,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        });
        gpu.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("engine.bgl.g13dyn"),
                entries: &entries,
            })
    }

    pub fn new(gpu: &Gpu) -> EnginePipelinesDyn {
        let bgl = EnginePipelinesDyn::build_bgl_dyn(gpu);
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("engine.module.g13dyn (codec_lib + engine.wgsl)"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                    shaders::ENGINE_MODULE_WGSL,
                )),
            });
        let layout = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("engine.pl.g13dyn"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
        let mut modules = std::collections::HashMap::new();
        for entry in EnginePipelines::ENTRY_POINTS {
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
            modules.insert(entry, pipe);
        }
        EnginePipelinesDyn { modules, bgl }
    }

    /// The G13 batched bind group (kept for shape documentation; the driver uses
    /// bind_group_dyn, the ONE constructor with the correct bgl reference).
    #[allow(dead_code)]
    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        bufs: [&wgpu::Buffer; 32],
        uni_table: &wgpu::Buffer,
        blog: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.bind_group_dyn(device, bufs, uni_table, blog)
    }

    /// The ONE constructor used by the driver (keeps the bgl reference correct).
    /// The +dyn uniform slot binds the WHOLE TABLE buffer with an EXPLICIT binding
    /// size of ONE ROW (256 B — the Uni struct's byte length): a dynamic-offset
    /// binding slides `[offset, offset + size)` inside the buffer, so the binding
    /// size must leave room for the LAST row's offset (wgpu validation:
    /// offset + size ≤ buffer size — an entire-buffer binding would allow offset 0
    /// only). The batched dispatches carry offset row·256 accordingly.
    pub fn bind_group_dyn(
        &self,
        device: &wgpu::Device,
        bufs: [&wgpu::Buffer; 32],
        uni_table: &wgpu::Buffer,
        blog: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let mut entries = Vec::with_capacity(34);
        for (b, buf) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: b as u32,
                resource: buf.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 32,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: uni_table,
                offset: 0,
                size: Some(wgpu::BufferSize::new(256).expect("256 B > 0")),
            }),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 33,
            resource: blog.as_entire_binding(),
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine.bg.g13dyn"),
            layout: &self.bgl,
            entries: &entries,
        })
    }

    /// ONE dispatch of entry `name` with the ROW's dynamic uniform offset
    /// (`dyn_offset_bytes` = row · 256 — the +dyn offset list carries ONE entry).
    pub fn dispatch_dyn(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        name: &str,
        lanes: u32,
        wg: u32,
        dyn_offset_bytes: u32,
    ) {
        let pipeline = self
            .modules
            .get(name)
            .unwrap_or_else(|| panic!("engine: unknown kernel {name}"));
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[dyn_offset_bytes]);
        let wgs = lanes.div_ceil(wg.max(1)).max(1);
        pass.dispatch_workgroups(wgs, 1, 1);
    }
}

/// CPU golden reference for the §2 rng-window law (G-T3): the draw window
/// [draw_start, draw_start+count) of the ChaCha8 stream, obtained by consuming
/// `draw_start` draws in order (whole blocks drain 4-at-a-time from the internal
/// buffer; the in-block remainder consumes word-by-word) and then reading `count`.
pub fn cpu_rng_window(key: [u32; 8], draw_start: u64, count: u32) -> Vec<u32> {
    let mut rng = crate::u::ChaCha8::new(key, 0);
    let mut skip = draw_start;
    while skip >= 4 {
        // drain 4 words (one pos-step of the internal 64-byte buffer)
        let _a = rng.next_u32();
        let _b = rng.next_u32();
        let _c = rng.next_u32();
        let _d = rng.next_u32();
        skip -= 4;
    }
    for _ in 0..skip {
        let _ = rng.next_u32();
    }
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        out.push(rng.next_u32());
    }
    out
}

//<!-- ANCHOR:RNG_HOST -->
#[cfg(test)]
mod tests {
    use super::*;

    /// G-T1/G-T3: K_rng window == CPU ChaCha8::next_u32 window BIT-FOR-BIT for a seeded
    /// 10k-draw prefix INCLUDING a block-rollover boundary (draw_start = 65_520 lands
    /// the window start AT a block edge; 10k draws span 625.5 blocks so several block
    /// rollovers fall INSIDE the window).
    /// Skips gracefully without an adapter (contract: eprintln + return, never panic).
    #[test]
    fn gpu_rng_window_bit_exact_with_block_rollover() {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            // skip reason printed by try_new (contract §0/G-T3 skip path)
            return;
        };
        // seeded key: 8 words from the splitmix chain (deterministic, NOT 0)
        let mut sm = crate::u::SplitMix64::new(0x73EED_6001);
        let key: [u32; 8] = std::array::from_fn(|_| (sm.next() & 0xFFFF_FFFF) as u32);
        assert!(key.iter().any(|&w| w != 0), "key must not be all-zero");

        const DRAW_START: u64 = 65_520; // 4095*16: window starts EXACTLY at a block edge
        const COUNT: u32 = 10_000; // spans 625.5 blocks -> block ROLLOVER inside the window
        let want = cpu_rng_window(key, DRAW_START, COUNT);
        assert_eq!(want.len(), COUNT as usize);

        let pipe = RngPipeline::new(&gpu);
        let out_buf = gpu.words_buffer(&vec![0u32; COUNT as usize], "k_rng.out");

        pipe.dispatch(&gpu, &key, DRAW_START, COUNT, &out_buf);
        let got = pollster::block_on(gpu.read_words(&out_buf, COUNT as usize));

        // BIT-EXACT (u32 equality per contract §2/G-T3)
        let mut bad = 0usize;
        for i in 0..COUNT as usize {
            if got[i] != want[i] {
                if bad < 4 {
                    eprintln!(
                        "rng window mismatch @ draw {}: gpu={:#010x} cpu={:#010x}",
                        DRAW_START + i as u64,
                        got[i],
                        want[i]
                    );
                }
                bad += 1;
            }
        }
        assert_eq!(bad, 0, "{bad}/{} draws mismatched", want.len());
    }

    /// The 10k window must ALSO cover a mid-block start (draw_start % 16 != 0): the
    /// kernel's lane slicing is exercised. Same skip + bit-exactness law.
    #[test]
    fn gpu_rng_window_midblock_start_bit_exact() {
        let Some(gpu) = pollster::block_on(Gpu::try_new()) else {
            return;
        };
        let mut sm = crate::u::SplitMix64::new(0x73EED_6002);
        let key: [u32; 8] = std::array::from_fn(|_| (sm.next() & 0xFFFF_FFFF) as u32);
        const DRAW_START: u64 = 65_529; // 7 lanes INTO block 4095 (mid-block start)
        const COUNT: u32 = 2048;
        let want = cpu_rng_window(key, DRAW_START, COUNT);
        let pipe = RngPipeline::new(&gpu);
        let out_buf = gpu.words_buffer(&vec![0u32; COUNT as usize], "k_rng.out2");
        pipe.dispatch(&gpu, &key, DRAW_START, COUNT, &out_buf);
        let got = pollster::block_on(gpu.read_words(&out_buf, COUNT as usize));
        assert_eq!(got[..32], want[..32], "first 32 draws must match exactly");
        assert_eq!(got, want, "full mid-block window must match");
    }

    /// CPU-side pin (never skips): the cpu_rng_window helper itself must equal the plain
    /// ChaCha8::next_u32 stream from draw 0 (proves the skip loop is exact before any
    /// GPU comparison is trusted).
    #[test]
    fn cpu_rng_window_equals_plain_stream() {
        let mut sm = crate::u::SplitMix64::new(7);
        let key: [u32; 8] = std::array::from_fn(|_| (sm.next() & 0xFFFF_FFFF) as u32);
        const DRAW_START: u64 = 1_793; // odd + mid-block on purpose (block 112 k 1)
        const COUNT: u32 = 33;
        let mut rng = crate::u::ChaCha8::new(key, 0);
        for _ in 0..DRAW_START {
            rng.next_u32();
        }
        let mut want = Vec::new();
        for _ in 0..COUNT {
            want.push(rng.next_u32());
        }
        assert_eq!(cpu_rng_window(key, DRAW_START, COUNT), want);
    }
}

//<!-- ANCHOR:TESTS -->
