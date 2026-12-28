pub mod deep_driver;
pub mod deep_engine;
pub mod deep_pack;
pub mod driver;
pub mod engine;
pub mod pack;

pub use pack::{build_layout, unpack_param_bytes, Layout, Packed};

pub mod shaders {
    pub const RNG_WGSL: &str = include_str!("shaders/rng.wgsl");
    pub const CODEC_LIB_WGSL: &str = include_str!("shaders/codec_lib.wgsl");
    pub const ENGINE_WGSL: &str = include_str!("shaders/engine.wgsl");
    pub const DEEP_WGSL: &str = include_str!("shaders/deep.wgsl");
    pub const ENGINE_MODULE_WGSL: &str = concat!(
        include_str!("shaders/codec_lib.wgsl"),
        include_str!("shaders/engine.wgsl")
    );
    pub const DEEP_MODULE_WGSL: &str = concat!(
        include_str!("shaders/codec_lib.wgsl"),
        include_str!("shaders/deep.wgsl")
    );
}

use wgpu::util::DeviceExt;

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: String,
    staging: std::sync::Mutex<Option<wgpu::Buffer>>,
}

pub const ENGINE_STORAGE_BUFFERS: u32 = 33;

impl Gpu {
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
        let adapter_limits = adapter.limits();
        if adapter_limits.max_storage_buffers_per_shader_stage < ENGINE_STORAGE_BUFFERS {
            eprintln!(
                "gpu: adapter supports {} storage buffers per shader stage, teen6 needs {ENGINE_STORAGE_BUFFERS}; skipping GPU path",
                adapter_limits.max_storage_buffers_per_shader_stage
            );
            return None;
        }
        let mut limits = adapter_limits;
        limits.max_storage_buffers_per_shader_stage = limits
            .max_storage_buffers_per_shader_stage
            .max(ENGINE_STORAGE_BUFFERS);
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
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            panic!("gpu: uncaptured wgpu error (fail-fast, G-T1): {e}");
        }));
        Some(Gpu {
            device,
            queue,
            info,
            staging: std::sync::Mutex::new(None),
        })
    }

    fn le_words_bytes(words: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    pub fn words_buffer(&self, words: &[u32], label: &'static str) -> wgpu::Buffer {
        let bytes = Self::le_words_bytes(words);
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
    }

    pub fn uniform_words_buffer(&self, words: &[u32], label: &'static str) -> wgpu::Buffer {
        let bytes = Self::le_words_bytes(words);
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
    }

    const READBACK_CHUNK_WORDS: usize = 16_777_216;
    const STAGING_CAP_WORDS: usize = Self::READBACK_CHUNK_WORDS;
    const STAGING_CAP_BYTES: u64 = (Self::STAGING_CAP_WORDS * 4) as u64;

    pub fn read_ranges(&self, ranges: &mut [(&wgpu::Buffer, u64, usize, &mut Vec<u32>)]) {
        for r in ranges.iter_mut() {
            r.3.resize(r.2, 0);
        }
        let total_words: usize = ranges.iter().map(|r| r.2).sum();
        if total_words == 0 {
            return;
        }

        let mut cache: std::sync::MutexGuard<'_, Option<wgpu::Buffer>> =
            self.staging.lock().unwrap_or_else(|e| e.into_inner());
        let staging = self.ensure_staging(&mut cache);

        let mut cursors: Vec<usize> = vec![0; ranges.len()];
        loop {
            let mut slots: Vec<(usize, usize, usize)> = Vec::new(); // (range, start_word, chunk_words)
            let mut budget: usize = Self::READBACK_CHUNK_WORDS;
            for i in 0..ranges.len() {
                if budget == 0 {
                    break;
                }
                if cursors[i] >= ranges[i].2 {
                    continue;
                }
                let cw = (ranges[i].2 - cursors[i]).min(budget);
                slots.push((i, cursors[i], cw));
                cursors[i] += cw;
                budget -= cw;
            }
            if slots.is_empty() {
                break;
            }
            let pass_bytes = (slots.iter().map(|&(_, _, cw)| cw).sum::<usize>() * 4) as u64;
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback.f4"),
                });
            let mut slot_word_base: usize = 0;
            for &(r, start, cw) in slots.iter() {
                let src = ranges[r].0;
                let src_byte = ranges[r].1 * 4 + (start as u64) * 4;
                let dst_byte = (slot_word_base * 4) as u64;
                enc.copy_buffer_to_buffer(src, src_byte, staging, dst_byte, (cw * 4) as u64);
                slot_word_base += cw;
            }
            self.queue.submit(Some(enc.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            staging.map_async(wgpu::MapMode::Read, 0..pass_bytes, move |res| {
                tx.send(res).expect("map callback channel");
            });
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("poll(Wait) after readback submit");
            rx.recv().expect("map_async completed").expect("map ok");
            let view = staging
                .get_mapped_range(0..pass_bytes)
                .expect("mapped readback view");
            let mut slot_word_base: usize = 0;
            for &(r, start, cw) in slots.iter() {
                let out = &mut *ranges[r].3;
                for j in 0..cw {
                    let b = &view[(slot_word_base + j) * 4..(slot_word_base + j) * 4 + 4];
                    out[start + j] = u32::from_le_bytes(b.try_into().unwrap());
                }
                slot_word_base += cw;
            }
            drop(view);
            staging.unmap();
        }
    }

    fn ensure_staging<'a>(&self, cache: &'a mut Option<wgpu::Buffer>) -> &'a wgpu::Buffer {
        let need = match cache {
            Some(buf) => buf.size() != Self::STAGING_CAP_BYTES,
            None => true,
        };
        if need {
            *cache = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback.f10.persistent"),
                size: Self::STAGING_CAP_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        cache.as_ref().unwrap()
    }

    pub(crate) fn read_staging_words(
        &self,
        src: &wgpu::Buffer,
        src_word_offset: u64,
        words: usize,
    ) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        self.read_ranges(&mut [(src, src_word_offset, words, &mut out)]);
        out
    }
}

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

    pub fn dispatch(
        &self,
        gpu: &Gpu,
        key: &[u32; 8],
        draw_start: u64,
        count: u32,
        out_buf: &wgpu::Buffer,
    ) {
        if count == 0 {
            return;
        }
        crate::gpu::engine::ensure_stream_window(draw_start, u64::from(count));
        let mut kb = [0u32; 16];
        kb[..8].copy_from_slice(key);
        let key_buf = gpu.words_buffer(&kb, "k_rng.key");
        let first_block = draw_start / 16;
        let last_block = (draw_start + count as u64 - 1) / 16;
        let n_blocks = (last_block - first_block + 1) as u32;
        let m = gpu.device.limits().max_compute_workgroups_per_dimension as u64;
        let s: u32 = m.min(u64::from(n_blocks).div_ceil(16)).max(1) as u32;
        let ub = [draw_start as u32, count, s, 0]; // uni.w2 = s (the SLICE-SPAN law)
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
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("k_rng.enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("k_rng.pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(s, 1, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
    }
}

pub struct EnginePipelines {
    pub pipes: Vec<wgpu::ComputePipeline>,
    index: std::collections::HashMap<&'static str, usize>,
    pub bgl: wgpu::BindGroupLayout,
}

impl EnginePipelines {
    pub const ENTRY_POINTS: [&'static str; 41] = [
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
        "k7c_counts",
        "k7c_prefix",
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
        "repair_f2_tail",
        "k_zero",
        "k_rng_folded",
        "k_cursor_log",
    ];

    pub fn new(gpu: &Gpu) -> EnginePipelines {
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("engine.module (codec_lib + engine.wgsl)"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(
                    shaders::ENGINE_MODULE_WGSL,
                )),
            });
        let mut entries = Vec::with_capacity(ENGINE_STORAGE_BUFFERS as usize + 1);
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
        let mut pipes = Vec::with_capacity(Self::ENTRY_POINTS.len());
        let mut index = std::collections::HashMap::with_capacity(Self::ENTRY_POINTS.len());
        for (slot, entry) in Self::ENTRY_POINTS.iter().enumerate() {
            let entry: &'static str = entry;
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
            let prev = index.insert(entry, slot);
            assert!(
                prev.is_none(),
                "engine: duplicate ENTRY_POINTS entry {entry}"
            );
            pipes.push(pipe);
        }
        EnginePipelines { pipes, index, bgl }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind_group(
        &self,
        gpu: &Gpu,
        bufs: [&wgpu::Buffer; 32],
        uni: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        self.bind_group_extra(gpu, bufs, uni, None)
    }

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
                let dummy_words =
                    crate::gpu::engine::LOG_ROWS_CAP * crate::gpu::engine::LOG_ROW_WORDS;
                _blog_keep = Some(gpu.words_buffer(&vec![0u32; dummy_words], "g13.blog.dummy"));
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
            None => panic!("engine: unknown kernel {name}"),
        };
        let pipeline = &self.pipes[idx];
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        let wgs = lanes.div_ceil(wg.max(1)).max(1);
        pass.dispatch_workgroups(wgs, 1, 1);
    }
}
