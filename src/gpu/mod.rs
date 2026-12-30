pub mod deep_driver;
pub mod deep_engine;
pub mod deep_pack;
pub mod driver;
pub mod pack;
pub mod util;

pub mod shaders {
    pub const RNG_WGSL: &str = include_str!("shaders/rng.wgsl");
    pub const CODEC_LIB_WGSL: &str = include_str!("shaders/codec_lib.wgsl");
    pub const DEEP_WGSL: &str = include_str!("shaders/deep.wgsl");
    pub const DEEP_MODULE_WGSL: &str = concat!(
        include_str!("shaders/codec_lib.wgsl"),
        include_str!("shaders/deep.wgsl")
    );
}

use wgpu::util::DeviceExt;

/// Round-6 DEFERRED READBACK ("next-chunk-entry consumption"): one
/// copy_buffer_to_buffer recorded into the CALLER's command encoder (it
/// rides inside the chunk's own submission, ordered after the compute
/// pass) and consumed at flush time. `src` is kept in the record —
/// unread at flush, but it pins the source buffer's lifetime until the
/// mapped drain and documents the copy's exact provenance.
struct DeferredRecord {
    #[allow(dead_code)] // contract/diagnostic only (see struct doc)
    src: wgpu::Buffer,
    #[allow(dead_code)] // provenance record; unread at flush (see struct doc)
    src_word_off: u64,
    words: usize,
    slot_word_base: usize,
}

/// A chunk's full deferred readback slab: contiguous staging slots in
/// record order, size-checked against the persistent staging buffer at
/// defer time.
struct PendingSlab {
    slab_bytes: u64,
    records: Vec<DeferredRecord>,
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: String,
    staging: std::sync::Mutex<Option<wgpu::Buffer>>,
    /// Pending deferred readback (Gpu::defer_copy → Gpu::flush_deferred).
    /// The staging map is armed ONLY at flush; between defer and flush the
    /// staging buffer stays unmapped, so Gpu::read_ranges refuses to run
    /// while this is Some (see its leading guard).
    pending: std::sync::Mutex<Option<PendingSlab>>,
}

impl Gpu {
    pub async fn try_new() -> Option<Gpu> {
        const STORAGE_BUFFERS_REQUIRED: u32 = crate::gpu::deep_engine::DEEP_STORAGE_BUFFERS;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
        {
            Ok(a) => a,
            Err(e) => {
                eprintln!("gpu: no adapter available ({e}); skipping GPU path (need GPU compute)");
                return None;
            }
        };
        let info = adapter.get_info();
        let info = format!("{} ({:?})", info.name, info.backend);
        let adapter_limits = adapter.limits();
        if adapter_limits.max_storage_buffers_per_shader_stage < STORAGE_BUFFERS_REQUIRED {
            eprintln!(
                "gpu: adapter supports {} storage buffers per shader stage, teen6 needs {STORAGE_BUFFERS_REQUIRED}; skipping GPU path",
                adapter_limits.max_storage_buffers_per_shader_stage
            );
            return None;
        }
        let mut limits = adapter_limits;
        limits.max_storage_buffers_per_shader_stage = limits
            .max_storage_buffers_per_shader_stage
            .max(STORAGE_BUFFERS_REQUIRED);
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
            pending: std::sync::Mutex::new(None),
        })
    }

    fn le_words_bytes(words: &[u32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    /// Whether a deferred readback slab is awaiting its flush. A pending
    /// slab has NOT armed any staging map (the map happens at flush), but
    /// it does own staging slots, so read_ranges must refuse to run while
    /// this is true.
    pub fn has_deferred(&self) -> bool {
        let pending = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pending.is_some()
    }

    /// Round-6 deferred readback, defer half: record one
    /// `copy_buffer_to_buffer` into the CALLER's encoder (src_word_off is a
    /// WORD offset; the copy lands at slot_word_base in the persistent
    /// staging buffer). The copy rides inside the chunk's own submission,
    /// ordered after its compute pass, so no separate readback encoder or
    /// second submit is needed. The staging map is armed only at
    /// flush_deferred. Fail-fast (panic) on any staging-cap overflow —
    /// the READBACK_CHUNK_WORDS slab law must hold even under deferral.
    pub fn defer_copy(
        &self,
        enc: &mut wgpu::CommandEncoder,
        src: &wgpu::Buffer,
        src_word_off: u64,
        words: usize,
    ) {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let slab = pending.get_or_insert_with(|| PendingSlab {
            slab_bytes: 0,
            records: Vec::new(),
        });
        if slab.records.is_empty() {
            debug_assert!(
                slab.slab_bytes == 0,
                "gpu: deferred slab with slab_bytes but no records"
            );
        }
        let total_words: usize = slab
            .records
            .iter()
            .map(|r| r.words)
            .sum::<usize>()
            .checked_add(words)
            .expect("gpu: deferred readback word count overflows usize");
        if total_words > Self::STAGING_CAP_WORDS {
            panic!(
                "gpu: deferred readback {} words exceeds the staging cap \
                 {} words (READBACK_CHUNK_WORDS law)",
                total_words,
                Self::STAGING_CAP_WORDS
            );
        }
        let slot_word_base = (slab.slab_bytes / 4) as usize;
        let staging = self.staging_ref();
        enc.copy_buffer_to_buffer(
            src,
            src_word_off * 4,
            &staging,
            (slot_word_base * 4) as u64,
            (words as u64) * 4,
        );
        slab.slab_bytes += (words as u64) * 4;
        slab.records.push(DeferredRecord {
            src: src.clone(),
            src_word_off,
            words,
            slot_word_base,
        });
    }

    /// The persistent staging readback buffer, creating (or recreating at
    /// the current cap) it under the locked `staging` cache. The lock is
    /// taken per call and dropped immediately: defer/freeze only records
    /// copies, and the flush drain does not touch staging through this
    /// path, so no lock cycle can be held across a map cycle.
    fn staging_ref(&self) -> wgpu::Buffer {
        let mut cache = self
            .staging
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_staging(&mut cache).clone()
    }

    /// Round-6 deferred readback, flush half: consume an armed (deferred)
    /// readback slab. Empty pending ⇒ empty vecs. Otherwise: arm the
    /// staging map over the slab, poll(Wait) for the chunk's submission
    /// (the copies are already ordered after its compute pass), drain the
    /// mapped words slot-by-slot in record order, unmap — exactly the
    /// map/poll/get_mapped_range/unmap protocol of read_ranges. Returns
    /// each record's words in record order.
    pub fn flush_deferred(&self) -> Vec<Vec<u32>> {
        let slab = match self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            Some(slab) => slab,
            None => return Vec::new(),
        };
        if slab.records.is_empty() {
            debug_assert!(slab.slab_bytes == 0, "gpu: armed empty deferred slab");
            return Vec::new();
        }
        debug_assert!(slab.slab_bytes > 0 && slab.slab_bytes % 4 == 0);
        let pass_bytes = slab.slab_bytes;
        let staging = self.staging_ref();
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, 0..pass_bytes, move |res| {
            tx.send(res).expect("map callback channel");
        });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("poll(Wait) after the chunk submit (deferred readback)");
        rx.recv()
            .expect("map_async completed")
            .expect("map ok (deferred readback)");
        let view = staging
            .get_mapped_range(0..pass_bytes)
            .expect("mapped deferred readback view");
        let mut outs: Vec<Vec<u32>> = Vec::with_capacity(slab.records.len());
        for rec in slab.records.iter() {
            let mut rec_words = Vec::with_capacity(rec.words);
            for j in 0..rec.words {
                let b = &view[(rec.slot_word_base + j) * 4..(rec.slot_word_base + j) * 4 + 4];
                rec_words.push(u32::from_le_bytes(b.try_into().unwrap()));
            }
            outs.push(rec_words);
        }
        drop(view);
        staging.unmap();
        outs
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
        if self.has_deferred() {
            panic!(
                "gpu: read_ranges while a deferred readback is pending (staging law: \
                 at most one armed map — call Gpu::flush_deferred, e.g. via \
                 DeepGpuEngine::sync_rng_bookkeeping, before a synchronous readback)"
            );
        }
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

    /// Binds the RNG pipeline into an EXISTING compute pass and dispatches
    /// the window (the caller owns the pass). Used by the deep chunk step,
    /// which folds the window regeneration in as the pass's FIRST dispatch:
    /// the chunk pass's implicit inter-dispatch barriers order these rngd
    /// writes before every k_decode/k_writeback/k_state_wb read.
    pub fn dispatch_into(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        bg: &wgpu::BindGroup,
        wgs: u32,
    ) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(wgs, 1, 1);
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
        crate::gpu::util::ensure_stream_window(draw_start, u64::from(count));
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
