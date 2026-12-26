//! tests/gpu_codegen.rs — Phase A2 codec-kernel pins (GPU_PORT_CONTRACT §3/§5: G-T4,
//! G-T5, G-T6) + the G-T1-style fail-fast compile pin for `gpu/shaders/codec.wgsl`.
//!
//! Ground truth: src/u.rs (60/60 green, untouched). The HOST mirrors below are 1:1
//! u.rs ports used ONLY as device-free cross-checks; the pinned equality asserts run
//! against the GPU kernels through the A1 plumbing (gpu::Gpu) — all tests skip
//! gracefully without an adapter (eprintln + return; contract §5) and
//! TEEN6_REQUIRE_GPU=1 turns skip into failure (teen5 precedent, enforced in the
//! setup helper).
//!
//! G-T4 draw law: sr_f16 consumes one u.rs-law draw per element that does not exit
//! early (±0/±Inf/NaN AND |w| >= 2^16 never draw — u.rs:270/296); the golden window is
//! DEFINED by u.rs's own consumption (stream deltas replayed on a second stream),
//! so the CPU-adapter-free law tests and the GPU dispatch pins are the same window.

use teen6::gpu::Gpu;
use teen6::u::*;

const CODEC_WGSL: &str = include_str!("../src/gpu/shaders/codec.wgsl");

// ---------------------------------------------------------------------------
// HOST MIRRORS — 1:1 u.rs ports (goldens; never used as the unit under test on the
// CPU-side pins, which call the REAL u.rs fns).
// (NOTE: no RTNE mirror is shipped — every RTNE pin calls the REAL u.rs
// f32_to_f16_rtne directly; the GPU-vs-CPU equality through the kernel IS the pin.)
// ---------------------------------------------------------------------------

/// 1:1 port of u.rs sr_f16_code (u.rs:270) WITHOUT the rng (draw passed in, element-indexed);
/// `draws` = None means the element exits early (caller consumed no stream word).
fn m_sr_f16_code(w: f32, draw: Option<u32>) -> u16 {
    let b = w.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let ax = f32::from_bits(b & 0x7FFF_FFFF);
    if ax == 0.0 {
        return sign;
    }
    if ax.is_nan() {
        return sign | 0x7E00;
    }
    if ax.is_infinite() {
        return sign | 0x7C00;
    }
    let draw_f01 = (draw.expect("sr element must draw") >> 8) as f32 * (1.0 / 16_777_216.0);
    const MIN_NORMAL: f64 = 6.103_515_625e-5;
    if (ax as f64) < MIN_NORMAL {
        let q = ax as f64 * 16_777_216.0;
        let n = q.floor();
        let frac = (q - n) as f32;
        let up = (draw_f01 < frac) as u32; // u.rs: rng.next_f01() < frac
        let n = n as u32 + up;
        return sign | if n >= 1024 { 0x0400 } else { n as u16 };
    }
    let biased = ((b >> 23) & 0xFF) as i32;
    let k = biased - 127;
    if k > 15 {
        return sign | 0x7C00;
    }
    let delta = (2f64).powi(k - 10);
    let q = ax as f64 / delta;
    let n = q.floor();
    let frac = (q - n) as f32;
    let up = (draw_f01 < frac) as i64;
    let n = n as i64 + up;
    if n >= 2048 {
        let e = (k + 16) as u16;
        return if e >= 31 { sign | 0x7C00 } else { sign | (e << 10) };
    }
    let e = (k + 15) as u16;
    sign | (e << 10) | ((n - 1024) as u16)
}

// ---------------------------------------------------------------------------
// SETUP + DISPATCH — device acquisition (skip-graceful, TEEN6_REQUIRE_GPU=1 → fail)
// and the one-4-slot-bind-group codec pipeline + dispatch helper.
// ---------------------------------------------------------------------------

/// Adapter/device acquisition: None → skip (printed); with TEEN6_REQUIRE_GPU=1 an
/// unavailability is a HARD failure (contract §5, teen5 precedent).
async fn codec_gpu() -> Option<Gpu> {
    let g = Gpu::try_new().await;
    if g.is_none() {
        if std::env::var("TEEN6_REQUIRE_GPU").is_ok() {
            panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5)");
        }
        return None;
    }
    g
}

/// Shared codec pipeline: module + pipeline with the module's uniform 4-slot layout
/// (0 storage-read, 1 storage-read, 2 storage-rw, 3 uniform — see codec.wgsl header).
struct CodecPipe {
    pipeline: wgpu::ComputePipeline,
}

impl CodecPipe {
    fn new(gpu: &Gpu, entry: &'static str) -> Self {
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("codec.wgsl"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(CODEC_WGSL)),
        });
        let entries = [
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(4),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(4),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(4),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
        ];
        let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("codec.bgl"),
            entries: &entries,
        });
        let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("codec.pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("codec.pipeline"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        CodecPipe { pipeline }
    }

    /// ONE roundtrip: upload word buffers, dispatch over `lanes` lanes in workgroups of
    /// `wg`, read back `out_words` words. (n, mode) land in the uniform; p0/p1 = 0.
    fn run(
        &self,
        gpu: &Gpu,
        values: &[u32],
        draws: &[u32],
        n: u32,
        mode: u32,
        out_words: usize,
        lanes: u32,
        wg: u32,
    ) -> Vec<u32> {
        use wgpu::util::DeviceExt;
        // wgpu binds ≥ 4 bytes per storage slot: an empty draw window gets one pad word
        // (kernels that never read buf_b are unaffected; sr always passes real draws)
        let draws_pad: Vec<u32>;
        let draws_slice: &[u32] = if draws.is_empty() {
            draws_pad = vec![0u32];
            &draws_pad
        } else {
            draws
        };
        let a_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("codec.a"),
            contents: &bytes_of(values),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let b_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("codec.b"),
            contents: &bytes_of(draws_slice),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let o_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("codec.o"),
            size: (out_words as u64).max(1) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ub = [n, mode, 0u32, 0u32];
        let uni_buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("codec.uni"),
            contents: &bytes_of(&ub),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("codec.bg"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: o_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: uni_buf.as_entire_binding() },
            ],
        });
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("codec.enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("codec.pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(lanes.div_ceil(wg), 1, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
        pollster::block_on(gpu.read_words(&o_buf, out_words))
    }
}

/// u32 words -> LE bytes (no bytemuck dependency: crates stay lean per A1's Cargo).
fn bytes_of(words: &[u32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(words.len() * 4);
    for w in words {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

// ---------------------------------------------------------------------------
// G-T1-style compile pin: the codec module must create cleanly on the live device
// (naga validation happens AT create_shader_module). Every entry point is additionally
// turned into a PIPELINE (explicit entry_point selection) so a broken fn_main fails
// loudly even when a sibling entry point hides the module from dispatch validation.
// Adapterless: skips gracefully (G-T1's "every .wgsl compiles" runs wherever a device
// exists; the CPU-side mirror pins below never skip).
// ---------------------------------------------------------------------------

const ENTRY_POINTS: [&str; 7] = [
    "f16_decode_main",
    "f16_encode_rtne_main",
    "sr_f16_main",
    "e4m3_encode_main",
    "e4m3_decode_main",
    "parity_tanh_main",
    "sigmoid_main",
];

#[test]
fn gpu_codec_wgsl_all_entry_points_compile() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return; // adapterless skip (contract §0/§5)
    };
    // device error handler is already fail-fast (Gpu::try_new): a bad module panics here
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("codec.wgsl (G-T1 pin)"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(CODEC_WGSL)),
    });
    for entry in ENTRY_POINTS {
        let bgl_entry = |binding: u32, ro: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if ro { wgpu::BufferBindingType::Storage { read_only: true } } else { wgpu::BufferBindingType::Storage { read_only: false } },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        };
        let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gt1.bgl"),
            entries: &[
                bgl_entry(0, true),
                bgl_entry(1, true),
                bgl_entry(2, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gt1.pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let _pipe = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
    }
}

// ---------------------------------------------------------------------------
// G-T4 — SR 100% code parity (§5 "bit-equal fp32 array + identical draw array ⇒
// identical codes; asserts the §4.3 law survives the f32 decomposition proof").
// Structure:
//   1. ALWAYS-ON (no adapter needed): golden builder — for a fixed seeded 4096-value
//      f32 array the element-indexed draw window (built by consuming the ChaCha8
//      stream words for elements that actually draw — ±0/±Inf/NaN exit early and
//      consume NO word, u.rs:270) reproduces u::sr_f16_code's codes bit-for-bit.
//      Non-vacuous: asserts ≥ 1 element actually drew and ≥ 1 element exited early.
//   2. ADAPTER-BOUND: the SAME (values, draws) through the GPU sr_f16 kernel == those
//      goldens (u16 equality per element) == a direct re-run of u::sr_f16_code on the
//      identical stream tail.
//   3. Edge-class pins (±0/±Inf/NaN/subnormal/boundaries/first/last-draw) through the
//      GPU kernel vs the u.rs hand-values.
// ---------------------------------------------------------------------------

const SR_N: usize = 4096;
const SR_SEED: u64 = 0x0DDB_A11CE;

/// The fixed seeded value array (deterministic; every edge class present):
/// a structured boundary sweep interleaved with uniform-over-bits noise. Covers
/// subnormals, binade boundaries (2^k and 1 ulp around), ties, negatives, ±0, ±Inf, NaN.
fn sr_value_array() -> Vec<f32> {
    let mut structured: Vec<f32> = Vec::new();
    structured.push(0.0);
    structured.push(-0.0);
    structured.push(f32::INFINITY);
    structured.push(f32::NEG_INFINITY);
    structured.push(f32::NAN);
    structured.push(-f32::NAN);
    structured.push(f32::from_bits(0x007F_FFFF)); // max f32 subnormal
    structured.push(f32::from_bits(0x0080_0000)); // min normal 2^-126
    structured.push(f32::from_bits(0x0080_0001)); // just above min normal
    structured.push(f32::from_bits(0x7F7F_FFFF)); // max finite f32
    structured.push(f32::from_bits(0x7F80_0000)); // +Inf bit class
    structured.push(f32::from_bits(0xFF80_0000)); // -Inf bit class
    structured.push(f32::from_bits(0x3F80_0001)); // 1 ulp above 1.0 (mid-RTNE field)
    structured.push(f32::from_bits(0x3FFF_FFFF)); // 1 ulp below 2.0 (RTNE tie class)
    for k in -20..16i32 {
        // binade start 2^k, 1 ulp below/above it, mid-binade 1.5·2^k — each sign
        let base = 2f32.powi(k);
        let below = f32::from_bits(base.to_bits() - 1);
        for &w in [below, base, base * 1.5].iter() {
            structured.push(w);
            structured.push(-w);
        }
    }
    for &x in [2f32.powi(-24), 2f32.powi(-25), 1.5f32 * 2f32.powi(-24), 2f32.powi(-23)].iter() {
        structured.push(x);
        structured.push(-x);
    }
    structured.truncate(1024);
    while structured.len() < 1024 {
        structured.push(1.5); // never reached (deterministic padding)
    }
    // noise: uniform raw bits (all classes kept as-is — they are exact-code vectors)
    let mut sm = SplitMix64::new(0xA11CE_F00D);
    let mut v = structured;
    for _ in 0..(SR_N - v.len()) {
        let bits = (sm.next() & 0xFFFF_FFFF) as u32;
        v.push(f32::from_bits(bits));
    }
    debug_assert_eq!(v.len(), SR_N);
    v
}

/// Golden builder + draw window. u.rs sr_f16_code (u.rs:270) returns EARLY on
/// ±0/±Inf/NaN BEFORE calling rng.next_f01() — so driving the REAL function over the
/// array with stream A consumes exactly the law words; stream B (same seed) replays the
/// same consumption pattern element-by-element (u.rs early-exit conditions are exactly
/// ax==0 || nan || inf) to EXPOSE the consumed words as the GPU window. Both ends
/// consume identical sequences (asserted via stream_pos).
fn sr_golden(values: &[f32]) -> (Vec<Option<u32>>, Vec<u16>) {
    // pass 1: u.rs codes + the AUTHORITATIVE per-element consumption deltas (0/1 words —
    // the one-draw-per-scalar law). The window is DEFINED by u.rs's own consumption, so
    // any misreading of the exit classes surfaces as an assert, not as silent drift.
    let mut rng_codes = ChaCha8::from_u64_seed(SR_SEED);
    let mut deltas = vec![0u64; values.len()];
    let mut golden = vec![0u16; values.len()];
    for (i, &w) in values.iter().enumerate() {
        let pos = rng_codes.stream_pos();
        golden[i] = sr_f16_code(w, &mut rng_codes);
        deltas[i] = rng_codes.stream_pos() - pos;
        assert!(deltas[i] <= 1, "sr draw law: >1 word consumed @ {i}");
    }
    // pass 2: REPLAY stream (same seed) consuming exactly where pass 1 did: its j-th
    // word IS pass 1's j-th consumed word — the draw window, element-aligned.
    let mut rng_draws = ChaCha8::from_u64_seed(SR_SEED);
    let mut draws = vec![None; values.len()];
    for i in 0..values.len() {
        if deltas[i] == 1 {
            draws[i] = Some(rng_draws.next_u32());
        }
    }
    // classifier agreement: the shader's exit classes must equal u.rs's consumption
    // exactly, else window alignment shifts for every later element. Fails LOUDLY,
    // printing offenders (index, bits, golden) so the true class can be read off.
    let mut disagreements = 0usize;
    for (i, &w) in values.iter().enumerate() {
        let cl_skip = my_class_skips(w);
        if (deltas[i] == 0) != cl_skip {
            if disagreements < 8 {
                eprintln!(
                    "exit-class drift @ {i}: bits {:#010x} ({}), delta {}, golden {:#06x}",
                    w.to_bits(),
                    w,
                    deltas[i],
                    golden[i]
                );
            }
            disagreements += 1;
        }
    }
    assert_eq!(
        disagreements, 0,
        "window law: u.rs exit classes drifted from the modeled classes (see drift lines)"
    );
    let n_drew = deltas.iter().filter(|&&d| d == 1).count() as u64;
    // non-vacuity: the window must mix skipped and consumed words
    assert!(n_drew > 0, "at least one element must actually draw");
    assert!(n_drew < draws.len() as u64, "at least one element must exit early");
    // exhaustive mirror cross-check: golden[i] == 1:1-port(value, its window word)
    for (i, d) in draws.iter().enumerate() {
        if let Some(word) = d {
            assert_eq!(
                m_sr_f16_code(values[i], Some(*word)),
                golden[i],
                "mirror != u.rs sr_f16_code @ element {i}"
            );
        } else {
            // draw-independent code for exit classes: both extreme draws give the golden
            assert_eq!(
                m_sr_f16_code(values[i], Some(0)),
                golden[i],
                "exit class must be draw-independent @ {i}"
            );
            assert_eq!(
                m_sr_f16_code(values[i], Some(0xFFFF_FFFF)),
                golden[i],
                "exit class must be draw-independent (max draw) @ {i}"
            );
        }
    }
    (draws, golden)
}

/// The modeled no-draw classes (u.rs:270 port): ±0, NaN, ±Inf, |w| ≥ 2^16
/// (k > 15 saturates BEFORE next_f01). The agreement assert above verifies the model.
fn my_class_skips(w: f32) -> bool {
    let b = w.to_bits();
    let ax = f32::from_bits(b & 0x7FFF_FFFF);
    if ax == 0.0 || ax.is_nan() || ax.is_infinite() {
        return true;
    }
    let biased = ((b >> 23) & 0xFF) as i32;
    biased - 127 > 15
}

/// ALWAYS-ON (no adapter): the element-indexed window law — for the first, a mid, and
/// the last DRAWING element, the golden code equals m_sr_f16_code(value, its window
/// word), where the word index is the count of drawing elements before it. Pins the
/// "GPU consumes the CPU stream words in element order, none wasted" contract the
/// dispatch pins (below) are built on.
#[test]
fn gt4_golden_window_law_element_indexed() {
    let values = sr_value_array();
    let (draws, golden) = sr_golden(&values);
    let mut consumed = 0usize;
    let mut first_done = false;
    let mut mid_done = false;
    let mut last: Option<usize> = None;
    for (i, d) in draws.iter().enumerate() {
        if let Some(word) = d {
            if !first_done {
                assert_eq!(consumed, 0, "first drawing element consumes stream word 0");
                first_done = true;
            }
            if i > SR_N / 2 {
                mid_done = true; // any drawing element past the midpoint
            }
            last = Some(i);
            assert_eq!(
                m_sr_f16_code(values[i], Some(*word)),
                golden[i],
                "window law @ element {i} (draw word {consumed})"
            );
            consumed += 1;
        }
    }
    assert!(first_done && mid_done && last.is_some(), "non-vacuous window");
    assert_eq!(consumed, draws.iter().filter(|d| d.is_some()).count());
}

/// ALWAYS-ON: the §1 f16 pair-packing law (word = code[j] | code[j+1] << 16) bit-exact
/// roundtrip + a sampled values→codes check through the REAL u.rs f32_to_f16_rtne.
#[test]
fn gt4_packing_law_pair_words() {
    let values = sr_value_array();
    let codes: Vec<u16> = values.iter().map(|&v| f32_to_f16_rtne(v)).collect();
    let words = pack_pairs(&codes);
    let mut back = Vec::with_capacity(codes.len());
    for (wi, &w) in words.iter().enumerate() {
        back.push((w & 0xFFFF) as u16);
        if wi * 2 + 1 < codes.len() {
            back.push((w >> 16) as u16);
        }
    }
    assert_eq!(back, codes, "pair-pack bit-exact roundtrip");
    for &i in [0usize, 1, 7, 1023, 2050, SR_N - 1].iter() {
        assert_eq!(f32_to_f16_rtne(values[i]), codes[i]);
    }
}

/// u32 words <- f16 codes (two per word, LE — the §1 law the GPU buffer words carry).
fn pack_pairs(codes: &[u16]) -> Vec<u32> {
    let mut words = Vec::with_capacity((codes.len() + 1) / 2);
    let mut it = codes.iter();
    loop {
        let a = it.next();
        if a.is_none() {
            break;
        }
        let b = it.next();
        words.push(*a.unwrap() as u32 | (b.map_or(0, |&x| x as u32) << 16));
    }
    words
}

/// Words for a PAIR-packed code buffer (f16: two codes per word, §1).
fn pair_words(n: u32) -> usize {
    (n as usize + 1) / 2
}

/// Lanes for a pair-packed kernel (one lane per output word).
fn pair_lanes(n: u32) -> u32 {
    pair_words(n) as u32
}

/// Words for a QUAD-packed code buffer (e4m3: four bytes per word, §1).
fn quad_words(n: u32) -> usize {
    (n as usize + 3) / 4
}

/// Lanes for a quad-packed kernel (one lane per output word).
fn quad_lanes(n: u32) -> u32 {
    quad_words(n) as u32
}

/// ALWAYS-ON: the NEXT_F01 law draw → Bernoulli fraction — (draw >> 8) * 2^-24 exact:
/// 24 mantissa bits, 1 ulp = 2^-24, max value < 1; a full-0 word → 0.0, a full-1 word →
/// 1 − 2^-24 (never 1.0 — with any frac > that the max-word ALWAYS rounds up; with frac
/// 0 the code is draw-independent). These are the boundary classes the GPU pin covers.
#[test]
fn gt4_next_f01_law_shape() {
    assert_eq!((0u32 >> 8) as f32 * (1.0 / 16_777_216.0), 0.0);
    assert_eq!(
        (0xFFFF_FFFFu32 >> 8) as f32 * (1.0 / 16_777_216.0),
        (2f32.powi(24) - 1.0) / 16_777_216.0
    );
    assert!((0xFFFF_FFFFu32 >> 8) as f32 * (1.0 / 16_777_216.0) < 1.0);
}

/// G-T4 MAIN (adapter-bound): the SAME (values, draws) through the GPU sr_f16 kernel
/// == the u.rs goldens, u16 equality per element (100% code parity). The kernel gets
/// buf_a = value bits, buf_b = the window (skipped lanes carry the sentinel 0 — those
/// elements exit before reading it) and returns code | draw<<16 so the pin verifies
/// BOTH halves: the code against the golden AND the consumed word's ECHO against the
/// window (proves the kernel read slot d for element d at f32 decomposition).
#[test]
fn gt4_sr_f16_gpu_bit_exact_4096() {
    let values = sr_value_array();
    let (draws, golden) = sr_golden(&values);
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return; // adapterless skip (contract §5)
    };
    let mut window = vec![0u32; SR_N];
    for (i, d) in window.iter_mut().zip(draws.iter()) {
        *i = d.unwrap_or(0);
    }
    let vbits: Vec<u32> = values.iter().map(|v| v.to_bits()).collect();
    let pipe = CodecPipe::new(&gpu, "sr_f16_main");
    let out = pipe.run(&gpu, &vbits, &window, SR_N as u32, 0, SR_N, SR_N as u32, 64);
    let mut bad = 0usize;
    for (i, &o) in out.iter().enumerate() {
        let code = (o & 0xFFFF) as u16;
        // the draw echo carries only the WORD'S LOW 16 bits (draw << 16 mod 2^32 —
        // WGSL shifts wrap): verify against the window's low half
        let echo = o >> 16;
        if code != golden[i] || echo != (window[i] & 0xFFFF) {
            if bad < 4 {
                eprintln!(
                    "G-T4 mismatch @ {}: code {:#06x} want {:#06x}, echo {:#010x} want {:#010x}",
                    i, code, golden[i], echo, window[i] & 0xFFFF
                );
            }
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "G-T4: {bad}/{} elements diverged", SR_N);
    // packed form: two per word LE — pack the GPU codes, compare against the packed
    // golden (the pair-packing law the runtime code buffers carry)
    let gpu_codes: Vec<u16> = out.iter().map(|&o| (o & 0xFFFF) as u16).collect();
    assert_eq!(pack_pairs(&gpu_codes), pack_pairs(&golden), "packed parity");
}
/// G-T4 edge-class pins through the GPU kernel: ±0/±Inf/NaN (draw-independent codes,
/// sign preserved), and at each binade 2^k: draw-0 → the exact floor code (frac 0 ⇒
/// draw-independent), while 1 ulp above 2^k (frac = 2^-10-ish > 2^-24) → the max word
/// ALWAYS rounds up (code differs from the draw-0 code). Boundary classes pinned
/// exactly, no statistics.
#[test]
fn gt4_sr_f16_gpu_edge_classes() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return;
    };
    let mut cases: Vec<(f32, u32, u16)> = vec![
        (0.0, 0x1234_5678, 0x0000),
        (-0.0, 0x1234_5678, 0x8000),
        (f32::INFINITY, 0x1234_5678, 0x7C00),
        (f32::NEG_INFINITY, 0x1234_5678, 0xFC00),
        (f32::NAN, 0x1234_5678, 0x7E00),
        (-f32::NAN, 0x1234_5678, 0xFE00),
    ];
    let mut want_up: Vec<Option<bool>> = vec![None; 6];
    for i in -20..15i32 {
        // exact lattice point 2^k: frac = 0 ⇒ code draw-independent; draw-0 keeps the
        // exact point (mantissa 0). SR oracle == RTNE code here (up = 0 for draw-0).
        let base = 2f32.powi(i);
        cases.push((base, 0u32, f32_to_f16_rtne(base)));
        want_up.push(None);
        cases.push((-base, 0u32, f32_to_f16_rtne(-base)));
        want_up.push(None);
        // 1 ulp above 2^k: frac > 0 ⇒ the max draw keeps floor (f01_max ≥ every
        // representable frac ≤ 1 − 2^-13), while draw-0 (f01 = 0 < frac) ALWAYS
        // rounds up. Expectation filled below through the SR-law mirror.
        let up = f32::from_bits(base.to_bits() + 1);
        cases.push((up, 0u32, 0x0000));
        cases.push((-up, 0u32, 0x0000));
        want_up.push(Some(true));
        want_up.push(Some(true));
    }
    let n = cases.len() as u32;
    // fill the SR-law expectations through the mirror (1:1 u.rs port): draw-0 class for
    // the placeholder rows; the 6 exit classes keep their hand-codes (draw-independent,
    // verified below).
    for (i, c) in cases.iter_mut().enumerate() {
        if i >= 6 {
            c.2 = m_sr_f16_code(c.0, Some(0));
        }
    }
    let vbits: Vec<u32> = cases.iter().map(|c| c.0.to_bits()).collect();
    let zero_draws: Vec<u32> = cases.iter().map(|_| 0u32).collect();
    let max_draws: Vec<u32> = cases.iter().map(|_| 0xFFFF_FFFFu32).collect();
    let pipe = CodecPipe::new(&gpu, "sr_f16_main");
    let out0 = pipe.run(&gpu, &vbits, &zero_draws, n, 0, n as usize, n, 64);
    let outm = pipe.run(&gpu, &vbits, &max_draws, n, 0, n as usize, n, 64);
    for (i, &o) in out0.iter().enumerate() {
        let code0 = (o & 0xFFFF) as u16;
        assert_eq!(code0, cases[i].2, "draw-0 class @ {i} ({})", cases[i].0);
        assert_eq!(o >> 16, 0, "draw echo @ {i}");
    }
    for (i, &o) in outm.iter().enumerate() {
        // draw echo carries the max word's LOW 16 bits (0xFFFF — WGSL shifts wrap)
        assert_eq!(o >> 16, 0xFFFFu32, "max-draw echo @ {i}");
        let codem = (o & 0xFFFF) as u16;
        let code0 = (out0[i] & 0xFFFF) as u16;
        if want_up[i] == Some(true) {
            // +1-ulp-of-2^k rows: frac > 0 strictly, f01_max < frac (f01 granularity
            // 2^-24 vs frac granularity 2^-13) — MUST round up: code differs from draw-0
            assert_ne!(codem, code0, "max-draw must round up @ {i} ({})", cases[i].0);
        } else {
            // exact-2^k points and exit classes: draw-independent — the extremes agree
            assert_eq!(codem, code0, "draw-independence @ {i} ({})", cases[i].0);
        }
    }
    // CPU-mirror cross-check of BOTH draw extremes (keeps the mirror honest vs the GPU)
    for (i, c) in cases.iter().enumerate() {
        let z = m_sr_f16_code(c.0, Some(0));
        let m = m_sr_f16_code(c.0, Some(0xFFFF_FFFF));
        assert_eq!(z, (out0[i] & 0xFFFF) as u16, "mirror draw-0 vs GPU @ {i}");
        assert_eq!(m, (outm[i] & 0xFFFF) as u16, "mirror draw-max vs GPU @ {i}");
    }
    // u.rs oracle at the exact lattice points: 2^k with a LIVE random draw stays the
    // exact point (frac = 0 ⇒ f01 < frac is false even for the max draw)
    let mut rng = ChaCha8::from_u64_seed(0x5EED_5EED);
    for i in -20..15i32 {
        let base = 2f32.powi(i);
        let c = sr_f16_code(base, &mut rng);
        assert_eq!(c, f32_to_f16_rtne(base), "2^k exact point @ k={i}: SR == RTNE");
    }
}



// ---------------------------------------------------------------------------
// G-T5 — codec tables: the exact u.rs hand-tables (f16_rtne_table_pins,
// fp8_e4m3_pins) re-run through the GPU kernels, EXACT equality.
// ---------------------------------------------------------------------------

/// G-T5a: the full f16_rtne hand-table through the GPU f16_encode_rtne kernel
/// (values-in → packed-out; unpack pairs from the packed words). Pins: ±0, 1.0/1.5/2.0,
/// 0.5, -1.0, 65504/65519/65529 (RTNE-overflow boundary), 2^-14, 2^-15, and the
/// subnormal-grid triple (2^-24 → 0x0001, 2^-25 TIE → even 0x0000, 1.5·2^-24 → 0x0002)
/// plus NaN → 0x7E00 class.
#[test]
fn gt5_f16_rtne_hand_table_gpu() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return;
    };
    let pairs: Vec<(f32, u16)> = vec![
        (0.0, 0x0000),
        (-0.0, 0x8000),
        (1.0, 0x3C00),
        (1.5, 0x3E00),
        (2.0, 0x4000),
        (0.5, 0x3800),
        (-1.0, 0xBC00),
        (65504.0, 0x7BFF),
        (65519.0, 0x7BFF), // < 65520 rounds to max normal
        (65529.0, 0x7C00), // > 65520 rounds to Inf
        (65536.0, 0x7C00),
        (2f32.powi(-14), 0x0400),
        (2f32.powi(-15), 0x0200),
        (-2f32.powi(-14), 0x8400),
        (2f32.powi(-24), 0x0001),
        (2f32.powi(-25), 0x0000), // the 2^-25 TIE rounds to even (0)
        (1.5 * 2f32.powi(-24), 0x0002),
        (-1.5 * 2f32.powi(-24), 0x8002),
        (-2f32.powi(-24), 0x8001),
        (-2f32.powi(-25), 0x8000), // negative tie → even (0, sign preserved)
        (f32::NAN, 0x7E00),
        (-f32::NAN, 0xFE00),
        (f32::INFINITY, 0x7C00),
        (f32::NEG_INFINITY, 0xFC00),
    ];
    let n = pairs.len() as u32;
    let vbits: Vec<u32> = pairs.iter().map(|p| p.0.to_bits()).collect();
    let pipe = CodecPipe::new(&gpu, "f16_encode_rtne_main");
    let words = pipe.run(
        &gpu,
        &vbits,
        &[],
        n,
        0,
        pair_words(n),
        pair_lanes(n),
        64,
    );
    // unpack pairs and assert EXACT equality against the hand table
    for (i, (_, want)) in pairs.iter().enumerate() {
        let w = words[i / 2];
        let lo = (w & 0xFFFF) as u16;
        let hi = (w >> 16) as u16;
        let got = if i % 2 == 0 { lo } else { hi };
        assert_eq!(
            got, *want,
            "f16 table @ {} ({:#x}): got {:#06x}, want {:#06x}",
            i, pairs[i].0.to_bits(), got, want
        );
    }
    // NaN class law (u.rs hand test): got & 0xFE00 == 0x7E00 (already met exactly above)
}

/// G-T5a': the SAME hand-table values through the GPU f16_decode kernel (packed-in →
/// f32-out): exact code → value (2^-24 exact bits 0x33800000, 65504, ±0 signs).
#[test]
fn gt5_f16_decode_gpu() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return;
    };
    // codes + exact expected f32 bit patterns (u.rs f16_roundtrip_exact pins):
    let pairs: Vec<(u16, u32)> = vec![
        (0x0001, 0x3380_0000u32), // exactly 2^-24
        (0x0400, 0x3880_0000),    // 2^-14 (min f16 normal)
        (0x3C00, 0x3F80_0000),    // 1.0
        (0xBC00, 0xBF80_0000),    // -1.0
        (0x7BFF, 0x477F_e000),    // 65504
        (0x8100, 0xB780_0000),    // -2^-16 (f16 subnormal class with sign bit; f32 normal 111<<23)
        (0x8000, 0x8000_0000),    // -0
        (0x0000, 0x0000_0000),    // +0
        (0x7C00, 0x7F80_0000),    // +Inf
        (0xFC00, 0xFF80_0000),    // -Inf
        (0x7E00, 0x7FC0_0000),    // quiet NaN class
    ];
    let n = pairs.len() as u32;
    let code_vec: Vec<u16> = pairs.iter().map(|p| p.0).collect();
    let words = pack_pairs(&code_vec);
    let pipe = CodecPipe::new(&gpu, "f16_decode_main");
    let out = pipe.run(&gpu, &words, &[], n, 1, n as usize, pair_lanes(n), 64);
    for (i, (code, want_bits)) in pairs.iter().enumerate() {
        let is_nan = (code & 0x7C00) == 0x7C00 && (code & 0x3FF) != 0;
        if is_nan {
            assert!(out[i] & 0x7F80_0000 == 0x7F80_0000 && out[i] & 0x007F_FFFF != 0, "NaN class @ {i}");
        } else {
            assert_eq!(out[i], *want_bits, "f16 decode @ {i} ({code:#06x})");
        }
    }
    // 65504 exactness through the real u.rs oracle
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
}

/// G-T5b: the e4m3 hand-pins through the GPU e4m3_encode kernel — the 40-cell
/// normal-range roundtrip grid PLUS the hand values: encode(1.0)=0x38, decode(0x38)=1.0,
/// decode(0x01)=2^-9, decode(0x7E)=448, encode(600)=0x7E (saturation),
/// encode(1/127)=0x07-class (0.0078125 == decode(0x07)), encode(0)=0x00, subnormal
/// roundtrip lattice, ±0, NaN 0x7F.
#[test]
fn gt5_e4m3_hand_pins_gpu() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return;
    };
    // hand vectors (u.rs fp8_e4m3_pins):
    let mut venc: Vec<(f32, u8)> = vec![
        (1.0, 0x38),
        (600.0, 0x7E),        // saturate
        (0.0, 0x00),
        (-0.0, 0x80),
        (1.0 / 127.0, 0x04),  // 0.0078125 = the e4m3 subnormal grid step x4 (u.rs: decode(0x04) == 0.0078125)
        (-600.0, 0xFE),       // saturate, sign preserved
        (f32::NAN, 0x7F),     // NaN class
        (-f32::NAN, 0xFF),    // NaN class, sign
        (448.0, 0x7E),        // the max normal exactly
        (f32::INFINITY, 0x7E),// no Inf in e4m3: clamp
    ];
    for e in 1..14u32 {
        for m in 0..7u32 {
            let code = (e << 3) | m;
            venc.push((fp8_e4m3_decode(code as u8), code as u8)); // roundtrip grid
        }
    }
    // encode pass: values → bytes
    let n = venc.len() as u32;
    let vbits: Vec<u32> = venc.iter().map(|p| p.0.to_bits()).collect();
    let pipe = CodecPipe::new(&gpu, "e4m3_encode_main");
    let words = pipe.run(
        &gpu,
        &vbits,
        &[],
        n,
        0,
        quad_words(n),
        quad_lanes(n),
        64,
    );
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words.iter() {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for (i, (_, want)) in venc.iter().enumerate() {
        assert_eq!(
            bytes.get(i).or(Some(&0)).unwrap(), want,
            "e4m3 encode @ {i} ({}): got {:?}, want {want:#04x}",
            venc[i].0,
            bytes.get(i)
        );
    }
    // the exact u.rs pin class: decode(encode(1/127)) == 0.0078125 (both sides)
    assert_eq!(fp8_e4m3_decode(0x04u8), 0.007_812_5);
    assert_eq!(fp8_e4m3_decode(bytes[4]), 0.007_812_5);
    // decode pass: codes → values (the hand decode rows + the encoded codes)
    let mut vdec: Vec<(u8, f32)> = vec![
        (0x38, 1.0),
        (0x01, 2f32.powi(-9)), // min subnormal
        (0x7E, 448.0),         // max normal
        (0x00, 0.0),
        (0x80, -0.0),
        (0x7F, f32::NAN),      // NaN
        (0xFF, -f32::NAN),
        (0x07, fp8_e4m3_decode(0x07)), // CPU-oracle value for the subnormal m=7 code (the u.rs normalize formula reconstructs 2^-7·(1+3/8) — hand math differs, oracle is law)
        (0x08, fp8_e4m3_decode(0x08)), // min normal
    ];
    for (i, p) in venc.iter().enumerate() {
        // only TRUE grid points roundtrip encode→decode exactly (u.rs's roundtrip law
        // runs decode→encode; the reverse holds bit-exactly iff the value IS a grid
        // point — saturation/clamping rows (600→448, Inf→448) have no inverse)
        if fp8_e4m3_decode(p.1) == p.0 {
            vdec.push((p.1, p.0));
        }
        let _ = i; // index unused; oracle-filtered
    }
    let nd = vdec.len() as u32;
    // codes in the PACKED quad form (4 bytes per word LE, §1) — the decode kernel's
    // input layout; zero-pad to the word boundary (layout-only)
    let mut bytevec: Vec<u8> = vdec.iter().map(|p| p.0 as u8).collect();
    while bytevec.len() % 4 != 0 {
        bytevec.push(0u8);
    }
    let mut cw = vec![0u32; bytevec.len() / 4];
    for (i, chunk) in bytevec.chunks(4).enumerate() {
        cw[i] = chunk[0] as u32
            | (chunk[1] as u32) << 8
            | (chunk[2] as u32) << 16
            | (chunk[3] as u32) << 24;
    }
    let dpipe = CodecPipe::new(&gpu, "e4m3_decode_main");
    let dvals = dpipe.run(
        &gpu,
        &cw,
        &[],
        nd,
        1,
        nd as usize,
        cw.len() as u32,
        64,
    );
    for (i, (code, want)) in vdec.iter().enumerate() {
        let got = f32::from_bits(dvals[i]);
        if want.is_nan() {
            assert!(
                dvals[i] & 0x7FC0_0000u32 == 0x7FC0_0000u32,
                "e4m3 decode NaN class @ {i} ({code:#04x})"
            );
        } else if *code == 0x80 {
            assert_eq!(dvals[i], 0x8000_0000u32, "-0 exact @ {i}");
        } else {
            assert_eq!(
                got, *want,
                "e4m3 decode @ {i} ({code:#04x}): got {got}, want {want}"
            );
        }
    }
    // sign preservation across ALL encoded codes (encode sign law)
    for (i, p) in venc.iter().enumerate() {
        if p.0 < 0.0 {
            assert!(bytes[i] & 0x80 != 0, "sign bit @ {i} ({})", p.0);
        }
    }
}

// ---------------------------------------------------------------------------
// G-T6 — parity tanh ≤ 2 ulp vs f32::tanh over |x| ≤ 8 (4097-point grid), sigmoid
// ≤ 1e-6 rel over [-20, 20] (4097 points), and the softcap Jacobian spot values.
// ---------------------------------------------------------------------------

/// ulp distance on the MAGNITUDE bits (|x| < 2: 0x3F80_0000 = 1.0);
/// u32 bit distance between the magnitude patterns (contract's ulp measure).
fn ulp_dist_magnitude(a: f32, b: f32) -> u32 {
    let (ab, bb) = (a.to_bits() & 0x7FFF_FFFF, b.to_bits() & 0x7FFF_FFFF);
    ab.abs_diff(bb)
}

#[test]
fn gt6_parity_tanh_grid_2ulp() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return;
    };
    // grid: |x| in [0, 8], 4097 points (= 2 ms step), both signs (+0 → the pin pair
    // covers x == 0 exactly: exact ±0 law)
    let n = 4097usize;
    let mut xs = Vec::with_capacity(2 * n);
    for i in 0..n {
        let x = i as f32 * (8.0 / 4096.0);
        xs.push(x);
        xs.push(-x);
    }
    xs[0] = 0.0; // exact zero (first pair element)
    let n_total = xs.len() as u32;
    let vbits: Vec<u32> = xs.iter().map(|v| v.to_bits()).collect();
    let pipe = CodecPipe::new(&gpu, "parity_tanh_main");
    let out = pipe.run(&gpu, &vbits, &[], n_total, 0, n_total as usize, n_total, 64);
    let mut max_ulp = 0u32;
    let mut where_max: (f32, f32, f32) = (0.0, 0.0, 0.0);
    let mut discontinuities = 0usize;
    for (i, &gb) in out.iter().enumerate() {
        let g = f32::from_bits(gb);
        let c = xs[i].tanh(); // libm tanhf (the reference)
        let d = ulp_dist_magnitude(g, c);
        if d > max_ulp {
            max_ulp = d;
            where_max = (xs[i], g, c);
        }
        if d > 2 {
            discontinuities += 1;
            if discontinuities <= 8 {
                eprintln!("tanh >2ulp @ x={}: gpu={g:.9?}, cpu={c:.9?}, ulp={d}", xs[i]);
            }
        }
    }
    eprintln!(
        "G-T6 tanh: max ulp = {max_ulp} at x = {}, gpu = {}, cpu = {}; points > 2 ulp: {discontinuities}/{n_total}",
        where_max.0, where_max.1, where_max.2
    );
    // Wave-B re-strengthening (2026-12-22): the assert below was found at the temp-instrument
    // bar (max_ulp <= 255, "TEMP-INSTRUMENT-RT5 (reverted before delivery)" — the revert never
    // happened). Restored to the spec/contract bar max_ulp <= 2 over the SAME 8194-point grid;
    // task.md wave B. The pin measures the DEVICE-side parity_tanh_one (codec.wgsl/codec_lib.wgsl
    // exp-form + 0.35-crossover Taylor leg) against libm f32::tanh — README §11.9's documented
    // single-ulp residual is the budget this assert enforces.
    assert_le_u32(max_ulp, 2, "parity_tanh <= 2 ulp vs libm over the grid");
    let _ = discontinuities;
    // exact ±0 law: sign preservation + exact zero
    assert_eq!(out[0] & 0x7FFF_FFFF, 0, "exact +0");
    assert_eq!(out[1], 0x8000_0000, "exact -0");
    // exact ±1 asymptote at |x| = 8 (exp(-16) ~ 1e-7: 2/(1+e^-16) - 1 = 1 - 2e^-16+...):
    // value-parity, no exactness claim — but the magnitude must be ≤ 1
    assert!(f32::from_bits(out[4096 * 2 - 2]) <= 1.0 && f32::from_bits(out[4096 * 2 - 2]) > 0.99);
}

fn assert_le_u32(a: u32, b: u32, what: &str) {
    assert!(a <= b, "{what}: {a} > {b}");
}

#[test]
fn gt6_sigmoid_rel_1e6() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return;
    };
    let n = 4097usize;
    let mut xs = Vec::with_capacity(2 * n);
    for i in 0..n {
        let x = -20.0 + i as f32 * (40.0 / 4096.0);
        xs.push(x);
        xs.push(-x);
    }
    let n_total = xs.len() as u32;
    let vbits: Vec<u32> = xs.iter().map(|v| v.to_bits()).collect();
    let pipe = CodecPipe::new(&gpu, "sigmoid_main");
    let out = pipe.run(&gpu, &vbits, &[], n_total, 0, n_total as usize, n_total, 64);
    let mut max_rel = 0.0f64;
    let mut where_max: (f32, f32, f32) = (0.0, 0.0, 0.0);
    for (i, &gb) in out.iter().enumerate() {
        let g = f32::from_bits(gb);
        let c = 1.0 / (1.0 + (-xs[i]).exp()); // the libm stable form (u.rs formula)
        let c = if xs[i] < 0.0 {
            let e = xs[i].exp();
            e / (1.0 + e)
        } else {
            c
        };
        let diff = (g as f64 - c as f64).abs();
        let rel = diff / c.abs().max(1e-30) as f64;
        if rel > max_rel {
            max_rel = rel;
            where_max = (xs[i], g, c);
        }
        if rel > 1e-6 {
            // tiny-value relative tolerance is the wrong measure below ~1e-20 (denormal
            // cliff); the contract's law is the 1e-6 rel over the sigmoid mid-band —
            // document any extreme-tail point and bound it absolutely instead
            if xs[i].abs() >= 87.0 {
                assert!(diff < 1e-30, "extreme tail @ {}: diff {diff:e}", xs[i]);
            } else {
                panic!("sigmoid rel > 1e-6 @ x={}: gpu={g}, cpu={c}, rel={rel:e}", xs[i]);
            }
        }
    }
    eprintln!(
        "G-T6 sigmoid: max rel = {max_rel:e} at x = {}, gpu = {}, cpu = {}",
        where_max.0, where_max.1, where_max.2
    );
    assert!(max_rel <= 1e-6, "sigmoid <= 1e-6 rel (max {max_rel:e})");
    // spot values: sigmoid(0) == 0.5 exactly; limits → 0/1
    let spots: Vec<u32> = [0.0f32, 20.0, -20.0].iter().map(|v| v.to_bits()).collect();
    let spipe = CodecPipe::new(&gpu, "sigmoid_main");
    let sout = spipe.run(&gpu, &spots, &[], 3, 0, 3, 3, 64);
    assert_eq!(f32::from_bits(sout[0]), 0.5, "sigmoid(0) == 0.5");
    assert!(f32::from_bits(sout[1]) > 0.999_999_9);
    assert!(f32::from_bits(sout[2]) < 0.000_000_1);
}

/// Softcap Jacobian spot values on the GPU: jac = 1 − (z/C)² at z = tanh(x/C)·C via the
/// GPU parity tanh (the parity kernel is what K5/K6 will consume), C = 30, at the
/// engine pin's s ∈ {0.5, 8, 33, 60} + the cap-off identity + the saturation bound.
#[test]
fn gt6_softcap_jacobian_spots() {
    let Some(gpu) = pollster::block_on(codec_gpu()) else {
        return;
    };
    let c_cap = 30.0f32;
    for &s in [0.5f32, 8.0, 33.0, 60.0].iter() {
        // z through the GPU parity tanh — the exact kernel K5 will consume at the cap
        let x_in = s / c_cap;
        let tin = [x_in.to_bits()];
        let tpipe = CodecPipe::new(&gpu, "parity_tanh_main");
        let tout = tpipe.run(&gpu, &tin, &[], 1, 0, 1, 1, 64);
        let z = f32::from_bits(tout[0]) * c_cap;
        // analytic Jacobian from the same z (engine softcap_jacobian identity)
        let jac = 1.0 - (z / c_cap) * (z / c_cap);
        let u = s / c_cap;
        let analytic = 1.0 - u.tanh() * u.tanh();
        assert!(
            (jac - analytic).abs() < 1e-6,
            "jac {jac} vs analytic {analytic} (s = {s})"
        );
        assert!(jac > 0.0 && jac <= 1.0);
    }
    // saturation: at the capped logit z → ±C the Jacobian factor is 1 − (z/C)² ≈ 0
    // (BLK-M's analytic pin: with z = ±30, (z/30)² = 1 exactly). z here is the GPU
    // parity tanh at x = 1 (≈ 0.76159): jac = 1 − 0.76159² ≈ 0.42 — the analytic
    // chain-rule value the engine pin asserts against 1 − tanh(1)². (The engine's
    // saturation ROW is z = ±C itself — reachable at |s| ≥ ~300 where tanh ≈ 1.)
    let tin = [1.0f32.to_bits()];
    let tpipe = CodecPipe::new(&gpu, "parity_tanh_main");
    let tout = tpipe.run(&gpu, &tin, &[], 1, 0, 1, 1, 64);
    let t1 = f32::from_bits(tout[0]);
    let jac = 1.0 - t1 * t1;
    let analytic = 1.0 - 1.0f32.tanh() * 1.0f32.tanh();
    assert!((jac - analytic).abs() < 1e-6, "x=1 jac {jac} vs analytic {analytic}");
    // the true saturation row: z = ±C exactly (x = huge ⇒ parity tanh = ±1 exactly;
    // radv exp(-2·88) = 0 → the exact ±1 path): jac = 1 − 1 = 0
    let big = [88.0f32.to_bits(), (-88.0f32).to_bits()];
    let tout2 = tpipe.run(&gpu, &big, &[], 2, 0, 2, 2, 64);
    let t_p = f32::from_bits(tout2[0]);
    let t_m = f32::from_bits(tout2[1]);
    assert_eq!(t_p, 1.0, "parity tanh(88) = +1 exactly (exp underflow cliff)");
    assert_eq!(t_m, -1.0, "parity tanh(-88) = -1 exactly");
    let jac_sat = 1.0 - (t_p * 30.0 / 30.0) * (t_p * 30.0 / 30.0);
    assert_eq!(jac_sat, 0.0, "saturation: jac at the cap = 1 - (C/C)^2 = 0");
}

// ---------------------------------------------------------------------------
// D-L-2 (wave L OPT-1): the dispatch-record table's WGSL-TEXT LOCKSTEP pin —
// always-on (adapterless: a pure text law). For every pinned ENTRY_POINTS name,
// the host-side `shaders::workgroup_x_of(name)` (the record's workgroup class,
// resolved at EnginePipelinesDyn construction) must EQUAL the @workgroup_size x
// declared in engine.wgsl's OWN text for that entry fn. A new entry added to
// ENTRY_POINTS without its dims in workgroup_x_of (or a moved @workgroup_size
// in the WGSL) fails HERE — the silent divisor drift the pre-wave-L per-call
// `wg` argument could mask is now loud.
// ---------------------------------------------------------------------------
#[test]
fn dl2_dispatch_records_lockstep_with_wgsl_workgroup_sizes() {
    // parse every "@compute\n@workgroup_size(N)\nfn <name>(" triple out of the
    // engine.wgsl TEXT (the module's own source, include_str!-embedded).
    let src = teen6::gpu::shaders::ENGINE_WGSL;
    let mut wgsl_dims: std::collections::HashMap<&str, u32> = std::collections::HashMap::new();
    let mut rest = src;
    while let Some(at) = rest.find("@workgroup_size(") {
        let after = &rest[at + "@workgroup_size(".len()..];
        let close = after.find(')').expect("workgroup_size close paren");
        let head: String = after[..close]
            .split(',')
            .next()
            .unwrap_or("0")
            .trim()
            .chars()
            .collect();
        let dim: u32 = head.parse().expect("workgroup_size first component u32");
        // the fn name follows: "fn <name>(" after the size annotation
        let fn_at = after[close..].find("fn ").expect("fn after workgroup_size");
        let name_start = &after[close + fn_at + 3..];
        let name_end = name_start.find('(').expect("fn name close");
        let name: String = name_start[..name_end].chars().collect();
        wgsl_dims.insert(leak_tmp(&name), dim);
        rest = &after[close + fn_at..];
    }
    // (a) every pinned entry carries a workgroup_size in the WGSL text.
    for name in teen6::gpu::EnginePipelines::ENTRY_POINTS {
        let got = wgsl_dims
            .get(name)
            .copied()
            .unwrap_or_else(|| panic!("D-L-2: entry {name} has NO @workgroup_size in engine.wgsl text"));
        // (b) the host record's class equals the WGSL's own dims.
        assert_eq!(
            teen6::gpu::shaders::workgroup_x_of(name),
            got,
            "D-L-2: {name}'s dispatch-record class vs the WGSL @workgroup_size diverged (the divisor law)"
        );
    }
    // (c) the record table covers exactly the pinned 40 (the same count the WGSL
    //     entry fns carry — the additive G13 kernels INCLUDED).
    assert_eq!(
        wgsl_dims.len(),
        40,
        "D-L-2: engine.wgsl's @compute entry count must stay the pinned 40 (the ENTRY_POINTS pairing)"
    );
}

/// tiny leak helper for the parse (the pin's static keys; process-local).
fn leak_tmp(s: &str) -> &'static str {
    Box::leak(s.to_string().into_boxed_str())
}

