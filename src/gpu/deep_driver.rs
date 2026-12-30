
use crate::config::{
    AdamFormat, DeepOptions, MatterRung, StateRung, TrainCfg, TrainReport, CE_DECAY,
};
use crate::gpu::deep_engine::DeepGpuEngine;
use crate::gpu::driver::{
    progress_line, prune_snapshots, schedule_eta, write_atomic, TrainFail,
};
use crate::gpu::Gpu;
use crate::matter::{Rung, VOCAB};
use crate::model::{
    deep_param_count, deep_param_count_scan, AdamMoments, Exec, Params, ADAM_Q8_BLOCK,
};
use crate::state_matter::StateMatter;
use crate::u::{ChaCha8, SplitMix64};

use std::io::Write as _;

#[doc(hidden)]
pub fn adam_state_buffer_bytes(fmt: AdamFormat, pc: u64) -> u64 {
    match fmt {
        AdamFormat::Fp32 => pc.saturating_mul(4),
        AdamFormat::Int8 => pc.div_ceil(ADAM_Q8_BLOCK as u64).saturating_mul(68),
    }
}

/// Round-6 SIDE-CAR STREAMING: the streaming twin of `write_atomic` (whose
/// temp+fsync+rename+parent-fsync protocol this mirrors byte-for-byte) for
/// a sidecar serialized ON THE FLY via `write_bytes` (e.g.
/// `crate::opt_ckpt::save_moments_to`): the temp file is created and
/// written incrementally (BufWriter; the sidecar never materializes as a
/// whole Vec), then fsync + rename + parent-dir fsync. On any error the
/// temp file is removed before returning. Private to the driver: the
/// savefile (.bin) path stays on the original write_atomic, out of scope.
fn write_atomic_stream(
    path: &std::path::Path,
    write_bytes: impl FnOnce(&mut dyn std::io::Write) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let tmp = std::path::PathBuf::from(format!("{}.tmp", path.display()));
    let write = || -> std::io::Result<()> {
        let f = std::fs::File::create(&tmp)?;
        {
            let mut bw = std::io::BufWriter::with_capacity(256 * 1024, &f);
            write_bytes(&mut bw)?;
            bw.flush()?;
        }
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    };
    match write() {
        Ok(()) => {
            if let Some(dir) = path.parent() {
                let _ = std::fs::File::open(dir).and_then(|d| d.sync_all());
            }
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn deep_pregate(
    nh: usize,
    layers: usize,
    slab: usize,
    chunk: usize,
    adam_format: AdamFormat,
    scan: bool,
    ssd: bool,
    dstate: usize,
    max_buffer_size: u64,
) -> Result<(), TrainFail> {
    if nh == 0 || nh as u64 > crate::savefile::MAX_LAWFUL_NH {
        return Err(TrainFail::Usage(format!(
            "train: --hidden {nh} exceeds the device's lawful widths: the u32 draw-stream ceiling is --hidden ≤ {} (deep param_count + layers·n must stay < 2^32)",
            crate::savefile::MAX_LAWFUL_NH
        )));
    }
    if layers == 0 || layers > 64 {
        return Err(TrainFail::Usage(format!(
            "train: --layers {layers} is outside the lawful range 1..=64"
        )));
    }
    if ssd && (dstate < crate::model::SSD_DSTATE_MIN || dstate > crate::model::SSD_DSTATE_MAX) {
        return Err(TrainFail::Usage(format!(
            "train: --dstate {dstate} is outside the lawful range {}..={} (the ssd state dimension p)",
            crate::model::SSD_DSTATE_MIN,
            crate::model::SSD_DSTATE_MAX
        )));
    }
    let pc = if ssd {
        crate::model::deep_param_count_ssd(nh, layers, dstate)
    } else if scan {
        deep_param_count_scan(nh, layers)
    } else {
        deep_param_count(nh, layers)
    };
    // Per-layer recurrent-state words: n on the minGRU spines, p·n on the
    // ssd spine (the p×n state matrix S).
    let sw = if ssd { dstate * nh } else { nh };
    let state = (layers as u64).saturating_mul(sw as u64);
    if pc.checked_add(state).map_or(true, |v| v >= (1u64 << 32)) {
        return Err(TrainFail::Usage(format!(
            "train: --hidden {nh} --layers {layers}{} exceeds the u32 draw-stream ceiling (param_count + layers·state_words must stay < 2^32)",
            if ssd {
                format!(" --dstate {dstate}")
            } else {
                String::new()
            }
        )));
    }
    let adam_bytes = adam_state_buffer_bytes(adam_format, pc);
    if adam_bytes > max_buffer_size {
        let what = match adam_format {
            AdamFormat::Fp32 => format!("Adam m/v 4·pc({pc})"),
            AdamFormat::Int8 => format!("q8 Adam state 68·ceil(pc({pc})/64)"),
        };
        return Err(TrainFail::Usage(format!(
            "train: --hidden {nh} --layers {layers} exceeds the device's lawful widths: {what} = {adam_bytes} B > max_buffer_size {max_buffer_size} B (lower --hidden or --layers)"
        )));
    }
    let window_bytes = (pc + state).checked_mul(4).unwrap_or(u64::MAX);
    if window_bytes > max_buffer_size {
        return Err(TrainFail::Usage(format!(
            "train: --hidden {nh} --layers {layers} exceeds the device's lawful widths: rng window (pc + layers·state_words)·4 = {window_bytes} B > max_buffer_size {max_buffer_size} B (lower --hidden or --layers)"
        )));
    }
    let acts_bytes = 6u64
        .checked_mul(chunk as u64)
        .and_then(|v| v.checked_mul(layers as u64))
        .and_then(|v| v.checked_mul(nh as u64))
        .and_then(|v| v.checked_mul(4))
        .unwrap_or(u64::MAX);
    let acts2_bytes = (chunk as u64)
        .checked_mul(layers as u64 + nh as u64 + 1 + VOCAB as u64)
        .and_then(|v| v.checked_mul(4))
        .unwrap_or(u64::MAX);
    if acts_bytes > max_buffer_size || acts2_bytes > max_buffer_size {
        return Err(TrainFail::Usage(format!(
            "train: --chunk {chunk} --layers {layers} --hidden {nh} exceeds the device's lawful widths: BPTT activation cache {acts_bytes} B / {acts2_bytes} B > max_buffer_size {max_buffer_size} B (lower --chunk, --layers or --hidden)"
        )));
    }
    let cln = (chunk as u64)
        .checked_mul(layers as u64)
        .and_then(|v| v.checked_mul(nh as u64))
        .unwrap_or(u64::MAX);
    let acts2_words = (chunk as u64).saturating_mul(layers as u64 + nh as u64 + 1 + VOCAB as u64);
    if cln >= (1u64 << 32) || acts2_words >= (1u64 << 32) {
        return Err(TrainFail::Usage(format!(
            "train: --chunk {chunk} --layers {layers} --hidden {nh} exceeds the u32 activation-offset ceiling (lower --chunk, --layers or --hidden)"
        )));
    }
    if scan || ssd {
        // Both chunk-parallel spines allocate and drive the shared scan head
        // kernels, so the u32-offset and max_buffer_size gates cover them
        // identically (S-2/S-7). Round-5: the ping-pong buffers now carry the
        // ds/dq cache in their upper half (4·chunk·n words total: the
        // coefficient pair at 2·(t·n+i) and the pair at
        // 2·chunk·n + 2·(t·n+i); every chain access stays < 2·chunk·n, so
        // the cache half never aliases the ping-pong).
        let scan_words = 4u64
            .checked_mul(chunk as u64)
            .and_then(|v| v.checked_mul(nh as u64))
            .unwrap_or(u64::MAX);
        let aux_words = (chunk as u64).saturating_mul(nh as u64 + VOCAB as u64);
        if scan_words >= (1u64 << 32) || aux_words >= (1u64 << 32) {
            return Err(TrainFail::Usage(format!(
                "train: --chunk {chunk} --hidden {nh} exceeds the u32 scan-workspace ceiling (lower --chunk or --hidden)"
            )));
        }
        let scan_bytes = scan_words.saturating_mul(4);
        let aux_bytes = aux_words.saturating_mul(4);
        if scan_bytes > max_buffer_size || aux_bytes > max_buffer_size {
            return Err(TrainFail::Usage(format!(
                "train: --chunk {chunk} --hidden {nh} exceeds the device's lawful widths: scan workspace {scan_bytes} B / {aux_bytes} B > max_buffer_size {max_buffer_size} B (lower --chunk or --hidden)"
            )));
        }
    }
    if ssd {
        // ssd workspace law: M (C·C) + G (C·C) + A (C) + a_t cache (C·L·p) +
        // B (C·L·p) + C (C·L·p) + X (C·L·n) + dD (L·n) + bwd scratch
        // (p·n + n + 3p + 2) + the S trajectory (C·L·p·n) + the per-(t,l) dY
        // stash (C·L·n). Every term is checked; the total must stay under
        // 2^32 words (u32 offsets) and 4·words bytes.
        let c = chunk as u64;
        let l = layers as u64;
        let n = nh as u64;
        let p = dstate as u64;
        let cc = c.checked_mul(c).unwrap_or(u64::MAX);
        let clp = c
            .checked_mul(l)
            .and_then(|v| v.checked_mul(p))
            .unwrap_or(u64::MAX);
        let cln_ssd = c
            .checked_mul(l)
            .and_then(|v| v.checked_mul(n))
            .unwrap_or(u64::MAX);
        let pn = p.checked_mul(n).unwrap_or(u64::MAX);
        // ssd workspace law (all eleven regions; the a_t cache and the dY stash
        // were missing pre-S-3, S-3/S-4):
        // M (c²) + G (c²) + A (c) + a_t (c·L·p·3 total with B and C)
        // + X (c·L·n) + dD (L·n) + bwd scratch (p·n+n+3p+2)
        // + S trajectory (c·L·p·n) + dY stash (c·L·n).
        let ws_words = cc
            .checked_mul(2)
            .and_then(|v| v.checked_add(c))
            .and_then(|v| v.checked_add(clp.checked_mul(3).unwrap_or(u64::MAX)))
            .and_then(|v| v.checked_add(cln_ssd.checked_mul(2).unwrap_or(u64::MAX)))
            .and_then(|v| v.checked_add(l.checked_mul(n).unwrap_or(u64::MAX)))
            .and_then(|v| {
                v.checked_add(
                    pn.checked_add(n)
                        .and_then(|v| v.checked_add(3 * p))
                        .and_then(|v| v.checked_add(2))
                        .unwrap_or(u64::MAX),
                )
            })
            .and_then(|v| v.checked_add(clp.checked_mul(n).unwrap_or(u64::MAX)))
            .unwrap_or(u64::MAX);
        if ws_words >= (1u64 << 32) {
            return Err(TrainFail::Usage(format!(
                "train: --chunk {chunk} --layers {layers} --hidden {nh} --dstate {dstate} exceeds the u32 ssd-workspace ceiling ({ws_words} words ≥ 2^32; lower --chunk, --layers, --hidden or --dstate)"
            )));
        }
        let ws_bytes = ws_words.saturating_mul(4);
        if ws_bytes > max_buffer_size {
            return Err(TrainFail::Usage(format!(
                "train: --chunk {chunk} --layers {layers} --hidden {nh} --dstate {dstate} exceeds the device's lawful widths: ssd workspace {ws_bytes} B > max_buffer_size {max_buffer_size} B (lower --chunk, --layers, --hidden or --dstate)"
            )));
        }
    }
    if slab == 0 {
        return Err(TrainFail::Usage(
            "train: --slab 0 is outside the lawful range 1..=256".to_string(),
        ));
    }
    if slab > 256 {
        return Err(TrainFail::Usage(format!(
            "train: --slab {slab} exceeds the device's lawful widths: the R1/R2 writeback trit scratch is a fixed array<u32, 256> (lower --slab ≤ 256)"
        )));
    }
    Ok(())
}

fn effective_mid_rung(params: &Params) -> Rung {
    let b = params.deep.blocks.first();
    if params.deep.ssd {
        return b.map(|b| b.w_ssd_x.rung).unwrap_or(Rung::R0);
    }
    b.map(|b| b.w_in_c.rung).unwrap_or(Rung::R0)
}

pub fn train_stream_gpu_deep(
    gpu: Gpu,
    cfg: TrainCfg,
    deep: DeepOptions,
    corpus: &[u8],
) -> Result<TrainReport, TrainFail> {
    let wall_start = std::time::Instant::now();
    if deep.layers == 0 || deep.layers > 64 || deep.chunk == 0 || deep.chunk > 4096 {
        return Err(TrainFail::Usage(format!(
            "deep options out of range: --layers {} --chunk {}",
            deep.layers, deep.chunk
        )));
    }
    let nh = cfg.hidden;
    let slab = cfg.slab as usize;
    let layers = deep.layers;
    let chunk = deep.chunk.max(1);
    let max_tokens = cfg.max_tokens.max(1);
    let heldout_frac = cfg.heldout_frac;
    let eta_core: f32 = if cfg.eta_core.is_finite() && cfg.eta_core > 0.0 {
        cfg.eta_core as f32
    } else {
        1e-4
    };
    let eta_out_factor: f32 = if cfg.eta_out_factor.is_finite() && cfg.eta_out_factor > 0.0 {
        if cfg.eta_out_factor > 100.0 {
            return Err(TrainFail::Usage(format!(
                "train: --eta-out-factor {} exceeds the lawful cap 100",
                cfg.eta_out_factor
            )));
        }
        cfg.eta_out_factor as f32
    } else {
        100.0
    };
    let seed = cfg.seed;
    let softcap = true;
    let save_path = cfg.save.clone();
    let save_every = cfg.save_every.unwrap_or(0);
    let matter_rung = match cfg.matter_rung {
        MatterRung::R1 => Rung::R1,
        MatterRung::R2 => Rung::R2,
        MatterRung::R0 => Rung::R0,
    };
    let state_rung = match cfg.state_rung {
        StateRung::Fp16 => StateMatter::Fp16Sr,
        StateRung::Int8 => StateMatter::Int8Sr,
        StateRung::Fp32 => StateMatter::Fp32,
    };
    if corpus.is_empty() {
        return Err(TrainFail::Usage(
            "empty corpus: there is nothing to train on".to_string(),
        ));
    }
    let cut = ((corpus.len().max(2) as f64) * (1.0 - heldout_frac.clamp(0.0, 0.999999))) as usize;
    let cut = cut.min(corpus.len().saturating_sub(1)).max(1);
    let held_slice = &corpus[cut..];
    let h1 = crate::vbytes::h1_unigram(held_slice);
    let h2 = crate::vbytes::h2_bigram(held_slice);
    let mut saved_meta: Option<crate::savefile::EvalMeta> = None;

    let (params, exec, mut adam, t0, budget_eff, resume_key, updates0) = if let Some(path) =
        cfg.resume.as_ref()
    {
        let opt_bytes = match std::fs::read(format!("{path}.opt")) {
            Ok(b) => b,
            Err(e) => return Err(TrainFail::Io(e)),
        };
        let ckpt = match crate::opt_ckpt::load(&opt_bytes) {
            Ok(c) => c,
            Err(e) => return Err(TrainFail::Load(format!("{e}"))),
        };
        let file_bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) => return Err(TrainFail::Io(e)),
        };
        let (r_params, r_exec, r_meta) = match crate::savefile::load(&file_bytes) {
            Ok(t) => t,
            Err(e) => return Err(TrainFail::Load(format!("{e}"))),
        };
        saved_meta = Some(r_meta);
        if r_params.layers != layers {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --layers {layers} vs savefile layers {}",
                r_params.layers
            )));
        }
        if r_params.mixed_rungs != deep.mixed_rungs {
            return Err(TrainFail::Load(
                "resume: sidecar/savefile mismatch: --mixed-rungs vs savefile mixed-rung law"
                    .to_string(),
            ));
        }
        if r_params.deep.scan != deep.scan {
            return Err(TrainFail::Load(
                "resume: sidecar/savefile mismatch: --scan vs savefile scan architecture"
                    .to_string(),
            ));
        }
        // Spine law: --ssd must match the savefile's section 28 vs 26/27, and
        // --dstate must match the recorded p (exit 3 on mismatch).
        if r_params.deep.ssd != deep.ssd {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --ssd {} vs savefile spine {} (section {})",
                if deep.ssd { "on" } else { "off" },
                if r_params.deep.ssd {
                    "ssd"
                } else if r_params.deep.scan {
                    "scan"
                } else {
                    "recurrent"
                },
                if r_params.deep.ssd {
                    crate::savefile::SSD_SECTION_ID
                } else if r_params.deep.scan {
                    crate::savefile::SCAN_SECTION_ID
                } else {
                    crate::savefile::DEEP_SECTION_ID
                }
            )));
        }
        if r_params.deep.ssd && r_params.deep.dstate != deep.dstate {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --dstate {} vs savefile dstate {} (the ssd state dimension p is recorded in section 28)",
                deep.dstate, r_params.deep.dstate
            )));
        }
        if ckpt.nh != r_params.nh || ckpt.slab != r_params.slab {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: sidecar (nh {}, slab {}) vs savefile (nh {}, slab {})",
                ckpt.nh, ckpt.slab, r_params.nh, r_params.slab
            )));
        }
        if nh != r_params.nh {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --hidden {nh} vs savefile nh {}",
                r_params.nh
            )));
        }
        if slab != r_params.slab {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --slab {slab} vs savefile slab {}",
                r_params.slab
            )));
        }
        let expected_mid = if r_params.mixed_rungs {
            Rung::R1
        } else {
            matter_rung
        };
        if effective_mid_rung(&r_params) != expected_mid {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --matter-rung {matter_rung:?} vs savefile middle rung {:?}",
                effective_mid_rung(&r_params)
            )));
        }
        let expected_embed = if r_params.mixed_rungs {
            Rung::R0
        } else {
            matter_rung
        };
        if r_params.deep.embed.rung != expected_embed {
            return Err(TrainFail::Load(
                "resume: sidecar/savefile mismatch: --matter-rung vs savefile embedding rung"
                    .to_string(),
            ));
        }
        if r_exec.state != state_rung {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --state-rung vs savefile state {:?}",
                r_exec.state
            )));
        }
        if ckpt.stream_pos >= 1u64 << 32 {
            return Err(TrainFail::Load(
                "resume: sidecar stream_pos ≥ 2^32: unlawful draw cursor".to_string(),
            ));
        }
        if ckpt.t != r_exec.n_tokens {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: sidecar t = {} vs savefile n_tokens = {}",
                ckpt.t, r_exec.n_tokens
            )));
        }
        let ckpt_format = if ckpt.q8.is_some() {
            AdamFormat::Int8
        } else {
            AdamFormat::Fp32
        };
        if ckpt_format != deep.adam_state {
            return Err(TrainFail::Load(format!(
                "resume: sidecar/savefile mismatch: --adam-state {:?} vs sidecar {:?} (v1 fp32 vs v2 q8)",
                deep.adam_state, ckpt_format
            )));
        }
        let want_pc = r_params.param_count() as usize;
        match &ckpt.q8 {
            Some(q8) => {
                if q8.param_count != want_pc || q8.block != ADAM_Q8_BLOCK {
                    return Err(TrainFail::Load(format!(
                        "resume: sidecar/savefile mismatch: q8 moments param_count {} block {} != param_count({}) = {} block {}",
                        q8.param_count, q8.block, r_params.nh, want_pc, ADAM_Q8_BLOCK
                    )));
                }
            }
            None => {
                if ckpt.m.len() != want_pc || ckpt.v.len() != want_pc {
                    return Err(TrainFail::Load(format!(
                        "resume: sidecar/savefile mismatch: moments {}·{} words != param_count({}) = {}",
                        ckpt.m.len(),
                        ckpt.v.len(),
                        r_params.nh,
                        want_pc
                    )));
                }
            }
        }
        if (corpus.len().saturating_sub(1) as u64) <= ckpt.t {
            return Err(TrainFail::Load(
                "resume: corpus train span exhausted at the checkpoint's token position (train bytes ≤ t0): the saved stream cannot be replayed here"
                    .to_string(),
            ));
        }
        deep_pregate(
            r_params.nh,
            r_params.layers,
            r_params.slab,
            chunk,
            deep.adam_state,
            deep.scan,
            deep.ssd,
            if r_params.deep.ssd {
                r_params.deep.dstate
            } else {
                deep.dstate
            },
            gpu.device.limits().max_buffer_size,
        )?;
        let updates0 = match ckpt.chunk {
            Some(stored_chunk) => {
                if stored_chunk != chunk as u64 {
                    return Err(TrainFail::Load(format!(
                        "resume: --chunk {chunk} differs from the sidecar's recorded chunk {stored_chunk}; repeat the original --chunk"
                    )));
                }
                ckpt
                    .updates
                    .unwrap_or_else(|| crate::gpu::util::update_count(ckpt.t, chunk as u64))
            }
            // Legacy v1/v2 sidecar: no stored geometry; keep the historical
            // ceil(t/chunk) reconstruction.
            None => crate::gpu::util::update_count(ckpt.t, chunk as u64),
        };
        if updates0 > ckpt.t
            || updates0 < crate::gpu::util::update_count(ckpt.t, chunk as u64)
        {
            return Err(TrainFail::Load(format!(
                "resume: sidecar update counter {updates0} is inconsistent with t={} at --chunk {chunk}",
                ckpt.t
            )));
        }
        let budget_eff = if cfg.budget > 0 {
            cfg.budget
        } else {
            ckpt.budget
        };
        (
            r_params,
            r_exec,
            AdamMoments {
                m: ckpt.m,
                v: ckpt.v,
                q8: ckpt.q8,
            },
            ckpt.t,
            budget_eff,
            Some((ckpt.key, ckpt.stream_pos)),
            updates0,
        )
    } else {
        deep_pregate(
            nh,
            layers,
            slab,
            chunk,
            deep.adam_state,
            deep.scan,
            deep.ssd,
            deep.dstate,
            gpu.device.limits().max_buffer_size,
        )?;
        let mut sm = SplitMix64::new(seed);
        let params = Params::new_deep_ssd_ex(
            nh,
            slab,
            layers,
            matter_rung,
            deep.mixed_rungs,
            deep.scan,
            deep.ssd,
            deep.dstate,
            &mut sm,
        );
        let mut exec = Exec::new(nh, 14);
        exec.state = state_rung;
        let sw = if deep.ssd { deep.dstate * nh } else { nh };
        exec.h_layers = vec![vec![0.0; sw]; layers];
        let state_len = match state_rung {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 2 * sw,
            StateMatter::Int8Sr => sw + (sw + 63) / 64,
        };
        exec.h_q_layers = vec![vec![0u8; state_len]; layers];
        let adam = if deep.adam_state == AdamFormat::Int8 {
            AdamMoments::new_q8(params.param_count())
        } else {
            AdamMoments::new(params.param_count())
        };
        (params, exec, adam, 0, cfg.budget, None, 0)
    };

    let step_rng = &mut ChaCha8::from_u64_seed(seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let mut ge = DeepGpuEngine::new(gpu, &params, &exec, &adam, step_rng, chunk, updates0);
    if let Some((key, stream_pos)) = resume_key {
        let cap = ge.rng_cap();
        // A checkpoint stores the key that was live at its cursor. If the next
        // window would cross 2^32, the uninterrupted run reseats before the
        // next chunk; apply that same transition here so resume stays
        // bit-identical (F-1).
        let (key, pos) = crate::gpu::util::stream_reseat(key, stream_pos, cap)
            .unwrap_or((key, stream_pos));
        ge.set_rng_mirror(key, pos);
    }

    let train_len = corpus.len().saturating_sub(1);
    let target: u64 = t0
        .checked_add((train_len.saturating_sub(t0 as usize) as u64).min(max_tokens))
        .expect("teen6 train: resume target t0 + max_tokens overflows u64");
    let mut provenance = crate::savefile::EvalMeta {
        heldout_start: cut,
        eval_shift: 14,
        seed_chain: seed,
        gen_seed: 0,
        runlog_digest: 0,
    };
    if let Some(meta) = saved_meta {
        provenance = meta;
    }
    if target >= provenance.heldout_start as u64 {
        eprintln!(
            "train: note the held-out carve (heldout_start={}) overlaps the trained span (target={target}); walk CE is (partly) in-sample",
            provenance.heldout_start
        );
    }

    let mut online_sum = 0.0f64;
    let mut online_n: u64 = 0;
    let mut ce_ema = f32::NAN;
    let mut last_ce = f32::NAN;
    let mut t: u64 = t0;
    let mut last_checked_tick: u64 = 0;
    let mut last_tick_instant = std::time::Instant::now();
    let mut last_tick_tokens: u64 = t0;
    let mut last_rate: f64 = 0.0;
    let mut rate_seeded = false;

    while t < target {
        // Round-6 deferral: make ge.rng_true_draws() (and the reseat gate
        // below) see the PREVIOUS chunk's draw consumption before anything
        // else of this chunk happens. Idempotent.
        ge.sync_rng_bookkeeping();
        let want = chunk.min((target - t) as usize);
        let xys: Vec<(u8, u8)> = (0..want)
            .map(|i| {
                (
                    corpus[(t + i as u64) as usize],
                    corpus[(t + i as u64 + 1) as usize],
                )
            })
            .collect();
        let eta_step: f32 = if budget_eff == 0 {
            eta_core
        } else {
            schedule_eta(t + want as u64, budget_eff, eta_core as f64) as f32
        };
        let cap = ge.rng_cap();
        if let Some((key, pos)) = crate::gpu::util::stream_reseat(ge.key, ge.rng_true_draws(), cap)
        {
            ge.set_rng_mirror(key, pos);
        }
        // Round-6 deferral: this is the PREVIOUS chunk's CEs (drained at
        // this chunk's entry sync). The per-token EMA/online body is
        // applied to the same values in the same order as the same-chunk
        // accounting did — one chunk later in wall-clock time. The value
        // never survives past the iteration (the post-loop drain uses
        // take_chunk_ces, not prev_ces).
        let prev_ces = ge.step_chunk(&xys, eta_step, eta_out_factor, softcap, t + want as u64);
        for ce in prev_ces.iter() {
            online_sum += *ce as f64;
            online_n += 1;
            ce_ema = if ce_ema.is_nan() {
                *ce
            } else {
                CE_DECAY * ce_ema + (1.0 - CE_DECAY) * *ce
            };
            last_ce = *ce;
        }
        t += want as u64;
        let tokens_now = t;

        if tokens_now >= last_checked_tick + 128 {
            last_checked_tick = tokens_now;
            let elapsed_secs = last_tick_instant.elapsed().as_secs_f64();
            let new_rate = (tokens_now - last_tick_tokens) as f64 / elapsed_secs;
            if elapsed_secs > 0.0 {
                last_rate = if !rate_seeded {
                    rate_seeded = true;
                    new_rate
                } else {
                    0.25 * new_rate + 0.75 * last_rate
                };
            }
            let eta_secs = if last_rate.is_finite() && last_rate > 0.0 {
                (target - tokens_now) as f64 / last_rate
            } else {
                f64::NAN
            };
            eprint!(
                "\r{}",
                progress_line(tokens_now, target, last_ce, ce_ema, last_rate, eta_secs)
            );
            last_tick_instant = std::time::Instant::now();
            last_tick_tokens = tokens_now;
        }

        if let Some(base) = save_path.as_ref() {
            if save_every > 0 && tokens_now % save_every == 0 {
                let (p_f, mut e_f) = ge.sync_to_host(&mut adam);
                e_f.n_tokens = tokens_now;
                let bytes = crate::savefile::save(&p_f, &e_f, &provenance);
                let snap_path = format!("{base}.snap{tokens_now}");
                match write_atomic(std::path::Path::new(&snap_path), &bytes) {
                    Ok(()) => {
                        let opt_path = format!("{snap_path}.opt");
                        // Round-6 SIDE-CAR STREAMING: the sidecar is
                        // serialized straight into the temp file and
                        // renamed — same bytes as save_moments (the same
                        // save*_to cores), never materialized as a Vec.
                        let opt_res = write_atomic_stream(
                            std::path::Path::new(&opt_path),
                            |sw| {
                                crate::opt_ckpt::save_moments_to(
                                    sw,
                                    tokens_now,
                                    budget_eff,
                                    p_f.nh,
                                    p_f.slab,
                                    &adam,
                                    ge.key,
                                    ge.stream_pos,
                                    ge.updates,
                                    chunk as u64,
                                )
                            },
                        );
                        if let Err(e) = opt_res {
                            eprintln!("snapshot sidecar write failed at {tokens_now}: {e}");
                        }
                        prune_snapshots(base, cfg.keep_snapshots);
                    }
                    Err(e) => eprintln!("snapshot write failed at {tokens_now}: {e}"),
                }
            }
        }
    }

    eprintln!();
    // Round-6 deferral: the FINAL chunk's CEs + bookkeeping were consumed at
    // no chunk entry (the loop just ended) — drain them here so the final
    // sync_to_host sees a clean engine and the final report includes the
    // last chunk's CE accounting. last_ce is intentionally not updated:
    // its only reader (the in-loop progress tick) is gone, so the store
    // would be provably dead here (rustc agrees: unused_assignments).
    ge.sync_rng_bookkeeping();
    for ce in ge.take_chunk_ces() {
        online_sum += ce as f64;
        online_n += 1;
        ce_ema = if ce_ema.is_nan() {
            ce
        } else {
            CE_DECAY * ce_ema + (1.0 - CE_DECAY) * ce
        };
    }
    let (params_f, mut exec_f) = ge.sync_to_host(&mut adam);
    exec_f.n_tokens = target;
    if let Some(path) = save_path.as_ref() {
        let bytes = crate::savefile::save(&params_f, &exec_f, &provenance);
        write_atomic(std::path::Path::new(path), &bytes).map_err(TrainFail::Io)?;
        let opt_path = format!("{path}.opt");
        // Round-6 SIDE-CAR STREAMING: final sidecar straight into the temp
        // file, same bytes as save_moments (the same save*_to cores). A
        // failed final write still surfaces the on-disk-pair-broken error.
        let opt_res = write_atomic_stream(std::path::Path::new(&opt_path), |sw| {
            crate::opt_ckpt::save_moments_to(
                sw,
                target,
                budget_eff,
                params_f.nh,
                params_f.slab,
                &adam,
                ge.key,
                ge.stream_pos,
                ge.updates,
                chunk as u64,
            )
        });
        if let Err(e) = opt_res {
            return Err(TrainFail::Load(format!(
                "final sidecar write failed after the savefile landed (on-disk pair broken): {e}"
            )));
        }
    }

    let mean = (online_sum / online_n.max(1) as f64) as f32;
    let wall_secs = wall_start.elapsed().as_secs_f64();
    let tok_per_sec = if wall_secs > 0.0 {
        (target - t0) as f64 / wall_secs
    } else {
        0.0
    };
    Ok(TrainReport {
        tokens: target,
        ce_window: mean as f64,
        wall_secs,
        tok_per_sec,
        h1: Some(h1),
        h2: Some(h2),
        pct: 100.0,
        eta_secs: 0.0,
    })
}
