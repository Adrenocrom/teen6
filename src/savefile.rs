use std::ops::Range;

use crate::matter::{Rung, VOCAB};
use crate::model::{Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::{fnv1a32, SplitMix64};

pub const MAGIC: &[u8; 8] = b"TEENV600";

pub const CORE_SECTION_IDS: [u32; 14] = [1, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25, 26, 27];

/// Section 26 carries the deep pre-RMSNorm residual stack (more_depth.md).
/// Its presence is the deep-model discriminator; legacy savefiles never have it.
pub const DEEP_SECTION_ID: u32 = 26;

/// Section 27 carries the scan-compatible deep stack: same payload as 26 but
/// with the recurrent matrices omitted (input-only candidate/gate). A file
/// must never contain both 26 and 27.
pub const SCAN_SECTION_ID: u32 = 27;

pub const MAX_LAWFUL_NH: u64 = 46148;

/// Decoded deep payload: parameters plus per-layer fp32 and quantized states.
type DeepPayload = (crate::model::DeepParams, Vec<Vec<f32>>, Vec<Vec<u8>>);
/// Per-layer recurrent states carried out of a deep payload.
type DeepStates = (Vec<Vec<f32>>, Vec<Vec<u8>>);

#[derive(Debug, PartialEq)]
pub enum SaveError {
    BadMagic,
    BadVersion,
    LegacyTail,
    UnknownSection,
    StatePayload,
    Checksum,
    Truncated,
    RangeViolation,
}

impl std::fmt::Display for SaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SaveError::BadMagic => write!(f, "savefile: bad magic (not TEENV600)"),
            SaveError::BadVersion => write!(f, "savefile: bad version/section id"),
            SaveError::LegacyTail => write!(f, "savefile: legacy tail section (THZ0/WLAD/YNGM/VB01); teen6-min refuses these savefiles"),
            SaveError::UnknownSection => write!(f, "savefile: unknown section id outside the TEENV600 core set (1 5 6 7 8 9 20 21 22 23 24 25 26 27)"),
            SaveError::StatePayload => write!(f, "savefile: state payload length wrong for the recorded state rung (min stores state rung on disk)"),
            SaveError::Checksum => write!(f, "savefile: section checksum mismatch"),
            SaveError::Truncated => write!(f, "savefile: truncated payload"),
            SaveError::RangeViolation => write!(f, "savefile: range violation"),
        }
    }
}

fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_f32_vec(o: &mut Vec<u8>, v: &[f32]) {
    put_u64(o, v.len() as u64);
    for &x in v {
        o.extend_from_slice(&x.to_le_bytes());
    }
}

fn section(out: &mut Vec<u8>, id: u32, body: &[u8]) {
    put_u32(out, id);
    put_u64(out, body.len() as u64);
    put_u32(out, 0);
    put_u32(out, fnv1a32(body));
    out.extend_from_slice(body);
}

fn put_tensor(o: &mut Vec<u8>, t: &crate::matter::WTensor) {
    put_u64(o, t.rows as u64);
    put_u64(o, t.cols as u64);
    put_u64(o, t.slab as u64);
    put_u64(o, t.nslab as u64);
    put_u64(
        o,
        match t.rung {
            Rung::R0 => 0,
            Rung::R1 => 1,
            Rung::R2 => 2,
        },
    );
    put_u64(o, t.codes.len() as u64);
    put_u64(o, t.alpha.len() as u64);
    o.extend_from_slice(&t.codes);
    o.extend_from_slice(&t.alpha);
}

fn tensor_blob_len(t: &crate::matter::WTensor) -> u64 {
    7 * 8 + t.codes.len() as u64 + t.alpha.len() as u64
}

fn read_tensor(
    b: &[u8],
    o: &mut usize,
    exp_rows: usize,
    exp_cols: usize,
    exp_slab: usize,
) -> Result<crate::matter::WTensor, SaveError> {
    let rows = rd_u64c(b, *o)?;
    let cols = rd_u64c(b, *o + 8)?;
    let slab = rd_u64c(b, *o + 16)?;
    let nslab = rd_u64c(b, *o + 24)?;
    let rung = match rd_u64c(b, *o + 32)? {
        0 => Rung::R0,
        1 => Rung::R1,
        2 => Rung::R2,
        _ => return Err(SaveError::RangeViolation),
    };
    let clen = rd_u64c(b, *o + 40)?;
    let alen = rd_u64c(b, *o + 48)?;
    *o = o.checked_add(56).ok_or(SaveError::RangeViolation)?;
    // Validate the geometry BEFORE allocating: a malformed section must not be
    // able to request an arbitrary rows×cols allocation.
    if rows != exp_rows as u64 || cols != exp_cols as u64 || slab != exp_slab as u64 {
        return Err(SaveError::RangeViolation);
    }
    let rows = exp_rows;
    let cols = exp_cols;
    let slab = exp_slab;
    let nslab = usize::try_from(nslab).map_err(|_| SaveError::RangeViolation)?;
    let clen = usize::try_from(clen).map_err(|_| SaveError::RangeViolation)?;
    let alen = usize::try_from(alen).map_err(|_| SaveError::RangeViolation)?;
    if slab == 0 || nslab != (cols + slab - 1) / slab {
        return Err(SaveError::RangeViolation);
    }
    let mut t = crate::matter::WTensor::new(rows, cols, slab, rung);
    if clen != t.codes.len() || alen != t.alpha.len() {
        return Err(SaveError::RangeViolation);
    }
    let end = o
        .checked_add(clen)
        .and_then(|v| v.checked_add(alen))
        .ok_or(SaveError::RangeViolation)?;
    if end > b.len() {
        return Err(SaveError::Truncated);
    }
    t.codes.copy_from_slice(&b[*o..*o + clen]);
    t.alpha.copy_from_slice(&b[*o + clen..end]);
    *o = end;
    Ok(t)
}

fn put_u16_vec(o: &mut Vec<u8>, v: &[u16]) {
    put_u64(o, v.len() as u64);
    for &x in v {
        o.extend_from_slice(&x.to_le_bytes());
    }
}

fn read_u16_vec(b: &[u8], o: &mut usize) -> Result<Vec<u16>, SaveError> {
    let len = usize::try_from(rd_u64c(b, *o)?).map_err(|_| SaveError::RangeViolation)?;
    *o = o.checked_add(8).ok_or(SaveError::RangeViolation)?;
    let bytes = len.checked_mul(2).ok_or(SaveError::RangeViolation)?;
    let end = o.checked_add(bytes).ok_or(SaveError::RangeViolation)?;
    if end > b.len() {
        return Err(SaveError::Truncated);
    }
    let mut v = Vec::with_capacity(len);
    for i in 0..len {
        v.push(u16::from_le_bytes([b[*o + 2 * i], b[*o + 2 * i + 1]]));
    }
    *o = end;
    Ok(v)
}

fn put_f32_slice(o: &mut Vec<u8>, v: &[f32]) {
    put_u64(o, v.len() as u64);
    for &x in v {
        o.extend_from_slice(&x.to_le_bytes());
    }
}

fn read_f32_slice(b: &[u8], o: &mut usize) -> Result<Vec<f32>, SaveError> {
    let len = usize::try_from(rd_u64c(b, *o)?).map_err(|_| SaveError::RangeViolation)?;
    *o = o.checked_add(8).ok_or(SaveError::RangeViolation)?;
    let bytes = len.checked_mul(4).ok_or(SaveError::RangeViolation)?;
    let end = o.checked_add(bytes).ok_or(SaveError::RangeViolation)?;
    if end > b.len() {
        return Err(SaveError::Truncated);
    }
    let mut v = Vec::with_capacity(len);
    for i in 0..len {
        v.push(f32::from_le_bytes(
            b[*o + 4 * i..*o + 4 * i + 4].try_into().unwrap(),
        ));
    }
    *o = end;
    Ok(v)
}

fn put_bytes(o: &mut Vec<u8>, v: &[u8]) {
    put_u64(o, v.len() as u64);
    o.extend_from_slice(v);
}

fn read_bytes(b: &[u8], o: &mut usize) -> Result<Vec<u8>, SaveError> {
    let len = usize::try_from(rd_u64c(b, *o)?).map_err(|_| SaveError::RangeViolation)?;
    *o = o.checked_add(8).ok_or(SaveError::RangeViolation)?;
    let end = o.checked_add(len).ok_or(SaveError::RangeViolation)?;
    if end > b.len() {
        return Err(SaveError::Truncated);
    }
    let v = b[*o..end].to_vec();
    *o = end;
    Ok(v)
}

fn deep_payload_len(d: &crate::model::DeepParams, exec: &Exec) -> u64 {
    let mut len = 4 * 8; // layers, mixed, nh, slab
    let state_wire_len = match exec.state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * d.nh,
        StateMatter::Int8Sr => {
            d.nh + (d.nh + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB
        }
    };
    len += tensor_blob_len(&d.embed);
    for (l, blk) in d.blocks.iter().enumerate() {
        len += tensor_blob_len(&blk.w_in_c);
        len += tensor_blob_len(&blk.w_in_g);
        len += tensor_blob_len(&blk.w_rec_c);
        len += tensor_blob_len(&blk.w_rec_g);
        len += 8 + 2 * blk.b.len() as u64;
        len += 8 + 2 * blk.norm_g.len() as u64;
        let h = exec.h_layers.get(l).map(|v| v.len()).unwrap_or(d.nh);
        let h = if h == d.nh { h } else { d.nh };
        let hq = exec.h_q_layers.get(l).map(|v| v.len()).unwrap_or(0);
        let hq = if hq == state_wire_len {
            hq
        } else {
            state_wire_len
        };
        len += 8 + 4 * h as u64;
        len += 8 + hq as u64;
    }
    len += 8 + 2 * d.out_norm_g.len() as u64;
    len += tensor_blob_len(&d.w_out);
    len += 8 + 2 * d.b_out.len() as u64;
    len
}

fn put_deep_payload(o: &mut Vec<u8>, d: &crate::model::DeepParams, exec: &Exec) {
    put_u64(o, d.layers as u64);
    put_u64(o, d.mixed_rungs as u64);
    put_u64(o, d.nh as u64);
    put_u64(o, d.slab as u64);
    put_tensor(o, &d.embed);
    let state_wire_len = match exec.state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * d.nh,
        StateMatter::Int8Sr => {
            d.nh + (d.nh + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB
        }
    };
    for (l, blk) in d.blocks.iter().enumerate() {
        put_tensor(o, &blk.w_in_c);
        put_tensor(o, &blk.w_in_g);
        put_tensor(o, &blk.w_rec_c);
        put_tensor(o, &blk.w_rec_g);
        put_u16_vec(o, &blk.b);
        put_u16_vec(o, &blk.norm_g);
        let mut h = exec
            .h_layers
            .get(l)
            .cloned()
            .unwrap_or_else(|| vec![0.0; d.nh]);
        if h.len() != d.nh {
            h = vec![0.0; d.nh];
        }
        put_f32_slice(o, &h);
        let mut hq = exec.h_q_layers.get(l).cloned().unwrap_or_default();
        if hq.len() != state_wire_len {
            hq = vec![0u8; state_wire_len];
        }
        put_bytes(o, &hq);
    }
    put_u16_vec(o, &d.out_norm_g);
    put_tensor(o, &d.w_out);
    put_u16_vec(o, &d.b_out);
}

fn read_deep_payload(
    b: &[u8],
    state: StateMatter,
) -> Result<(crate::model::DeepParams, Vec<Vec<f32>>, Vec<Vec<u8>>), SaveError> {
    let mut o = 0usize;
    let layers = usize::try_from(rd_u64c(b, o)?).map_err(|_| SaveError::RangeViolation)?;
    let mixed = rd_u64c(b, o + 8)? != 0;
    let nh = usize::try_from(rd_u64c(b, o + 16)?).map_err(|_| SaveError::RangeViolation)?;
    let slab = usize::try_from(rd_u64c(b, o + 24)?).map_err(|_| SaveError::RangeViolation)?;
    o += 32;
    if layers == 0 || layers > 64 || nh == 0 || slab == 0 || nh as u64 > MAX_LAWFUL_NH {
        return Err(SaveError::RangeViolation);
    }
    let embed = read_tensor(b, &mut o, nh, VOCAB, slab)?;
    if embed.rows != nh || embed.cols != VOCAB {
        return Err(SaveError::RangeViolation);
    }
    let mut blocks = Vec::with_capacity(layers);
    let mut h_layers = Vec::with_capacity(layers);
    let mut h_q_layers = Vec::with_capacity(layers);
    let state_wire_len = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * nh,
        StateMatter::Int8Sr => {
            nh + (nh + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB
        }
    };
    for _ in 0..layers {
        let w_in_c = read_tensor(b, &mut o, nh, nh, slab)?;
        let w_in_g = read_tensor(b, &mut o, nh, nh, slab)?;
        let w_rec_c = read_tensor(b, &mut o, nh, nh, slab)?;
        let w_rec_g = read_tensor(b, &mut o, nh, nh, slab)?;
        for t in [&w_in_c, &w_in_g, &w_rec_c, &w_rec_g] {
            if t.rows != nh || t.cols != nh {
                return Err(SaveError::RangeViolation);
            }
        }
        let bias = read_u16_vec(b, &mut o)?;
        let norm_g = read_u16_vec(b, &mut o)?;
        if bias.len() != nh || norm_g.len() != nh {
            return Err(SaveError::RangeViolation);
        }
        let h = read_f32_slice(b, &mut o)?;
        let hq = read_bytes(b, &mut o)?;
        if h.len() != nh || hq.len() != state_wire_len {
            return Err(SaveError::StatePayload);
        }
        blocks.push(crate::model::DeepLayer {
            w_in_c,
            w_in_g,
            w_rec_c,
            w_rec_g,
            b: bias,
            norm_g,
        });
        h_layers.push(h);
        h_q_layers.push(hq);
    }
    let out_norm_g = read_u16_vec(b, &mut o)?;
    if out_norm_g.len() != nh {
        return Err(SaveError::RangeViolation);
    }
    let w_out = read_tensor(b, &mut o, VOCAB, nh, slab)?;
    if w_out.rows != VOCAB || w_out.cols != nh {
        return Err(SaveError::RangeViolation);
    }
    let b_out = read_u16_vec(b, &mut o)?;
    if b_out.len() != VOCAB {
        return Err(SaveError::RangeViolation);
    }
    if o != b.len() {
        return Err(SaveError::RangeViolation);
    }
    let d = crate::model::DeepParams {
        nh,
        slab,
        layers,
        mixed_rungs: mixed,
        scan: false,
        embed,
        blocks,
        out_norm_g,
        w_out,
        b_out,
    };
    Ok((d, h_layers, h_q_layers))
}

/// Section-27 payload length: identical to section 26 minus the two recurrent
/// tensor blobs per layer (scan-compatible input-only candidate/gate).
fn scan_payload_len(d: &crate::model::DeepParams, exec: &Exec) -> u64 {
    let mut len = 4 * 8; // layers, mixed, nh, slab
    let state_wire_len = match exec.state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * d.nh,
        StateMatter::Int8Sr => d.nh + d.nh.div_ceil(crate::state_matter::STATE_SLAB),
    };
    len += tensor_blob_len(&d.embed);
    for (l, blk) in d.blocks.iter().enumerate() {
        len += tensor_blob_len(&blk.w_in_c);
        len += tensor_blob_len(&blk.w_in_g);
        len += 8 + 2 * blk.b.len() as u64;
        len += 8 + 2 * blk.norm_g.len() as u64;
        let h = exec.h_layers.get(l).map(|v| v.len()).unwrap_or(d.nh);
        let h = if h == d.nh { h } else { d.nh };
        let hq = exec.h_q_layers.get(l).map(|v| v.len()).unwrap_or(0);
        let hq = if hq == state_wire_len {
            hq
        } else {
            state_wire_len
        };
        len += 8 + 4 * h as u64;
        len += 8 + hq as u64;
    }
    len += 8 + 2 * d.out_norm_g.len() as u64;
    len += tensor_blob_len(&d.w_out);
    len += 8 + 2 * d.b_out.len() as u64;
    len
}

fn put_scan_payload(o: &mut Vec<u8>, d: &crate::model::DeepParams, exec: &Exec) {
    put_u64(o, d.layers as u64);
    put_u64(o, d.mixed_rungs as u64);
    put_u64(o, d.nh as u64);
    put_u64(o, d.slab as u64);
    put_tensor(o, &d.embed);
    let state_wire_len = match exec.state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * d.nh,
        StateMatter::Int8Sr => d.nh + d.nh.div_ceil(crate::state_matter::STATE_SLAB),
    };
    for (l, blk) in d.blocks.iter().enumerate() {
        put_tensor(o, &blk.w_in_c);
        put_tensor(o, &blk.w_in_g);
        put_u16_vec(o, &blk.b);
        put_u16_vec(o, &blk.norm_g);
        let mut h = exec
            .h_layers
            .get(l)
            .cloned()
            .unwrap_or_else(|| vec![0.0; d.nh]);
        if h.len() != d.nh {
            h = vec![0.0; d.nh];
        }
        put_f32_slice(o, &h);
        let mut hq = exec.h_q_layers.get(l).cloned().unwrap_or_default();
        if hq.len() != state_wire_len {
            hq = vec![0u8; state_wire_len];
        }
        put_bytes(o, &hq);
    }
    put_u16_vec(o, &d.out_norm_g);
    put_tensor(o, &d.w_out);
    put_u16_vec(o, &d.b_out);
}

fn read_scan_payload(b: &[u8], state: StateMatter) -> Result<DeepPayload, SaveError> {
    let mut o = 0usize;
    let layers = usize::try_from(rd_u64c(b, o)?).map_err(|_| SaveError::RangeViolation)?;
    let mixed = rd_u64c(b, o + 8)? != 0;
    let nh = usize::try_from(rd_u64c(b, o + 16)?).map_err(|_| SaveError::RangeViolation)?;
    let slab = usize::try_from(rd_u64c(b, o + 24)?).map_err(|_| SaveError::RangeViolation)?;
    o += 32;
    if layers == 0 || layers > 64 || nh == 0 || slab == 0 || nh as u64 > MAX_LAWFUL_NH {
        return Err(SaveError::RangeViolation);
    }
    let embed = read_tensor(b, &mut o, nh, VOCAB, slab)?;
    if embed.rows != nh || embed.cols != VOCAB {
        return Err(SaveError::RangeViolation);
    }
    let mut blocks = Vec::with_capacity(layers);
    let mut h_layers = Vec::with_capacity(layers);
    let mut h_q_layers = Vec::with_capacity(layers);
    let state_wire_len = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * nh,
        StateMatter::Int8Sr => nh + nh.div_ceil(crate::state_matter::STATE_SLAB),
    };
    for _ in 0..layers {
        let w_in_c = read_tensor(b, &mut o, nh, nh, slab)?;
        let w_in_g = read_tensor(b, &mut o, nh, nh, slab)?;
        for t in [&w_in_c, &w_in_g] {
            if t.rows != nh || t.cols != nh {
                return Err(SaveError::RangeViolation);
            }
        }
        let bias = read_u16_vec(b, &mut o)?;
        let norm_g = read_u16_vec(b, &mut o)?;
        if bias.len() != nh || norm_g.len() != nh {
            return Err(SaveError::RangeViolation);
        }
        let h = read_f32_slice(b, &mut o)?;
        let hq = read_bytes(b, &mut o)?;
        if h.len() != nh || hq.len() != state_wire_len {
            return Err(SaveError::StatePayload);
        }
        // Scan mode has no recurrent matrices on disk; reconstruct the
        // zero-sized dummies with the input matrices' rung.
        let rec_rung = w_in_c.rung;
        blocks.push(crate::model::DeepLayer {
            w_in_c,
            w_in_g,
            w_rec_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_rec_g: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            b: bias,
            norm_g,
        });
        h_layers.push(h);
        h_q_layers.push(hq);
    }
    let out_norm_g = read_u16_vec(b, &mut o)?;
    if out_norm_g.len() != nh {
        return Err(SaveError::RangeViolation);
    }
    let w_out = read_tensor(b, &mut o, VOCAB, nh, slab)?;
    if w_out.rows != VOCAB || w_out.cols != nh {
        return Err(SaveError::RangeViolation);
    }
    let b_out = read_u16_vec(b, &mut o)?;
    if b_out.len() != VOCAB {
        return Err(SaveError::RangeViolation);
    }
    if o != b.len() {
        return Err(SaveError::RangeViolation);
    }
    let d = crate::model::DeepParams {
        nh,
        slab,
        layers,
        mixed_rungs: mixed,
        scan: true,
        embed,
        blocks,
        out_norm_g,
        w_out,
        b_out,
    };
    Ok((d, h_layers, h_q_layers))
}

pub fn save(params: &Params, exec: &Exec, eval_meta: &EvalMeta) -> Vec<u8> {
    let mut out = Vec::new();
    out.reserve_exact(model_len(params, exec, eval_meta) as usize - MAGIC.len());
    out.extend_from_slice(MAGIC);

    let mut h1 = Vec::new();
    put_u64(&mut h1, params.nh as u64);
    put_u64(&mut h1, params.slab as u64);
    put_u64(
        &mut h1,
        match params.deep {
            Some(_) => 0,
            None => match params.w_hv.rung {
                Rung::R0 => 0,
                Rung::R1 => 1,
                Rung::R2 => 2,
            },
        },
    );
    put_u64(
        &mut h1,
        match exec.state {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 16,
            StateMatter::Int8Sr => 8,
        },
    );
    section(&mut out, 1, &h1);

    if params.deep.is_none() {
        for (t, id) in [
            (&params.w_hv, 20),
            (&params.w_hh, 21),
            (&params.w_ina, 22),
            (&params.w_hha, 23),
            (&params.w_out, 24),
        ] {
            let mut b = Vec::new();
            put_u64(&mut b, t.rows as u64);
            put_u64(&mut b, t.cols as u64);
            put_u64(&mut b, t.slab as u64);
            put_u64(&mut b, (t.nslab) as u64);
            put_u64(&mut b, t.codes.len() as u64);
            b.extend_from_slice(&t.codes);
            b.extend_from_slice(&t.alpha);
            section(&mut out, id, &b);
        }
        let mut bb = Vec::new();
        put_f32_vec_u16(&mut bb, &params.b);
        put_f32_vec_u16(&mut bb, &params.b_out);
        section(&mut out, 25, &bb);
    }

    let mut s5 = Vec::new();
    let state_wire_len = match exec.state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * params.nh,
        StateMatter::Int8Sr => {
            params.nh
                + (params.nh + crate::state_matter::STATE_SLAB - 1)
                    / crate::state_matter::STATE_SLAB
        }
    };
    let hq_fallback: Vec<u8>;
    let h_fallback: Vec<f32>;
    let (h_save, hq_save): (&[f32], &[u8]) = match &params.deep {
        Some(_) => {
            let h = exec.h_layers.last().map(|v| v.as_slice()).unwrap_or(&[]);
            let h = if h.len() == params.nh {
                h
            } else {
                h_fallback = vec![0.0; params.nh];
                &h_fallback
            };
            let hq = exec.h_q_layers.last().map(|v| v.as_slice()).unwrap_or(&[]);
            let hq = if hq.len() == state_wire_len {
                hq
            } else {
                hq_fallback = vec![0u8; state_wire_len];
                &hq_fallback
            };
            (h, hq)
        }
        None => (&exec.h, &exec.h_q),
    };
    put_u64(&mut s5, h_save.len() as u64);
    put_u64(&mut s5, hq_save.len() as u64);
    s5.extend_from_slice(hq_save);
    for &x in h_save {
        s5.extend_from_slice(&x.to_le_bytes());
    }
    section(&mut out, 5, &s5);

    let mut s6 = Vec::new();
    put_f32_vec(&mut s6, &exec.d_act);
    put_f32_vec(&mut s6, &exec.d_gate);
    put_f32_vec(&mut s6, &exec.d_out);
    for &a in &exec.age {
        put_u32(&mut s6, a);
    }
    for &c in &exec.cooldown {
        put_u32(&mut s6, c as u32);
    }
    for &m in &exec.mask_h {
        s6.push(if m { 1 } else { 0 });
    }
    for &m in &exec.m_freq {
        put_u32(&mut s6, m as u32);
    }
    put_u64(&mut s6, exec.interrupts);
    put_u64(&mut s6, exec.birth_limited_noops);
    put_u64(&mut s6, exec.wb_writes);
    put_u64(&mut s6, exec.wb_changes);
    put_f32_vec(&mut s6, &[exec.e_state_ema, exec.ce_decay_ema]);
    put_u64(&mut s6, 0);
    section(&mut out, 6, &s6);

    let mut s7 = Vec::new();
    put_u64(&mut s7, exec.sr_seed);
    put_u64(&mut s7, exec.n_tokens);
    put_u64(&mut s7, eval_meta.heldout_start as u64);
    put_u64(&mut s7, eval_meta.eval_shift as u64);
    put_u64(&mut s7, eval_meta.seed_chain);
    section(&mut out, 7, &s7);

    let mut s8 = Vec::new();
    put_u64(&mut s8, eval_meta.gen_seed);
    section(&mut out, 8, &s8);
    let mut s9 = Vec::new();
    put_u64(&mut s9, eval_meta.runlog_digest);
    section(&mut out, 9, &s9);

    if let Some(d) = &params.deep {
        let mut payload = Vec::new();
        let id = if d.scan {
            put_scan_payload(&mut payload, d, exec);
            SCAN_SECTION_ID
        } else {
            put_deep_payload(&mut payload, d, exec);
            DEEP_SECTION_ID
        };
        section(&mut out, id, &payload);
    }

    let cs = fnv1a32(&out);
    out.extend_from_slice(&cs.to_le_bytes());
    out
}

pub fn model_len(params: &Params, exec: &Exec, _eval_meta: &EvalMeta) -> u64 {
    let s6_len = (8 + 4 * exec.d_act.len() as u64)
        + (8 + 4 * exec.d_gate.len() as u64)
        + (8 + 4 * exec.d_out.len() as u64)
        + 4 * exec.age.len() as u64
        + 4 * exec.cooldown.len() as u64
        + exec.mask_h.len() as u64
        + 4 * exec.m_freq.len() as u64
        + 8
        + 8
        + 8
        + 8
        + 8
        + 8
        + 8;
    if let Some(d) = &params.deep {
        // 7 sections: 1, 5, 6, 7, 8, 9, 26.
        let mut len: u64 = 8 + 7 * 20 + 4;
        len += 32; // s1
        let state_wire_len = match exec.state {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 2 * params.nh,
            StateMatter::Int8Sr => {
                params.nh
                    + (params.nh + crate::state_matter::STATE_SLAB - 1)
                        / crate::state_matter::STATE_SLAB
            }
        };
        let h_len = exec.h_layers.last().map(|v| v.len()).unwrap_or(0);
        let h_len = if h_len == params.nh { h_len } else { params.nh };
        let hq_len = exec.h_q_layers.last().map(|v| v.len()).unwrap_or(0);
        let hq_len = if hq_len == state_wire_len {
            hq_len
        } else {
            state_wire_len
        };
        len += 16 + hq_len as u64 + 4 * h_len as u64; // s5
        len += s6_len;
        len += 40; // s7
        len += 8; // s8
        len += 8; // s9
        len += if d.scan {
            scan_payload_len(d, exec)
        } else {
            deep_payload_len(d, exec)
        };
        return len;
    }
    let mut len: u64 = 8 + 12 * 20 + 4;
    len += 32; // s1: nh, slab, rung, state (4 × u64)
    for t in [
        &params.w_hv,
        &params.w_hh,
        &params.w_ina,
        &params.w_hha,
        &params.w_out,
    ] {
        len += 40 + t.codes.len() as u64 + t.alpha.len() as u64;
    }
    len += 16 + 2 * params.b.len() as u64 + 2 * params.b_out.len() as u64; // s25
    len += 16 + exec.h_q.len() as u64 + 4 * exec.h.len() as u64; // s5
    len += s6_len;
    len += 40; // s7: sr_seed, n_tokens, heldout_start, eval_shift, seed_chain
    len += 8; // s8: gen_seed
    len += 8; // s9: runlog_digest
    len
}

fn put_f32_vec_u16(o: &mut Vec<u8>, v: &[u16]) {
    put_u64(o, v.len() as u64);
    for &x in v {
        o.extend_from_slice(&x.to_le_bytes());
    }
}

pub struct EvalMeta {
    pub heldout_start: usize,
    pub eval_shift: u32,
    pub seed_chain: u64,
    pub gen_seed: u64,
    pub runlog_digest: u64,
}

fn rd_u64c(b: &[u8], o: usize) -> Result<u64, SaveError> {
    let end = o.checked_add(8).ok_or(SaveError::Truncated)?;
    if end > b.len() {
        return Err(SaveError::Truncated);
    }
    Ok(u64::from_le_bytes(b[o..end].try_into().unwrap()))
}

fn span_of<'a>(
    bytes: &'a [u8],
    sections: &[(u32, Range<usize>)],
    id: u32,
) -> Result<&'a [u8], SaveError> {
    sections
        .iter()
        .find(|(i, _)| *i == id)
        .map(|(_, span)| &bytes[span.start..span.end])
        .ok_or(SaveError::BadVersion)
}

/// Cheap discriminator for the driver: `Some(layers)` when section 26 or 27 is
/// present, `None` for a legacy savefile. Parses section framing only (no
/// payload decode). A file carrying both deep sections is rejected.
pub fn peek_layers(bytes: &[u8]) -> Result<Option<usize>, SaveError> {
    if bytes.len() < 8 + 8 + 4 || &bytes[0..8] != MAGIC {
        return Err(SaveError::BadMagic);
    }
    let end = bytes.len().saturating_sub(4);
    let mut cur = 8usize;
    let mut found_id: Option<u32> = None;
    let mut found_layers: Option<usize> = None;
    while cur < end {
        if end - cur < 20 {
            return Err(SaveError::Truncated);
        }
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len64 = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap());
        let blen = usize::try_from(len64).map_err(|_| SaveError::RangeViolation)?;
        let boff = cur.checked_add(20).ok_or(SaveError::RangeViolation)?;
        let bend = boff.checked_add(blen).ok_or(SaveError::RangeViolation)?;
        if bend > end {
            return Err(SaveError::Truncated);
        }
        if id == DEEP_SECTION_ID || id == SCAN_SECTION_ID {
            if let Some(prev) = found_id {
                if prev != id {
                    // Both 26 and 27: ambiguous architecture — reject.
                    return Err(SaveError::RangeViolation);
                }
            } else {
                if blen < 8 {
                    return Err(SaveError::RangeViolation);
                }
                let layers = u64::from_le_bytes(bytes[boff..boff + 8].try_into().unwrap());
                found_layers =
                    Some(usize::try_from(layers).map_err(|_| SaveError::RangeViolation)?);
                found_id = Some(id);
            }
        }
        cur = bend;
    }
    Ok(found_layers)
}

pub fn load(bytes: &[u8]) -> Result<(Params, Exec, EvalMeta), SaveError> {
    if bytes.len() < 8 + 8 + 4 || &bytes[0..8] != MAGIC {
        return Err(SaveError::BadMagic);
    }
    let trailer_len = 4;
    let body_len = bytes.len().saturating_sub(8 + trailer_len);
    let end = 8usize.saturating_add(body_len);
    let trailer = u32::from_le_bytes([
        bytes[bytes.len() - 4],
        bytes[bytes.len() - 3],
        bytes[bytes.len() - 2],
        bytes[bytes.len() - 1],
    ]);
    if fnv1a32(&bytes[..bytes.len() - 4]) != trailer {
        return Err(SaveError::Checksum);
    }
    let mut sections: Vec<(u32, Range<usize>)> = Vec::new();
    let mut cur = 8usize;
    while cur < end {
        if end - cur < 20 {
            return Err(SaveError::Truncated);
        }
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len64 = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap());
        let cs = u32::from_le_bytes(bytes[cur + 16..cur + 20].try_into().unwrap());
        let blen = usize::try_from(len64).map_err(|_| SaveError::RangeViolation)?;
        let boff = cur.checked_add(20).ok_or(SaveError::RangeViolation)?;
        let bend = boff.checked_add(blen).ok_or(SaveError::RangeViolation)?;
        if bend > end {
            return Err(SaveError::Truncated);
        }
        if fnv1a32(&bytes[boff..bend]) != cs {
            return Err(SaveError::Checksum);
        }
        sections.push((id, boff..bend));
        cur = bend;
    }

    let h1 = span_of(bytes, &sections, 1)?;
    if h1.len() != 32 {
        return Err(SaveError::RangeViolation);
    }
    let nh64 = rd_u64c(h1, 0)?;
    let slab64 = rd_u64c(h1, 8)?;
    let rung = match rd_u64c(h1, 16)? {
        0 => Rung::R0,
        1 => Rung::R1,
        2 => Rung::R2,
        _ => return Err(SaveError::RangeViolation),
    };
    let state = match rd_u64c(h1, 24)? {
        0 => StateMatter::Fp32,
        16 => StateMatter::Fp16Sr,
        8 => StateMatter::Int8Sr,
        _ => return Err(SaveError::RangeViolation),
    };
    if nh64 > MAX_LAWFUL_NH {
        return Err(SaveError::RangeViolation);
    }
    if slab64 == 0 {
        return Err(SaveError::RangeViolation);
    }
    if slab64 > u32::MAX as u64 {
        return Err(SaveError::RangeViolation);
    }
    let nh = nh64 as usize;
    let slab = slab64 as usize;
    let mut sm = SplitMix64::new(0);
    let deep_span = sections
        .iter()
        .find(|(i, _)| *i == DEEP_SECTION_ID)
        .map(|(_, r)| &bytes[r.start..r.end]);
    let scan_span = sections
        .iter()
        .find(|(i, _)| *i == SCAN_SECTION_ID)
        .map(|(_, r)| &bytes[r.start..r.end]);
    if deep_span.is_some() && scan_span.is_some() {
        return Err(SaveError::RangeViolation);
    }
    let mut deep_states: Option<DeepStates> = None;
    let params = if let Some(db) = deep_span {
        let (d, h_layers, h_q_layers) = read_deep_payload(db, state)?;
        if d.nh != nh || d.slab != slab {
            return Err(SaveError::RangeViolation);
        }
        deep_states = Some((h_layers, h_q_layers));
        let dummy = |r: Rung| crate::matter::WTensor::new(0, 0, slab, r);
        Params {
            nh,
            slab,
            layers: d.layers,
            mixed_rungs: d.mixed_rungs,
            deep: Some(d),
            w_hv: dummy(rung),
            w_hh: dummy(rung),
            w_ina: dummy(rung),
            w_hha: dummy(rung),
            w_out: dummy(Rung::R0),
            b: Vec::new(),
            b_out: Vec::new(),
        }
    } else if let Some(sb) = scan_span {
        let (d, h_layers, h_q_layers) = read_scan_payload(sb, state)?;
        if d.nh != nh || d.slab != slab {
            return Err(SaveError::RangeViolation);
        }
        deep_states = Some((h_layers, h_q_layers));
        let dummy = |r: Rung| crate::matter::WTensor::new(0, 0, slab, r);
        Params {
            nh,
            slab,
            layers: d.layers,
            mixed_rungs: d.mixed_rungs,
            deep: Some(d),
            w_hv: dummy(rung),
            w_hh: dummy(rung),
            w_ina: dummy(rung),
            w_hha: dummy(rung),
            w_out: dummy(Rung::R0),
            b: Vec::new(),
            b_out: Vec::new(),
        }
    } else {
        let mut params = Params::new(nh, slab, rung, &mut sm);
        let bbytes = span_of(bytes, &sections, 25)?;
        {
            let read_tensor = |b: &[u8], t: &mut crate::matter::WTensor| -> Result<(), SaveError> {
                let rows = rd_u64c(b, 0)?;
                let cols = rd_u64c(b, 8)?;
                let tslab = rd_u64c(b, 16)?;
                let nslab = rd_u64c(b, 24)?;
                let clen = rd_u64c(b, 32)?;
                if rows != t.rows as u64
                    || cols != t.cols as u64
                    || tslab != t.slab as u64
                    || nslab != t.nslab as u64
                    || clen != t.codes.len() as u64
                {
                    return Err(SaveError::RangeViolation);
                }
                let alen = t.alpha.len();
                let e1 = 40usize
                    .checked_add(clen as usize)
                    .ok_or(SaveError::RangeViolation)?;
                let e2 = e1.checked_add(alen).ok_or(SaveError::RangeViolation)?;
                if b.len() < e2 {
                    return Err(SaveError::Truncated);
                }
                if b.len() != e2 {
                    return Err(SaveError::RangeViolation);
                }
                t.codes.copy_from_slice(&b[40..e1]);
                t.alpha.copy_from_slice(&b[e1..e2]);
                Ok(())
            };
            for (id, t) in [
                (20, &mut params.w_hv),
                (21, &mut params.w_hh),
                (22, &mut params.w_ina),
                (23, &mut params.w_hha),
                (24, &mut params.w_out),
            ] {
                let b = span_of(bytes, &sections, id)?;
                read_tensor(b, t)?;
            }
        }
        let len_b = rd_u64c(bbytes, 0)?;
        let off = usize::try_from(len_b.checked_mul(2).ok_or(SaveError::RangeViolation)?)
            .map_err(|_| SaveError::RangeViolation)?;
        if off < 2 * params.b.len() {
            return Err(SaveError::RangeViolation);
        }
        let bbase = 8usize
            .checked_add(off)
            .and_then(|v| v.checked_add(8))
            .ok_or(SaveError::RangeViolation)?;
        let need25 = bbase
            .checked_add(2 * params.b_out.len())
            .ok_or(SaveError::RangeViolation)?;
        if bbytes.len() != need25 {
            return Err(SaveError::RangeViolation);
        }
        for (i, c) in params.b.iter_mut().enumerate() {
            *c = u16::from_le_bytes([bbytes[8 + 2 * i], bbytes[9 + 2 * i]]);
        }
        for (i, c) in params.b_out.iter_mut().enumerate() {
            *c = u16::from_le_bytes([bbytes[bbase + 2 * i], bbytes[bbase + 1 + 2 * i]]);
        }
        params
    };
    let s7 = span_of(bytes, &sections, 7)?;
    let s6 = span_of(bytes, &sections, 6)?;
    let s8 = span_of(bytes, &sections, 8)?;
    let s9 = span_of(bytes, &sections, 9)?;
    if s7.len() != 40 || s8.len() != 8 || s9.len() != 8 {
        return Err(SaveError::RangeViolation);
    }
    let heldout_start64 = rd_u64c(s7, 16)?;
    if heldout_start64 > u32::MAX as u64 {
        return Err(SaveError::RangeViolation);
    }
    let eval_shift64 = rd_u64c(s7, 24)?;
    if eval_shift64 == 0 || eval_shift64 > 63 {
        return Err(SaveError::RangeViolation);
    }
    let meta = EvalMeta {
        heldout_start: heldout_start64 as usize,
        eval_shift: eval_shift64 as u32,
        seed_chain: rd_u64c(s7, 32)?,
        gen_seed: rd_u64c(s8, 0)?,
        runlog_digest: rd_u64c(s9, 0)?,
    };
    let mut exec = Exec::new(nh, meta.eval_shift);
    exec.state = state;
    let s5 = span_of(bytes, &sections, 5)?;
    let hq_len64 = rd_u64c(s5, 8)?;
    let state_wire_len: usize = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * nh,
        StateMatter::Int8Sr => {
            nh + (nh + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB
        }
    };
    if hq_len64 != state_wire_len as u64 {
        return Err(SaveError::StatePayload);
    }
    let hq_len = state_wire_len;
    if s5.len() != 16 + hq_len + 4 * nh {
        return Err(SaveError::RangeViolation);
    }
    let hbase = 16 + hq_len;
    exec.h_q = s5[16..16 + hq_len].to_vec();
    if hq_len != 0 {
        let mut h = vec![0.0f32; nh];
        crate::state_matter::state_dequant(&exec.h_q, nh, state, &mut h);
        exec.h = h;
    }
    for (i, v) in exec.h.iter_mut().enumerate() {
        *v = f32::from_le_bytes(s5[hbase + 4 * i..hbase + 4 * i + 4].try_into().unwrap());
    }
    if let Some((h_layers, h_q_layers)) = deep_states {
        exec.h_layers = h_layers;
        exec.h_q_layers = h_q_layers;
        if let Some(last) = exec.h_layers.last() {
            exec.h = last.clone();
        }
        if let Some(last) = exec.h_q_layers.last() {
            exec.h_q = last.clone();
        }
    }
    exec.sr_seed = rd_u64c(s7, 0)?;
    exec.n_tokens = rd_u64c(s7, 8)?;

    {
        let mut o = 0usize;
        let need = |o: usize, k: usize| -> Result<(), SaveError> {
            match o.checked_add(k) {
                Some(e) if e <= s6.len() => Ok(()),
                _ => Err(SaveError::Truncated),
            }
        };
        let rd_f32_vec = |b: &[u8], o: &mut usize| -> Result<Vec<f32>, SaveError> {
            let l64 = rd_u64c(b, *o)?;
            let span64 = 8u64
                .checked_add(l64.checked_mul(4).ok_or(SaveError::RangeViolation)?)
                .ok_or(SaveError::RangeViolation)?;
            let vend64 = (*o as u64)
                .checked_add(span64)
                .ok_or(SaveError::RangeViolation)?;
            if vend64 > b.len() as u64 {
                return Err(SaveError::Truncated);
            }
            let l = usize::try_from(l64).map_err(|_| SaveError::RangeViolation)?;
            let mut v = Vec::with_capacity(l);
            for i in 0..l {
                v.push(f32::from_le_bytes(
                    b[*o + 8 + 4 * i..*o + 8 + 4 * i + 4].try_into().unwrap(),
                ));
            }
            *o += span64 as usize;
            Ok(v)
        };
        let d_act = rd_f32_vec(s6, &mut o)?;
        let d_gate = rd_f32_vec(s6, &mut o)?;
        let d_out = rd_f32_vec(s6, &mut o)?;
        if d_act.len() != nh || d_gate.len() != nh || d_out.len() != 256 {
            return Err(SaveError::RangeViolation);
        }
        exec.d_act = d_act;
        exec.d_gate = d_gate;
        exec.d_out = d_out;
        need(o, 16 * nh)?;
        for (i, a) in exec.age.iter_mut().enumerate() {
            *a = u32::from_le_bytes(s6[o + 4 * i..o + 4 * i + 4].try_into().unwrap());
        }
        o += 16 * nh;
        need(o, 4 * nh)?;
        for (i, c) in exec.cooldown.iter_mut().enumerate() {
            *c = u32::from_le_bytes(s6[o + 4 * i..o + 4 * i + 4].try_into().unwrap()) as i32;
        }
        o += 4 * nh;
        need(o, nh)?;
        for (i, m) in exec.mask_h.iter_mut().enumerate() {
            *m = s6[o + i] != 0;
        }
        o += nh;
        need(o, 4 * 256)?;
        for (i, m) in exec.m_freq.iter_mut().enumerate() {
            *m = u32::from_le_bytes(s6[o + 4 * i..o + 4 * i + 4].try_into().unwrap()) as i32;
        }
        o += 4 * 256;
        exec.interrupts = rd_u64c(s6, o)?;
        o += 8;
        need(o, 48)?;
        exec.birth_limited_noops = rd_u64c(s6, o)?;
        exec.wb_writes = rd_u64c(s6, o + 8)?;
        exec.wb_changes = rd_u64c(s6, o + 16)?;
        o += 24;
        let plen = rd_u64c(s6, o)?;
        if plen != 2 {
            return Err(SaveError::RangeViolation);
        }
        o += 8;
        need(o, 8)?;
        exec.e_state_ema = f32::from_le_bytes(s6[o..o + 4].try_into().unwrap());
        exec.ce_decay_ema = f32::from_le_bytes(s6[o + 4..o + 8].try_into().unwrap());
        o += 8;
        need(o, 8)?;
        o += 8;
        exec.r_gate_tick = 0;
        if s6.len() != o {
            return Err(SaveError::RangeViolation);
        }
    }
    if sections.iter().any(|(i, _)| *i == 10) {
        return Err(SaveError::LegacyTail);
    }
    let mut present = sections.iter().map(|(i, _)| *i).collect::<Vec<u32>>();
    present.sort_unstable();
    present.dedup();
    if present.len() != sections.len() {
        return Err(SaveError::RangeViolation);
    }
    for id in &present {
        if !CORE_SECTION_IDS.contains(id) {
            return Err(SaveError::UnknownSection);
        }
    }
    Ok((params, exec, meta))
}
