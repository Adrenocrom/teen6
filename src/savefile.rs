use std::ops::Range;

use crate::matter::{Rung, VOCAB};
use crate::model::{Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::fnv1a32;

pub const MAGIC: &[u8; 8] = b"TEENV600";

/// Core section set: exactly one of {26, 27, 28} must be present (the three
/// spines are mutually exclusive).
pub const CORE_SECTION_IDS: [u32; 9] = [1, 5, 6, 7, 8, 9, 26, 27, 28];

pub const DEEP_SECTION_ID: u32 = 26;

pub const SCAN_SECTION_ID: u32 = 27;

/// SSD/Mamba-2 spine payload: self-describing tensors that RECORD the d_state
/// `p`, so eval/gen/resume can check `--dstate` against the file.
pub const SSD_SECTION_ID: u32 = 28;

pub const MAX_LAWFUL_NH: u64 = 46148;

type DeepPayload = (crate::model::DeepParams, Vec<Vec<f32>>, Vec<Vec<u8>>);
type DeepStates = (Vec<Vec<f32>>, Vec<Vec<u8>>);

/// Per-layer recurrent-state word count: the minGRU spines carry one n-vector
/// per layer; the ssd spine carries the p×n state matrix S per layer
/// (row-major, S[i·n + j] with i = state dim, j = hidden dim).
pub fn deep_state_words(d: &crate::model::DeepParams) -> usize {
    if d.ssd {
        d.dstate * d.nh
    } else {
        d.nh
    }
}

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
            SaveError::LegacyTail => write!(f, "savefile: legacy one-layer sections (20-25) or legacy tails refused: this build is deep-only"),
            SaveError::UnknownSection => write!(f, "savefile: unknown section id outside the TEENV600 core set (1 5 6 7 8 9 26 27 28)"),
            SaveError::StatePayload => write!(f, "savefile: state payload length wrong for the recorded state rung (min stores state rung on disk)"),
            SaveError::Checksum => write!(f, "savefile: section checksum mismatch"),
            SaveError::Truncated => write!(f, "savefile: truncated payload"),
            SaveError::RangeViolation => write!(f, "savefile: range violation"),
        }
    }
}

fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}
fn put_bytes(o: &mut Vec<u8>, v: &[u8]) {
    put_u64(o, v.len() as u64);
    o.extend_from_slice(v);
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
    // Validate the declared code/alpha spans analytically *before* allocating
    // the tensor: a crafted frame must not be able to force a multi-GB
    // allocation ahead of its length rejection (F-5).
    let exp_codes = rows
        .checked_mul(crate::matter::row_len(rung, cols))
        .ok_or(SaveError::RangeViolation)?;
    let exp_alpha = rows
        .checked_mul(nslab)
        .ok_or(SaveError::RangeViolation)?;
    if clen != exp_codes || alen != exp_alpha {
        return Err(SaveError::RangeViolation);
    }
    let end = o
        .checked_add(clen)
        .and_then(|v| v.checked_add(alen))
        .ok_or(SaveError::RangeViolation)?;
    if end > b.len() {
        return Err(SaveError::Truncated);
    }
    // Both the analytic spans and the actual file span are validated: only
    // now is it safe to allocate the (potentially large) tensor.
    let mut t = crate::matter::WTensor::new(rows, cols, slab, rung);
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
        let x = f32::from_le_bytes(b[*o + 4 * i..*o + 4 * i + 4].try_into().unwrap());
        // Non-finite fp32 in a state/s5 payload is a range violation, not a
        // downstream NaN: eval would print `CE NaN` instead of a clean exit 3
        // (the q8 sidecar already refuses non-finite scales — keep the same
        // posture here; round 4).
        if !x.is_finite() {
            return Err(SaveError::RangeViolation);
        }
        v.push(x);
    }
    *o = end;
    Ok(v)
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

/// Quantized state payload bytes for one layer holding `words` fp32 state
/// words: fp16 → 2·words, int8 → words + ceil(words/64) (block-scaled
/// slab-64, one scale byte per 64-word slab).
fn state_wire_len_words(words: usize, state: StateMatter) -> usize {
    match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * words,
        StateMatter::Int8Sr => words + words.div_ceil(crate::state_matter::STATE_SLAB),
    }
}

fn deep_payload_len(d: &crate::model::DeepParams, exec: &Exec) -> u64 {
    let mut len = 4 * 8; // layers, mixed, nh, slab
    let state_words = deep_state_words(d);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
    len += tensor_blob_len(&d.embed);
    for (l, blk) in d.blocks.iter().enumerate() {
        len += tensor_blob_len(&blk.w_in_c);
        len += tensor_blob_len(&blk.w_in_g);
        len += tensor_blob_len(&blk.w_rec_c);
        len += tensor_blob_len(&blk.w_rec_g);
        len += 8 + 2 * blk.b.len() as u64;
        len += 8 + 2 * blk.norm_g.len() as u64;
        let h = exec.h_layers.get(l).map(|v| v.len()).unwrap_or(state_words);
        let h = if h == state_words { h } else { state_words };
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
    let state_words = deep_state_words(d);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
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
            .unwrap_or_else(|| vec![0.0; state_words]);
        if h.len() != state_words {
            h = vec![0.0; state_words];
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
) -> Result<DeepPayload, SaveError> {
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
        let mid_rung = w_in_c.rung;
        blocks.push(crate::model::DeepLayer {
            w_in_c,
            w_in_g,
            w_rec_c,
            w_rec_g,
            b: bias,
            norm_g,
            w_ssd_b: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            w_ssd_c: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            w_ssd_x: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            w_ssd_a: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            d_skip: Vec::new(),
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
        ssd: false,
        dstate: 0,
        embed,
        blocks,
        out_norm_g,
        w_out,
        b_out,
    };
    Ok((d, h_layers, h_q_layers))
}

fn scan_payload_len(d: &crate::model::DeepParams, exec: &Exec) -> u64 {
    let mut len = 4 * 8; // layers, mixed, nh, slab
    let state_words = deep_state_words(d);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
    len += tensor_blob_len(&d.embed);
    for (l, blk) in d.blocks.iter().enumerate() {
        len += tensor_blob_len(&blk.w_in_c);
        len += tensor_blob_len(&blk.w_in_g);
        len += 8 + 2 * blk.b.len() as u64;
        len += 8 + 2 * blk.norm_g.len() as u64;
        let h = exec.h_layers.get(l).map(|v| v.len()).unwrap_or(state_words);
        let h = if h == state_words { h } else { state_words };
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
    let state_words = deep_state_words(d);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
    for (l, blk) in d.blocks.iter().enumerate() {
        put_tensor(o, &blk.w_in_c);
        put_tensor(o, &blk.w_in_g);
        put_u16_vec(o, &blk.b);
        put_u16_vec(o, &blk.norm_g);
        let mut h = exec
            .h_layers
            .get(l)
            .cloned()
            .unwrap_or_else(|| vec![0.0; state_words]);
        if h.len() != state_words {
            h = vec![0.0; state_words];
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
        let rec_rung = w_in_c.rung;
        blocks.push(crate::model::DeepLayer {
            w_in_c,
            w_in_g,
            w_rec_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_rec_g: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            b: bias,
            norm_g,
            w_ssd_b: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_ssd_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_ssd_x: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_ssd_a: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            d_skip: Vec::new(),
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
        ssd: false,
        dstate: 0,
        embed,
        blocks,
        out_norm_g,
        w_out,
        b_out,
    };
    Ok((d, h_layers, h_q_layers))
}

// ------------------------------------------------------------- ssd (28)

/// Section 28 payload layout (self-describing, mirrors the 26/27 style):
/// `[layers][mixed][nh][slab][dstate]` (5×u64) then the embedding tensor,
/// then per layer `w_ssd_b, w_ssd_c, w_ssd_x, w_ssd_a, b, norm_g, d_skip,
/// S (p·n fp32), S_q (quantized payload)`, then `out_norm_g, w_out, b_out`.
/// The recorded `dstate` is what eval/gen/resume check `--dstate` against.
fn ssd_payload_len(d: &crate::model::DeepParams, exec: &Exec) -> u64 {
    let mut len = 5 * 8; // layers, mixed, nh, slab, dstate
    let state_words = deep_state_words(d);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
    len += tensor_blob_len(&d.embed);
    for (l, blk) in d.blocks.iter().enumerate() {
        len += tensor_blob_len(&blk.w_ssd_b);
        len += tensor_blob_len(&blk.w_ssd_c);
        len += tensor_blob_len(&blk.w_ssd_x);
        len += tensor_blob_len(&blk.w_ssd_a);
        len += 8 + 2 * blk.b.len() as u64;
        len += 8 + 2 * blk.norm_g.len() as u64;
        len += 8 + 2 * blk.d_skip.len() as u64;
        let h = exec.h_layers.get(l).map(|v| v.len()).unwrap_or(state_words);
        let h = if h == state_words { h } else { state_words };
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

fn put_ssd_payload(o: &mut Vec<u8>, d: &crate::model::DeepParams, exec: &Exec) {
    put_u64(o, d.layers as u64);
    put_u64(o, d.mixed_rungs as u64);
    put_u64(o, d.nh as u64);
    put_u64(o, d.slab as u64);
    put_u64(o, d.dstate as u64);
    put_tensor(o, &d.embed);
    let state_words = deep_state_words(d);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
    for (l, blk) in d.blocks.iter().enumerate() {
        put_tensor(o, &blk.w_ssd_b);
        put_tensor(o, &blk.w_ssd_c);
        put_tensor(o, &blk.w_ssd_x);
        put_tensor(o, &blk.w_ssd_a);
        put_u16_vec(o, &blk.b);
        put_u16_vec(o, &blk.norm_g);
        put_u16_vec(o, &blk.d_skip);
        let mut h = exec
            .h_layers
            .get(l)
            .cloned()
            .unwrap_or_else(|| vec![0.0; state_words]);
        if h.len() != state_words {
            h = vec![0.0; state_words];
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

fn read_ssd_payload(b: &[u8], state: StateMatter) -> Result<DeepPayload, SaveError> {
    let mut o = 0usize;
    let layers = usize::try_from(rd_u64c(b, o)?).map_err(|_| SaveError::RangeViolation)?;
    let mixed = rd_u64c(b, o + 8)? != 0;
    let nh = usize::try_from(rd_u64c(b, o + 16)?).map_err(|_| SaveError::RangeViolation)?;
    let slab = usize::try_from(rd_u64c(b, o + 24)?).map_err(|_| SaveError::RangeViolation)?;
    let dstate = usize::try_from(rd_u64c(b, o + 32)?).map_err(|_| SaveError::RangeViolation)?;
    o += 40;
    if layers == 0 || layers > 64 || nh == 0 || slab == 0 || nh as u64 > MAX_LAWFUL_NH {
        return Err(SaveError::RangeViolation);
    }
    if dstate < crate::model::SSD_DSTATE_MIN || dstate > crate::model::SSD_DSTATE_MAX {
        return Err(SaveError::RangeViolation);
    }
    let embed = read_tensor(b, &mut o, nh, VOCAB, slab)?;
    if embed.rows != nh || embed.cols != VOCAB {
        return Err(SaveError::RangeViolation);
    }
    let mut blocks = Vec::with_capacity(layers);
    let mut h_layers = Vec::with_capacity(layers);
    let mut h_q_layers = Vec::with_capacity(layers);
    // ssd state law: one p×n fp32 matrix per layer; the quantized payload is
    // 2·p·n bytes (fp16) or p·n + ceil(p·n/64) bytes (int8).
    let state_words = dstate * nh;
    let state_wire_len = state_wire_len_words(state_words, state);
    for _ in 0..layers {
        let w_ssd_b = read_tensor(b, &mut o, dstate, nh, slab)?;
        let w_ssd_c = read_tensor(b, &mut o, dstate, nh, slab)?;
        let w_ssd_x = read_tensor(b, &mut o, nh, nh, slab)?;
        let w_ssd_a = read_tensor(b, &mut o, 1, nh, slab)?;
        for t in [&w_ssd_b, &w_ssd_c, &w_ssd_x, &w_ssd_a] {
            if t.rows * t.cols == 0 {
                return Err(SaveError::RangeViolation);
            }
        }
        let bias = read_u16_vec(b, &mut o)?;
        let norm_g = read_u16_vec(b, &mut o)?;
        let d_skip = read_u16_vec(b, &mut o)?;
        if bias.len() != nh || norm_g.len() != nh || d_skip.len() != nh {
            return Err(SaveError::RangeViolation);
        }
        let h = read_f32_slice(b, &mut o)?;
        let hq = read_bytes(b, &mut o)?;
        if h.len() != state_words || hq.len() != state_wire_len {
            return Err(SaveError::StatePayload);
        }
        let rec_rung = w_ssd_x.rung;
        blocks.push(crate::model::DeepLayer {
            w_in_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_in_g: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_rec_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_rec_g: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            b: bias,
            norm_g,
            w_ssd_b,
            w_ssd_c,
            w_ssd_x,
            w_ssd_a,
            d_skip,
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
        ssd: true,
        dstate,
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
    put_u64(&mut h1, 0 /* rung slot: deep-only, kept for byte-compat with existing deep savefiles */);
    put_u64(
        &mut h1,
        match exec.state {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 16,
            StateMatter::Int8Sr => 8,
        },
    );
    section(&mut out, 1, &h1);

    let mut s5 = Vec::new();
    // s5 law: a bitwise-consistency-checked mirror of the LAST layer's state.
    // The state size is spine-dependent: n words for the minGRU spines,
    // p·n words for the ssd spine (the p×n state matrix S).
    let state_words = deep_state_words(&params.deep);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
    let hq_fallback: Vec<u8>;
    let h_fallback: Vec<f32>;
    let h = exec.h_layers.last().map(|v| v.as_slice()).unwrap_or(&[]);
    let h = if h.len() == state_words {
        h
    } else {
        h_fallback = vec![0.0; state_words];
        &h_fallback
    };
    let hq = exec.h_q_layers.last().map(|v| v.as_slice()).unwrap_or(&[]);
    let hq = if hq.len() == state_wire_len {
        hq
    } else {
        hq_fallback = vec![0u8; state_wire_len];
        &hq_fallback
    };
    put_u64(&mut s5, h.len() as u64);
    put_u64(&mut s5, hq.len() as u64);
    s5.extend_from_slice(hq);
    for &x in h {
        s5.extend_from_slice(&x.to_le_bytes());
    }
    section(&mut out, 5, &s5);

    let mut s6 = Vec::new();
    put_u64(&mut s6, exec.wb_writes);
    put_u64(&mut s6, exec.wb_changes);
    put_u64(&mut s6, exec.e_state_ema.to_bits() as u64);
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

    {
        let d = &params.deep;
        let mut payload = Vec::new();
        let id = if d.ssd {
            put_ssd_payload(&mut payload, d, exec);
            SSD_SECTION_ID
        } else if d.scan {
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
    let d = &params.deep;
    let state_words = deep_state_words(d);
    let state_wire_len = state_wire_len_words(state_words, exec.state);
    let h_len = exec.h_layers.last().map(|v| v.len()).unwrap_or(0);
    let h_len = if h_len == state_words {
        h_len
    } else {
        state_words
    };
    let hq_len = exec.h_q_layers.last().map(|v| v.len()).unwrap_or(0);
    let hq_len = if hq_len == state_wire_len {
        hq_len
    } else {
        state_wire_len
    };
    let mut len: u64 = 8 + 7 * 20 + 4; // magic + section framing + checksum trailer
    len += 32; // s1
    len += 16 + hq_len as u64 + 4 * h_len as u64; // s5
    len += 24; // s6
    len += 40; // s7
    len += 8; // s8
    len += 8; // s9
    len += if d.ssd {
        ssd_payload_len(d, exec)
    } else if d.scan {
        scan_payload_len(d, exec)
    } else {
        deep_payload_len(d, exec)
    };
    len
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

    // Spine exclusivity law: EXACTLY ONE of {26, 27, 28} may be present.
    // 26+27, 26+28, 27+28 and 26+27+28 are all refused (RangeViolation).
    let has_deep = sections.iter().any(|(i, _)| *i == DEEP_SECTION_ID);
    let has_scan = sections.iter().any(|(i, _)| *i == SCAN_SECTION_ID);
    let has_ssd = sections.iter().any(|(i, _)| *i == SSD_SECTION_ID);
    let spine_count =
        usize::from(has_deep) + usize::from(has_scan) + usize::from(has_ssd);
    if spine_count > 1 {
        return Err(SaveError::RangeViolation);
    }
    if spine_count == 0 {
        // deep-only: require a deep payload (26/27/28); anything that carries
        // only the legacy one-layer sections is a legacy savefile.
        if sections
            .iter()
            .any(|(i, _)| matches!(*i, 10 | 20 | 21 | 22 | 23 | 24 | 25))
        {
            return Err(SaveError::LegacyTail);
        }
        return Err(SaveError::BadVersion);
    }

    let h1 = span_of(bytes, &sections, 1)?;
    if h1.len() != 32 {
        return Err(SaveError::RangeViolation);
    }
    let nh64 = rd_u64c(h1, 0)?;
    let slab64 = rd_u64c(h1, 8)?;
    // rung slot is unused on this deep-only build (deep files carry 0; the 0..=2
    // range check stays so the loader keeps validating the field the same way)
    match rd_u64c(h1, 16)? {
        0 | 1 | 2 => {}
        _ => return Err(SaveError::RangeViolation),
    }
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
    let deep_span = sections
        .iter()
        .find(|(i, _)| *i == DEEP_SECTION_ID)
        .map(|(_, r)| &bytes[r.start..r.end]);
    let scan_span = sections
        .iter()
        .find(|(i, _)| *i == SCAN_SECTION_ID)
        .map(|(_, r)| &bytes[r.start..r.end]);
    let ssd_span = sections
        .iter()
        .find(|(i, _)| *i == SSD_SECTION_ID)
        .map(|(_, r)| &bytes[r.start..r.end]);
    let (params, deep_states): (Params, DeepStates) = if let Some(db) = deep_span {
        let (d, h_layers, h_q_layers) = read_deep_payload(db, state)?;
        if d.nh != nh || d.slab != slab {
            return Err(SaveError::RangeViolation);
        }
        (
            Params {
                nh,
                slab,
                layers: d.layers,
                mixed_rungs: d.mixed_rungs,
                deep: d,
            },
            (h_layers, h_q_layers),
        )
    } else if let Some(sb) = scan_span {
        let (d, h_layers, h_q_layers) = read_scan_payload(sb, state)?;
        if d.nh != nh || d.slab != slab {
            return Err(SaveError::RangeViolation);
        }
        (
            Params {
                nh,
                slab,
                layers: d.layers,
                mixed_rungs: d.mixed_rungs,
                deep: d,
            },
            (h_layers, h_q_layers),
        )
    } else if let Some(sdb) = ssd_span {
        let (d, h_layers, h_q_layers) = read_ssd_payload(sdb, state)?;
        if d.nh != nh || d.slab != slab {
            return Err(SaveError::RangeViolation);
        }
        (
            Params {
                nh,
                slab,
                layers: d.layers,
                mixed_rungs: d.mixed_rungs,
                deep: d,
            },
            (h_layers, h_q_layers),
        )
    } else {
        return Err(SaveError::BadVersion);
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
    let h_len64 = rd_u64c(s5, 0)?;
    let hq_len64 = rd_u64c(s5, 8)?;
    // s5 state-size law: n words per layer on the minGRU spines, p·n words on
    // the ssd spine (the p×n state matrix S).
    let state_words = deep_state_words(&params.deep);
    let state_wire_len = state_wire_len_words(state_words, state);
    let hq_len = state_wire_len;
    if hq_len64 != state_wire_len as u64 || h_len64 != state_words as u64 {
        return Err(SaveError::StatePayload);
    }
    if s5.len() != 16 + hq_len + 4 * state_words {
        return Err(SaveError::RangeViolation);
    }
    // s5 is the last-layer state mirror of the deep payload; both come from the
    // same exec at save time, so they must match bitwise.
    let (h_layers, h_q_layers) = deep_states;
    if let Some(last) = h_q_layers.last() {
        if s5[16..16 + hq_len] != last[..] {
            return Err(SaveError::StatePayload);
        }
    }
    if let Some(last) = h_layers.last() {
        for (i, hv) in last.iter().enumerate() {
            let off = 16 + hq_len + 4 * i;
            if s5[off..off + 4] != hv.to_le_bytes() {
                return Err(SaveError::StatePayload);
            }
        }
    }
    exec.h_layers = h_layers;
    exec.h_q_layers = h_q_layers;
    exec.sr_seed = rd_u64c(s7, 0)?;
    exec.n_tokens = rd_u64c(s7, 8)?;

    if s6.len() != 24 {
        return Err(SaveError::RangeViolation);
    }
    exec.wb_writes = rd_u64c(s6, 0)?;
    exec.wb_changes = rd_u64c(s6, 8)?;
    exec.e_state_ema = f32::from_bits(rd_u64c(s6, 16)? as u32);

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
