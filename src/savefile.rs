use std::ops::Range;

use crate::matter::{Rung, VOCAB};
use crate::model::{Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::fnv1a32;

pub const MAGIC: &[u8; 8] = b"TEENV600";

pub const CORE_SECTION_IDS: [u32; 9] = [1, 5, 6, 7, 8, 9, 26, 27, 28];

pub const DEEP_SECTION_ID: u32 = 26;

pub const SCAN_SECTION_ID: u32 = 27;

pub const SSD_SECTION_ID: u32 = 28;

pub const MAX_LAWFUL_NH: u64 = 46148;

type DeepPayload = (crate::model::DeepParams, Vec<Vec<f32>>, Vec<Vec<u8>>);
type DeepStates = (Vec<Vec<f32>>, Vec<Vec<u8>>);

pub fn deep_state_words(d: &crate::model::DeepParams) -> usize {
    // LAW (state words, wave C): the ssd spine's row is mixed — per-layer
    // ssd [S (p·n), ring (3·n)] / swa [K̂ ring, V ring] (2·W·h_kv·d); the
    // TOTAL is Σ_l row(l) via the model single-source-of-truth fns, the
    // snapshot/s5 wire stride is the LAST layer's row (the s5 payload
    // carries one row: the last layer's state). Non-ssd spines stay n.
    if d.ssd {
        crate::model::deep_layer_state_words(
            d,
            d.layers.max(1) - 1,
            d.swa_every,
        )
    } else {
        d.nh
    }
}

/// item-3 (wave C): the wire's LARGEST per-layer state row (the s28 stream
/// reader's per-layer expectation walks the model predicate; the s5 payload
/// and the snapshot row remain LAST-LAYER law).
pub fn deep_state_words_s5(d: &crate::model::DeepParams) -> usize {
    deep_state_words(d)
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
            b_ssd_a: Vec::new(),
            w_conv: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            w_swa_q: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            w_swa_k: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            w_swa_v: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            w_swa_o: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            // item-4 (patch): recurrent spine never patches (L0:ssd-only).
            w_patch: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            patch_d: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            patch_w_d: crate::matter::WTensor::new(0, 0, slab, mid_rung),
            patch_d0: Vec::new(),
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
        swa_every: 0,
        swa_window: 0,
        // item-4 (patch): recurrent spine never patches (the header carries
        // no patch word; the store is the normalized 0).
        patch_every: 0,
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
            b_ssd_a: Vec::new(),
            w_conv: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_swa_q: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_swa_k: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_swa_v: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            w_swa_o: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            // item-4 (patch): the scan spine never patches (L0: ssd-only).
            w_patch: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            patch_d: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            patch_w_d: crate::matter::WTensor::new(0, 0, slab, rec_rung),
            patch_d0: Vec::new(),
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
        swa_every: 0,
        swa_window: 0,
        // item-4 (patch): scan spine never patches (the header carries no
        // patch word; the store is the normalized 0).
        patch_every: 0,
        embed,
        blocks,
        out_norm_g,
        w_out,
        b_out,
    };
    Ok((d, h_layers, h_q_layers))
}


pub(crate) fn swa_layer(d: &crate::model::DeepParams, l: usize) -> bool {
    crate::model::deep_is_swa_layer(d, l)
}

/// The variable per-layer tensor-stream length at layer l (wave C order law;
/// item-4 amend): ssd layers 9 tensors (…w_conv) + h/hq; swa layers 4 swa
/// tensors (q/k/v/o) + b + norm_g + h/hq; PATCHED layers (interior of a
/// patch-on build — never swa layers, the exclusivity law) carry the ssd row
/// VERBATIM plus the slot-9..12 patch block (w_patch n×q + D n×2n + W_d n×n
/// R0 tensors and the d_0 1×n fp16 vector). Both carry NO d_skip/b_ssd_a on
/// swa (empty), and swa pushes NO w_conv.
fn s28_layer_len(d: &crate::model::DeepParams, l: usize) -> u64 {
    let blk = &d.blocks[l];
    if swa_layer(d, l) {
        tensor_blob_len(&blk.w_swa_q)
            + tensor_blob_len(&blk.w_swa_k)
            + tensor_blob_len(&blk.w_swa_v)
            + tensor_blob_len(&blk.w_swa_o)
            + 8 + 2 * blk.b.len() as u64
            + 8 + 2 * blk.norm_g.len() as u64
    } else {
        let patch_block = if crate::model::deep_is_patched_layer(d, l) {
            tensor_blob_len(&blk.w_patch)
                + tensor_blob_len(&blk.patch_d)
                + tensor_blob_len(&blk.patch_w_d)
                + 8 + 2 * blk.patch_d0.len() as u64
        } else {
            0
        };
        tensor_blob_len(&blk.w_ssd_b)
            + tensor_blob_len(&blk.w_ssd_c)
            + tensor_blob_len(&blk.w_ssd_x)
            + tensor_blob_len(&blk.w_ssd_a)
            + 8 + 2 * blk.b_ssd_a.len() as u64
            + 8 + 2 * blk.b.len() as u64
            + 8 + 2 * blk.norm_g.len() as u64
            + 8 + 2 * blk.d_skip.len() as u64
            + tensor_blob_len(&blk.w_conv)
            + patch_block
    }
}

/// The per-layer h payload lengths ride the layer's own row (wave C): the
/// wire row is the exact per-layer state words (model::deep_layer_state_words)
pub(crate) fn s28_layer_state_words(d: &crate::model::DeepParams, l: usize) -> usize {
    crate::model::deep_layer_state_words(d, l, d.swa_every)
}

/// item-3 (wave C): the whole-stack state words — the engine's
/// deep_total_state_words is the single source of truth (this wrapper kept
/// the savefile layer decoupled; used by no caller today, kept for the law
/// text locality).
#[allow(dead_code)]
pub(crate) fn s28_total_state_words(d: &crate::model::DeepParams) -> usize {
    crate::model::deep_total_state_words(d, d.swa_every)
}

fn ssd_payload_len(d: &crate::model::DeepParams, exec: &Exec) -> u64 {
    // item-3 (wave C): s28 header is SEVEN u64 words
    // [layers][mixed][nh][slab][dstate][swa_every][swa_window]; the per-layer
    // stream is variable by the predicate (ssd tensor order verbatim; swa
    // q/k/v/o + b + norm_g) and the h/hq lengths are PER-LAYER rows.
    // item-4 (patch format break): the header grew to EIGHT u64 words —
    // [..][swa_every][swa_window][patch_every] (patch last, Law L8).
    let mut len = 8 * 8;
    len += tensor_blob_len(&d.embed);
    for l in 0..d.blocks.len() {
        len += s28_layer_len(d, l);
        let row = s28_layer_state_words(d, l);
        let wire = state_wire_len_words(row, exec.state);
        len += 8 + 4 * row as u64;
        len += 8 + wire as u64;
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
    // item-3 (wave C format break): the header records the SWA interleave.
    put_u64(o, d.swa_every as u64);
    put_u64(o, d.swa_window as u64);
    // item-4 (patch format break, L8): the header gained the patch u64 word —
    // written LAST. (0) = off ⇔ the swa-era 7-word header exactly + 0.
    put_u64(o, d.patch_every as u64);
    put_tensor(o, &d.embed);
    for (l, blk) in d.blocks.iter().enumerate() {
        let row = s28_layer_state_words(d, l);
        let wire = state_wire_len_words(row, exec.state);
        if swa_layer(d, l) {
            put_tensor(o, &blk.w_swa_q);
            put_tensor(o, &blk.w_swa_k);
            put_tensor(o, &blk.w_swa_v);
            put_tensor(o, &blk.w_swa_o);
            put_u16_vec(o, &blk.b);
            put_u16_vec(o, &blk.norm_g);
        } else {
            put_tensor(o, &blk.w_ssd_b);
            put_tensor(o, &blk.w_ssd_c);
            put_tensor(o, &blk.w_ssd_x);
            put_tensor(o, &blk.w_ssd_a);
            put_u16_vec(o, &blk.b_ssd_a);
            put_u16_vec(o, &blk.b);
            put_u16_vec(o, &blk.norm_g);
            put_u16_vec(o, &blk.d_skip);
            put_tensor(o, &blk.w_conv);
            // item-4 (patch, L5 slot law): the slot-9..12 patch block rides
            // the wire AFTER the ssd block on a patched layer (the exact read
            // order mirrors this); nothing follows on non-patched layers.
            if crate::model::deep_is_patched_layer(d, l) {
                put_tensor(o, &blk.w_patch);
                put_tensor(o, &blk.patch_d);
                put_tensor(o, &blk.patch_w_d);
                put_u16_vec(o, &blk.patch_d0);
            }
        }
        let mut h = exec
            .h_layers
            .get(l)
            .cloned()
            .unwrap_or_else(|| vec![0.0; row]);
        if h.len() != row {
            h = vec![0.0; row];
        }
        put_f32_slice(o, &h);
        let mut hq = exec.h_q_layers.get(l).cloned().unwrap_or_default();
        if hq.len() != wire {
            hq = vec![0u8; wire];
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
    // item-3 (wave C): the SEVEN-word header. Old 5-word payloads misparse
    // either the swa_every/… range law below or the immediately-following
    // tensor/state reads — either way a clean SaveError (the sanctioned
    // format-break protocol; NO special-casing of old files).
    let swa_every_u = rd_u64c(b, o + 40)?;
    let swa_window_u = rd_u64c(b, o + 48)?;
    // item-4 (patch format break, L8): the header is EIGHT u64 words — patch
    // reads at o+56 and o advances by 64. Old 7-word payloads (swa-era) hit
    // the rd_u64c bounds check here (Truncated) or, with the extra word
    // present-but-garbage, the range/pairing law below — either way a clean
    // SaveError (exit 3).
    let patch_u = rd_u64c(b, o + 56)?;
    o += 64;
    if layers == 0 || layers > 64 || nh == 0 || slab == 0 || nh as u64 > MAX_LAWFUL_NH {
        return Err(SaveError::RangeViolation);
    }
    if dstate < crate::model::SSD_DSTATE_MIN || dstate > crate::model::SSD_DSTATE_MAX {
        return Err(SaveError::RangeViolation);
    }
    // HEADER PAIRING LAW (wave C): swa_every ∈ {0} ∪ {1..=16};
    // swa_window ∈ {0} ∪ {16..=1024}; (0,0) XOR both-nonzero.
    let ev_ok = swa_every_u == 0
        || (crate::model::SWA_EVERY_MIN as u64..=crate::model::SWA_EVERY_MAX as u64)
            .contains(&swa_every_u);
    let wi_ok = swa_window_u == 0
        || (crate::model::SWA_WINDOW_MIN as u64..=crate::model::SWA_WINDOW_MAX as u64)
            .contains(&swa_window_u);
    if !ev_ok || !wi_ok {
        return Err(SaveError::RangeViolation);
    }
    if (swa_every_u == 0) != (swa_window_u == 0) {
        return Err(SaveError::RangeViolation);
    }
    let swa_every = swa_every_u as usize;
    let swa_window = swa_window_u as usize;
    // item-4 (patch header law, L8): patch_every ∈ {0} ∪ {1..=64}; patch on
    // REQUIRES the ssd spine (this reader IS the ssd payload), layers ≥ 3
    // (byte stem 0, patched 1..=L−2, byte decoder L−1) and even n ≥ 4
    // (q = n/4 has no lawful odd n).
    let patch_ok = patch_u == 0
        || (crate::model::PATCH_EVERY_MIN as u64..=crate::model::PATCH_EVERY_MAX as u64)
            .contains(&patch_u);
    if !patch_ok {
        return Err(SaveError::RangeViolation);
    }
    if patch_u != 0 && (layers < 3 || nh % 2 != 0 || nh < 4) {
        return Err(SaveError::RangeViolation);
    }
    // item-4 (L0, the mutual-exclusion law): patch and swa both re-rate
    // layers — the header must never record both nonzero (the CLI/constructor
    // make this unreachable; a tampered payload refuses here).
    if patch_u != 0 && swa_every_u != 0 {
        return Err(SaveError::RangeViolation);
    }
    let patch_every = patch_u as usize;
    let nh_u = nh as u64;
    // Odd-n with SWA on is unlawful (swa_geom needs an even d of at least 8).
    if swa_every != 0 && (nh % 2 != 0 || nh < 8) {
        return Err(SaveError::RangeViolation);
    }
    // ROUND-7 GQA head-group law, same class as the neighboring geometry
    // refusals (refused, never ignored): the host mirror and the WGSL
    // kernels map query -> key head by kvh = h / (h_q / h_kv) (integer
    // division), which only covers every query head when h_q % h_kv == 0.
    // The CLI arms refuse at flag-parse time, but a CRAFTED savefile (the
    // constructor debug-asserts only) could carry an unlawful pairing —
    // e.g. hidden 320 (swa_geom = (64, 2, 5), the first broken width) would
    // read head 4 past the hkvd key/v staging. The first broken width is
    // refused here, before any tensor is parsed.
    if swa_every != 0 {
        let (dd, h_kv, h_q) = crate::model::swa_geom(nh);
        if dd != 0 && h_kv != 1 && h_q % h_kv != 0 {
            return Err(SaveError::RangeViolation);
        }
    }
    let _ = nh_u;
    // item-4: the per-layer stream law — PATCHED layers (interior 1..=L−2 of
    // a patch-on build; the ssd-spine positional twin of model::
    // is_patched_pos — this reader IS the ssd spine) stream the ssd tensors
    // VERBATIM plus the slot-9..12 patch block; byte stem 0 /
    // byte decoder L−1 stream verbatim today; swa layers the swa stream.
    // patch/swa exclusivity (L0) means the two slot families never co-fire.
    let patched_layer = |l: usize| -> bool {
        patch_u != 0 && crate::model::is_patched_pos(patch_every, l, layers)
    };
    let embed = read_tensor(b, &mut o, nh, VOCAB, slab)?;
    if embed.rows != nh || embed.cols != VOCAB {
        return Err(SaveError::RangeViolation);
    }
    let mut blocks = Vec::with_capacity(layers);
    let mut h_layers = Vec::with_capacity(layers);
    let mut h_q_layers = Vec::with_capacity(layers);
    // The PER-LAYER state law (wave C): the predicate decides the row length
    // and the tensor stream order.
    for l in 0..layers {
        let is_swa = swa_every != 0 && l % swa_every == swa_every - 1;
        let is_patch = patched_layer(l);
        // The slot-9..12 patch carriers (declared BEFORE the stream branches;
        // a patched layer fills them from the wire, every other layer keeps
        // 0×0 placeholders). patch and swa are mutually exclusive (L0), so
        // the swa arm and the patch block never co-fire on one layer.
        let mut patch_w_nq = crate::matter::WTensor::new(0, 0, slab, Rung::R0);
        let mut patch_d_n2n = crate::matter::WTensor::new(0, 0, slab, Rung::R0);
        let mut patch_w_d_nn = crate::matter::WTensor::new(0, 0, slab, Rung::R0);
        let mut patch_d0_n = Vec::new();
        let row = if is_swa {
            let (dd, h_kv, _h_q) = crate::model::swa_geom(nh);
            2 * swa_window * h_kv * dd
        } else {
            dstate * nh + 3 * nh
        };
        let wire = state_wire_len_words(row, state);
        let rec_rung;
        if is_swa {
            // SWA layer stream: w_swa_q(n×d), w_swa_k(hkvd×n), w_swa_v(hkvd×n),
            // w_swa_o(n×n), b(1×n), norm_g(1×n) — every swa tensor R0-enforced
            // on read (the always-R0 law; a non-R0 swa tensor is a
            // RangeViolation refusal).
            let (dd, h_kv, _h_q) = crate::model::swa_geom(nh);
            let w_swa_q = read_tensor(b, &mut o, nh, dd, slab)?;
            let w_swa_k = read_tensor(b, &mut o, h_kv * dd, nh, slab)?;
            let w_swa_v = read_tensor(b, &mut o, h_kv * dd, nh, slab)?;
            let w_swa_o = read_tensor(b, &mut o, nh, nh, slab)?;
            for t in [&w_swa_q, &w_swa_k, &w_swa_v, &w_swa_o] {
                if t.rung != Rung::R0 {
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
            if h.len() != row || hq.len() != wire {
                return Err(SaveError::StatePayload);
            }
            rec_rung = w_swa_o.rung;
            blocks.push(crate::model::DeepLayer {
                w_in_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_in_g: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_rec_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_rec_g: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                b: bias,
                norm_g,
                w_ssd_b: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_ssd_c: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_ssd_x: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_ssd_a: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                d_skip: Vec::new(),
                b_ssd_a: Vec::new(),
                w_conv: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_swa_q,
                w_swa_k,
                w_swa_v,
                w_swa_o,
                // item-4 (patch): swa and patch are exclusive (L0) — swa
                // layers carry 0×0 patch placeholders.
                w_patch: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                patch_d: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                patch_w_d: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                patch_d0: Vec::new(),
            });
            h_layers.push(h);
            h_q_layers.push(hq);
        } else {
            // SSD layer stream: today's order verbatim.
            let w_ssd_b = read_tensor(b, &mut o, dstate, nh, slab)?;
            let w_ssd_c = read_tensor(b, &mut o, dstate, nh, slab)?;
            let w_ssd_x = read_tensor(b, &mut o, nh, nh, slab)?;
            let w_ssd_a = read_tensor(b, &mut o, dstate, nh, slab)?;
            for t in [&w_ssd_b, &w_ssd_c, &w_ssd_x, &w_ssd_a] {
                if t.rows * t.cols == 0 {
                    return Err(SaveError::RangeViolation);
                }
            }
            let b_ssd_a = read_u16_vec(b, &mut o)?;
            let bias = read_u16_vec(b, &mut o)?;
            let norm_g = read_u16_vec(b, &mut o)?;
            let d_skip = read_u16_vec(b, &mut o)?;
            let w_conv = read_tensor(b, &mut o, nh, 4, slab)?;
            if w_conv.rung != Rung::R0 {
                return Err(SaveError::RangeViolation);
            }
            // item-4 (patch, L5 slot law): on a PATCHED layer the wire's
            // slot-9..12 patch block follows the ssd block (the exact writer
            // order); on non-patched non-swa layers NOTHING follows (0×0
            // placeholders are lane-neutral, zero wire words).
            if is_patch {
                let q = crate::model::deep_patch_q(nh);
                let w_patch = read_tensor(b, &mut o, nh, q, slab)?;
                let patch_d = read_tensor(b, &mut o, nh, 2 * nh, slab)?;
                let patch_w_d = read_tensor(b, &mut o, nh, nh, slab)?;
                for t in [&w_patch, &patch_d, &patch_w_d] {
                    if t.rung != Rung::R0 {
                        return Err(SaveError::RangeViolation);
                    }
                }
                let patch_d0 = read_u16_vec(b, &mut o)?;
                if patch_d0.len() != nh {
                    return Err(SaveError::RangeViolation);
                }
                patch_w_nq = w_patch;
                patch_d_n2n = patch_d;
                patch_w_d_nn = patch_w_d;
                patch_d0_n = patch_d0;
            }
            if b_ssd_a.len() != dstate {
                return Err(SaveError::RangeViolation);
            }
            if bias.len() != nh || norm_g.len() != nh || d_skip.len() != nh {
                return Err(SaveError::RangeViolation);
            }
            let h = read_f32_slice(b, &mut o)?;
            let hq = read_bytes(b, &mut o)?;
            if h.len() != row || hq.len() != wire {
                return Err(SaveError::StatePayload);
            }
            rec_rung = w_ssd_x.rung;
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
                b_ssd_a,
                w_conv,
                w_swa_q: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_swa_k: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_swa_v: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                w_swa_o: crate::matter::WTensor::new(0, 0, slab, rec_rung),
                // item-4 (patch): the slot-9..12 carriers read above — the
                // real (n×q, n×2n, n×n, 1×n) tensors on a patched layer, the
                // 0×0/empty placeholders on the byte stem/byte decoder (the
                // swa-off placeholder law verbatim).
                w_patch: patch_w_nq,
                patch_d: patch_d_n2n,
                patch_w_d: patch_w_d_nn,
                patch_d0: patch_d0_n,
            });
            h_layers.push(h);
            h_q_layers.push(hq);
        }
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
        swa_every,
        swa_window,
        // item-4 (patch): the header's patch word IS the stored switch.
        patch_every,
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

#[derive(Clone, Copy)]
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

    let has_deep = sections.iter().any(|(i, _)| *i == DEEP_SECTION_ID);
    let has_scan = sections.iter().any(|(i, _)| *i == SCAN_SECTION_ID);
    let has_ssd = sections.iter().any(|(i, _)| *i == SSD_SECTION_ID);
    let spine_count =
        usize::from(has_deep) + usize::from(has_scan) + usize::from(has_ssd);
    if spine_count > 1 {
        return Err(SaveError::RangeViolation);
    }
    if spine_count == 0 {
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
    let state_words = deep_state_words(&params.deep);
    let state_wire_len = state_wire_len_words(state_words, state);
    let hq_len = state_wire_len;
    if hq_len64 != state_wire_len as u64 || h_len64 != state_words as u64 {
        return Err(SaveError::StatePayload);
    }
    if s5.len() != 16 + hq_len + 4 * state_words {
        return Err(SaveError::RangeViolation);
    }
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
