use crate::model::{AdamMoments, Q8AdamMoments, ADAM_Q8_BLOCK};
use crate::u::fnv1a32;

use std::io::{self, Write};

pub const MAGIC: &[u8; 8] = b"TEENVOPT";

pub const SECTION_IDS: [u32; 4] = [1, 2, 3, 4];
pub const SECTION_IDS_Q8: [u32; 4] = [1, 4, 5, 6];

pub const ADAM_FORMAT_Q8: u64 = 1;
pub const Q8_SCALE_FORMAT: u64 = 0;

pub struct OptCkpt {
    pub t: u64,
    pub budget: u64,
    pub nh: usize,
    pub slab: usize,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub q8: Option<Q8AdamMoments>,
    pub key: [u32; 8],
    pub stream_pos: u64,
    pub updates: Option<u64>,
    pub chunk: Option<u64>,
}


struct Fnv1aSink<S> {
    h: u32,
    child: S,
}

impl<S: Write> Write for Fnv1aSink<S> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.h = fnv1a32_step(self.h, buf);
        self.child.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.child.flush()
    }
}

fn fnv1a32_step(h: u32, data: &[u8]) -> u32 {
    let mut h = h;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

const FNV1A_SEED: u32 = 0x811C_9DC5;

#[derive(Debug, PartialEq)]
pub enum OptError {
    BadMagic,
    BadVersion,
    Truncated,
    Checksum,
    RangeViolation,
    StatePayload,
}

impl std::fmt::Display for OptError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OptError::BadMagic => write!(f, "opt sidecar: bad magic (not TEENVOPT)"),
            OptError::BadVersion => write!(f, "opt sidecar: bad version/section id"),
            OptError::Truncated => write!(f, "opt sidecar: truncated payload"),
            OptError::Checksum => write!(f, "opt sidecar: section checksum mismatch"),
            OptError::RangeViolation => write!(f, "opt sidecar: range violation"),
            OptError::StatePayload => {
                write!(
                    f,
                    "opt sidecar: state payload length wrong for the recorded header"
                )
            }
        }
    }
}

fn put_u32(o: &mut (impl Write + ?Sized), v: u32) -> io::Result<()> {
    o.write_all(&v.to_le_bytes())
}
fn put_u64(o: &mut (impl Write + ?Sized), v: u64) -> io::Result<()> {
    o.write_all(&v.to_le_bytes())
}

fn put_f32_vec(o: &mut (impl Write + ?Sized), v: &[f32]) -> io::Result<()> {
    put_u64(o, v.len() as u64)?;
    for &x in v {
        put_u32(o, x.to_bits())?;
    }
    Ok(())
}

struct Discard;

impl Write for Discard {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn stream_h1_to<W: Write>(out: &mut Fnv1aSink<W>, words: &[u64]) -> io::Result<()> {
    let mut body = Vec::with_capacity(words.len() * 8);
    for &val in words {
        body.extend_from_slice(&val.to_le_bytes());
    }
    section_bytes(out, 1, &body)
}

fn stream_section_to<W: Write>(
    out: &mut Fnv1aSink<W>,
    id: u32,
    body_len: u64,
    write_body: impl Fn(&mut dyn Write) -> io::Result<()>,
) -> io::Result<()> {
    let mut hasher = Fnv1aSink {
        h: FNV1A_SEED,
        child: Discard,
    };
    write_body(&mut hasher)?;
    let body_cs = hasher.h;
    put_u32(out, id)?;
    put_u64(out, body_len)?;
    put_u32(out, 0)?;
    put_u32(out, body_cs)?;
    write_body(&mut *out)?;
    Ok(())
}

fn section_bytes(out: &mut impl Write, id: u32, body: &[u8]) -> io::Result<()> {
    put_u32(out, id)?;
    put_u64(out, body.len() as u64)?;
    put_u32(out, 0)?; // reserved
    put_u32(out, fnv1a32(body))?;
    out.write_all(body)?;
    Ok(())
}

pub fn ckpt_len(pc: u64) -> u64 {
    8 + (20 + 56) + 2 * (20 + 8 + 4 * pc) + (20 + 8 + 32 + 8) + 4
}

pub fn ckpt_len_q8(pc: u64) -> u64 {
    let nb = pc.div_ceil(ADAM_Q8_BLOCK as u64);
    236 + 136 * nb
}

fn rng_body_to(o: &mut (impl Write + ?Sized), key: [u32; 8], stream_pos: u64) -> io::Result<()> {
    put_u64(o, 32)?;
    for k in key {
        put_u32(o, k)?;
    }
    put_u64(o, stream_pos)
}

fn q8_body_len(param_count: usize) -> u64 {
    let nb = Q8AdamMoments::nblocks(param_count);
    8u64 + (nb * 4) as u64 + (nb * ADAM_Q8_BLOCK) as u64
}

fn q8_body_to(
    o: &mut (impl Write + ?Sized),
    param_count: usize,
    scales: &[f32],
    codes: &[u8],
) -> io::Result<()> {
    let nb = Q8AdamMoments::nblocks(param_count);
    put_u64(o, param_count as u64)?;
    for i in 0..nb {
        let s = scales.get(i).copied().unwrap_or(0.0);
        put_u32(o, s.to_bits())?;
    }
    for i in 0..nb * ADAM_Q8_BLOCK {
        o.write_all(&[codes.get(i).copied().unwrap_or(0)])?;
    }
    Ok(())
}

pub fn save(
    t: u64,
    budget: u64,
    nh: usize,
    slab: usize,
    m: &[f32],
    v: &[f32],
    key: [u32; 8],
    stream_pos: u64,
    updates: u64,
    chunk: u64,
) -> Vec<u8> {
    let mut out = Vec::new();
    save_to(
        &mut out,
        t,
        budget,
        nh,
        slab,
        m,
        v,
        key,
        stream_pos,
        updates,
        chunk,
    )
    .expect("opt sidecar: fp32 save into memory failed");
    out
}

pub fn save_to<W: Write + ?Sized>(
    w: &mut W,
    t: u64,
    budget: u64,
    nh: usize,
    slab: usize,
    m: &[f32],
    v: &[f32],
    key: [u32; 8],
    stream_pos: u64,
    updates: u64,
    chunk: u64,
) -> io::Result<()> {
    let mut f = Fnv1aSink {
        h: FNV1A_SEED,
        child: w,
    };
    f.write_all(MAGIC)?;
    stream_h1_to(&mut f, &[3, t, budget, nh as u64, slab as u64, updates, chunk])?;
    stream_section_to(&mut f, 2, 8u64 + 4 * (m.len() as u64), |bw: &mut dyn Write| {
        put_f32_vec(bw, m)
    })?;
    stream_section_to(&mut f, 3, 8u64 + 4 * (v.len() as u64), |bw: &mut dyn Write| {
        put_f32_vec(bw, v)
    })?;
    stream_section_to(&mut f, 4, 48, |bw: &mut dyn Write| {
        rng_body_to(bw, key, stream_pos)
    })?;
    let cs = f.h;
    put_u32(&mut *f.child, cs)?;
    Ok(())
}

pub fn save_q8(
    t: u64,
    budget: u64,
    nh: usize,
    slab: usize,
    q8: &Q8AdamMoments,
    key: [u32; 8],
    stream_pos: u64,
    updates: u64,
    chunk: u64,
) -> Vec<u8> {
    let mut out = Vec::new();
    save_q8_to(
        &mut out,
        t,
        budget,
        nh,
        slab,
        q8,
        key,
        stream_pos,
        updates,
        chunk,
    )
    .expect("opt sidecar: q8 save into memory failed");
    out
}

pub fn save_q8_to<W: Write + ?Sized>(
    w: &mut W,
    t: u64,
    budget: u64,
    nh: usize,
    slab: usize,
    q8: &Q8AdamMoments,
    key: [u32; 8],
    stream_pos: u64,
    updates: u64,
    chunk: u64,
) -> io::Result<()> {
    let mut f = Fnv1aSink {
        h: FNV1A_SEED,
        child: w,
    };
    f.write_all(MAGIC)?;
    stream_h1_to(
        &mut f,
        &[
            3, // version
            t,
            budget,
            nh as u64,
            slab as u64,
            ADAM_FORMAT_Q8,
            ADAM_Q8_BLOCK as u64,
            Q8_SCALE_FORMAT,
            updates,
            chunk,
        ],
    )?;
    stream_section_to(&mut f, 4, 48, |bw: &mut dyn Write| {
        rng_body_to(bw, key, stream_pos)
    })?;
    stream_section_to(
        &mut f,
        5,
        q8_body_len(q8.param_count as usize),
        |bw: &mut dyn Write| q8_body_to(bw, q8.param_count, &q8.m_scales, &q8.m_codes),
    )?;
    stream_section_to(
        &mut f,
        6,
        q8_body_len(q8.param_count as usize),
        |bw: &mut dyn Write| q8_body_to(bw, q8.param_count, &q8.v_scales, &q8.v_codes),
    )?;
    let cs = f.h;
    put_u32(&mut *f.child, cs)?;
    Ok(())
}

pub fn save_moments(
    t: u64,
    budget: u64,
    nh: usize,
    slab: usize,
    adam: &AdamMoments,
    key: [u32; 8],
    stream_pos: u64,
    updates: u64,
    chunk: u64,
) -> Vec<u8> {
    match &adam.q8 {
        Some(q8) => save_q8(t, budget, nh, slab, q8, key, stream_pos, updates, chunk),
        None => save(
            t, budget, nh, slab, &adam.m, &adam.v, key, stream_pos, updates, chunk,
        ),
    }
}

pub fn save_moments_to<W: Write + ?Sized>(
    w: &mut W,
    t: u64,
    budget: u64,
    nh: usize,
    slab: usize,
    adam: &AdamMoments,
    key: [u32; 8],
    stream_pos: u64,
    updates: u64,
    chunk: u64,
) -> io::Result<()> {
    match &adam.q8 {
        Some(q8) => save_q8_to(
            w, t, budget, nh, slab, q8, key, stream_pos, updates, chunk,
        ),
        None => save_to(
            w, t, budget, nh, slab, &adam.m, &adam.v, key, stream_pos, updates, chunk,
        ),
    }
}

fn rd_u64c(b: &[u8], o: usize) -> Result<u64, OptError> {
    let end = o.checked_add(8).ok_or(OptError::Truncated)?;
    if end > b.len() {
        return Err(OptError::Truncated);
    }
    Ok(u64::from_le_bytes(b[o..end].try_into().unwrap()))
}

fn check_section_set(
    sections: &[(u32, std::ops::Range<usize>)],
    expected: &[u32],
) -> Result<(), OptError> {
    let mut present = sections.iter().map(|(i, _)| *i).collect::<Vec<u32>>();
    present.sort_unstable();
    present.dedup();
    if present.as_slice() != expected || present.len() != sections.len() {
        return Err(OptError::BadVersion);
    }
    Ok(())
}

fn read_nh_slab(h1: &[u8]) -> Result<(usize, usize), OptError> {
    let nh64 = rd_u64c(h1, 24)?;
    let slab64 = rd_u64c(h1, 32)?;
    if nh64 == 0 || nh64 > crate::savefile::MAX_LAWFUL_NH {
        return Err(OptError::RangeViolation);
    }
    if slab64 == 0 || slab64 > u32::MAX as u64 {
        return Err(OptError::RangeViolation);
    }
    Ok((nh64 as usize, slab64 as usize))
}

fn read_rng(s4: &[u8]) -> Result<([u32; 8], u64), OptError> {
    if s4.len() != 48 {
        return Err(OptError::StatePayload);
    }
    if rd_u64c(s4, 0)? != 32 {
        return Err(OptError::RangeViolation);
    }
    let mut key = [0u32; 8];
    for (i, k) in key.iter_mut().enumerate() {
        *k = u32::from_le_bytes(s4[8 + 4 * i..8 + 4 * i + 4].try_into().unwrap());
    }
    let stream_pos = rd_u64c(s4, 40)?;
    if stream_pos >= 1u64 << 32 {
        return Err(OptError::RangeViolation);
    }
    Ok((key, stream_pos))
}

fn read_q8_body(b: &[u8]) -> Result<(usize, Vec<f32>, Vec<u8>), OptError> {
    if b.len() < 8 {
        return Err(OptError::RangeViolation);
    }
    let count64 = rd_u64c(b, 0)?;
    if count64 == 0 || count64 >= 1u64 << 32 {
        return Err(OptError::RangeViolation);
    }
    let pc = usize::try_from(count64).map_err(|_| OptError::RangeViolation)?;
    let nb = Q8AdamMoments::nblocks(pc);
    let scales_len = nb.checked_mul(4).ok_or(OptError::RangeViolation)?;
    let codes_len = nb
        .checked_mul(ADAM_Q8_BLOCK)
        .ok_or(OptError::RangeViolation)?;
    let expected = 8usize
        .checked_add(scales_len)
        .and_then(|x| x.checked_add(codes_len))
        .ok_or(OptError::RangeViolation)?;
    if b.len() != expected {
        return Err(OptError::RangeViolation);
    }
    let mut scales = Vec::with_capacity(nb);
    for i in 0..nb {
        let s = f32::from_le_bytes(b[8 + 4 * i..12 + 4 * i].try_into().unwrap());
        if !s.is_finite() || s < 0.0 {
            return Err(OptError::RangeViolation);
        }
        scales.push(s);
    }
    let codes = b[8 + scales_len..].to_vec();
    Ok((pc, scales, codes))
}

pub fn load(bytes: &[u8]) -> Result<OptCkpt, OptError> {
    if bytes.len() < 8 + 8 + 4 || &bytes[0..8] != MAGIC {
        return Err(OptError::BadMagic);
    }
    let trailer = u32::from_le_bytes([
        bytes[bytes.len() - 4],
        bytes[bytes.len() - 3],
        bytes[bytes.len() - 2],
        bytes[bytes.len() - 1],
    ]);
    if fnv1a32(&bytes[..bytes.len() - 4]) != trailer {
        return Err(OptError::Checksum);
    }
    let mut sections: Vec<(u32, std::ops::Range<usize>)> = Vec::new();
    let end = 8usize
        .checked_add(bytes.len().saturating_sub(8 + 4))
        .ok_or(OptError::RangeViolation)?;
    let mut cur = 8usize;
    while cur < end {
        if end - cur < 20 {
            return Err(OptError::Truncated);
        }
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len64 = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap());
        let cs = u32::from_le_bytes(bytes[cur + 16..cur + 20].try_into().unwrap());
        let blen = usize::try_from(len64).map_err(|_| OptError::RangeViolation)?;
        let boff = cur.checked_add(20).ok_or(OptError::RangeViolation)?;
        let bend = boff.checked_add(blen).ok_or(OptError::RangeViolation)?;
        if bend > end {
            return Err(OptError::Truncated);
        }
        if fnv1a32(&bytes[boff..bend]) != cs {
            return Err(OptError::Checksum);
        }
        sections.push((id, boff..bend));
        cur = bend;
    }

    let h1 = section_span(bytes, &sections, 1)?;
    let version = rd_u64c(h1, 0)?;
    match version {
        1 => load_v1(bytes, &sections, h1),
        2 => load_v2(bytes, &sections, h1),
        3 => {
            if sections.iter().any(|(id, _)| *id == 2) {
                load_v3_fp32(bytes, &sections, h1)
            } else {
                load_v3_q8(bytes, &sections, h1)
            }
        }
        _ => Err(OptError::BadVersion),
    }
}

fn load_v1(
    bytes: &[u8],
    sections: &[(u32, std::ops::Range<usize>)],
    h1: &[u8],
) -> Result<OptCkpt, OptError> {
    check_section_set(sections, &SECTION_IDS)?;
    if h1.len() != 40 {
        return Err(OptError::RangeViolation);
    }
    let t = rd_u64c(h1, 8)?;
    let budget = rd_u64c(h1, 16)?;
    let (nh, slab) = read_nh_slab(h1)?;

    let read_vec = |b: &[u8]| -> Result<Vec<f32>, OptError> {
        if b.len() < 8 {
            return Err(OptError::RangeViolation);
        }
        let l64 = rd_u64c(b, 0)?;
        let span = 8usize
            .checked_add(
                l64.checked_mul(4)
                    .ok_or(OptError::RangeViolation)?
                    .try_into()
                    .map_err(|_| OptError::RangeViolation)?,
            )
            .ok_or(OptError::RangeViolation)?;
        if span != b.len() {
            return Err(OptError::RangeViolation);
        }
        let l = l64 as usize;
        let mut vv = Vec::with_capacity(l);
        for i in 0..l {
            vv.push(f32::from_le_bytes(
                b[8 + 4 * i..8 + 4 * i + 4].try_into().unwrap(),
            ));
        }
        Ok(vv)
    };
    let m = read_vec(section_span(bytes, sections, 2)?)?;
    let v = read_vec(section_span(bytes, sections, 3)?)?;
    if m.len() != v.len() {
        return Err(OptError::StatePayload);
    }

    let (key, stream_pos) = read_rng(section_span(bytes, sections, 4)?)?;

    Ok(OptCkpt {
        t,
        budget,
        nh,
        slab,
        m,
        v,
        q8: None,
        key,
        stream_pos,
        updates: None,
        chunk: None,
    })
}

fn load_v2(
    bytes: &[u8],
    sections: &[(u32, std::ops::Range<usize>)],
    h1: &[u8],
) -> Result<OptCkpt, OptError> {
    check_section_set(sections, &SECTION_IDS_Q8)?;
    if h1.len() != 64 {
        return Err(OptError::RangeViolation);
    }
    let t = rd_u64c(h1, 8)?;
    let budget = rd_u64c(h1, 16)?;
    let (nh, slab) = read_nh_slab(h1)?;
    let adam_format = rd_u64c(h1, 40)?;
    let qblock = rd_u64c(h1, 48)?;
    let scale_format = rd_u64c(h1, 56)?;
    if adam_format != ADAM_FORMAT_Q8
        || qblock != ADAM_Q8_BLOCK as u64
        || scale_format != Q8_SCALE_FORMAT
    {
        return Err(OptError::BadVersion);
    }

    let (m_pc, m_scales, m_codes) = read_q8_body(section_span(bytes, sections, 5)?)?;
    let (v_pc, v_scales, v_codes) = read_q8_body(section_span(bytes, sections, 6)?)?;
    if m_pc != v_pc {
        return Err(OptError::StatePayload);
    }

    let (key, stream_pos) = read_rng(section_span(bytes, sections, 4)?)?;

    let q8 = Q8AdamMoments {
        param_count: m_pc,
        block: ADAM_Q8_BLOCK,
        m_scales,
        v_scales,
        m_codes,
        v_codes,
    };
    Ok(OptCkpt {
        t,
        budget,
        nh,
        slab,
        m: Vec::new(),
        v: Vec::new(),
        q8: Some(q8),
        key,
        stream_pos,
        updates: None,
        chunk: None,
    })
}

fn read_updates_chunk(h1: &[u8], off: usize) -> Result<(u64, u64), OptError> {
    let updates = rd_u64c(h1, off)?;
    let chunk = rd_u64c(h1, off + 8)?;
    if chunk == 0 || chunk > 4096 {
        return Err(OptError::RangeViolation);
    }
    Ok((updates, chunk))
}

fn load_v3_fp32(
    bytes: &[u8],
    sections: &[(u32, std::ops::Range<usize>)],
    h1: &[u8],
) -> Result<OptCkpt, OptError> {
    check_section_set(sections, &SECTION_IDS)?;
    if h1.len() != 56 {
        return Err(OptError::RangeViolation);
    }
    let t = rd_u64c(h1, 8)?;
    let budget = rd_u64c(h1, 16)?;
    let (nh, slab) = read_nh_slab(h1)?;
    let (updates, chunk) = read_updates_chunk(h1, 40)?;

    let read_vec = |b: &[u8]| -> Result<Vec<f32>, OptError> {
        if b.len() < 8 {
            return Err(OptError::RangeViolation);
        }
        let l64 = rd_u64c(b, 0)?;
        let span = 8usize
            .checked_add(
                l64.checked_mul(4)
                    .ok_or(OptError::RangeViolation)?
                    .try_into()
                    .map_err(|_| OptError::RangeViolation)?,
            )
            .ok_or(OptError::RangeViolation)?;
        if span != b.len() {
            return Err(OptError::RangeViolation);
        }
        let l = l64 as usize;
        let mut vv = Vec::with_capacity(l);
        for i in 0..l {
            vv.push(f32::from_le_bytes(
                b[8 + 4 * i..8 + 4 * i + 4].try_into().unwrap(),
            ));
        }
        Ok(vv)
    };
    let m = read_vec(section_span(bytes, sections, 2)?)?;
    let v = read_vec(section_span(bytes, sections, 3)?)?;
    if m.len() != v.len() {
        return Err(OptError::StatePayload);
    }
    let (key, stream_pos) = read_rng(section_span(bytes, sections, 4)?)?;

    Ok(OptCkpt {
        t,
        budget,
        nh,
        slab,
        m,
        v,
        q8: None,
        key,
        stream_pos,
        updates: Some(updates),
        chunk: Some(chunk),
    })
}

fn load_v3_q8(
    bytes: &[u8],
    sections: &[(u32, std::ops::Range<usize>)],
    h1: &[u8],
) -> Result<OptCkpt, OptError> {
    check_section_set(sections, &SECTION_IDS_Q8)?;
    if h1.len() != 80 {
        return Err(OptError::RangeViolation);
    }
    let t = rd_u64c(h1, 8)?;
    let budget = rd_u64c(h1, 16)?;
    let (nh, slab) = read_nh_slab(h1)?;
    let adam_format = rd_u64c(h1, 40)?;
    let qblock = rd_u64c(h1, 48)?;
    let scale_format = rd_u64c(h1, 56)?;
    if adam_format != ADAM_FORMAT_Q8
        || qblock != ADAM_Q8_BLOCK as u64
        || scale_format != Q8_SCALE_FORMAT
    {
        return Err(OptError::BadVersion);
    }
    let (updates, chunk) = read_updates_chunk(h1, 64)?;

    let (m_pc, m_scales, m_codes) = read_q8_body(section_span(bytes, sections, 5)?)?;
    let (v_pc, v_scales, v_codes) = read_q8_body(section_span(bytes, sections, 6)?)?;
    if m_pc != v_pc {
        return Err(OptError::StatePayload);
    }
    let (key, stream_pos) = read_rng(section_span(bytes, sections, 4)?)?;

    let q8 = Q8AdamMoments {
        param_count: m_pc,
        block: ADAM_Q8_BLOCK,
        m_scales,
        v_scales,
        m_codes,
        v_codes,
    };
    Ok(OptCkpt {
        t,
        budget,
        nh,
        slab,
        m: Vec::new(),
        v: Vec::new(),
        q8: Some(q8),
        key,
        stream_pos,
        updates: Some(updates),
        chunk: Some(chunk),
    })
}

fn section_span<'a>(
    bytes: &'a [u8],
    sections: &[(u32, std::ops::Range<usize>)],
    id: u32,
) -> Result<&'a [u8], OptError> {
    sections
        .iter()
        .find(|(i, _)| *i == id)
        .map(|(_, span)| &bytes[span.start..span.end])
        .ok_or(OptError::BadVersion)
}
