
use std::ops::Range;

use crate::matter::Rung;
use crate::model::{Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::{fnv1a32, SplitMix64};

pub const MAGIC: &[u8; 8] = b"TEENV600";

pub const CORE_SECTION_IDS: [u32; 12] = [1, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25];

pub const MAX_LAWFUL_NH: u64 = 46148;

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
            SaveError::UnknownSection => write!(f, "savefile: unknown section id outside the TEENV600 core set (1 5 6 7 8 9 20 21 22 23 24 25)"),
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

pub fn save(params: &Params, exec: &Exec, eval_meta: &EvalMeta) -> Vec<u8> {
    let mut out = Vec::new();
    out.reserve_exact(model_len(params, exec, eval_meta) as usize - MAGIC.len());
    out.extend_from_slice(MAGIC);

    let mut h1 = Vec::new();
    put_u64(&mut h1, params.nh as u64);
    put_u64(&mut h1, params.slab as u64);
    put_u64(&mut h1, match params.w_hv.rung {
        Rung::R0 => 0,
        Rung::R1 => 1,
        Rung::R2 => 2,
    });
    put_u64(&mut h1, match exec.state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 16,
        StateMatter::Int8Sr => 8,
    });
    section(&mut out, 1, &h1);

    for (t, id) in [(&params.w_hv, 20), (&params.w_hh, 21), (&params.w_ina, 22), (&params.w_hha, 23), (&params.w_out, 24)] {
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

    let mut s5 = Vec::new();
    put_u64(&mut s5, exec.h.len() as u64);
    put_u64(&mut s5, exec.h_q.len() as u64);
    s5.extend_from_slice(&exec.h_q);
    for &x in &exec.h {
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

    let cs = fnv1a32(&out);
    out.extend_from_slice(&cs.to_le_bytes());
    out
}

pub fn model_len(params: &Params, exec: &Exec, _eval_meta: &EvalMeta) -> u64 {
    let mut len: u64 = 8 + 12 * 20 + 4;
    len += 32; // s1: nh, slab, rung, state (4 × u64)
    for t in [&params.w_hv, &params.w_hh, &params.w_ina, &params.w_hha, &params.w_out] {
        len += 40 + t.codes.len() as u64 + t.alpha.len() as u64;
    }
    len += 16 + 2 * params.b.len() as u64 + 2 * params.b_out.len() as u64; // s25
    len += 16 + exec.h_q.len() as u64 + 4 * exec.h.len() as u64; // s5
    len += (8 + 4 * exec.d_act.len() as u64)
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
        + 8 + 8
        + 8;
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
            let e2 = e1
                .checked_add(alen)
                .ok_or(SaveError::RangeViolation)?;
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
        for (id, t) in [(20, &mut params.w_hv), (21, &mut params.w_hh), (22, &mut params.w_ina), (23, &mut params.w_hha), (24, &mut params.w_out)] {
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
        StateMatter::Int8Sr => nh + (nh + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB,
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
