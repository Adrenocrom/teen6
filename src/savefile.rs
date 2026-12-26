use crate::matter::Rung;
use crate::model::{Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::{fnv1a32, SplitMix64};

pub const MAGIC: &[u8; 8] = b"TEENV600";

pub const CORE_SECTION_IDS: [u32; 12] = [1, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25];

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

pub fn load(bytes: &[u8]) -> Result<(Params, Exec, EvalMeta), SaveError> {
    if bytes.len() < 8 + 8 + 4 || &bytes[0..8] != MAGIC {
        return Err(SaveError::BadMagic);
    }
    let split = |data: &[u8]| -> Result<(u32, Vec<u8>), SaveError> {
        if data.len() < 20 {
            return Err(SaveError::Truncated);
        }
        let id = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let len = u64::from_le_bytes(data[4..12].try_into().unwrap()) as usize;
        let cs = u32::from_le_bytes(data[16..20].try_into().unwrap());
        if data.len() < 20 + len {
            return Err(SaveError::Truncated);
        }
        let body = data[20..20 + len].to_vec();
        if fnv1a32(&body) != cs {
            return Err(SaveError::Checksum);
        }
        Ok((id, body))
    };
    let trailer_len = 4;
    let body_len = bytes.len().saturating_sub(8 + trailer_len);
    let mut cur = &bytes[8..8 + body_len];
    let trailer = u32::from_le_bytes([bytes[bytes.len() - 4], bytes[bytes.len() - 3], bytes[bytes.len() - 2], bytes[bytes.len() - 1]]);
    if fnv1a32(&bytes[..bytes.len() - 4]) != trailer {
        return Err(SaveError::Checksum);
    }
    let mut sections: Vec<(u32, Vec<u8>)> = Vec::new();
    while !cur.is_empty() {
        let (id, b) = split(cur)?;
        let used = 20 + b.len();
        sections.push((id, b));
        cur = &cur[used..];
    }
    let get = |id: u32| sections.iter().find(|(i, _)| *i == id).map(|(_, b)| b.clone()).ok_or(SaveError::BadVersion);
    let rd_u64 = |b: &[u8], o: usize| -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) };
    let rd_u64q = |b: &[u8], o: usize| -> Result<u64, SaveError> {
        if o + 8 > b.len() {
            return Err(SaveError::Truncated);
        }
        Ok(u64::from_le_bytes(b[o..o + 8].try_into().unwrap()))
    };

    let h1 = get(1)?;
    let nh = rd_u64(&h1, 0) as usize;
    let slab = rd_u64(&h1, 8) as usize;
    let rung = match rd_u64(&h1, 16) {
        0 => Rung::R0,
        1 => Rung::R1,
        2 => Rung::R2,
        _ => return Err(SaveError::RangeViolation),
    };
    let state = match rd_u64(&h1, 24) {
        0 => StateMatter::Fp32,
        16 => StateMatter::Fp16Sr,
        8 => StateMatter::Int8Sr,
        _ => return Err(SaveError::RangeViolation),
    };
    if h1.len() > 32 {
        return Err(SaveError::RangeViolation);
    }
    let mut sm = SplitMix64::new(0);
    let mut params = Params::new(nh, slab, rung, &mut sm);
    let bbytes = get(25)?;
    {
        let read_tensor = |b: &[u8], t: &mut crate::matter::WTensor| -> Result<(), SaveError> {
            let rows = rd_u64(b, 0) as usize;
            let cols = rd_u64(b, 8) as usize;
            let tslab = rd_u64(b, 16) as usize;
            let nslab = rd_u64(b, 24) as usize;
            let clen = rd_u64(b, 32) as usize;
            if rows != t.rows || cols != t.cols || tslab != t.slab || nslab != t.nslab || clen != t.codes.len() {
                return Err(SaveError::RangeViolation);
            }
            let alen = t.alpha.len();
            t.codes.copy_from_slice(&b[40..40 + clen]);
            t.alpha.copy_from_slice(&b[40 + clen..40 + clen + alen]);
            Ok(())
        };
        for (id, t) in [(20, &mut params.w_hv), (21, &mut params.w_hh), (22, &mut params.w_ina), (23, &mut params.w_hha), (24, &mut params.w_out)] {
            let b = get(id)?;
            read_tensor(&b, t)?;
        }
    }
    let off = rd_u64(&bbytes, 0) as usize * 2;
    for (i, c) in params.b.iter_mut().enumerate() {
        *c = u16::from_le_bytes([bbytes[8 + 2 * i], bbytes[9 + 2 * i]]);
    }
    let bbase = 8 + off + 8;
    for (i, c) in params.b_out.iter_mut().enumerate() {
        *c = u16::from_le_bytes([bbytes[bbase + 2 * i], bbytes[bbase + 1 + 2 * i]]);
    }
    let s7 = get(7)?;
    let s6 = get(6)?;
    let meta = EvalMeta {
        heldout_start: rd_u64(&s7, 16) as usize,
        eval_shift: rd_u64(&s7, 24) as u32,
        seed_chain: rd_u64(&s7, 32),
        gen_seed: rd_u64(&get(8)?, 0),
        runlog_digest: rd_u64(&get(9)?, 0),
    };
    if meta.eval_shift == 0 || meta.eval_shift > 63 {
        return Err(SaveError::RangeViolation);
    }
    let mut exec = Exec::new(nh, meta.eval_shift);
    exec.state = state;
    let s5 = get(5)?;
    let hq_len = rd_u64(&s5, 8) as usize;
    let state_wire_len: usize = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * nh,
        StateMatter::Int8Sr => nh + (nh + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB,
    };
    if hq_len != state_wire_len {
        return Err(SaveError::StatePayload);
    }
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
    exec.sr_seed = rd_u64(&s7, 0);
    exec.n_tokens = rd_u64(&s7, 8);

    {
        let mut o = 0usize;
        let rd_f32_vec = |b: &[u8], o: &mut usize| -> Result<Vec<f32>, SaveError> {
            let l = u64::from_le_bytes(b[*o..*o + 8].try_into().unwrap()) as usize;
            *o += 8;
            let mut v = Vec::with_capacity(l);
            for i in 0..l {
                v.push(f32::from_le_bytes(b[*o + 4 * i..*o + 4 * i + 4].try_into().unwrap()));
            }
            *o += 4 * l;
            Ok(v)
        };
        let d_act = rd_f32_vec(&s6, &mut o)?;
        let d_gate = rd_f32_vec(&s6, &mut o)?;
        let d_out = rd_f32_vec(&s6, &mut o)?;
        if d_act.len() != nh || d_gate.len() != nh || d_out.len() != 256 {
            return Err(SaveError::RangeViolation);
        }
        exec.d_act = d_act;
        exec.d_gate = d_gate;
        exec.d_out = d_out;
        if o + 16 * nh > s6.len() {
            return Err(SaveError::Truncated);
        }
        for (i, a) in exec.age.iter_mut().enumerate() {
            *a = u32::from_le_bytes(s6[o + 4 * i..o + 4 * i + 4].try_into().unwrap());
        }
        o += 16 * nh;
        for (i, c) in exec.cooldown.iter_mut().enumerate() {
            *c = u32::from_le_bytes(s6[o + 4 * i..o + 4 * i + 4].try_into().unwrap()) as i32;
        }
        o += 4 * nh;
        for (i, m) in exec.mask_h.iter_mut().enumerate() {
            *m = s6[o + i] != 0;
        }
        o += nh;
        for (i, m) in exec.m_freq.iter_mut().enumerate() {
            *m = u32::from_le_bytes(s6[o + 4 * i..o + 4 * i + 4].try_into().unwrap()) as i32;
        }
        o += 4 * 256;
        exec.interrupts = rd_u64q(&s6, o)?;
        o += 8;
        if s6.len() < o + 48 {
            return Err(SaveError::Truncated);
        }
        exec.birth_limited_noops = rd_u64q(&s6, o)?;
        exec.wb_writes = rd_u64q(&s6, o + 8)?;
        exec.wb_changes = rd_u64q(&s6, o + 16)?;
        o += 24;
        let plen = rd_u64q(&s6, o)? as usize;
        if plen != 2 {
            return Err(SaveError::RangeViolation);
        }
        o += 8;
        exec.e_state_ema = f32::from_le_bytes(s6[o..o + 4].try_into().unwrap());
        exec.ce_decay_ema = f32::from_le_bytes(s6[o + 4..o + 8].try_into().unwrap());
        o += 8;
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
    for id in &present {
        if !CORE_SECTION_IDS.contains(id) {
            return Err(SaveError::UnknownSection);
        }
    }
    Ok((params, exec, meta))
}
