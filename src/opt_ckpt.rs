
use crate::u::fnv1a32;

pub const MAGIC: &[u8; 8] = b"TEENVOPT";

pub const SECTION_IDS: [u32; 4] = [1, 2, 3, 4];

pub struct OptCkpt {
    pub t: u64,
    pub budget: u64,
    pub nh: usize,
    pub slab: usize,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub key: [u32; 8],
    pub stream_pos: u64,
}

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
                write!(f, "opt sidecar: state payload length wrong for the recorded header")
            }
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

pub fn ckpt_len(pc: u64) -> u64 {
    8 + (20 + 40) + 2 * (20 + 8 + 4 * pc) + (20 + 8 + 32 + 8) + 4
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
) -> Vec<u8> {
    let mut out = Vec::new();
    out.reserve_exact(ckpt_len(m.len() as u64) as usize);
    out.extend_from_slice(MAGIC);

    let mut h1 = Vec::new();
    put_u64(&mut h1, 1); // version
    put_u64(&mut h1, t);
    put_u64(&mut h1, budget);
    put_u64(&mut h1, nh as u64);
    put_u64(&mut h1, slab as u64);
    section(&mut out, 1, &h1);

    section(&mut out, 2, &put_f32_vec_out(m));
    section(&mut out, 3, &put_f32_vec_out(v));

    let mut s4 = Vec::new();
    put_u64(&mut s4, 32);
    for k in key {
        put_u32(&mut s4, k);
    }
    put_u64(&mut s4, stream_pos);
    section(&mut out, 4, &s4);

    let cs = fnv1a32(&out);
    out.extend_from_slice(&cs.to_le_bytes());
    out
}

fn put_f32_vec_out(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    put_f32_vec(&mut b, v);
    b
}

fn rd_u64c(b: &[u8], o: usize) -> Result<u64, OptError> {
    let end = o.checked_add(8).ok_or(OptError::Truncated)?;
    if end > b.len() {
        return Err(OptError::Truncated);
    }
    Ok(u64::from_le_bytes(b[o..end].try_into().unwrap()))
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
    let mut present = sections.iter().map(|(i, _)| *i).collect::<Vec<u32>>();
    present.sort_unstable();
    present.dedup();
    if present != SECTION_IDS || present.len() != sections.len() {
        return Err(OptError::BadVersion);
    }

    let h1 = section_span(bytes, &sections, 1)?;
    if h1.len() != 40 {
        return Err(OptError::RangeViolation);
    }
    let version = rd_u64c(h1, 0)?;
    if version != 1 {
        return Err(OptError::BadVersion);
    }
    let t = rd_u64c(h1, 8)?;
    let budget = rd_u64c(h1, 16)?;
    let nh64 = rd_u64c(h1, 24)?;
    let slab64 = rd_u64c(h1, 32)?;
    if nh64 == 0 || nh64 > crate::savefile::MAX_LAWFUL_NH {
        return Err(OptError::RangeViolation);
    }
    if slab64 == 0 || slab64 > u32::MAX as u64 {
        return Err(OptError::RangeViolation);
    }
    let _nh = nh64 as usize;
    let _slab = slab64 as usize;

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
    let m = read_vec(section_span(bytes, &sections, 2)?)?;
    let v = read_vec(section_span(bytes, &sections, 3)?)?;
    if m.len() != v.len() {
        return Err(OptError::StatePayload);
    }

    let s4 = section_span(bytes, &sections, 4)?;
    if s4.len() != 48 {
        return Err(OptError::StatePayload);
    }
    if rd_u64c(s4, 0)? != 32 {
        return Err(OptError::RangeViolation);
    }
    let mut key = [0u32; 8];
    for (i, k) in key.iter_mut().enumerate() {
        *k = u32::from_le_bytes(
            s4[8 + 4 * i..8 + 4 * i + 4].try_into().unwrap(),
        );
    }
    let stream_pos = rd_u64c(s4, 40)?;
    if stream_pos >= 1u64 << 32 {
        return Err(OptError::RangeViolation);
    }

    Ok(OptCkpt { t, budget, nh: _nh, slab: _slab, m, v, key, stream_pos })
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
