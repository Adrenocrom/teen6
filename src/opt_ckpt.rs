//! TEENVOPT — the Adam-optimizer SIDECAR (`.opt`), the W6 resume law's second half.
//!
//! Why this file exists: TEENV600 law 3 deliberately NEVER stores the optimizer state —
//! "moments never persisted ⇒ m = v = 0 after load" (README law 3, pinned by
//! tests/laws.rs `gpu_resume_from_save_gen_is_deterministic`). A resumed run therefore
//! lost (a) the Adam m/v moments, (b) the per-step ChaCha8 stream cursor (data-dependent,
//! NOT reconstructible from `n_tokens` — ideas.md S-2), and (c) the trained-tokens t /
//! schedule budget B pair the F-A1 schedule needs. This sidecar restores exactly those
//! three things beside every `--save`/`.snapN` artifact; the TEENV600 savefile itself is
//! untouched (law 3 + the section-id whitelist stay byte-identical).
//!
//! Wire contract (byte-exact, pinned by tests/opt_resume.rs + tests/laws.rs):
//!   `[MAGIC "TEENVOPT"]`, then 4 framed sections
//!   `[u32 id][u64 len][u32 0][u32 fnv1a32(body)][body]`, then a final
//!   `[u32 trailer = fnv1a32(everything before it)]` — the savefile's 20-byte section
//!   pattern with a DIFFERENT magic so the two files (adjacent on disk: `run.bin` and
//!   `run.bin.opt`) can never be confused; a `.opt` fed to a savefile loader refuses
//!   (BadMagic) and vice versa.
//!   Sections (each present EXACTLY once):
//!   id 1  header (40 B): u64 version = 1, u64 t (tokens trained so far),
//!         u64 budget B (0 = the F-A1 schedule is off), u64 nh, u64 slab.
//!   id 2  m body:    u64 len = 4·pc + then the f32 LE byte span (pc = param_count(nh)).
//!   id 3  v body:    same shape as id 2.
//!   id 4  stream body (48 B): u64 32 + the 8 key words LE (32 B) + u64 stream_pos.
//!   Exact total length: `196 + 8·pc` bytes (the closed form tests pin).
//!
//! Loader contract (the W3 discipline, imported wholesale): the load path is TOTAL over
//! `&[u8]` — for every byte string constructible, `load` returns `Ok(...)` or
//! `Err(OptError)`; it NEVER panics (no unchecked slice arithmetic, no unchecked adds —
//! a truncated sidecar is a clean `TrainFail::Load` → exit 3, never a crash). The W3
//! walk structure is mirrored exactly: trailer check first over the whole prefix, then
//! a checked 20-byte section walk over borrowed spans, per-section checksum over the
//! SAME span, then the section-level shape laws (ids/lengths/ranges).

use crate::u::fnv1a32;

pub const MAGIC: &[u8; 8] = b"TEENVOPT";

/// The lawful section-id set: {1, 2, 3, 4}, each exactly once, enforced by the loader.
pub const SECTION_IDS: [u32; 4] = [1, 2, 3, 4];

/// The restored-Adam payload + the schedule/stream cursor the driver resumes from:
/// `m`/`v` are the bit-exact f32 moments at save time, `t` the trained-token count
/// (== the savefile's `exec.n_tokens`, law-checked by the driver), `budget` the F-A1
/// schedule budget (0 = off), and `(key, stream_pos)` the byte-exact ChaCha8 stream
/// state the engine re-seats with `set_rng_mirror` (F-A2/S-2: the cursor is
/// data-dependent and must ride the sidecar, never be reconstructed).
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

/// THE total sidecar LENGTH closing form — mirrored line by line with the builder below
/// (the pin the tests walk): 8 B magic + section framing (id 1: 20 + 40; ids 2/3: each
/// 20 + 8 + 4·pc; id 4: 20 + 8 + 32 + 8) + the final 4-byte trailer.
/// 8 + 60 + 2·(28 + 4·pc) + 68 + 4 = 196 + 8·pc.
pub fn ckpt_len(pc: u64) -> u64 {
    8 + (20 + 40) + 2 * (20 + 8 + 4 * pc) + (20 + 8 + 32 + 8) + 4
}

/// Build the whole sidecar for the given restorable state. Every f32 leaves the host LE
/// (`to_le_bytes`) — the bit-exact transport read back by `f32::from_le_bytes`.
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
    // the closed form above = the exact final length: one allocation, no redoubling.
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

/// `put_f32_vec` as an owned builder (save() passes each vec exactly once).
fn put_f32_vec_out(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    put_f32_vec(&mut b, v);
    b
}

/// F-16 (1) — the one checked word read, the savefile shape imported locally (the
/// modules stay independent; re-implemented, NOT shared) so no loader code may ever
/// index an 8-byte word by hand. Err(Truncated) when the word does not sit inside `b`.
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
    // THE OUTER TRAILER CHECK first (savefile's discipline): the whole-file fnv1a32
    // over everything before the last 4 bytes must equal the last 4 bytes — the exact
    // arithmetic both modules share, so a `.opt` and a TEENV600 never cross-load.
    let trailer = u32::from_le_bytes([
        bytes[bytes.len() - 4],
        bytes[bytes.len() - 3],
        bytes[bytes.len() - 2],
        bytes[bytes.len() - 1],
    ]);
    if fnv1a32(&bytes[..bytes.len() - 4]) != trailer {
        return Err(OptError::Checksum);
    }
    // THE SPAN WALK (F-13 structure): sections become (id, body_range) over the BORROWED
    // input; every length add is checked (checked_add → RangeViolation on wrap, a body
    // past the walk end → Truncated), every checksum verified over the same borrowed
    // span the body will be parsed from.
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
    // THE ID SET LAW: exactly the ids {1, 2, 3, 4}, each present EXACTLY once —
    // unknown and duplicate ids are BadVersion (a shape this loader was never built
    // for must refuse, not guess).
    let mut present = sections.iter().map(|(i, _)| *i).collect::<Vec<u32>>();
    present.sort_unstable();
    present.dedup();
    if present != SECTION_IDS || present.len() != sections.len() {
        return Err(OptError::BadVersion);
    }

    let h1 = section_span(bytes, &sections, 1)?;
    // THE ALLOC-AFTER-PROOF LAW (F-36 shape): the 40-byte header is proven exact BEFORE
    // any word is read and long before anything is sized from it.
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
    // THE WIDTH/SHAPE LAWS (F-17/F-36): nh above the savefile ceiling can never run
    // (Params::new would die later — refuse FIRST, no allocation); slab 0 breaks the
    // nslab machinery, and a slab above u32::MAX would overflow the same unchecked
    // `(cols + slab − 1)` arithmetic the savefile's M.2 ceiling closes (the sidecar
    // mirror — every lawful writer emits a u32 slab). All RangeViolation, exactly
    // like the savefile's arms.
    if nh64 == 0 || nh64 > crate::savefile::MAX_LAWFUL_NH {
        return Err(OptError::RangeViolation);
    }
    if slab64 == 0 || slab64 > u32::MAX as u64 {
        return Err(OptError::RangeViolation);
    }
    let _nh = nh64 as usize;
    let _slab = slab64 as usize;

    // THE MOMENT VECTORS: [u64 words][f32 × words], LE; the spans are derived from the
    // HEADER's declared word count and checked against the body BEFORE the copy.
    let read_vec = |b: &[u8]| -> Result<Vec<f32>, OptError> {
        if b.len() < 8 {
            return Err(OptError::RangeViolation);
        }
        let l64 = rd_u64c(b, 0)?;
        // RangeViolation (not Truncated) for any shape where the declared span math
        // itself does not fit usize/the body — the savefile rd_f32_vec shape.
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
    // THE PAIR LAW: m and v are one Adam state — a shape where the two declare
    // different sizes is a StatePayload (the savefile's own name for
    // payload-vs-recorded-shape mismatch), not a silently wrong-armed resume.
    if m.len() != v.len() {
        return Err(OptError::StatePayload);
    }

    // THE STREAM SECTION: [u64 32][u32 × 8 LE][u64 stream_pos] = exactly 48 bytes;
    // a wrong-length body is the recorded-shape mismatch (StatePayload), the key
    // length word itself is RangeViolation — the same split the savefile uses for
    // its fixed-form payloads.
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
    // E.2/I.2 mirror-image: stream draws are indexed in u32 words — a checkpoint claiming a draw cursor ≥ 2^32 breaks the RNG-mirror reseating and must be refused (a lawful writer can never emit this — the cycle law keeps true_draws < 2^32).
    if stream_pos >= 1u64 << 32 {
        return Err(OptError::RangeViolation);
    }

    Ok(OptCkpt { t, budget, nh: _nh, slab: _slab, m, v, key, stream_pos })
}

/// F-13 — find a section's body as a borrowed span of the input; missing id →
/// Err (BadVersion), exactly like the savefile's span_of.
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
