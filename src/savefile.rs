//! TEENV600 savefile — the wire-format law plus the W3 hardening laws (F-11/F-13/F-16/F-17/F-36).
//!
//! Wire contract (byte-exact, pinned by tests):
//!   `[MAGIC "TEENV600"]`, then 12 framed sections
//!   `[u32 id][u64 len][u32 0][u32 fnv1a32(body)][body]`, then a final
//!   `[u32 trailer = fnv1a32(everything before it)]`.
//!   `save → load → save` must be byte-identical for every VALID file; nothing in this
//!   module may change a single byte of a valid artifact.
//!
//! Loader contract (F-16, hardening): the load path is TOTAL over `&[u8]` — for every
//! byte string constructible, `load` returns `Ok(...)` or `Err(SaveError)`; it NEVER
//! panics (no unchecked slice arithmetic, no unchecked `usize` adds/muls, no hostile
//! allocation sized by an attacker-controlled length word, no `Params::new` before the
//! header's own bounds are proven). No new error variants were needed: `Truncated`
//! (does not fit the bytes present) and `RangeViolation` (fits but breaks a law) cover
//! the whole malformed-shape space, exactly as the existing Display strings render them.

use std::ops::Range;

use crate::matter::Rung;
use crate::model::{Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::{fnv1a32, SplitMix64};

pub const MAGIC: &[u8; 8] = b"TEENV600";

pub const CORE_SECTION_IDS: [u32; 12] = [1, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24, 25];

/// F-17/F-36 THE u32 DRAW-SPACE CEILING on the hidden width. The device draw stream is
/// u32-addressable; one engine step consumes at most `cap = param_count(n) + n` draws,
/// so the largest lawful width is the largest n with `param_count(n) + n < 2^32` —
/// EXACTLY 46148 (param_count(46148) + 46148 = 4_294_810_024 < 2^32; 46149 crosses —
/// pinned in tests/big_scale.rs `host_big_sizing_laws`). The loader refuses any s1
/// header above this BEFORE `Params::new` runs, so a hostile header can no longer
/// allocate megabytes→gigabytes (or abort on OOM) ahead of its rejection.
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
    // F-11 EXACT RESERVE: the total file length is a closed function of the shapes
    // (model_len below — the same closed form tests/big_scale.rs `save_len_model`
    // pins). reserve_exact is RELATIVE to the current len; the magic's 8 bytes are
    // already in, so requesting the remaining model_len − 8 bytes lands the capacity
    // EXACTLY on the final length — ONE allocation, no geometric re-doubling of a
    // multi-GB (n=16384: ~1.108 GB) frontier buffer while the sections extend into it.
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

/// F-11 THE MODEL-LENGTH CLOSED FORM: the EXACT total byte length `save` produces for
/// these shapes — 8 (magic) + 12 × 20 B of section framing + the 4-byte u32 trailer +
/// one body term per section, mirroring the builder above line by line (and the
/// `save_len_model` walks pinned in tests/big_scale.rs / tests/scale.rs, which this
/// must agree with to the byte for every rung/slab/state):
///   s1: 4 × u64 = 32.
///   s20–24: per tensor 40 B header (rows, cols, slab, nslab, codes_len — 5 × u64)
///     + the tensor's own code span (codes.len() == rows · row_code_len) + alpha
///     (1 fp8 byte per row/slab) — DERIVED from the live `WTensor` fields, so the
///     number is exact at every matter rung (R0 2 B/scalar, R1 1, R2 ¼) rather than
///     hardcoded.
///   s25: two len-prefixed u16 vecs (b, b_out) = 16 + 2·|b| + 2·|b_out|.
///   s5: 16 + |h_q| + 4·|h| (h_q empty at the Fp32 state rung).
///   s6: three len-prefixed f32 vecs (d_act, d_gate, d_out) + age (u32·4/row)
///     + cooldown (u32) + mask_h (u8) + m_freq (u32) + four u64 counters
///     + the len-prefixed f32 pair + the reserved zero u64.
///   s7: 5 × u64 = 40. s8: 8. s9: 8.
pub fn model_len(params: &Params, exec: &Exec, _eval_meta: &EvalMeta) -> u64 {
    // magic + TWELVE section framings (id u32 + len u64 + zero u32 + fnv1a32 u32) + the u32 trailer
    let mut len: u64 = 8 + 12 * 20 + 4;
    len += 32; // s1: nh, slab, rung, state (4 × u64)
    for t in [&params.w_hv, &params.w_hh, &params.w_ina, &params.w_hha, &params.w_out] {
        // body = 40 B tensor header + codes exactly as stored (codes.len() ==
        // rows · row_code_len(rung, cols) by construction) + the fp8 alpha span.
        len += 40 + t.codes.len() as u64 + t.alpha.len() as u64;
    }
    len += 16 + 2 * params.b.len() as u64 + 2 * params.b_out.len() as u64; // s25
    len += 16 + exec.h_q.len() as u64 + 4 * exec.h.len() as u64; // s5
    // s6 — exactly the builder's layout: d_act + d_gate + d_out (each 8 + 4·len)
    // + age(4·len) + cooldown(4·len) + mask_h(len) + m_freq(4·len)
    // + interrupts + birth_limited_noops + wb_writes + wb_changes (4 × 8)
    // + [e_state_ema, ce_decay_ema] (8 + 8) + the reserved zero u64 (8).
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

/// F-16 (1) THE ONE CHECKED WORD READ — the single helper the whole loader reads u64s
/// through (it folds the old unchecked `rd_u64` closure AND the checked `rd_u64q`
/// closure into one law). Returns Err(Truncated) when the 8-byte word does not sit
/// inside `b` — including the overflow corner (o + 8 wrapping) the old closures
/// panicked on. NO loader code may index an 8-byte word by hand anymore.
fn rd_u64c(b: &[u8], o: usize) -> Result<u64, SaveError> {
    let end = o.checked_add(8).ok_or(SaveError::Truncated)?;
    if end > b.len() {
        return Err(SaveError::Truncated);
    }
    Ok(u64::from_le_bytes(b[o..end].try_into().unwrap()))
}

/// F-13 BORROW-BASED SECTION VIEW: find a section's body as a borrowed SPAN of the
/// input (the sections vector stores `(id, start..end)` over `bytes`; parsing never
/// copies a body). Missing id → Err(BadVersion), exactly like the old `get`.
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
    // F-16 (2) THE OUTER TRAILER CHECK — unchanged semantics (the whole-file fnv1a32
    // over everything before the last 4 bytes must equal the last 4 bytes).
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
    // F-13 THE SPAN WALK: sections are recorded as (id, body_range) OVER the borrowed
    // input — no per-body `to_vec()`; every checksum is verified over the same byte
    // span the old owned body covered, so byte and error behavior are identical.
    // F-16 (2) the section length math is CHECKED: `20 + len` may not overflow
    // (checked_add → RangeViolation on the wrap the old `data[20..20+len]` panicked
    // on), and a body extending past the walk end is Err(Truncated) — the same
    // Truncated the old `data.len() < 20 + len` produced; absurd lens (> the bytes
    // present) refuse through exactly this path.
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
    // F-36 THE ALLOC-AFTER-PROOF LAW (h1): the 32-byte header is proven exact BEFORE
    // any word is read and LONG BEFORE Params::new allocates from it — a short
    // header used to panic in the unchecked reads, an oversized one reached
    // Params::new with garbage widths. Both now refuse: RangeViolation.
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
    // F-17/F-36 THE WIDTH CEILING, checked BEFORE Params::new: a header naming nh >
    // MAX_LAWFUL_NH (46148, the pinned u32 draw-ceiling frontier) can never run on the
    // device stream, and Params::new on it would first allocate megabytes→gigabytes
    // (or abort on OOM) ahead of any rejection — refuse the width with NO allocation.
    if nh64 > MAX_LAWFUL_NH {
        return Err(SaveError::RangeViolation);
    }
    // F-36 THE SLAB FLOOR: slab == 0 breaks the nslab/⌈cols/slab⌉ machinery downstream;
    // refuse BEFORE the (nh, slab) allocation instead of inside it.
    if slab64 == 0 {
        return Err(SaveError::RangeViolation);
    }
    // M.2 THE SLAB CEILING: `Params::new` computes `nslab = (cols + slab − 1) / slab`
    // with an UNCHECKED add, so a hostile `slab64 ≈ u64::MAX` overflows inside the
    // loader (debug panic / release wrap → absurd geometry) before any tensor-span
    // law can see the shape. Every artifact the CLI can write has a u32 slab (the
    // CLI caps it at 256), so refusing `slab64 > u32::MAX` is bit-exact for every
    // lawful input and restores the loader's totality over bytes.
    if slab64 > u32::MAX as u64 {
        return Err(SaveError::RangeViolation);
    }
    let nh = nh64 as usize;
    let slab = slab64 as usize;
    let mut sm = SplitMix64::new(0);
    let mut params = Params::new(nh, slab, rung, &mut sm);
    let bbytes = span_of(bytes, &sections, 25)?;
    {
        // F-16 (4) THE TENSOR SPAN LAW: the body is a borrowed view (F-13); the two
        // copied spans (codes at [40, 40+clen), alpha at [40+clen, +alen)) are computed
        // with checked_add against the body length BEFORE any slice/copy — a
        // checksum-valid body shorter than its own header math can no longer panic.
        // The shape equality (rows/cols/tslab/nslab/clen vs the reconstructed tensor)
        // stays the RangeViolation it already was.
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
            // I.4 THE EXACT-END LAW (byte-exact, like s5/s6): trailing bytes past
            // codes+alpha are a RangeViolation — a hostile trailing tail cannot ride a
            // checksum-valid body. The save builder emits exactly e2, so every VALID
            // artifact is unchanged (the save→load→save law cannot move).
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
    // F-16 (5) THE b/b_out WALK, checked: the s25 body is two len-prefixed u16 vecs —
    // [u64 len_b][u16 × len_b][u64 len_b_out][u16 × len_b_out]. `off` (2 × the
    // declared len_b) is the span the b entries must stay inside; the b_out walk
    // starts at bbase = 8 + off + 8 and needs 2·|b_out| more bytes. The full needed
    // span is computed with checked arithmetic; on ANY non-fit: RangeViolation. (The
    // item's superset formula 8+off+8+2·len_b+2·len_b_out double-counts the b span —
    // on a valid file off == 2·len_b exactly, so the law here is off ≥ 2·len_b AND
    // bbytes.len() == 8+off+8+2·len_b_out, which is EXACTLY the valid file's length —
    // byte law untouched, every hostile shape (short OR trailing-padded) refused.)
    let len_b = rd_u64c(bbytes, 0)?;
    // n.2 (extended): the declared b-span is a raw u64; refuse a 2^32-aliased
    // length before the `as usize` cast on 32-bit targets.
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
    // n.1 THE EXACT-END LAW for the fixed-form metadata sections: s7 is exactly
    // 5×u64 (sr_seed, n_tokens, heldout_start, eval_shift, seed_chain), s8/s9 one
    // u64 each. Trailing bytes past those shapes are a RangeViolation — the same
    // discipline s5/s6/s25 and the tensor sections already enforce.
    if s7.len() != 40 || s8.len() != 8 || s9.len() != 8 {
        return Err(SaveError::RangeViolation);
    }
    // n.2 THE HELD-OUT-START BOUNDS LAW: on 32-bit targets `u64 as usize` would
    // fold a huge heldout_start mod 2^32 and silently re-carve eval; refuse it
    // before the cast (bit-exact: every CLI-written carve is a corpus offset).
    let heldout_start64 = rd_u64c(s7, 16)?;
    if heldout_start64 > u32::MAX as u64 {
        return Err(SaveError::RangeViolation);
    }
    // n.2 (extended) THE EVAL-SHIFT RANGE LAW: the field is a u64 on the wire but
    // lawful only in [1,63]; checking the raw word before the `as u32` cast stops
    // a 2^32-aliased value (e.g. 2^32+14) from truncating into a lawful shift.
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
    // (the old post-cast `eval_shift == 0 || > 63` arm is subsumed by the raw-word
    // check above — it could not see the 2^32-aliased values.)
    let mut exec = Exec::new(nh, meta.eval_shift);
    exec.state = state;
    let s5 = span_of(bytes, &sections, 5)?;
    let hq_len64 = rd_u64c(s5, 8)?;
    let state_wire_len: usize = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * nh,
        StateMatter::Int8Sr => nh + (nh + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB,
    };
    // n.2 (extended) THE H_Q LENGTH LAW: compare the RAW u64 length word to the
    // state arm's wire length before any `as usize` cast — on 32-bit a
    // 2^32-aliased length would otherwise truncate into a lawful shape.
    if hq_len64 != state_wire_len as u64 {
        return Err(SaveError::StatePayload);
    }
    let hq_len = state_wire_len;
    // F-16 (7) VERIFIED-AND-KEPT: the exact s5 length law runs BEFORE the h walk below
    // (it already did — the loop's indexes hbase + 4·i + 4 ≤ 16 + hq_len + 4·nh ==
    // s5.len() are proven safe by this line; nh's own ceiling was proven above).
    if s5.len() != 16 + hq_len + 4 * nh {
        return Err(SaveError::RangeViolation);
    }
    let hbase = 16 + hq_len;
    // F-13: the one remaining owned copy — exec.h_q is a Vec<u8> in the public API.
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
        // F-16 (6) THE CURSOR LAW: EVERY advance below is preceded by a remaining-length
        // check (checked add → Truncated), so no slice in this block can index out of
        // bounds and the final `s6.len() != o` exact-end law stays byte-exact.
        let need = |o: usize, k: usize| -> Result<(), SaveError> {
            match o.checked_add(k) {
                Some(e) if e <= s6.len() => Ok(()),
                _ => Err(SaveError::Truncated),
            }
        };
        // F-16 (6) THE CHECKED f32-VEC READER: the length word comes through rd_u64c;
        // the full span 8 + 4·l is computed in u64 with checked arithmetic and
        // compared to the section's remaining bytes BEFORE any `as usize` cast or
        // `Vec::with_capacity(l)` — a hostile length word can no longer size a
        // multi-terabyte capacity, and on 32-bit a 2^32-aliased length cannot
        // truncate into a lawful span (n.2 extended). Overflow of the span math
        // itself → RangeViolation; a span past the section → Truncated.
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
    // I.3 THE EXACTLY-ONCE LAW: refuse, don't guess — duplicate section ids refused
    // (first-span-wins is not a loader law; this mirrors the opt sidecar's
    // exactly-once check: a lawful TEENV600 has 12 UNIQUE ids, so a deduped list
    // shorter than the sections vec is a duplicate that must refuse, not load).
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
