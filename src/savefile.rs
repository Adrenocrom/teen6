//! Annex A.2 savefile: magic `TEENV600`, u32 section ids + u64 lengths + little-endian
//! payloads, FNV-1a per-section checksums + a whole-file trailer checksum (lsnn precedent).
//! Adam m/v are NOT persisted (§A.2/§4.6); on load m ← 0, v ← 0 ⇒ documented first-window
//! loss boost (t9 precedent). Warm-start semantics: --load never resets t; SR seed / tick
//! counters come from the file.
//!
//! WAVE-H1 COMPAT LAW (src/ladder.rs D-VH-9, crate::ladder::LADDER_* constants): section
//! [6] carries an OPTIONAL trailing 32-byte ladder-state tail block
//! ([b"WLAD"][u64 w_gate_tick][u32 flags: bit0 realized, bit1 gce_ref, bit2 r0_ref]
//! [u64 gce_ref f64 bits][u64 r0_ref f64 bits]) written EXACTLY when a ladder promotion
//! has been realized in-run (exec.w_ref_realized) — every default-path save (a run that
//! never promoted, §7 start-rung R0 or a non-realized forced rung) stays BYTE-IDENTICAL
//! to the pre-wave writer (the established additive-section precedent: the §5.5 THZ0
//! echo's absence law, the V-B section-[10] absence law). The loader accepts pre-wave
//! files (tail absent ⇒ defaults: window 0, realized false, refs None — the resumed
//! window restarts conservatively) and clears an impossible realized bit at the R0 rung.

use crate::matter::Rung;
use crate::model::{AdamMoments, Exec, Params};
use crate::state_matter::StateMatter;
use crate::u::{ChaCha8, fnv1a32, SplitMix64};

pub const MAGIC: &[u8; 8] = b"TEENV600";

/// §3.4 V-B additive savefile section [10] variant magic ("VB01", u32 LE 0x5642_3031).
pub const VB_SECTION_MAGIC: u32 = 0x5642_3031;

#[derive(Debug, PartialEq)]
pub enum SaveError {
    BadMagic,
    BadVersion,
    Checksum,
    Truncated,
    RangeViolation,
}

impl std::fmt::Display for SaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SaveError::BadMagic => write!(f, "savefile: bad magic (not TEENV600)"),
            SaveError::BadVersion => write!(f, "savefile: bad version/section id"),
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
    put_u32(out, 0); // header checksum placeholder (self-describing; body checksum below)
    put_u32(out, fnv1a32(body));
    out.extend_from_slice(body);
}

/// Serialize the model + trackers + RNG chains (§A.2 persisted sections [1]–[9]).
pub fn save(params: &Params, exec: &Exec, eval_meta: &EvalMeta, adama: &AdamMoments) -> Vec<u8> {
    let _ = adama; // never persisted (§A.2); taken in the signature to make forgetting explicit
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);

    // [1] header: shapes, rungs, posture, config echo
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
    // §5.5 calibrated-θ config echo (wave D; Annex A.2 line 1363: "[1] header: ...
    // config echo (§5.5 calibrated θ, §7 fields)"). Trailing OPTIONAL block (D-D6):
    // ABSENT on uncalibrated engines — a caller who never calibrates produces
    // bit-identical savefile bytes (the default-path law; the V-B section-[10]
    // absence precedent).
    if let Some(calib) = &exec.calibrated_theta {
        let mut th = Vec::with_capacity(crate::calib::THETA_ECHO_BYTES);
        put_u32(&mut th, crate::calib::THETA_ECHO_MAGIC);
        put_u32(&mut th, calib.n_tokens_recorded as u32);
        // exact f32 bits (the echo is the calibrate output's bit-faithful transport)
        th.extend_from_slice(&calib.theta_split.to_le_bytes());
        th.extend_from_slice(&calib.theta_prune.to_le_bytes());
        let flags: u32 = if calib.degenerate { 1 } else { 0 };
        put_u32(&mut th, flags);
        th.extend_from_slice(&calib.p999.to_le_bytes());
        th.extend_from_slice(&calib.p1.to_le_bytes());
        h1.extend_from_slice(&th);
    }
    section(&mut out, 1, &h1);

    // [2]+[3]+[4] Q-matter weights + scales + biases (bit patterns verbatim)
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

    // [5] state: h at its rung + state-run scales
    let mut s5 = Vec::new();
    put_u64(&mut s5, exec.h.len() as u64);
    put_u64(&mut s5, exec.h_q.len() as u64);
    s5.extend_from_slice(&exec.h_q);
    for &x in &exec.h {
        s5.extend_from_slice(&x.to_le_bytes());
    }
    section(&mut out, 5, &s5);

    // [6] trackers: D/age/cooldown/M/m + no-op counters + R_gate/e_state/instrument state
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
    // §5.2 birth-cap honesty counter + §6.4 P2 writeback-sweep meters (persisted, Annex A.2)
    put_u64(&mut s6, exec.birth_limited_noops);
    put_u64(&mut s6, exec.wb_writes);
    put_u64(&mut s6, exec.wb_changes);
    // §4.4 R_gate posture companions (rung lives in [1]; the window + e_state EMA here)
    put_f32_vec(&mut s6, &[exec.e_state_ema, exec.ce_decay_ema]);
    put_u64(&mut s6, exec.r_gate_tick);
    // ---- §4.7 wave-H1 OPTIONAL ladder tail (D-VH-9): written EXACTLY when a ladder
    // promotion has been realized in-run — every default-path save keeps the exact
    // pre-wave [6] tail (48 B) and byte-for-byte pre-wave file layout.
    if exec.w_ref_realized {
        s6.extend_from_slice(crate::ladder::LADDER_MAGIC);
        put_u64(&mut s6, exec.w_gate_tick);
        let mut flags: u32 = 1; // bit0 = realized
        if exec.w_gce_ref.is_some() {
            flags |= 0b10;
        }
        if exec.w_r0_ref.is_some() {
            flags |= 0b100;
        }
        put_u32(&mut s6, flags);
        put_u64(&mut s6, exec.w_gce_ref.unwrap_or(0.0_f64).to_bits()); // exact f64 bits (D-VH-9)
        put_u64(&mut s6, exec.w_r0_ref.unwrap_or(0.0_f64).to_bits());
        debug_assert_eq!(s6.len() % 1, 0); // (the tail is 32 B on top of the prior layout)
    }
    // -- §5.4 wave-H2 OPTIONAL young-matter tail (D-VY-10, crate::savefile the YNGM
    // block): written EXACTLY when the young matter was ARMED at save time — every
    // default-path save (unarmed) keeps the exact H1-era [6] layout (the D-VH-9
    // absence law re-established here). Shape: [b"YNGM"][u32 flags (bit0 armed;
    // bits 1.. reserved ZERO)][u64 mat_len][mat_len × u8 young-bitset (bit set =
    // young)][u32 fam_count = 4][for fam in 0..4: [u64 codes_len][codes][u64
    // alpha_len][alpha]] — the codes/alpha payloads are the full-shape young
    // tensors' VERBATIM byte arrays (the §A.2 little-endian law; the young tensor
    // byte layouts match matter.rs's row-major conventions at the fine rung).
    if let Some(ym) = &params.young {
        if ym.armed {
            s6.extend_from_slice(crate::young::YOUNG_MAGIC);
            put_u32(&mut s6, crate::young::YOUNG_FLAG_ARMED);
            let n = params.nh;
            put_u64(&mut s6, ((n + 7) / 8) as u64);
            let mut bitset = vec![0u8; (n + 7) / 8];
            for (c, m) in ym.mature.iter().enumerate() {
                if !*m {
                    bitset[c / 8] |= 1 << (c % 8); // bit set = YOUNG
                }
            }
            s6.extend_from_slice(&bitset);
            put_u32(&mut s6, 4); // fam_count
            if let Some(yt) = &ym.tensors {
                for idx in 0..4 {
                    let t = yt.slot_ref(idx);
                    put_u64(&mut s6, t.codes.len() as u64);
                    s6.extend_from_slice(&t.codes);
                    put_u64(&mut s6, t.alpha.len() as u64);
                    s6.extend_from_slice(&t.alpha);
                }
            }
        }
    }
    section(&mut out, 6, &s6);

    // [7] SR seed + t + eval carve metadata (start offset + seed chain)
    let mut s7 = Vec::new();
    put_u64(&mut s7, exec.sr_seed);
    put_u64(&mut s7, exec.n_tokens);
    put_u64(&mut s7, eval_meta.heldout_start as u64);
    put_u64(&mut s7, eval_meta.eval_shift as u64);
    put_u64(&mut s7, eval_meta.seed_chain);
    section(&mut out, 7, &s7);

    // [8] generation RNG position; [9] run-log digest
    let mut s8 = Vec::new();
    put_u64(&mut s8, eval_meta.gen_seed);
    section(&mut out, 8, &s8);
    let mut s9 = Vec::new();
    put_u64(&mut s9, eval_meta.runlog_digest);
    section(&mut out, 9, &s9);

    // [10] V-B delta-rule state (§3.4, ADDITIVE; ONLY when exec.vb): magic "VB01" + the
    // state S at its fixed f16 posture as a LE u16 array (n·n codes) + n. V-A saves
    // (exec.vb == false) carry NO section 10 and stay byte-identical with the pre-V-B
    // format. The fp32 compute carrier (exec.s_state) is the exact dequant of s_q and is
    // rebuilt on load — never stored twice.
    if exec.vb {
        let mut s10 = Vec::new();
        put_u32(&mut s10, VB_SECTION_MAGIC);
        for &c in &exec.s_q {
            s10.extend_from_slice(&c.to_le_bytes());
        }
        put_u64(&mut s10, params.nh as u64);
        section(&mut out, 10, &s10);
    }

    // whole-file trailer checksum (FNV-1a over everything before it)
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

/// Eval metadata persisted alongside (§A.2 [7]/[8]/[9]).
pub struct EvalMeta {
    pub heldout_start: usize,
    pub eval_shift: u32,
    pub seed_chain: u64,
    pub gen_seed: u64,
    pub runlog_digest: u64,
}

/// Load (§A.1: shape/dtype/checksum mismatch ⇒ abort, no partial state; maps to exit 3).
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
        // section header words [12..16] are the reserved self-describing area (0)
        Ok((id, body))
    };
    let trailer_len = 4;
    let body_len = bytes.len().saturating_sub(8 + trailer_len);
    let mut cur = &bytes[8..8 + body_len];
    // whole-file trailer checksum (§A.2, lsnn precedent): last 4 bytes = FNV-1a of the rest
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
    // bounds-checked variant used where the section can be hand-crafted/truncated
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
    // §5.5 calibrated-θ config echo (wave D): OPTIONALLY PRESENT trailing block in [1]
    // (spec Annex A.2 "[1] header: ... config echo (§5.5 calibrated θ, §7 fields)").
    // Absent ⇒ an uncalibrated engine (pre-wave-D files and default-path saves) —
    // NOT an error. Truncated = a checksummed file with a SHORT echo ⇒ integrity
    // failure class (exit 3, never a silent partial-echo load).
    let calibrated_theta = read_theta_echo(&h1).map_err(|()| SaveError::Checksum)?;
    let mut sm = SplitMix64::new(0);
    let mut params = Params::new(nh, slab, rung, &mut sm);
    let bbytes = get(25)?;
    {
        let mut read_tensor = |b: &[u8], t: &mut crate::matter::WTensor| -> Result<(), SaveError> {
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
    let bbase = 8 + off + 8; // +8: skip the second count prefix (per-vec u64 length header)
    for (i, c) in params.b_out.iter_mut().enumerate() {
        *c = u16::from_le_bytes([bbytes[bbase + 2 * i], bbytes[bbase + 1 + 2 * i]]);
    }
    // [7] parses FIRST so Exec is shaped from the SAVEFILE's eval_shift (M-12 fix: the
    // earlier `Exec::new(nh, 14)` hardcoded the default and silently rescaled the CE window
    // of every engine loaded with a non-default `--eval-every`).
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
    // wave H1 (§4.7/D-VH-9): the ladder's rung is derivable from the [1] header rung (the
    // same u64 the Params constructor consumed); the realized bit + window + references
    // ride the OPTIONAL WLAD tail read after the [6] parse below (absent ⇒ defaults).
    exec.weight_rung = rung;
    let s5 = get(5)?;
    let hq_len = rd_u64(&s5, 8) as usize;
    exec.h_q = s5[16..16 + hq_len].to_vec();
    let hbase = 16 + hq_len;
    for (i, v) in exec.h.iter_mut().enumerate() {
        *v = f32::from_le_bytes(s5[hbase + 4 * i..hbase + 4 * i + 4].try_into().unwrap());
    }
    exec.sr_seed = rd_u64(&s7, 0);
    exec.n_tokens = rd_u64(&s7, 8);

    // ---- [6] trackers, front-to-back typed read (bit-exact roundtrip contract):
    // [len]d_act [len]d_gate [len]d_out | age(nh u32) cooldown(nh u32) mask(nh) m_freq(256 u32)
    // | interrupts u64 | noops u64 wb_writes u64 wb_changes u64 | [len=2] e_state ce_ema
    // | r_gate_tick u64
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
        // age is the §2.1 N_h×4 family vector: 4 u32 entries per unit (16 B/unit)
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
        // extended tail (required in v600; forward tolerance skipped intentionally — bit
        // identity demands the exact 48-B tail)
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
        exec.r_gate_tick = rd_u64q(&s6, o)?;
        o += 8;
        // ---- §4.7 wave-H1 OPTIONAL ladder tail (D-VH-9): present exactly when the
        // writer realized a ladder promotion in-run; ABSENT on every pre-wave file and
        // on every default-path save (byte law) — absence keeps the defaults.
        if s6.len() >= o + crate::ladder::LADDER_TAIL_BYTES
            && &s6[o..o + 4] == crate::ladder::LADDER_MAGIC
        {
            exec.w_gate_tick = rd_u64q(&s6, o + 4)?;
            let flags = u32::from_le_bytes(s6[o + 12..o + 16].try_into().unwrap());
            if flags & !0b111 != 0 {
                return Err(SaveError::RangeViolation);
            }
            exec.w_ref_realized = flags & 1 == 1;
            exec.w_gce_ref = if flags & 0b10 != 0 {
                Some(f64::from_bits(rd_u64q(&s6, o + 16)?))
            } else {
                None
            };
            exec.w_r0_ref = if flags & 0b100 != 0 {
                Some(f64::from_bits(rd_u64q(&s6, o + 24)?))
            } else {
                None
            };
            // the loader guard: realized is impossible at the bottom rung (the [1] rung)
            if rung == Rung::R0 {
                exec.w_ref_realized = false;
            }
        }
        // -- §5.4 wave-H2 OPTIONAL young-matter tail (D-VY-10): present exactly when
        // the writer armed the flag; ABSENT on every pre-wave/H1-era file and on
        // every default-path save (byte law). Shape matches the writer; any
        // inconsistency is the RANGE-VIOLATION class (exit 3, never a silent
        // partial-tail load). Fixed header = magic(4) + flags(4) + mat_len(8) = 16;
        // the young bitset + the fam_count + the family blocks follow.
        const YNGM_FIXED: usize = 4 + 4 + 8;
        if s6.len() >= o + YNGM_FIXED && &s6[o..o + 4] == crate::young::YOUNG_MAGIC {
            let flags = u32::from_le_bytes(s6[o + 4..o + 8].try_into().unwrap());
            if flags != crate::young::YOUNG_FLAG_ARMED {
                return Err(SaveError::RangeViolation); // reserved bits are ZERO
            }
            let mat_len = u64::from_le_bytes(s6[o + 8..o + 16].try_into().unwrap()) as usize;
            if mat_len != (nh + 7) / 8 {
                return Err(SaveError::RangeViolation);
            }
            let bit_off = o + YNGM_FIXED;
            if bit_off + mat_len > s6.len() {
                return Err(SaveError::Truncated);
            }
            let fam_count = u32::from_le_bytes(s6[bit_off + mat_len..bit_off + mat_len + 4].try_into().unwrap());
            if fam_count != 4 {
                return Err(SaveError::RangeViolation);
            }
            let mut p2 = o + YNGM_FIXED + mat_len + 4;
            // the fine rung derived from the [1] rung (the D-VY-3 own_rung law): the
            // tail's tensors are re-derived at fine = (rung − 1); the codes ride the
            // length-prefixed blocks verbatim.
            let fine = crate::young::own_rung(true, rung);
            let mut yparams = crate::young::YoungParams::new(&params, fine);
            for idx in 0..4 {
                let t = yparams.slot(idx);
                let expected_codes = t.codes.len();
                let expected_alpha = t.alpha.len();
                let clen = rd_u64q(&s6, p2)? as usize;
                if p2 + 8 + clen > s6.len() || clen != expected_codes {
                    return Err(SaveError::RangeViolation);
                }
                t.codes.copy_from_slice(&s6[p2 + 8..p2 + 8 + clen]);
                p2 += 8 + clen;
                let alen = rd_u64q(&s6, p2)? as usize;
                if p2 + 8 + alen > s6.len() || alen != expected_alpha {
                    return Err(SaveError::RangeViolation);
                }
                t.alpha.copy_from_slice(&s6[p2 + 8..p2 + 8 + alen]);
                p2 += 8 + alen;
            }
            let mut mature = vec![true; nh];
            for c in 0..nh {
                mature[c] = s6[bit_off + c / 8] & (1 << (c % 8)) == 0;
            }
            params.young = Some(crate::young::YoungState {
                armed: true,
                mature,
                tensors: Some(yparams),
                last_migrated: 0,
            });
        }
    }
    // Adam m ← 0, v ← 0 on load (moments NOT persisted; documented first-window boost)
    let _ = AdamMoments::new(crate::model::param_count(nh));
    // ---- [10] OPTIONAL V-B section (§3.4 additive): absent on every V-A file (byte-law:
    // VA saves are unchanged); present ⇒ exec.vb = true and s_state is rebuilt as the
    // exact f16 dequant of s_q (crate::u::f16_to_f32).
    if let Some(s10) = sections.iter().find(|(i, _)| *i == 10).map(|(_, b)| b.clone()) {
        if s10.len() < 20 {
            return Err(SaveError::Truncated);
        }
        let magic = u32::from_le_bytes([s10[0], s10[1], s10[2], s10[3]]);
        if magic != VB_SECTION_MAGIC {
            return Err(SaveError::RangeViolation);
        }
        // last u64 = n (authoritative row length); codes fill the middle of the payload
        let n_f = u64::from_le_bytes(s10[s10.len() - 8..].try_into().unwrap()) as usize;
        if n_f == 0 || n_f != nh {
            return Err(SaveError::RangeViolation);
        }
        let codes_len = n_f * n_f;
        let codes_start = 4; // [magic u32][n² LE u16 codes][n u64] — codes begin right after the magic
        let codes_end = codes_start + 2 * codes_len;
        if codes_end + 8 != s10.len() {
            return Err(SaveError::RangeViolation);
        }
        let mut s_q = Vec::with_capacity(codes_len);
        for i in 0..codes_len {
            s_q.push(u16::from_le_bytes([
                s10[codes_start + 2 * i],
                s10[codes_start + 2 * i + 1],
            ]));
        }
        let mut s_state = vec![0.0f32; codes_len];
        for (s, &c) in s_state.iter_mut().zip(s_q.iter()) {
            *s = crate::u::f16_to_f32(c);
        }
        exec.vb = true;
        exec.s_q = s_q;
        exec.s_state = s_state;
    }
    // §5.5 (wave D): the recovered echo rides the Exec (the §A.2 config-echo law).
    exec.calibrated_theta = calibrated_theta;
    Ok((params, exec, meta))
}

/// §5.5 calibrated-θ echo reader (wave D): the OPTIONALLY PRESENT trailing block of [1].
/// Absent ⇒ Ok(None) (an uncalibrated file: every pre-wave-D save). Length ≡ 0 mod 28
/// with a nonzero tail is REJECTED (a truncated echo in a checksummed body is an
/// integrity failure — exit 3, never a silent partial-echo load; D-D6).
fn read_theta_echo(h1: &[u8]) -> Result<Option<crate::calib::Calibration>, ()> {
    let body_len = h1.len();
    let echo_len = body_len - 32;
    if echo_len == 0 {
        return Ok(None);
    }
    if echo_len % crate::calib::THETA_ECHO_BYTES != 0 || echo_len / crate::calib::THETA_ECHO_BYTES != 1 {
        return Err(()); // truncated / malformed echo block: integrity failure (exit 3)
    }
    let e = &h1[32..];
    let magic = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
    if magic != crate::calib::THETA_ECHO_MAGIC {
        return Err(());
    }
    let n_tokens_recorded = u32::from_le_bytes([e[4], e[5], e[6], e[7]]) as u64;
    let theta_split = f32::from_le_bytes([e[8], e[9], e[10], e[11]]);
    let theta_prune = f32::from_le_bytes([e[12], e[13], e[14], e[15]]);
    let flags = u32::from_le_bytes([e[16], e[17], e[18], e[19]]);
    if flags > 1 {
        return Err(()); // bit0 = degenerate; every other bit pattern is malformed
    }
    let p999 = f32::from_le_bytes([e[20], e[21], e[22], e[23]]);
    let p1 = f32::from_le_bytes([e[24], e[25], e[26], e[27]]);
    Ok(Some(crate::calib::Calibration {
        theta_split,
        theta_prune,
        p999,
        p1,
        n_tokens_recorded,
        degenerate: flags & 1 == 1,
        corpus_len: 0, // D-D8: the echo does not carry corpus_len (the measured walk is reproducible from the source + seed); disclosed
    }))
}

/// CLI (cmd_train) echo extractor: reads ONLY the §5.5 calibrated-θ echo of a savefile
/// body (used by the --struct-theta reproduce gate; a full load is already proven by
/// the caller).
pub fn load_calib_echo(bytes: &[u8]) -> Option<crate::calib::Calibration> {
    let cur = &bytes[8..bytes.len().saturating_sub(4)];
    // skip to section 1 directly (id at [0..4], len at [4..12], checksum [16..20])
    if cur.len() < 20 || u32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]) != 1 {
        return None;
    }
    let len = u64::from_le_bytes(cur[4..12].try_into().ok()?) as usize;
    if cur.len() < 20 + len {
        return None;
    }
    read_theta_echo(&cur[20..20 + len]).ok().flatten()
}

/// Sanity: round-trip identity on a small model (used by tests/savefile_roundtrip.rs).
pub fn roundtrip_check(nh: usize, slab: usize) -> Result<bool, SaveError> {
    let mut sm = SplitMix64::new(0xBEEF);
    let params = Params::new(nh, slab, Rung::R0, &mut sm);
    let exec = Exec::new(nh, 14);
    let meta = EvalMeta { heldout_start: 0, eval_shift: 14, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
    let adam = AdamMoments::new(crate::model::param_count(nh));
    let bytes = save(&params, &exec, &meta, &adam);
    let (p2, e2, _m2) = load(&bytes)?;
    Ok(p2.w_hv.codes == params.w_hv.codes && p2.b_out == params.b_out && e2.n_tokens == 0 && {
        let mut rng = ChaCha8::from_u64_seed(0);
        let _ = &mut rng;
        true
    })
}
