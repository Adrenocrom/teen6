//! teen6 W3 loader-hardening bench — host-only laws for the TEENV600 load path.
//!
//! Scope (work package W3, items F-16/F-13/F-11/F-17/F-36 — HOST side, no GPU, no CLI
//! spawn; the CLI exit-code surface is pinned by tests/laws.rs
//! `cli_exit_codes_match_contract`, the wire length at the frontier by tests/big_scale.rs):
//!   * F-13/B: `load` parses sections as BORROWED spans of the input (no hostile
//!     allocation is sized by a length word before its span is proven to fit);
//!   * F-16/A: `load` is TOTAL — every malformed-but-checksum-consistent shape
//!     constructed here returns `Err(SaveError::_)` and NEVER panics (the old loader
//!     could panic on unchecked `rd_u64` slices, unchecked `20 + len` framing math,
//!     unchecked tensor/index arithmetic and an oversized s1 header);
//!   * F-17/F-36: an s1 header naming `nh > 46148` (the pinned u32 draw-ceiling
//!     frontier, tests/big_scale.rs `host_big_sizing_laws`) or `slab == 0` is refused
//!     with `RangeViolation` BEFORE `Params::new` allocates anything from it;
//!   * F-11: `savefile::model_len` — the EXACT closed-form file length — matches
//!     `save(...).len()` to the byte at every tested shape (and equals the
//!     `129n²/32 + 1583n + 3212` polynomial tests/big_scale.rs pins at slab 64);
//!   * byte law unchanged: `save → load → save` byte-identity holds for the small
//!     valid artifact (the same law pinned at scale in tests/big_scale.rs /
//!     tests/scale.rs).
//!
//! Valid base artifact: `Params::new(8, 64, R0, SplitMix64(0))` + a fresh
//! `Exec::new(8, 14)` (state defaults to Fp32, `h_q` empty) + zero EvalMeta, exactly
//! the host construction tests/laws.rs uses.

use std::panic::{catch_unwind, AssertUnwindSafe};

use teen6::matter::Rung;
use teen6::model::{Exec, Params};
use teen6::savefile::{self, EvalMeta, SaveError};
use teen6::u::{fnv1a32, SplitMix64};

/// The zero EvalMeta every artifact in this bench saves with (eval_shift 14 is the
/// driver's lawful default — any value in 1..=63 loads).
fn zero_meta() -> EvalMeta {
    EvalMeta { heldout_start: 0, eval_shift: 14, seed_chain: 0, gen_seed: 0, runlog_digest: 0 }
}

/// A small valid TEENV600 artifact ( nh 8, slab 64, R0 matter, Fp32 state ).
fn good_bytes() -> Vec<u8> {
    let mut sm = SplitMix64::new(0);
    let params = Params::new(8, 64, Rung::R0, &mut sm);
    let exec = Exec::new(8, 14);
    savefile::save(&params, &exec, &zero_meta())
}

/// Body span of section `want` in a valid save-produced file (framing walk mirroring
/// the loader's: [u32 id][u64 len][u32 0][u32 csum][body] × 12 + trailer).
fn body_span(bytes: &[u8], want: u32) -> (usize, usize) {
    let end = bytes.len() - 4;
    let mut cur = 8usize;
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let l = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        if id == want {
            return (cur + 20, cur + 20 + l);
        }
        cur += 20 + l;
    }
    panic!("section {want} not found in the valid artifact");
}

/// Assemble TEENV600 framing by hand: [MAGIC][id][len][0][fnv1a32(body)][body][trailer].
fn crafted(file_body: Vec<u8>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(savefile::MAGIC);
    out.extend_from_slice(&file_body);
    let cs = fnv1a32(&out);
    out.extend_from_slice(&cs.to_le_bytes());
    out
}

/// One framed section with an EXPLICIT length word (which may disagree with the body
/// actually appended — that is the point of the crafted-hostile arms).
fn crafted_section(id: u32, len_word: u64, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&len_word.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&fnv1a32(body).to_le_bytes());
    out.extend_from_slice(body);
    out
}

/// Rebuild a valid artifact with section `want`'s body replaced by `new_body`
/// (framing, per-section checksum and outer trailer all recomputed), so the
/// loader reaches the section-level law under test instead of failing framing.
fn replace_section_body(bytes: &[u8], want: u32, new_body: &[u8]) -> Vec<u8> {
    let end = bytes.len() - 4;
    let mut cur = 8usize;
    let mut out = Vec::new();
    out.extend_from_slice(&bytes[..8]);
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let l = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        if id == want {
            out.extend_from_slice(&crafted_section(id, new_body.len() as u64, new_body));
        } else {
            out.extend_from_slice(&bytes[cur..cur + 20 + l]);
        }
        cur += 20 + l;
    }
    let cs = fnv1a32(&out);
    out.extend_from_slice(&cs.to_le_bytes());
    out
}

/// Duplicate one framed section (its checksum stays valid) before the trailer —
/// the exactly-once law's hostile shape.
fn duplicate_section(bytes: &[u8], want: u32) -> Vec<u8> {
    let end = bytes.len() - 4;
    let mut cur = 8usize;
    let mut out = Vec::new();
    out.extend_from_slice(&bytes[..8]);
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let l = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        out.extend_from_slice(&bytes[cur..cur + 20 + l]);
        if id == want {
            out.extend_from_slice(&bytes[cur..cur + 20 + l]);
        }
        cur += 20 + l;
    }
    let cs = fnv1a32(&out);
    out.extend_from_slice(&cs.to_le_bytes());
    out
}

/// The 32-byte s1 header: nh, slab, matter rung, state — 4 × u64 LE.
fn s1_body(nh: u64, slab: u64, rung: u64, state: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&nh.to_le_bytes());
    b.extend_from_slice(&slab.to_le_bytes());
    b.extend_from_slice(&rung.to_le_bytes());
    b.extend_from_slice(&state.to_le_bytes());
    b
}

/// The load-under-panic-watch law: `load` must return SOMETHING (not unwind) for
/// every hostile byte string — the outer is_ok asserts "no panic", the Ok(Err)
/// branch asserts the refusal itself, and the variant is returned for exact pins.
fn load_err_watched(
    r: Result<Result<(Params, Exec, EvalMeta), SaveError>, Box<dyn std::any::Any + Send>>,
) -> SaveError {
    match r {
        Ok(Ok(_)) => panic!("load unexpectedly ACCEPTED malformed bytes"),
        Ok(Err(e)) => e,
        Err(_) => panic!("load PANICKED on malformed input (the total-function law)"),
    }
}

fn refused_without_panic(bytes: &[u8], what: &str) {
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(bytes))));
    let _ = e;
    let _ = what;
}

#[test]
fn loader_roundtrip_identity_small() {
    let good = good_bytes();
    // F-13 byte law: load must not perturb any byte the save produced.
    let (p, e, m) = savefile::load(&good).expect("small valid artifact loads");
    assert_eq!(savefile::save(&p, &e, &m), good, "save → load → save byte-identity");
    // the header/state defaults survived the borrowed-span parse
    assert_eq!(p.nh, 8);
    assert_eq!(p.slab, 64);
    assert_eq!(e.state, teen6::state_matter::StateMatter::Fp32);
    assert_eq!(e.h_q.len(), 0);
    assert_eq!(m.eval_shift, 14);
    // and the length is the model (F-11 sanity before the dedicated closed-form law)
    let mut sm = SplitMix64::new(0);
    let params = Params::new(8, 64, Rung::R0, &mut sm);
    let exec = Exec::new(8, 14);
    assert_eq!(savefile::model_len(&params, &exec, &zero_meta()), good.len() as u64);
}

/// F-11 MODEL-LENGTH LAW: `savefile::model_len` (pub) is the EXACT length `save`
/// produces — asserted against the real bytes for nh ∈ {8, 32, 512} at R0/Fp32/slab
/// 64, at the R2/Fp16 rung-shape (the per-rung derivation from t.codes/t.alpha must
/// be exact, no hardcoded 2-bytes-per-scalar), and against the pinned polynomial
/// 129n²/32 + 1583n + 3212 (tests/big_scale.rs `host_big_sizing_laws`) at n = 512.
#[test]
fn loader_save_len_closed_form_matches() {
    let mut sm = SplitMix64::new(0x51C);
    for nh in [8usize, 32, 512] {
        let params = Params::new(nh, 64, Rung::R0, &mut sm);
        let exec = Exec::new(nh, 14);
        let bytes = savefile::save(&params, &exec, &zero_meta());
        assert_eq!(
            savefile::model_len(&params, &exec, &zero_meta()),
            bytes.len() as u64,
            "model_len == save len at nh={nh} (R0/Fp32)"
        );
    }
    // a non-R0 / non-Fp32 shape: the helper must still be byte-exact (it derives each
    // tensor's storage from the LIVE WTensor, so R2's ¼-b/scalar codes and the Fp16
    // state's 2n-byte h_q land exactly).
    let params = Params::new(32, 64, Rung::R2, &mut sm);
    let mut exec = Exec::new(32, 14);
    exec.state = teen6::state_matter::StateMatter::Fp16Sr;
    exec.h_q = vec![0xAA; 2 * 32];
    let bytes = savefile::save(&params, &exec, &zero_meta());
    assert_eq!(
        savefile::model_len(&params, &exec, &zero_meta()),
        bytes.len() as u64,
        "model_len == save len at R2 matter / Fp16 state"
    );
    // the pinned closed polynomial from tests/big_scale.rs at a slab-64 shape
    // (129n²/32 + 1583n + 3212 — n ≡ 0 mod 64 so every nslab is exact):
    let n = 512usize;
    let params = Params::new(n, 64, Rung::R0, &mut sm);
    let exec = Exec::new(n, 14);
    let big_scale_closed = |n: u64| 129 * n * n / 32 + 1583 * n + 3212;
    assert_eq!(
        savefile::model_len(&params, &exec, &zero_meta()),
        big_scale_closed(n as u64),
        "model_len agrees with the big-scale wire-length polynomial at n=512"
    );
}

/// F-16 TRUNCATION MATRIX: every hostile byte surgery on the valid artifact returns
/// Err(_) WITHOUT a panic (each under catch_unwind — the old loader could panic on
/// unchecked slice arithmetic; the hardened loader is total over &[u8]).
#[test]
fn loader_truncation_matrix_no_panics() {
    let good = good_bytes();

    // (1) cut INSIDE section 1's body (magic + 20 B framing + 32 − 1 body bytes):
    // the outer trailer and the walk both lose ground — refused, no panic.
    let s1_cut = &good[..8 + 20 + 32 - 1];
    refused_without_panic(s1_cut, "cut inside section 1's body");

    // (2) truncate exactly AFTER section 5's body (the whole s6/s7/s8/s9 slice plus
    // the trailer is gone — the walk stops mid-file, the trailer check fails):
    let (_b5o, b5e) = body_span(&good, 5);
    refused_without_panic(&good[..b5e], "truncate after section 5");

    // (3) corrupt one byte INSIDE section 7's body, recompute nothing: the outer
    // fnv1a32 trailer covers everything before it, so this is EXACTLY Checksum.
    let (b7o, b7e) = body_span(&good, 7);
    let mut corrupt = good.clone();
    let mid = b7o + (b7e - b7o) / 2;
    corrupt[mid] ^= 0x01;
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&corrupt))));
    assert_eq!(
        e,
        SaveError::Checksum,
        "a body byte flipped without recomputing the trailer ⇒ Checksum"
    );

    // (4) zero the 4-byte trailer: the whole-file fnv1a32 mismatch ⇒ Checksum.
    let mut zeroed = good.clone();
    let n = zeroed.len();
    zeroed[n - 4..].copy_from_slice(&[0u8; 4]);
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&zeroed))));
    assert_eq!(e, SaveError::Checksum, "zeroed trailer ⇒ Checksum");

    // (5) strip the trailer: the last 4 bytes were a live body slice — the loader
    // lawfully refuses (Checksum when the shrunken file's implied trailer does not
    // re-verify; BadMagic/Truncated would also be within the documented refusal set).
    refused_without_panic(&good[..good.len() - 4], "stripped trailer");
}

/// F-16/A2 THE CHECKED-ADD FRAMING PATH: a section whose length word is absurd
/// (2^40 ≫ anything addressable) but whose framing + trailer are otherwise
/// self-consistent must be refused (Truncated — the body span does not fit the
/// bytes present) WITHOUT panicking on `20 + len` (the old unchecked indexing
/// slipped a `usize` wrap past `data.len() < 20 + len` at the extremes).
#[test]
fn loader_crafted_len_overflow_refused() {
    let body = s1_body(8, 64, 0, 0); // a plausible 32-byte s1 payload
    let len_word: u64 = 1u64 << 40;
    let file = crafted(crafted_section(1, len_word, &body));
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        e,
        SaveError::Truncated,
        "a 2^40 length word cannot fit the bytes present ⇒ Truncated"
    );
}

/// F-17/F-36 GIANT-nh REFUSAL: an s1 header naming nh = 1 000 000 (≫ the 46 148
/// u32 draw-ceiling frontier) with a self-consistent framing + trailer is refused
/// with RangeViolation — BEFORE Params::new runs its multi-gigabyte WTensor
/// allocations (the wl-alloc-before-proof bug this work package closes). Fast and
/// panic-free; the file never reaches a single allocation sized by the header.
#[test]
fn loader_giant_nh_refused_before_alloc() {
    let body = s1_body(1_000_000, 64, 0, 0);
    assert_eq!(body.len(), 32, "the s1 header is 4 × u64");
    let file = crafted(crafted_section(1, body.len() as u64, &body));
    let started = std::time::Instant::now();
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        e,
        SaveError::RangeViolation,
        "nh > 46148 refused with RangeViolation (the pinned u32 draw-ceiling frontier)"
    );
    // the FAST law: refusal happens before ANY header-shaped allocation — the old
    // path would have constructed Params::new(1_000_000) (terabyte-scale WTensor
    // reservations) first. Generous wall-clock bound; the hardened path is µs.
    assert!(
        started.elapsed().as_secs() < 5,
        "the giant-nh refusal must be fast (no header-sized allocation may run first)"
    );
}

/// F-36 SLAB-FLOOR REFUSAL: slab == 0 in an otherwise lawful header breaks the
/// nslab/⌈cols/slab⌉ machinery downstream — refused with RangeViolation before the
/// (nh, 0) allocation, same crafted-framing shape as the giant-nh arm.
#[test]
fn loader_slab_zero_refused_before_alloc() {
    let body = s1_body(8, 0, 0, 0);
    let file = crafted(crafted_section(1, body.len() as u64, &body));
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        e,
        SaveError::RangeViolation,
        "slab == 0 refused with RangeViolation before Params::new"
    );
}

/// F-16 THE SHORT-HEADER LAW: a section 1 body SHORTER than the 4 × u64 header
/// (len word < 32) must refuse — the unchecked `rd_u64` closure of the old loader
/// panicked on exactly this (`b[o..o+8]` past the end). The hardened loader checks
/// the header's own length BEFORE any word read.
#[test]
fn loader_short_s1_header_refused() {
    let body = s1_body(8, 64, 0, 0);
    body[..24].to_vec(); // well-formed 24-byte variant (3 words only)
    let file = crafted(crafted_section(1, 24, &body[..24]));
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        e,
        SaveError::RangeViolation,
        "an s1 body ≠ 32 B is a RangeViolation before any word is read"
    );
}

/// F-39 CLI-INTEGRATION LAW (truncated-but-internally-consistent savefile through the
/// REAL argv path): a TEENV600 file with a valid magic, live framing and LIVE trailer
/// but a section whose length word reaches into the truncated tail must exit 3 (the
/// savefile-integrity code), with the reason named on stderr — the direct end-to-end
/// pin pairing the host-side `Err` arms above with the README exit-code table. This
/// is the shape a partial write produces after F-18's tmp+fsync+rename removes
/// torn-file writes — a live artifact from an older writer/older crash is the
/// remaining real-world source.
#[test]
fn cli_truncated_savefile_exits_3_named_cause() {
    let bin = env!("CARGO_BIN_EXE_teen6");
    let dir = std::path::PathBuf::from("target/teen6-loader-hardening");
    std::fs::create_dir_all(&dir).expect("tmp dir");
    // Craft: MAGIC + section(id 1, 32-byte lawful header body) + NOTHING else + a
    // self-consistent outer trailer — the loader must refuse with BadVersion (the
    // remaining 11 sections are missing: a missing-id refusal, not a panic and not
    // an accept).
    let body = s1_body(8, 64, 0, 0);
    let file = crafted(crafted_section(1, body.len() as u64, &body));
    let bad = dir.join("trunc.bin");
    std::fs::write(&bad, &file).expect("write the crafted artifact");
    let out = std::process::Command::new(bin)
        .args(["eval", "--load"])
        .arg(&bad)
        .args(["--source", "shakespeare.txt"])
        .output()
        .expect("spawn teen6");
    assert_eq!(out.status.code(), Some(3), "the missing-section refusal is the exit-3 integrity arm");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("savefile:"),
        "the refusal line names the cause in the savefile voice: {err:?}"
    );
}

/// M.2 THE SLAB-CEILING LAW: an s1 header naming `slab64 ≈ u64::MAX` used to
/// overflow `Params::new`'s unchecked `cols + slab − 1` inside the loader (debug
/// panic / release wrap). It is now a RangeViolation BEFORE any allocation — the
/// huge-slab arm of the loader_hardening matrix.
#[test]
fn loader_huge_slab_refused_before_alloc() {
    let body = s1_body(8, u64::MAX, 0, 0);
    let file = crafted(crafted_section(1, body.len() as u64, &body));
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        e,
        SaveError::RangeViolation,
        "slab64 > u32::MAX is a RangeViolation, never an nslab overflow"
    );
}

/// m.5(c) THE EXACTLY-ONCE LAW: a duplicate section id (valid framing, valid
/// per-section checksum, valid outer trailer) is refused, not first-span-wins.
#[test]
fn loader_duplicate_section_id_refused() {
    let file = duplicate_section(&good_bytes(), 8);
    let e = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        e,
        SaveError::RangeViolation,
        "a duplicate section id is a RangeViolation (exactly-once law)"
    );
}

/// m.5(d) THE TENSOR EXACT-END LAW: a checksum-valid tensor body with one
/// trailing byte past codes+alpha is refused (the save builder emits exactly e2,
/// so every lawful artifact is unchanged).
#[test]
fn loader_tensor_trailing_bytes_refused() {
    let good = good_bytes();
    let (s, e) = body_span(&good, 20);
    let mut body = good[s..e].to_vec();
    body.push(0xAA);
    let file = replace_section_body(&good, 20, &body);
    let err = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        err,
        SaveError::RangeViolation,
        "trailing bytes past a tensor section's codes+alpha are a RangeViolation"
    );
}

/// n.2 (extended) THE EVAL-SHIFT RANGE LAW: a wire value of 2^32+14 would
/// truncate to the lawful shift 14 through `as u32`; the raw-word [1,63] check
/// refuses it before the cast.
#[test]
fn loader_eval_shift_wide_refused() {
    let good = good_bytes();
    let (s, e) = body_span(&good, 7);
    let mut body = good[s..e].to_vec();
    body[24..32].copy_from_slice(&((1u64 << 32) + 14).to_le_bytes());
    let file = replace_section_body(&good, 7, &body);
    let err = load_err_watched(catch_unwind(AssertUnwindSafe(|| savefile::load(&file))));
    assert_eq!(
        err,
        SaveError::RangeViolation,
        "a 2^32-aliased eval_shift is a RangeViolation, never a truncated lawful shift"
    );
}
