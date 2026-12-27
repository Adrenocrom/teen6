//! W6 — the resume law: a resumed run must be byte-identical to the uninterrupted run.
//!
//! The benches in this file pin the three laws Wave 6 added:
//!   RESUME-IDENTITY  A fresh run trained 128 tokens must produce BYTE-IDENTICAL
//!                    artifacts (savefile AND sidecar) to a run trained 64 + RESUMED
//!                    for 64 more — the Adam moments, the step-stream cursor and the
//!                    schedule (t, B) pair restore exactly what the uninterrupted run
//!                    would have had (opt_ckpt.rs's law comment).
//!   RESUME-SHAPE     a sidecar/savefile PAIR whose recorded shape (nh/slab/moments
//!                    lens) disagrees with the caller's cfg is an integrity failure
//!                    (TrainFail::Load → exit 3), never a silent wrong-armed resume.
//!   RESUME-TRUNCATED a truncated sidecar is refused with the same integrity failure
//!                    (the checked loader is total: Truncated → exit 3, never a panic).
//!
//! Plus the host-only sidecar laws (total length 196 + 8·pc; the framing/refusal
//! matrix mirroring tests/laws.rs's savefile pins) and the prune-sweep law for
//! `{snap}.opt` siblings (the F-15 extension): swept alongside, never keep-counted.
//!
//! GPU benches skip (with a printed note) when no adapter is present; host benches
//! always run. The GPU arms use the SAME gpu_serial/GPU_GATE pattern as tests/laws.rs
//! (concurrent Vulkan device creation inside one process SIGSEGVs radv).

use std::path::PathBuf;

use teen6::config::{MatterRung, StateRung, TrainCfg};
use teen6::gpu::driver::{self, TrainFail};
use teen6::gpu::Gpu;
use teen6::opt_ckpt::{self, OptError};
use teen6::savefile;
use teen6::u::fnv1a32;

// ---------------------------------------------------------------------------
// fixtures and helpers (mirroring tests/laws.rs)
// ---------------------------------------------------------------------------

/// A deterministic ~8 KiB corpus of the laws-bench's FIXTURE style: repetitive
/// English-like doubled sentences — learnable enough that the resumed arms exercise
/// real, nonzero Adam moments (an all-zero-moment resume would pass the byte-identity
/// pin vacuously).
const FIXTURE: &[u8] = b"the king said to the queen: to be, or not to be, that is the question. \
to be, or not to be, said the king. so it is, said the queen to the king.";

/// The fixture repeated enough times to be an 8 KiB-ish corpus file.
fn fixture_corpus() -> Vec<u8> {
    let mut out = Vec::with_capacity(8 * 1024);
    while out.len() < 8 * 1024 {
        out.extend_from_slice(FIXTURE);
    }
    out.truncate(8 * 1024);
    out
}

fn resume_dir() -> PathBuf {
    let dir = PathBuf::from("target").join("teen6-opt-test");
    std::fs::create_dir_all(&dir).expect("create target/teen6-opt-test temp dir");
    dir
}

/// Write the W6 fixture corpus once per file tag (fresh bytes every call — the corpus
/// is constant, the tag keeps the artifact names unique).
fn corpus_file(tag: &str) -> PathBuf {
    let path = resume_dir().join(format!("{tag}.txt"));
    std::fs::write(&path, fixture_corpus()).expect("write corpus fixture");
    path
}

/// Adapter discovery or skip (the laws.rs pattern; every GPU bench starts with
/// `let Some(gpu) = gpu_or_skip() else { return; };` so host-only machines keep
/// coverage).
fn gpu_or_skip() -> Option<Gpu> {
    match pollster::block_on(Gpu::try_new()) {
        Some(gpu) => Some(gpu),
        None => {
            eprintln!("opt-resume-bench: skipping GPU group (no adapter)");
            None
        }
    }
}

/// Serializes every GPU bench: each bench builds its own Vulkan device, and concurrent
/// devices crash some drivers (observed: radv SIGSEGV under parallel cargo test).
static GPU_GATE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gpu_serial() -> std::sync::MutexGuard<'static, ()> {
    match GPU_GATE.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Standard small bench config (the bench_cfg shape with resume/budget added).
fn base_cfg(seed: u64, source: &str, max_tokens: u64, budget: u64) -> TrainCfg {
    TrainCfg {
        source: source.to_string(),
        max_tokens,
        heldout_frac: 0.1,
        hidden: 32,
        slab: 64,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        seed,
        matter_rung: MatterRung::R0,
        state_rung: StateRung::Fp32,
        save: None,
        save_every: None,
        keep_snapshots: 2,
        resume: None,
        budget,
        prompt_b: None,
        prompt_text: None,
        gen_temp: None,
        gen_seed: None,
    }
}

macro_rules! train_or_skip {
    ($cfg:expr) => {
        match driver::train_stream_gpu($cfg) {
            Ok(rep) => rep,
            Err(TrainFail::NoAdapter) => {
                eprintln!("opt-resume-bench: skipping GPU group (no adapter)");
                return;
            }
            Err(TrainFail::Load(m)) => panic!("train_stream_gpu: load failure: {m}"),
            Err(TrainFail::Io(e)) => panic!("train_stream_gpu: io error: {e}"),
            // the F-20 pre-gate fire would be a bench-cfg bug (a width the bench
            // itself cannot host) — a loud failure, not a skip.
            Err(TrainFail::Usage(m)) => panic!("train_stream_gpu: pre-gate refusal: {m}"),
        }
    };
}

// ---------------------------------------------------------------------------
// HOST laws — the TEENVOPT wire, no adapter required
// ---------------------------------------------------------------------------

/// THE SIDECAR WIRE LAW: the exact total length 196 + 8·pc (the closed form), the
/// magic/section framing, and save → load → save byte-identity.
#[test]
fn host_opt_ckpt_wire_laws() {
    // a synthetic m/v: distinctive floats, nonzero fractions (not just 0/1)
    let pc = 1024usize;
    let m: Vec<f32> = (0..pc).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let v: Vec<f32> = (0..pc).map(|i| ((i % 977) as f32) * 0.5 + 1e-6).collect();
    let key: [u32; 8] = [0xDEADBEEF, 0x1234_5678, 7, 8, 9, 10, 11, 12];
    let bytes = opt_ckpt::save(777, 4_000_000, 32, 64, &m, &v, key, 123_456_789);

    // the LENGTH law: 196 + 8·pc exactly (8 magic + 60 header-section + 2·(28 + 4·pc)
    // + 68 stream-section + 4 trailer).
    assert_eq!(bytes.len() as u64, 196 + 8 * pc as u64, "the sidecar length closed form");
    // and its own closed-form fn agrees (the same walk the builder does)
    assert_eq!(opt_ckpt::ckpt_len(pc as u64) as usize, bytes.len(), "ckpt_len == save");

    // round trip
    let c = opt_ckpt::load(&bytes).expect("a lawful sidecar loads");
    assert_eq!(c.t, 777);
    assert_eq!(c.budget, 4_000_000);
    assert_eq!(c.nh, 32);
    assert_eq!(c.slab, 64);
    assert_eq!(c.key, key);
    assert_eq!(c.stream_pos, 123_456_789);
    assert_eq!(c.m, m, "moments round-trip bit-exactly");
    assert_eq!(c.v, v, "second moments round-trip bit-exactly");
    // save → load → save byte-identity (the savefile law, mirrored)
    let bytes2 = opt_ckpt::save(c.t, c.budget, c.nh, c.slab, &c.m, &c.v, c.key, c.stream_pos);
    assert_eq!(bytes, bytes2, "save→load→save must be byte-identical");

    // the framing IS the savefile's: [u32 id][u64 len][u32 0][u32 fnv1a32(body)][body]
    // — recompute each section's checksum from the bytes and the ids must be 1,2,3,4
    // in save order.
    let mut cur = 8usize;
    let mut ids = Vec::new();
    while cur < bytes.len() - 4 {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        let cs = u32::from_le_bytes(bytes[cur + 16..cur + 20].try_into().unwrap());
        assert_eq!(cs, fnv1a32(&bytes[cur + 20..cur + 20 + len]), "section id {id}: checksum");
        ids.push(id);
        cur += 20 + len;
    }
    assert_eq!(ids, vec![1u32, 2, 3, 4], "sections in save order: header, m, v, stream");
}

/// m.5(b) THE STREAM-CURSOR CEILING LAW: a sidecar claiming a draw cursor at or
/// past 2^32 is refused (the u32 device stream cannot address it), while the
/// largest lawful cursor still loads — the loader arm the driver's resume mirror
/// duplicates as defense-in-depth.
#[test]
fn host_opt_ckpt_stream_pos_ceiling_refused() {
    let m = vec![0.5f32; 8];
    let v = vec![0.25f32; 8];
    let key = [7u32; 8];
    let bad = opt_ckpt::save(9, 0, 32, 64, &m, &v, key, 1u64 << 32);
    match opt_ckpt::load(&bad) {
        Err(OptError::RangeViolation) => {}
        Err(e) => panic!("stream_pos == 2^32 must be RangeViolation, got {e:?}"),
        Ok(_) => panic!("stream_pos == 2^32 must be refused, not loaded"),
    }
    let ok = opt_ckpt::save(9, 0, 32, 64, &m, &v, key, (1u64 << 32) - 1);
    assert!(opt_ckpt::load(&ok).is_ok(), "the largest lawful u32 cursor still loads");
}

/// THE HOSTILE-BYTES REFUSAL MATRIX — the loader is TOTAL over &[u8] (W3 discipline:
/// checked reads, no panic on hostile input), mirroring tests/laws.rs's savefile pins.
#[test]
fn host_opt_ckpt_refusals_and_framing() {
    let m = vec![1.5f32; 8];
    let v = vec![0.25f32; 8];
    let good = opt_ckpt::save(9, 0, 32, 64, &m, &v, [0u32; 8], 64);

    let load_err = |bytes: &[u8]| -> OptError {
        match opt_ckpt::load(bytes) {
            Ok(_) => panic!("load unexpectedly accepted malformed bytes"),
            Err(e) => e,
        }
    };

    // bad magic — including too-short junk and a savefile's magic handed to the
    // sidecar loader (the two files must never cross-load)
    let mut bad = good.clone();
    bad[0] = b'X';
    assert_eq!(load_err(&bad), OptError::BadMagic);
    assert_eq!(load_err(b"TEENV600" as &[u8]), OptError::BadMagic, "a .bin is not a .opt (and too short)");

    // short prefixes refuse (never panic) — every cut from 0 to the full len; small
    // cuts land BadMagic (below the 20-byte minimum the framing needs), deeper cuts
    // Checksum (the OUTER trailer guard fires first) or Truncated (deep cuts inside
    // the section area) — exactly the discipline tests/laws.rs pins for the savefile.
    for cut in [0usize, 1, 7, 8, 12, 28, 67, 80] {
        let cut_bytes = &good[..cut.min(good.len())];
        assert!(
            matches!(load_err(cut_bytes), OptError::Checksum | OptError::Truncated | OptError::BadMagic),
            "cut {cut}: truncated shapes refuse"
        );
    }
    // a checksummed-but-cut tail (the "truncated sidecar exit-3" law, host arm):
    // cutting INSIDE the last section must stay Err, not panic
    let cut = &good[..good.len() - 9];
    assert!(matches!(load_err(cut), OptError::Checksum | OptError::Truncated | OptError::RangeViolation));

    // a tampered body byte with the trailer fixed up so the whole-file checksum holds
    // → the SECTION checksum must catch it
    let mut tampered = good.clone();
    let body_at = 8 + 20 + 8; // the m body's payload area
    tampered[body_at] ^= 0x40;
    let last4 = tampered.len() - 4;
    let trailer = fnv1a32(&tampered[..last4]);
    tampered[last4..].copy_from_slice(&trailer.to_le_bytes());
    assert_eq!(load_err(&tampered), OptError::Checksum, "tampered m body → section checksum");

    // wrong version (2) with valid framing/checksums → BadVersion
    let mut ver2 = good.clone();
    // the header section's body is at 8 + 20 (framing) + 0; version is the first u64
    let vpos = 28usize;
    ver2[vpos..vpos + 8].copy_from_slice(&2u64.to_le_bytes());
    let sect_len = u64::from_le_bytes(ver2[8 + 4..8 + 12].try_into().unwrap()) as usize;
    let sect_cs = fnv1a32(&ver2[8 + 20..8 + 20 + sect_len]);
    ver2[8 + 16..8 + 20].copy_from_slice(&sect_cs.to_le_bytes());
    let last4 = ver2.len() - 4;
    let trailer = fnv1a32(&ver2[..last4]);
    ver2[last4..].copy_from_slice(&trailer.to_le_bytes());
    assert_eq!(load_err(&ver2), OptError::BadVersion, "version 2 refuses");

    // an unknown extra section (id 9), framed + checksummed + trailer fixed → BadVersion
    let mut extra = good.clone();
    extra.truncate(extra.len() - 4);
    let body: Vec<u8> = vec![0xAB; 5];
    let mut sec = Vec::new();
    sec.extend_from_slice(&9u32.to_le_bytes());
    sec.extend_from_slice(&(body.len() as u64).to_le_bytes());
    sec.extend_from_slice(&[0u8; 4]);
    sec.extend_from_slice(&fnv1a32(&body).to_le_bytes());
    sec.extend_from_slice(&body);
    extra.extend_from_slice(&sec);
    extra.extend_from_slice(&fnv1a32(&extra).to_le_bytes());
    assert_eq!(load_err(&extra), OptError::BadVersion, "id 9 ∉ {{1,2,3,4}}");

    // a duplicated section (two stream bodies) → BadVersion
    let mut dup = good.clone();
    dup.truncate(dup.len() - 4);
    let stream_start = 8 + (20 + 40) + 2 * (20 + 8 + 4 * 8);
    let stream_len = 20 + 48;
    let stream_copy = dup[stream_start..stream_start + stream_len].to_vec();
    dup.extend_from_slice(&stream_copy);
    dup.extend_from_slice(&fnv1a32(&dup).to_le_bytes());
    assert_eq!(load_err(&dup), OptError::BadVersion, "duplicated section id");

    // an m/v pair with different lengths → StatePayload
    let short_m = opt_ckpt::save(9, 0, 32, 64, &m[..7], &v, [0u32; 8], 64);
    assert_eq!(load_err(&short_m), OptError::StatePayload, "m.len != v.len");

    // a stream section of the wrong length → StatePayload
    let mut badstream = good.clone();
    badstream.truncate(badstream.len() - 4 - (20 + 48));
    let mut sec = Vec::new();
    let body: Vec<u8> = vec![0u8; 47]; // 47 != 48
    sec.extend_from_slice(&4u32.to_le_bytes());
    sec.extend_from_slice(&(body.len() as u64).to_le_bytes());
    sec.extend_from_slice(&[0u8; 4]);
    sec.extend_from_slice(&fnv1a32(&body).to_le_bytes());
    sec.extend_from_slice(&body);
    badstream.extend_from_slice(&sec);
    badstream.extend_from_slice(&fnv1a32(&badstream).to_le_bytes());
    assert_eq!(load_err(&badstream), OptError::StatePayload, "stream body != 48 B");

    // the width laws: nh 0 and nh past the savefile ceiling refuse BEFORE anything
    let zero = opt_ckpt::save(9, 0, 0, 64, &m, &v, [0u32; 8], 64);
    assert_eq!(load_err(&zero), OptError::RangeViolation, "nh 0");
    let big = opt_ckpt::save(9, 0, 46_149, 64, &m, &v, [0u32; 8], 64);
    assert_eq!(load_err(&big), OptError::RangeViolation, "nh past MAX_LAWFUL_NH (shape laws: len is m/v-driven, header still checked)");
    let slab0 = opt_ckpt::save(9, 0, 32, 0, &m, &v, [0u32; 8], 64);
    assert_eq!(load_err(&slab0), OptError::RangeViolation, "slab 0");
}

/// THE PRUNE-SWEEP LAW for `*.opt` siblings (the F-15 extension), exercised through
/// the DRIVER's real snapshot path: with `--save-every N` small enough to emit many
/// snapshots and `--keep-snapshots 1`, older snapshots AND their rank-matched `.opt`
/// siblings must be gone after the run, while the newest pair + the final artifact
/// survive. (prune_snapshots is driver-private — law pins go through the real call.)
#[test]
fn gpu_snapshot_prune_sweeps_opt_siblings() {
    let _serial = gpu_serial();
    let Some(_probe) = gpu_or_skip() else { return };
    let corpus = corpus_file("resume_prune");
    let s = corpus.display().to_string();
    let dir = resume_dir();
    let base = dir.join("prune_run.bin");

    // clean any stale artifacts from a previous run of this bench
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with("prune_run.bin") {
                let _ = std::fs::remove_file(dir.join(&name));
            }
        }
    }

    // max_tokens 160, save_every 64 → snapshots at 64 and 128 (flush boundaries;
    // flush = 32 rows here, so 64 IS a boundary) and the FINAL artifact at 160
    // (160 % 64 ≠ 0 — the end gate is NOT a snapshot boundary: "newest snapshot" and
    // "final artifact" stay distinct); keep_snapshots 1 → after the snap@128 write,
    // snap@64 (and its .opt) are pruned.
    let mut cfg = base_cfg(0x5EED6, &s, 160, 128);
    cfg.save = Some(base.display().to_string());
    cfg.save_every = Some(64);
    cfg.keep_snapshots = 1;
    let _rep = train_or_skip!(cfg);

    // the newest snapshot pair survives (64 would be pruned: 2 snapshots existed)
    assert!(
        dir.join("prune_run.bin.snap128").exists(),
        "the newest snapshot (128) survives the keep-1 prune"
    );
    assert!(
        dir.join("prune_run.bin.snap128.opt").exists(),
        "the newest snapshot's sidecar survives with it"
    );
    assert!(
        !dir.join("prune_run.bin.snap64").exists(),
        "the older snapshot is pruned (keep 1)"
    );
    assert!(
        !dir.join("prune_run.bin.snap64.opt").exists(),
        "the older snapshot's sidecar is SWEPT WITH it (no orphaned .opt)"
    );
    // the final artifact pair is never pruned
    assert!(dir.join("prune_run.bin").exists(), "the final savefile survives");
    assert!(dir.join("prune_run.bin.opt").exists(), "the final sidecar survives");
    // and no stale .tmp survived a successful run
    let leftovers: Vec<String> = std::fs::read_dir(&dir)
        .expect("dir")
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with("prune_run.bin") && n.ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "no write-temps remain: {leftovers:?}");

    // the sweep did not LOSE track of ranks: the surviving .opt is the SAME rank as
    // its snapshot (sidecar t == 128) and the final sidecar t == 160.
    let c = opt_ckpt::load(&std::fs::read(dir.join("prune_run.bin.snap128.opt")).expect("opt 128"))
        .expect("128 sidecar loads");
    assert_eq!(c.t, 128, "the surviving sidecar is the rank-128 snapshot's (same rank, not recount)");
    let f = opt_ckpt::load(&std::fs::read(dir.join("prune_run.bin.opt")).expect("final opt"))
        .expect("final sidecar loads");
    assert_eq!(f.t, 160, "the final sidecar records the end-gate t");
}

// ---------------------------------------------------------------------------
// GPU laws — the byte-identity of the resumed run
// ---------------------------------------------------------------------------

/// THE RESUME IDENTITY LAW (the core W6 proof): a.fresh(128, budget 128) vs
/// b.fresh(64, budget 128) + b2.resume-from-b(64 more, budget 128) must produce
/// byte-identical savefiles, byte-identical sidecars and bit-equal ce_window —
/// with the schedule ACTIVE (budget > 0: eta varies per step; the pure (t, B) law
/// makes the resumed arm recompute the identical sequence from the persisted pair).
#[test]
fn resume_byte_identity_n32() {
    let _serial = gpu_serial();
    let Some(_probe) = gpu_or_skip() else { return };
    let corpus = corpus_file("resume_id");
    let s = corpus.display().to_string();
    let dir = resume_dir();

    // Run A — the uninterrupted 128-token run (schedule on: budget = 128).
    let mut cfg_a = base_cfg(0x5EED6, &s, 128, 128);
    cfg_a.save = Some(dir.join("resume_a.bin").display().to_string());
    let rep_a = train_or_skip!(cfg_a);
    let _ = rep_a;
    let bytes_a = std::fs::read(dir.join("resume_a.bin")).expect("savefile A exists");
    let opt_a = std::fs::read(dir.join("resume_a.bin.opt")).expect("sidecar A exists");

    // Run B1 — the first 64 tokens.
    let mut cfg_b1 = base_cfg(0x5EED6, &s, 64, 128);
    cfg_b1.save = Some(dir.join("resume_b.bin").display().to_string());
    let rep_b1 = train_or_skip!(cfg_b1);
    assert_eq!(rep_b1.tokens, 64, "B1 stops at 64 (the report counts trained tokens)");
    let opt_b1 = std::fs::read(dir.join("resume_b.bin.opt")).expect("sidecar B1 exists");
    let ckpt_b = opt_ckpt::load(&opt_b1).expect("B1 sidecar loads");
    assert_eq!(ckpt_b.t, 64, "the sidecar records the trained tokens");
    assert_eq!(ckpt_b.budget, 128, "the sidecar records the budget (F-A2)");
    assert_eq!(ckpt_b.nh, 32);
    assert_eq!(ckpt_b.slab, 64);
    assert_eq!(ckpt_b.m.len(), ckpt_b.v.len(), "m/v same length");
    // the moments at B1 are NONZERO (an all-zero resume would make the identity pin
    // vacuous): at least one m word is a real value.
    assert!(ckpt_b.m.iter().any(|&x| x != 0.0), "Adam m must be nonzero at save time");
    // the stream cursor is nonzero (the steps consumed draws)
    assert!(ckpt_b.stream_pos > 0, "the step-stream cursor is nonzero after 64 tokens");

    // Run B2 — resume from B for 64 ADDITIONAL tokens (max_tokens means ADDITIONAL
    // on resume), schedule from the persisted (t=64, B=128).
    let mut cfg_b2 = base_cfg(0x5EED6, &s, 64, 128);
    cfg_b2.resume = Some(dir.join("resume_b.bin").display().to_string());
    cfg_b2.save = Some(dir.join("resume_b2.bin").display().to_string());
    let rep_b2 = train_or_skip!(cfg_b2.clone());

    // Run B3 — the SAME resume run again, identical cfg: full-run determinism through
    // the resume path (the resumed construction itself must be a deterministic
    // function of the persisted pair; this is the report-level pin — the report's CE
    // mean covers each run's OWN rows, so two resumed runs (identical rows) must be
    // bit-equal, while A's mean covers a different row set by construction and is
    // pinned via the byte-identity laws above instead).
    let mut cfg_b3 = cfg_b2.clone();
    cfg_b3.save = Some(dir.join("resume_b3.bin").display().to_string());
    let rep_b3 = train_or_skip!(cfg_b3);

    // THE IDENTITY: savefile bytes, sidecar bytes, token count and bit-equal CE.
    let bytes_b2 = std::fs::read(dir.join("resume_b2.bin")).expect("savefile B2 exists");
    let opt_b2 = std::fs::read(dir.join("resume_b2.bin.opt")).expect("sidecar B2 exists");
    assert_eq!(rep_b2.tokens, 128, "B2 reports 128 ABSOLUTE tokens (64 resumed + 64 more)");
    assert_eq!(bytes_b2, bytes_a, "resumed savefile == uninterrupted savefile (byte-identical)");
    assert_eq!(opt_b2, opt_a, "resumed sidecar == uninterrupted sidecar (byte-identical)");
    assert_eq!(rep_b3.ce_window.to_bits(), rep_b2.ce_window.to_bits(), "bit-equal mean CE: two identical resumed runs");
    assert_eq!(
        std::fs::read(dir.join("resume_b3.bin")).expect("b3 savefile"),
        bytes_b2,
        "re-run of the same resumed run: byte-identical savefile"
    );

    // the savefile's own counters agree with the sidecar's t (the coherence law)
    let (p, e, _m) = savefile::load(&bytes_a).expect("A savefile loads");
    assert_eq!(p.nh, 32);
    assert_eq!(e.n_tokens, ckpt_b.t + 64, "n_tokens continues across the seam");
    let ckpt_a = opt_ckpt::load(&opt_a).expect("A sidecar loads");
    assert_eq!(e.n_tokens, ckpt_a.t, "final: savefile n_tokens == sidecar t");
}

/// THE SHAPE-MISMATCH LAW: a --resume whose cfg shape (hidden 64) disagrees with the
/// saved pair (hidden 32) is an INTEGRITY failure — Err(TrainFail::Load(_)) → exit 3,
/// never a silent re-construction at the caller's width.
#[test]
fn resume_shape_mismatch_refused() {
    let _serial = gpu_serial();
    let Some(_probe) = gpu_or_skip() else { return };
    let corpus = corpus_file("resume_mismatch");
    let s = corpus.display().to_string();
    let dir = resume_dir();

    let mut cfg_a = base_cfg(0x5EED6, &s, 32, 128);
    cfg_a.save = Some(dir.join("mismatch_a.bin").display().to_string());
    let _rep = train_or_skip!(cfg_a);

    // resume with hidden 64 (the file's nh is 32): the pair-coherence law refuses.
    let mut cfg_bad = base_cfg(0x5EED6, &s, 32, 128);
    cfg_bad.hidden = 64;
    cfg_bad.resume = Some(dir.join("mismatch_a.bin").display().to_string());
    match driver::train_stream_gpu(cfg_bad) {
        Err(TrainFail::Load(_)) => {}
        Err(TrainFail::NoAdapter) => {
            eprintln!("opt-resume-bench: skipping GPU group (no adapter)");
            return;
        }
        Err(_) => panic!("expected TrainFail::Load (shape mismatch)"),
        Ok(_) => panic!("a shape-mismatched resume must NOT succeed"),
    }
}

/// THE TRUNCATED-SIDECAR LAW: resume from a savefile whose `.opt` was cut to 10 bytes
/// → Err(TrainFail::Load(_)) (the total loader's Truncated → the integrity exit-3 arm,
/// never a panic, never a silent continue).
#[test]
fn resume_truncated_sidecar_exit3() {
    let _serial = gpu_serial();
    let Some(_probe) = gpu_or_skip() else { return };
    let corpus = corpus_file("resume_trunc");
    let s = corpus.display().to_string();
    let dir = resume_dir();

    let mut cfg_a = base_cfg(0x5EED6, &s, 32, 128);
    cfg_a.save = Some(dir.join("trunc_a.bin").display().to_string());
    let _rep = train_or_skip!(cfg_a);

    // forge a truncated sidecar for a DIFFERENT path (c.bin) from A's real one
    let opt_a = std::fs::read(dir.join("trunc_a.bin.opt")).expect("sidecar A exists");
    std::fs::write(dir.join("trunc_c.bin"), &std::fs::read(dir.join("trunc_a.bin")).expect("A savefile"))
        .expect("copy savefile to c");
    std::fs::write(dir.join("trunc_c.bin.opt"), &opt_a[..10.min(opt_a.len())]).expect("write truncated sidecar");

    let mut cfg_bad = base_cfg(0x5EED6, &s, 32, 128);
    cfg_bad.resume = Some(dir.join("trunc_c.bin").display().to_string());
    match driver::train_stream_gpu(cfg_bad) {
        Err(TrainFail::Load(_)) => {}
        Err(TrainFail::NoAdapter) => {
            eprintln!("opt-resume-bench: skipping GPU group (no adapter)");
            return;
        }
        Err(_) => panic!("expected TrainFail::Load (truncated sidecar)"),
        Ok(_) => panic!("a truncated-sidecar resume must NOT succeed"),
    }
}

/// THE SIDEAR-TOLERANT BUDGET LAW (F-A2 precedence, GPU arm): a resume WITHOUT
/// --budget continues on the sidecar's stored B — byte-identical to the resumed run
/// that re-states the same B explicitly (the precedence is cfg.budget > 0 else stored).
#[test]
fn resume_absent_budget_uses_sidecar_budget() {
    let _serial = gpu_serial();
    let Some(_probe) = gpu_or_skip() else { return };
    let corpus = corpus_file("resume_budget");
    let s = corpus.display().to_string();
    let dir = resume_dir();

    // first half: budget 128
    let mut cfg_b1 = base_cfg(0x5EED6, &s, 64, 128);
    cfg_b1.save = Some(dir.join("bud_b.bin").display().to_string());
    let _rep_b1 = train_or_skip!(cfg_b1);

    // resume variant 1: no --budget (cfg.budget stays 0) → the stored B (128) applies
    let mut cfg_b2 = base_cfg(0x5EED6, &s, 64, 0);
    cfg_b2.resume = Some(dir.join("bud_b.bin").display().to_string());
    cfg_b2.save = Some(dir.join("bud_s.bin").display().to_string());
    let rep_s = train_or_skip!(cfg_b2);
    // resume variant 2: --budget 128 restated explicitly
    let mut cfg_b3 = base_cfg(0x5EED6, &s, 64, 128);
    cfg_b3.resume = Some(dir.join("bud_b.bin").display().to_string());
    cfg_b3.save = Some(dir.join("bud_e.bin").display().to_string());
    let rep_e = train_or_skip!(cfg_b3);

    assert_eq!(
        std::fs::read(dir.join("bud_s.bin")).expect("bud_s"),
        std::fs::read(dir.join("bud_e.bin")).expect("bud_e"),
        "absent --budget on resume == the stored sidecar B (bit-identical artifacts)"
    );
    assert_eq!(std::fs::read(dir.join("bud_s.bin.opt")).expect("opt s"), std::fs::read(dir.join("bud_e.bin.opt")).expect("opt e"));
    assert_eq!(rep_s.ce_window.to_bits(), rep_e.ce_window.to_bits(), "bit-equal CE across the precedence arms");
}
