//! Host-only law tests: savefile framing/integrity, sidecar roundtrips,
//! parameter-count formulas, entropy helpers, the UTF-8 mask law and host
//! generation determinism. No GPU adapter is ever requested.
#![forbid(unsafe_code)]

use teen6::gen::Utf8Mask;
use teen6::matter::{Rung, VOCAB};
use teen6::model::{
    deep_param_count, deep_param_count_scan, AdamMoments, DeepParams, Exec, Q8AdamMoments,
    Params, ADAM_Q8_BLOCK,
};
use teen6::savefile::{EvalMeta, SaveError};
use teen6::state_matter::{StateMatter, STATE_SLAB};
use teen6::u::{fnv1a32, SplitMix64};

// ------------------------------------------------------------- model builder

fn mkmeta(len: usize) -> EvalMeta {
    EvalMeta {
        heldout_start: (len / 10) * 8,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    }
}

fn mkparams(nh: usize, layers: usize, rung: Rung, mixed: bool, scan: bool) -> Params {
    let mut rng = SplitMix64::new(0xC0FFEE);
    Params::new_deep_ex(nh, 64, layers, rung, mixed, scan, &mut rng)
}

/// Last-layer state wire length under each state rung (the loader's own
/// accounting: fp32 → none, fp16 → 2·nh, int8 → nh + ceil(nh/64)).
fn hq_wire_len(nh: usize, state: StateMatter) -> usize {
    match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * nh,
        StateMatter::Int8Sr => nh + nh.div_ceil(STATE_SLAB),
    }
}

fn mkexec(layers: usize, nh: usize, state: StateMatter) -> Exec {
    let mut ex = Exec::new(nh, 14);
    ex.state = state;
    ex.h_layers = vec![vec![0.0; nh]; layers];
    ex.h_q_layers = vec![vec![0u8; hq_wire_len(nh, state)]; layers];
    ex
}

fn deep_tensor_eq(a: &DeepParams, b: &DeepParams, ctx: &str) {
    assert_eq!(a.nh, b.nh, "{ctx}: nh");
    assert_eq!(a.slab, b.slab, "{ctx}: slab");
    assert_eq!(a.layers, b.layers, "{ctx}: layers");
    assert_eq!(a.mixed_rungs, b.mixed_rungs, "{ctx}: mixed_rungs");
    assert_eq!(a.scan, b.scan, "{ctx}: scan flag must roundtrip");
    assert_eq!(
        a.embed.codes, b.embed.codes,
        "{ctx}: embedding codes must roundtrip byte-exactly"
    );
    assert_eq!(a.embed.alpha, b.embed.alpha, "{ctx}: embedding alpha");
    for (l, (x, y)) in a.blocks.iter().zip(b.blocks.iter()).enumerate() {
        for (name, ta, tb) in [
            ("w_in_c", &x.w_in_c, &y.w_in_c),
            ("w_in_g", &x.w_in_g, &y.w_in_g),
            ("w_rec_c", &x.w_rec_c, &y.w_rec_c),
            ("w_rec_g", &x.w_rec_g, &y.w_rec_g),
        ] {
            assert_eq!(ta.codes, tb.codes, "{ctx}: block {l} {name} codes");
            assert_eq!(ta.alpha, tb.alpha, "{ctx}: block {l} {name} alpha");
            assert_eq!(ta.rung, tb.rung, "{ctx}: block {l} {name} rung");
        }
        assert_eq!(x.b, y.b, "{ctx}: block {l} bias");
        assert_eq!(x.norm_g, y.norm_g, "{ctx}: block {l} norm_g");
    }
    assert_eq!(a.out_norm_g, b.out_norm_g, "{ctx}: out_norm_g");
    assert_eq!(a.w_out.codes, b.w_out.codes, "{ctx}: w_out codes");
    assert_eq!(a.w_out.alpha, b.w_out.alpha, "{ctx}: w_out alpha");
    assert_eq!(a.b_out, b.b_out, "{ctx}: b_out");
}

const LAWS: [(usize, usize, Rung, bool, bool, StateMatter); 5] = [
    (32, 1, Rung::R0, false, false, StateMatter::Fp32),
    (64, 2, Rung::R0, false, false, StateMatter::Fp32),
    (64, 2, Rung::R0, false, true, StateMatter::Fp32),
    (48, 3, Rung::R1, false, false, StateMatter::Int8Sr),
    (64, 2, Rung::R2, true, true, StateMatter::Fp16Sr),
];

// ------------------------------------------------------------- length & laws

#[test]
fn model_len_matches_save_len() {
    for (nh, l, rung, mixed, scan, state) in LAWS {
        let p = mkparams(nh, l, rung, mixed, scan);
        let ex = mkexec(l, nh, state);
        let meta = mkmeta(4096);
        assert_eq!(
            teen6::savefile::model_len(&p, &ex, &meta) as usize,
            teen6::savefile::save(&p, &ex, &meta).len(),
            "model_len law for nh={nh} L={l} state={state:?}"
        );
    }
}

#[test]
fn save_load_save_byte_identity() {
    for (nh, l, rung, mixed, scan, state) in LAWS {
        let p = mkparams(nh, l, rung, mixed, scan);
        let ex = mkexec(l, nh, state);
        let meta = mkmeta(4096);
        let bytes = teen6::savefile::save(&p, &ex, &meta);
        assert_eq!(
            teen6::savefile::model_len(&p, &ex, &meta) as usize,
            bytes.len(),
            "nh={nh} L={l}"
        );
        let (p2, ex2, meta2) =
            teen6::savefile::load(&bytes).unwrap_or_else(|e| panic!("load failed: {e:?}"));
        assert_eq!(ex2.state, state);
        assert_eq!(ex2.h_layers.len(), l);
        assert_eq!(ex2.n_tokens, 0);
        assert_eq!(meta2.heldout_start, meta.heldout_start);
        assert_eq!(meta2.gen_seed, meta.gen_seed);
        assert_eq!(meta2.seed_chain, meta.seed_chain);
        let bytes2 = teen6::savefile::save(&p2, &ex2, &meta2);
        assert_eq!(bytes, bytes2, "save→load→save identity nh={nh} L={l}");
        deep_tensor_eq(&p2.deep, &p.deep, "loaded tensors");
        // param_count law per config
        let pc = p.param_count();
        let want = if p.deep.scan {
            deep_param_count_scan(nh, l)
        } else {
            deep_param_count(nh, l)
        };
        assert_eq!(pc, want);
        assert_eq!(p.param_count(), p.deep.param_count());
    }
}

#[test]
fn mixed_rung_tensor_equality_on_save_reload() {
    let p = mkparams(64, 2, Rung::R2, true, true);
    let ex = mkexec(2, 64, StateMatter::Fp16Sr);
    let meta = mkmeta(4096);
    let bytes = teen6::savefile::save(&p, &ex, &meta);
    let (p2, _, _) = teen6::savefile::load(&bytes).unwrap();
    assert!(p2.mixed_rungs);
    assert!(p2.deep.scan);
    // mixed-rungs law: the constructor forces the embedding and head to R0
    // and the middle matrices to R1, regardless of the --matter-rung passed.
    assert_eq!(p2.deep.embed.rung, Rung::R0);
    assert_eq!(p2.deep.blocks[0].w_in_c.rung, Rung::R1);
    assert_eq!(p2.deep.w_out.rung, Rung::R0);
    deep_tensor_eq(&p2.deep, &p.deep, "mixed-rung roundtrip");
}

// ---------------------------------------------------------------- tampering

#[test]
fn checksum_tamper_and_truncation() {
    let p = mkparams(32, 1, Rung::R0, false, false);
    let ex = mkexec(1, 32, StateMatter::Fp32);
    let meta = mkmeta(4096);
    let bytes = teen6::savefile::save(&p, &ex, &meta);
    assert!(bytes.len() > 128);

    // 1a. flip one payload byte mid-file → Checksum
    let mut bad = bytes.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0x80;
    match teen6::savefile::load(&bad) {
        Err(SaveError::Checksum) => {}
        Err(e) => panic!("expected Checksum, got {e:?}"),
        Ok(_) => panic!("expected Checksum, got Ok"),
    }

    // 1b. drop the last byte → the loader reads the final 4 payload bytes as
    //     the trailer and fails the whole-file checksum: Checksum (the
    //     checksum gate precedes the framing walk, so any truncation that
    //     disturbs the trailer is classified under the checksum umbrella).
    let mut short = bytes.clone();
    short.pop();
    match teen6::savefile::load(&short) {
        Err(SaveError::Checksum) => {}
        Err(e) => panic!("expected Checksum for a trailer-less file, got {e:?}"),
        Ok(_) => panic!("expected an error, got Ok"),
    }

    // 1c. declared section lengths that outrun the frame → the framing walk
    //     itself fails with Truncated / RangeViolation. These frames carry a
    //     RECOMPUTED trailer so the checksum gate passes and the truncation
    //     paths are actually exercised.
    let rebuild = |payload: &[u8]| -> Vec<u8> {
        let mut f = payload.to_vec();
        f.extend_from_slice(&fnv1a32(&f).to_le_bytes());
        f
    };
    // strip the trailer, cut everything from section 1's body onward, rebuild
    let cut = 8 + 20; // magic + s1 framing
    let header_only = &bytes[..cut];
    // 1c-i: the s1 header claims a 32-byte body but none follows → Truncated
    let mut f1 = Vec::new();
    f1.extend_from_slice(b"TEENV600");
    f1.extend_from_slice(&1u32.to_le_bytes());
    f1.extend_from_slice(&32u64.to_le_bytes());
    f1.extend_from_slice(&0u32.to_le_bytes());
    f1.extend_from_slice(&fnv1a32(&[0u8; 32]).to_le_bytes());
    // (body intentionally omitted; note the payload checksum matches the body
    // it *would* carry, so the failure comes from the framing walk)
    let f1 = rebuild(&f1);
    assert!(teen6::savefile::load(&f1).is_err(), "1c-i must fail");

    // header_only reference: the real file cut to the framing boundary loads
    // or fails depending on the payload, it must never panic — call it once.
    let _ = teen6::savefile::load(header_only);

    // sanity: the intact file still loads
    assert!(teen6::savefile::load(&bytes).is_ok());
}

#[test]
fn legacy_frames_are_refused() {
    // Frame: MAGIC + a valid section 1 (32-byte s1 body a deep save writes) +
    // the fnv1a32 trailer over everything before it. No 26/27 anywhere.
    let mut file = Vec::new();
    file.extend_from_slice(b"TEENV600");
    let mut h1 = Vec::new();
    for v in [32u64, 64, 0, 0] {
        h1.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(h1.len(), 32);
    // 20-byte framing: [u32 id][u64 len][u32 0][u32 fnv1a32]
    file.extend_from_slice(&1u32.to_le_bytes());
    file.extend_from_slice(&(h1.len() as u64).to_le_bytes());
    file.extend_from_slice(&0u32.to_le_bytes());
    file.extend_from_slice(&fnv1a32(&h1).to_le_bytes());
    file.extend_from_slice(&h1);
    file.extend_from_slice(&fnv1a32(&file).to_le_bytes());

    match teen6::savefile::load(&file) {
        Err(SaveError::BadVersion) => {}
        Err(SaveError::LegacyTail) => {
            panic!(
                "loader returned LegacyTail for a clean frame with no legacy section; \
                 the LegacyTail-before-BadVersion order only applies when 20-25 are present"
            )
        }
        Err(e) => panic!("expected BadVersion, got {e:?}"),
        Ok(_) => panic!("expected BadVersion, got Ok"),
    }

    // Now append one more section with id 20 (8-byte body, correct framing).
    let mut with20 = file[..file.len() - 4].to_vec();
    let body20 = [0u8, 1, 2, 3, 4, 5, 6, 7];
    with20.extend_from_slice(&20u32.to_le_bytes());
    with20.extend_from_slice(&(body20.len() as u64).to_le_bytes());
    with20.extend_from_slice(&0u32.to_le_bytes());
    with20.extend_from_slice(&fnv1a32(&body20).to_le_bytes());
    with20.extend_from_slice(&body20);
    with20.extend_from_slice(&fnv1a32(&with20).to_le_bytes());

    match teen6::savefile::load(&with20) {
        Err(SaveError::LegacyTail) => {}
        Err(e) => panic!("expected LegacyTail when section 20 is present, got {e:?}"),
        Ok(_) => panic!("expected LegacyTail, got Ok"),
    }
}

#[test]
fn both_sidekick_sections_are_refused() {
    // A hand-built frame carrying BOTH 26 and 27 → RangeViolation (checked
    // even before the per-section bodies are parsed).
    let mut file = Vec::new();
    file.extend_from_slice(b"TEENV600");
    for (id, body) in [
        (1u32, vec![0u8; 32]),
        (5u32, vec![0u8; 16]),
        (6u32, vec![0u8; 24]),
        (7u32, vec![0u8; 40]),
        (8u32, vec![0u8; 8]),
        (9u32, vec![0u8; 8]),
    ] {
        file.extend_from_slice(&id.to_le_bytes());
        file.extend_from_slice(&(body.len() as u64).to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&fnv1a32(&body).to_le_bytes());
        file.extend_from_slice(&body);
    }
    for id in [26u32, 27u32] {
        let mut body = Vec::new();
        for v in [2u64, 0, 32, 64] {
            body.extend_from_slice(&v.to_le_bytes());
        }
        file.extend_from_slice(&id.to_le_bytes());
        file.extend_from_slice(&(body.len() as u64).to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&fnv1a32(&body).to_le_bytes());
        file.extend_from_slice(&body);
    }
    file.extend_from_slice(&fnv1a32(&file).to_le_bytes());
    match teen6::savefile::load(&file) {
        Err(SaveError::RangeViolation) => {}
        Err(e) => panic!("expected RangeViolation for 26+27 together, got {e:?}"),
        Ok(_) => panic!("expected RangeViolation, got Ok"),
    }
}

#[test]
fn unknown_section_is_refused() {
    // A deep frame that also carries an unknown section 77 → UnknownSection.
    let p = mkparams(32, 1, Rung::R0, false, false);
    let ex = mkexec(1, 32, StateMatter::Fp32);
    let meta = mkmeta(4096);
    let good = teen6::savefile::save(&p, &ex, &meta);
    // splice a section 77 right before the trailer
    let body77 = vec![9u8; 8];
    let mut frame = good[..good.len() - 4].to_vec();
    frame.extend_from_slice(&77u32.to_le_bytes());
    frame.extend_from_slice(&(body77.len() as u64).to_le_bytes());
    frame.extend_from_slice(&0u32.to_le_bytes());
    frame.extend_from_slice(&fnv1a32(&body77).to_le_bytes());
    frame.extend_from_slice(&body77);
    frame.extend_from_slice(&fnv1a32(&frame).to_le_bytes());
    match teen6::savefile::load(&frame) {
        Err(SaveError::UnknownSection) => {}
        Err(e) => panic!("expected UnknownSection, got {e:?}"),
        Ok(_) => panic!("expected UnknownSection, got Ok"),
    }
}

// ------------------------------------------------------------ param counts

#[test]
fn param_count_formulas() {
    for nh in [1usize, 32, 48, 64, 256, 1024] {
        for l in [1usize, 2, 3, 4] {
            let (n, nl) = (nh as u128, l as u128);
            let want_recurrent: u128 =
                256 * n + nl * (4 * n * n + 2 * n) + n + 256 * n + 256;
            let want_scan: u128 = 256 * n + nl * (2 * n * n + 2 * n) + n + 256 * n + 256;
            assert_eq!(
                deep_param_count(nh, l) as u128,
                want_recurrent,
                "deep_param_count({nh},{l})"
            );
            assert_eq!(
                deep_param_count_scan(nh, l) as u128,
                want_scan,
                "deep_param_count_scan({nh},{l})"
            );
            assert_eq!(
                want_recurrent - want_scan,
                2 * nl * n * n,
                "scan omits the two recurrent n×n matrices per block"
            );
        }
    }
    // closed forms at n=64, L=2: P = 4Ln² + (2L+513)n + 256
    assert_eq!(deep_param_count(64, 2), 4 * 2 * 64 * 64 + (2 * 2 + 513) * 64 + 256);
    assert_eq!(
        deep_param_count_scan(64, 2),
        2 * 2 * 64 * 64 + (2 * 2 + 513) * 64 + 256
    );
    // Params::param_count agrees with DeepParams::param_count (scan and non-scan)
    let p1 = mkparams(64, 2, Rung::R0, false, false);
    let p2 = mkparams(64, 2, Rung::R0, false, true);
    assert_eq!(p1.param_count(), p1.deep.param_count());
    assert_eq!(p2.param_count(), p2.deep.param_count());
    // and with the actual tensor layout: sum of rows·cols over the tensors
    let sum_tensors = |p: &Params| -> u64 {
        let mut s = 0u64;
        s += (p.deep.nh * VOCAB) as u64;
        for b in &p.deep.blocks {
            s += (b.w_in_c.rows * b.w_in_c.cols) as u64;
            s += (b.w_in_g.rows * b.w_in_g.cols) as u64;
            s += (b.w_rec_c.rows * b.w_rec_c.cols) as u64;
            s += (b.w_rec_g.rows * b.w_rec_g.cols) as u64;
            s += b.b.len() as u64;
            s += b.norm_g.len() as u64;
        }
        s += p.deep.out_norm_g.len() as u64;
        s += (p.deep.w_out.rows * p.deep.w_out.cols) as u64;
        s += p.deep.b_out.len() as u64;
        s
    };
    assert_eq!(p1.param_count(), sum_tensors(&p1));
    assert_eq!(p2.param_count(), sum_tensors(&p2));
}

// ------------------------------------------------------------------ entropy

#[test]
fn entropy_helpers() {
    // a full uniform sweep of all 256 bytes → h1 == ln 256
    let uni: Vec<u8> = (0..4096u32).map(|i| (i % 256) as u8).collect();
    let h1 = teen6::vbytes::h1_unigram(&uni);
    assert!((h1 - (256f64).ln()).abs() < 1e-6, "h1={h1}");
    // two-byte repeating pattern → h2 == ln 2
    let two: Vec<u8> = (0..4096).map(|i| if i % 2 == 0 { 0xAB } else { 0xCD }).collect();
    let h2 = teen6::vbytes::h2_bigram(&two);
    assert!((h2 - (2f64).ln()).abs() < 1e-6, "h2={h2}");
    // the uniform sweep is also bigram-flat (all 256 wrap bigrams, prob 1/256;
    // the 4095-sample finite-size deviation is ~8e-6)
    let h2_uni = teen6::vbytes::h2_bigram(&uni);
    assert!((h2_uni - (256f64).ln()).abs() < 1e-4, "h2_uni={h2_uni}");
    // degenerate inputs
    assert!(f64::is_nan(teen6::vbytes::h1_unigram(&[])));
    assert!(f64::is_nan(teen6::vbytes::h2_bigram(&[1u8])));
    // the synthetic fallback corpus has genuine textual structure: it uses
    // well under half the alphabet (h1 ≪ ln 256), and its joint bigram
    // entropy h2 cannot be below h1 (data-processing inequality).
    let syn = crate_synthetic(4096);
    let syn_h1 = teen6::vbytes::h1_unigram(&syn);
    let syn_h2 = teen6::vbytes::h2_bigram(&syn);
    assert!(
        syn_h1 < (256f64).ln() - 1.0,
        "synthetic h1 {syn_h1} must sit clearly below ln(256) = {:.3}",
        (256f64).ln()
    );
    assert!(
        syn_h2 >= syn_h1 - 1e-9,
        "joint bigram entropy {syn_h2} ≥ unigram entropy {syn_h1}"
    );
    assert!(syn.len() >= 4096);
}

// --------------------------------------------------------------------- mask

#[test]
fn utf8_mask_all_lead_widths() {
    let fresh: Vec<f32> = (0..VOCAB).map(|b| b as f32 - 128.0).collect();
    let logits_idle: Vec<f32> = {
        let mask0 = Utf8Mask::new();
        let mut lg = fresh.clone();
        mask0.apply(&mut lg);
        lg
    };
    assert!(logits_idle.iter().all(|v| v.is_finite()));

    // 2-byte lead 0xC3 → exactly 1 pending continuation
    let mut mask = Utf8Mask::new();
    assert_eq!(mask.advance(0xC3), 1);
    let mut lg = fresh.clone();
    mask.apply(&mut lg);
    for (b, v) in lg.iter().enumerate() {
        if (0x80..=0xBF).contains(&b) {
            assert!(v.is_finite(), "continuation 0x{b:02X} must not be masked");
        } else {
            assert_eq!(*v, f32::NEG_INFINITY, "byte 0x{b:02X} should be -inf");
        }
    }
    assert_eq!(mask.advance(0x80), 0, "final continuation decrements to 0");
    let mut lg_after = (0..VOCAB).map(|b| b as f32 - 128.0).collect::<Vec<f32>>();
    mask.apply(&mut lg_after);
    assert!(
        lg_after.iter().all(|v| v.is_finite()),
        "with n_cont == 0 nothing is masked"
    );

    // 3-byte lead 0xE0 → 2 pending continuations
    let mut m2 = Utf8Mask::new();
    assert_eq!(m2.advance(0xE0), 2);
    let mut lg2 = fresh.clone();
    m2.apply(&mut lg2);
    assert_eq!(lg2[0x00], f32::NEG_INFINITY);
    assert!(!lg2[0x80..=0xBF].iter().any(|v| *v == f32::NEG_INFINITY));
    assert_eq!(m2.advance(0xA0), 1);
    assert_eq!(m2.advance(0xBF), 0);
    let mut lg3 = fresh.clone();
    m2.apply(&mut lg3);
    assert!(lg3.iter().all(|v| v.is_finite()));

    // 4-byte lead 0xF0 → 3 pending continuations
    let mut m3 = Utf8Mask::new();
    assert_eq!(m3.advance(0xF0), 3);
    assert_eq!(m3.advance(0x90), 2);
    assert_eq!(m3.advance(0x8C), 1);
    assert_eq!(m3.advance(0x80), 0);

    // non-lead bytes never arm the mask
    let mut m4 = Utf8Mask::new();
    assert_eq!(m4.advance(b'a'), 0);
    assert_eq!(m4.advance(0xC1), 0, "C1 is not a lead in the 0xC2..=0xDF arm");
    assert_eq!(m4.advance(0xF5), 0, "F5 is outside the 0xF0..=0xF4 arm");
    let mut lg4 = fresh.clone();
    m4.apply(&mut lg4);
    assert!(lg4.iter().all(|v| v.is_finite()));
}

// ------------------------------------------------------------- opt sidecar

#[test]
fn opt_ckpt_v3_roundtrips() {
    // v3 fp32: exact m/v restoration plus every header field
    for (nh, pc) in [(32usize, 26_912usize), (48, 60_560), (64, 107_968)] {
        let m: Vec<f32> = (0..pc).map(|i| (i as f32) * 0.25 - 10.25).collect();
        let v: Vec<f32> = (0..pc).map(|i| (i as f32) * 0.5 + 1.0).collect();
        assert!(teen6::opt_ckpt::load(&teen6::opt_ckpt::save(
            nh as u64, 1, nh, 64, &m, &v, [0u32; 8], 0, 0, 1,
        ))
        .is_ok());
        let key = [7u32, 0, 0, 0, 0, 0, 0, 9];
        let bytes = teen6::opt_ckpt::save(
            1234,
            8_000_000,
            nh,
            64,
            &m,
            &v,
            key,
            0x1234_5678,
            77,
            16,
        );
        assert_eq!(teen6::opt_ckpt::ckpt_len(pc as u64) as usize, bytes.len());
        let ck = teen6::opt_ckpt::load(&bytes).expect("v3 load");
        assert_eq!(ck.t, 1234);
        assert_eq!(ck.budget, 8_000_000);
        assert_eq!(ck.nh, nh);
        assert_eq!(ck.slab, 64);
        assert_eq!(ck.key, key);
        assert_eq!(ck.stream_pos, 0x1234_5678);
        assert_eq!(ck.updates, Some(77));
        assert_eq!(ck.chunk, Some(16));
        assert!(ck.q8.is_none());
        assert_eq!(ck.m, m, "exact m restoration");
        assert_eq!(ck.v, v, "exact v restoration");
    }

    // v2 q8: scales/codes equality and exact length law
    let pc = 107_968usize;
    let nb = pc.div_ceil(ADAM_Q8_BLOCK);
    let mut q8 = Q8AdamMoments::zeros(pc);
    for b in 0..nb {
        q8.m_scales[b] = 1.0e-3 + b as f32 * 1e-5;
        q8.v_scales[b] = 2.0e-3 + b as f32 * 2e-5;
        for j in 0..ADAM_Q8_BLOCK {
            q8.m_codes[b * ADAM_Q8_BLOCK + j] = ((j % 251) as i8 - 5) as u8;
            q8.v_codes[b * ADAM_Q8_BLOCK + j] = (j % 253) as u8;
        }
    }
    let key = [3u32; 8];
    let bytes = teen6::opt_ckpt::save_q8(4096, 0, 64, 64, &q8, key, 777, 512, 8);
    assert_eq!(teen6::opt_ckpt::ckpt_len_q8(pc as u64) as usize, bytes.len());
    let ck = teen6::opt_ckpt::load(&bytes).expect("v3 q8 load");
    let got = ck.q8.expect("q8 present on a v3 sidecar");
    assert_eq!(got.param_count, pc);
    assert_eq!(got.m_scales, q8.m_scales, "m scales exact");
    assert_eq!(got.v_scales, q8.v_scales, "v scales exact");
    assert_eq!(got.m_codes, q8.m_codes, "m codes exact");
    assert_eq!(got.v_codes, q8.v_codes, "v codes exact");
    assert_eq!(ck.key, key);
    assert_eq!(ck.stream_pos, 777);
    assert_eq!(ck.updates, Some(512));
    assert_eq!(ck.chunk, Some(8));

    // save_moments dispatches on the q8 arm
    let mut adam_q = AdamMoments::new_q8(pc as u64);
    adam_q.q8 = Some(q8);
    let b2 = teen6::opt_ckpt::save_moments(1, 0, 64, 64, &adam_q, key, 0, 1, 1);
    assert!(teen6::opt_ckpt::load(&b2).unwrap().q8.is_some());
    let adam_f = AdamMoments::new(26_912);
    let b3 = teen6::opt_ckpt::save_moments(1, 0, 32, 64, &adam_f, key, 0, 1, 1);
    assert!(teen6::opt_ckpt::load(&b3).unwrap().q8.is_none());
}

fn opt_section(out: &mut Vec<u8>, id: u32, body: &[u8]) {
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&fnv1a32(body).to_le_bytes());
    out.extend_from_slice(body);
}

#[test]
fn legacy_v1_sidecar_still_loads() {
    // Hand-build the pre-v3 fp32 layout (h1 body 40 B, no updates/chunk).
    let nh = 32usize;
    let pc = 26_912usize;
    let m: Vec<f32> = (0..pc).map(|i| i as f32 * 0.5 - 3.0).collect();
    let v: Vec<f32> = (0..pc).map(|i| i as f32 * 0.25 + 1.0).collect();
    let key = [9u32; 8];
    let mut f = Vec::new();
    f.extend_from_slice(b"TEENVOPT");
    let mut h1 = Vec::new();
    for x in [1u64, 1234, 8_000_000, nh as u64, 64] {
        h1.extend_from_slice(&x.to_le_bytes());
    }
    opt_section(&mut f, 1, &h1);
    let mut b2 = Vec::new();
    b2.extend_from_slice(&(pc as u64).to_le_bytes());
    for x in &m {
        b2.extend_from_slice(&x.to_le_bytes());
    }
    opt_section(&mut f, 2, &b2);
    let mut b3 = Vec::new();
    b3.extend_from_slice(&(pc as u64).to_le_bytes());
    for x in &v {
        b3.extend_from_slice(&x.to_le_bytes());
    }
    opt_section(&mut f, 3, &b3);
    let mut s4 = Vec::new();
    s4.extend_from_slice(&32u64.to_le_bytes());
    for k in key {
        s4.extend_from_slice(&k.to_le_bytes());
    }
    s4.extend_from_slice(&777u64.to_le_bytes());
    opt_section(&mut f, 4, &s4);
    let cs = fnv1a32(&f);
    f.extend_from_slice(&cs.to_le_bytes());

    let ck = teen6::opt_ckpt::load(&f).expect("legacy v1 sidecar loads");
    assert_eq!(ck.t, 1234);
    assert_eq!(ck.budget, 8_000_000);
    assert_eq!(ck.key, key);
    assert_eq!(ck.stream_pos, 777);
    assert_eq!(ck.updates, None, "v1 carries no update counter");
    assert_eq!(ck.chunk, None, "v1 carries no chunk geometry");
    assert_eq!(ck.m, m);
    assert_eq!(ck.v, v);
}

#[test]
fn adam_format_defaults() {
    let q = Q8AdamMoments::zeros(300);
    assert_eq!(q.param_count, 300);
    assert_eq!(q.block, ADAM_Q8_BLOCK);
    assert_eq!(q.m_scales.len(), 300usize.div_ceil(ADAM_Q8_BLOCK));
    assert_eq!(q.m_codes.len(), 300usize.div_ceil(ADAM_Q8_BLOCK) * ADAM_Q8_BLOCK);
    let (md, vd) = q.dequantize();
    assert_eq!(md.len(), 300);
    assert_eq!(vd.len(), 300);
}

// -------------------------------------------------------------------- gen

#[test]
fn greedy_generation_is_deterministic_and_warm_consistent() {
    let p = mkparams(32, 1, Rung::R0, false, false);
    let a = teen6::gen::deep_generate(&p.deep, b"a", 8, false, None, 1);
    let b = teen6::gen::deep_generate(&p.deep, b"a", 8, false, None, 1);
    assert_eq!(a.len(), 8);
    assert_eq!(a, b, "greedy generation must be deterministic");
    let c = teen6::gen::deep_generate(&p.deep, b"a", 8, false, Some(0.5), 1);
    let d = teen6::gen::deep_generate(&p.deep, b"a", 8, false, Some(0.5), 1);
    assert_eq!(c, d, "temperature generation must be seed-deterministic");
    // warm bootstrap from all-zero states equals the cold path (None = zeros)
    let warm_zero = vec![vec![0.0f32; p.deep.nh]; p.deep.layers];
    let e = teen6::gen::deep_generate_warm(&p.deep, warm_zero, b"a", 8, false, None, 1);
    assert_eq!(e, a, "zero warm states equal the cold-start generation");
    // prompt and length affect the output plausibly
    let f = teen6::gen::deep_generate(&p.deep, b"b", 8, false, None, 1);
    assert_eq!(f.len(), 8);
}

// ---------------------------------------------------------- frame surgery

/// Parse a TEENV600 frame into (section id, body) pairs (test-side mirror of
/// the loader's framing walk; the trailer is verified by `load`).
fn parse_frame(bytes: &[u8]) -> Vec<(u32, Vec<u8>)> {
    assert_eq!(&bytes[..8], b"TEENV600");
    let end = bytes.len() - 4;
    let mut cur = 8usize;
    let mut out = Vec::new();
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        let body = bytes[cur + 20..cur + 20 + len].to_vec();
        out.push((id, body));
        cur += 20 + len;
    }
    assert_eq!(cur, end, "frame sections must tile the payload exactly");
    out
}

/// Rebuild a frame with fresh per-section checksums and a fresh trailer.
fn build_frame(sections: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(b"TEENV600");
    for (id, body) in sections {
        f.extend_from_slice(&id.to_le_bytes());
        f.extend_from_slice(&(body.len() as u64).to_le_bytes());
        f.extend_from_slice(&0u32.to_le_bytes());
        f.extend_from_slice(&fnv1a32(body).to_le_bytes());
        f.extend_from_slice(body);
    }
    let cs = fnv1a32(&f);
    f.extend_from_slice(&cs.to_le_bytes());
    f
}

fn nonzero_exec(layers: usize, nh: usize, state: StateMatter) -> Exec {
    let mut ex = mkexec(layers, nh, state);
    for (l, h) in ex.h_layers.iter_mut().enumerate() {
        for (i, v) in h.iter_mut().enumerate() {
            *v = (l * nh + i) as f32 * 0.25 + 0.5;
        }
    }
    for (l, hq) in ex.h_q_layers.iter_mut().enumerate() {
        for (i, b) in hq.iter_mut().enumerate() {
            *b = (l * 251 + i * 7 + 1) as u8;
        }
    }
    ex
}

#[test]
fn s5_mirror_mismatch_is_state_payload() {
    let p = mkparams(32, 2, Rung::R0, false, false);
    let ex = nonzero_exec(2, 32, StateMatter::Fp16Sr);
    let meta = mkmeta(4096);
    let good = teen6::savefile::save(&p, &ex, &meta);
    assert!(teen6::savefile::load(&good).is_ok());

    // Doctor the last-layer hq mirror byte (s5 body: [h_len][hq_len][hq][h]).
    let mut secs = parse_frame(&good);
    let s5 = secs.iter_mut().find(|(id, _)| *id == 5).unwrap();
    s5.1[16] ^= 0x01;
    match teen6::savefile::load(&build_frame(&secs)) {
        Err(SaveError::StatePayload) => {}
        Err(e) => panic!("expected StatePayload for hq mirror, got {e:?}"),
        Ok(_) => panic!("expected StatePayload for hq mirror, got Ok"),
    }

    // Doctor the last-layer f32 h mirror word.
    let mut secs = parse_frame(&good);
    let s5 = secs.iter_mut().find(|(id, _)| *id == 5).unwrap();
    let h_off = 16 + hq_wire_len(32, StateMatter::Fp16Sr);
    s5.1[h_off] ^= 0x01;
    match teen6::savefile::load(&build_frame(&secs)) {
        Err(SaveError::StatePayload) => {}
        Err(e) => panic!("expected StatePayload for h mirror, got {e:?}"),
        Ok(_) => panic!("expected StatePayload for h mirror, got Ok"),
    }

    // A wrong hq wire length in the s5 header is the other StatePayload arm.
    let mut secs = parse_frame(&good);
    let s5 = secs.iter_mut().find(|(id, _)| *id == 5).unwrap();
    s5.1[8..16].copy_from_slice(&0u64.to_le_bytes());
    match teen6::savefile::load(&build_frame(&secs)) {
        Err(SaveError::StatePayload) => {}
        Err(e) => panic!("expected StatePayload for hq length, got {e:?}"),
        Ok(_) => panic!("expected StatePayload for hq length, got Ok"),
    }
}

#[test]
fn duplicate_section_id_is_refused() {
    let p = mkparams(32, 1, Rung::R0, false, false);
    let ex = mkexec(1, 32, StateMatter::Fp32);
    let good = teen6::savefile::save(&p, &ex, &mkmeta(4096));
    let mut secs = parse_frame(&good);
    let s8 = secs.iter().find(|(id, _)| *id == 8).unwrap().clone();
    secs.push(s8);
    match teen6::savefile::load(&build_frame(&secs)) {
        Err(SaveError::RangeViolation) => {}
        Err(e) => panic!("expected RangeViolation for duplicate id, got {e:?}"),
        Ok(_) => panic!("expected RangeViolation for duplicate id, got Ok"),
    }
}

#[test]
fn legacy_section_10_with_deep_payload_is_refused() {
    let p = mkparams(32, 1, Rung::R0, false, false);
    let ex = mkexec(1, 32, StateMatter::Fp32);
    let good = teen6::savefile::save(&p, &ex, &mkmeta(4096));
    let mut secs = parse_frame(&good);
    secs.push((10, vec![0u8; 8]));
    match teen6::savefile::load(&build_frame(&secs)) {
        Err(SaveError::LegacyTail) => {}
        Err(e) => panic!("expected LegacyTail for 10+26, got {e:?}"),
        Ok(_) => panic!("expected LegacyTail for 10+26, got Ok"),
    }
}

#[test]
fn eval_shift_bounds_are_enforced() {
    let p = mkparams(32, 1, Rung::R0, false, false);
    let ex = mkexec(1, 32, StateMatter::Fp32);
    let good = teen6::savefile::save(&p, &ex, &mkmeta(4096));
    for bad_shift in [0u64, 64, 100] {
        let mut secs = parse_frame(&good);
        let s7 = secs.iter_mut().find(|(id, _)| *id == 7).unwrap();
        s7.1[24..32].copy_from_slice(&bad_shift.to_le_bytes());
        match teen6::savefile::load(&build_frame(&secs)) {
            Err(SaveError::RangeViolation) => {}
            Err(e) => panic!("eval_shift {bad_shift}: expected RangeViolation, got {e:?}"),
            Ok(_) => panic!("eval_shift {bad_shift}: expected RangeViolation, got Ok"),
        }
    }
    // 63 is the documented upper bound and must load.
    let mut secs = parse_frame(&good);
    let s7 = secs.iter_mut().find(|(id, _)| *id == 7).unwrap();
    s7.1[24..32].copy_from_slice(&63u64.to_le_bytes());
    assert!(teen6::savefile::load(&build_frame(&secs)).is_ok());
}

#[test]
fn extreme_shapes_roundtrip() {
    for (nh, layers, slab, rung, mixed, scan, state) in [
        (32, 64, 64, Rung::R0, false, false, StateMatter::Fp32),
        (32, 1, 1, Rung::R0, false, false, StateMatter::Fp32),
        (32, 1, 256, Rung::R0, false, false, StateMatter::Fp32),
        (32, 2, 1, Rung::R1, false, false, StateMatter::Int8Sr),
        (32, 2, 256, Rung::R2, true, true, StateMatter::Fp16Sr),
    ] {
        let mut rng = SplitMix64::new(0xC0FFEE);
        let p = Params::new_deep_ex(nh, slab, layers, rung, mixed, scan, &mut rng);
        let ex = mkexec(layers, nh, state);
        let meta = mkmeta(4096);
        let bytes = teen6::savefile::save(&p, &ex, &meta);
        assert_eq!(
            teen6::savefile::model_len(&p, &ex, &meta) as usize,
            bytes.len(),
            "model_len law nh={nh} L={layers} slab={slab}"
        );
        let (p2, ex2, _) = teen6::savefile::load(&bytes).unwrap_or_else(|e| {
            panic!("load nh={nh} L={layers} slab={slab}: {e:?}")
        });
        assert_eq!(p2.deep.layers, layers);
        assert_eq!(p2.slab, slab);
        assert_eq!(ex2.h_layers.len(), layers);
        let bytes2 = teen6::savefile::save(&p2, &ex2, &meta);
        assert_eq!(bytes, bytes2, "roundtrip nh={nh} L={layers} slab={slab}");
    }
}

#[test]
fn chunk_update_bookkeeping_law() {
    use teen6::gpu::util::{adam_bias_corrections, update_count};
    for chunk in [1u64, 2, 3, 7, 64, 4096] {
        for tokens in [0u64, 1, 2, 3, 17, 4095, 4096, 100_000] {
            assert_eq!(
                update_count(tokens, chunk),
                tokens.div_ceil(chunk),
                "update_count({tokens}, {chunk})"
            );
        }
    }
    // Adam bias correction counts updates, not bytes.
    assert_eq!(update_count(4096, 1), 4096);
    assert_eq!(update_count(4096, 64), 64);
    let (bc1_1, bc2_1) = adam_bias_corrections(update_count(4096, 1));
    let (bc1_64, bc2_64) = adam_bias_corrections(update_count(4096, 64));
    assert_ne!(bc1_1, bc1_64);
    assert_ne!(bc2_1, bc2_64);
}

#[test]
fn rng_reseat_law_is_deterministic_and_fresh() {
    use teen6::gpu::util::stream_reseat;
    use teen6::u::restart_fresh;
    let key = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let next = restart_fresh(key);
    assert_ne!(next, key, "reseat must change the key");
    assert_eq!(next, restart_fresh(key), "reseat chain is deterministic");
    assert_ne!(restart_fresh(next), next, "chain keeps advancing");
    // A long reseat chain must not repeat a key (no cursor-restart replay).
    let mut seen = std::collections::HashSet::new();
    let mut k = key;
    for _ in 0..1000 {
        assert!(seen.insert(k), "reseat chain repeated a key");
        k = restart_fresh(k);
    }

    // Below the boundary the window is untouched.
    assert_eq!(stream_reseat(key, 100, 1000), None);
    // At/over the boundary the same transition applies on driver and resume.
    let boundary = (1u64 << 32) - 500;
    let (k_driver, pos_driver) = stream_reseat(key, boundary, 1000).unwrap();
    let (k_resume, pos_resume) = stream_reseat(key, boundary, 1000).unwrap();
    assert_eq!(pos_driver, 0);
    assert_eq!(k_driver, next);
    assert_eq!((k_resume, pos_resume), (k_driver, pos_driver));
}

// ------------------------------------------------------------------ helpers

fn crate_synthetic(len: usize) -> Vec<u8> {
    // Mirrors tests/common/mod.rs::synthetic_bytes so laws.rs stays standalone.
    const PHRASE: &[u8] = b"the quick brown fox jumps over the lazy dog. \
PACK MY BOX WITH FIVE DOZEN LIQUOR JUGS 0123456789! ";
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let p = PHRASE[i % PHRASE.len()];
        let gen: u8 = ((i / PHRASE.len()) % 4) as u8;
        let b = if gen == 0 {
            p
        } else {
            0x20 + (p.wrapping_sub(0x20).wrapping_add(gen.wrapping_mul(19))) % 95
        };
        out.push(b);
    }
    out
}

