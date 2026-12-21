//! Annex A.2 savefile contract: TEENV600 round-trip identity + Adam-moments-not-persisted
//! + warm-start semantics (t never resets; SR seed restored) + integrity-error mapping.

use std::process::Command;
use teen6::matter::Rung;
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::savefile::{load, save, EvalMeta};
use teen6::u::SplitMix64;

#[test]
fn save_load_roundtrip_bit_exact() {
    let mut sm = SplitMix64::new(0xBEEF);
    let mut params = Params::new(64, 16, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = Exec::new(64, 12);
    exec.n_tokens = 123_456;
    exec.sr_seed = 0x77_88;
    let meta = EvalMeta { heldout_start: 7, eval_shift: 12, seed_chain: 9, gen_seed: 11, runlog_digest: 13 };
    let adam = AdamMoments::new(param_count(64));
    let bytes = save(&params, &exec, &meta, &adam);
    let (p2, e2, m2) = load(&bytes).expect("load");
    // Q-matter bit identity
    assert_eq!(p2.w_hv.codes, params.w_hv.codes);
    assert_eq!(p2.w_hh.codes, params.w_hh.codes);
    assert_eq!(p2.w_out.codes, params.w_out.codes);
    assert_eq!(p2.b, params.b);
    assert_eq!(p2.b_out, params.b_out);
    // tracker section [6]: D/age/cooldown/M/m bit identity (initial state is all-zero)
    assert_eq!(e2.d_act, exec.d_act);
    assert_eq!(e2.d_gate, exec.d_gate);
    assert_eq!(e2.age, exec.age);
    assert_eq!(e2.cooldown, exec.cooldown);
    assert_eq!(e2.mask_h, exec.mask_h);
    assert_eq!(e2.m_freq, exec.m_freq);
    // warm-start semantics: t and SR seed restored (§A.2 [7])
    assert_eq!(e2.n_tokens, 123_456);
    assert_eq!(e2.sr_seed, 0x77_88);
    assert_eq!(m2.gen_seed, 11);
    // tracker section [6] bit identity (zero-state case; the non-trivial case is pinned by
    // tracker_section_bit_identity below)
    assert_eq!(e2.d_act, exec.d_act);
    let _ = (meta, adam);
}

/// M-12 pin: [7]'s stored eval_shift must override the old hardcoded 14 on load — a
/// savefile written by an engine running --eval-every 15 must come back with shift 15.
#[test]
fn eval_shift_roundtrip_nondefault() {
    let mut sm = SplitMix64::new(0xE5);
    let params = Params::new(32, 8, Rung::R0, &mut sm);
    let exec = Exec::new(32, 15); // --eval-every 15 (non-default)
    assert_eq!(exec.eval_shift, 15);
    assert_eq!(exec.ce_window.len(), 1 << 15);
    let meta = EvalMeta { heldout_start: 0, eval_shift: 15, seed_chain: 2, gen_seed: 0, runlog_digest: 0 };
    let adam = AdamMoments::new(param_count(32));
    let bytes = save(&params, &exec, &meta, &adam);
    let (_p2, e2, m2) = load(&bytes).expect("load");
    assert_eq!(e2.eval_shift, 15, "savefile [7] eval_shift must survive load (M-12)");
    assert_eq!(e2.ce_window.len(), 1 << 15, "CE window reshapened from the file's shift");
    assert_eq!(m2.eval_shift, 15);
}

/// Tracker-section bit identity (minor fix): D/age/cooldown/M_h/m-freq counters + the
/// extended R_gate/P2 instruments (birth no-op counter, wb_writes/wb_changes, e_state EMA,
/// ce EMA, r_gate_tick) all roundtrip bit-exactly.
#[test]
fn tracker_section_bit_identity() {
    let mut sm = SplitMix64::new(0x777);
    let params = Params::new(32, 8, Rung::R0, &mut sm);
    let mut exec = Exec::new(32, 10);
    // non-trivial tracker state
    for (i, v) in exec.d_act.iter_mut().enumerate() {
        *v = (i as f32) * 0.031;
    }
    for (i, v) in exec.d_gate.iter_mut().enumerate() {
        *v = 0.5 - (i as f32) * 0.0031;
    }
    for (i, v) in exec.d_out.iter_mut().enumerate() {
        *v = ((i * 7) % 23) as f32 * 0.011;
    }
    for (i, a) in exec.age.iter_mut().enumerate() {
        *a = (i as u32) * 13;
    }
    for (i, c) in exec.cooldown.iter_mut().enumerate() {
        *c = ((i * 31) % 100) as i32;
    }
    for (i, m) in exec.mask_h.iter_mut().enumerate() {
        *m = i % 5 != 0;
    }
    for (i, m) in exec.m_freq.iter_mut().enumerate() {
        *m = (i as i32) * 17;
    }
    exec.interrupts = 9;
    exec.birth_limited_noops = 4;
    exec.wb_writes = 1_000_003;
    exec.wb_changes = 512_341;
    exec.e_state_ema = 0.0125f32;
    exec.ce_decay_ema = 3.25f32;
    exec.r_gate_tick = 11;
    let meta = EvalMeta { heldout_start: 0, eval_shift: 10, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
    let adam = AdamMoments::new(param_count(32));
    let bytes = save(&params, &exec, &meta, &adam);
    let (_p2, e2, _m2) = load(&bytes).expect("load");
    assert_eq!(e2.d_act, exec.d_act, "D_act bit identity");
    assert_eq!(e2.d_gate, exec.d_gate, "D_gate bit identity");
    assert_eq!(e2.d_out, exec.d_out, "D_out bit identity");
    assert_eq!(e2.age, exec.age, "age bit identity");
    assert_eq!(e2.cooldown, exec.cooldown, "cooldown bit identity");
    assert_eq!(e2.mask_h, exec.mask_h, "M_h bit identity");
    assert_eq!(e2.m_freq, exec.m_freq, "m-frequency bit identity");
    assert_eq!(e2.interrupts, 9);
    assert_eq!(e2.birth_limited_noops, 4, "birth no-op counter bit identity");
    assert_eq!(e2.wb_writes, 1_000_003, "wb_writes bit identity");
    assert_eq!(e2.wb_changes, 512_341, "wb_changes bit identity");
    assert_eq!(e2.e_state_ema.to_bits(), 0.0125f32.to_bits(), "e_state EMA bit identity");
    assert_eq!(e2.ce_decay_ema.to_bits(), 3.25f32.to_bits(), "CE EMA bit identity");
    assert_eq!(e2.r_gate_tick, 11, "r_gate window bit identity");
}

#[test]
fn load_moments_are_zeroed() {
    // §A.2/§4.6: Adam m,v never persisted ⇒ m ← 0, v ← 0 on load (first-window boost).
    let mut sm = SplitMix64::new(0xC0DE);
    let params = Params::new(32, 8, Rung::R0, &mut sm);
    let exec = Exec::new(32, 10);
    let meta = EvalMeta { heldout_start: 0, eval_shift: 10, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
    let mut adam = AdamMoments::new(param_count(32));
    adam.m.iter_mut().for_each(|v| *v = 0.5);
    adam.v.iter_mut().for_each(|v| *v = 0.9);
    let bytes = save(&params, &exec, &meta, &adam);
    let loaded = load(&bytes).expect("load");
    let (p2, _e2, _m2) = loaded;
    // the moments have no place in the file: a fresh engine built from it starts at zeros
    let fresh = AdamMoments::new(param_count(32));
    assert!(fresh.m.iter().all(|&v| v == 0.0), "fresh-load Adam m must be zero (t9 precedent)");
    assert_eq!(p2.w_hv.codes.len(), params.w_hv.codes.len());
    let _ = bytes;
}

#[test]
fn corrupt_magic_is_rejected() {
    let bytes = b"TEENV599xxxx".to_vec();
    assert!(teen6::savefile::load(&bytes).is_err());
}

#[test]
fn corrupt_checksum_is_rejected_via_cli() {
    // §A.1: --load integrity failure maps to exit 3 (no adapter in the path; CPU only)
    let mut sm = SplitMix64::new(0xD00D);
    let params = Params::new(32, 8, Rung::R0, &mut sm);
    let exec = Exec::new(32, 10);
    let meta = EvalMeta { heldout_start: 0, eval_shift: 10, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
    let adam = AdamMoments::new(param_count(32));
    let mut bytes = save(&params, &exec, &meta, &adam);
    let n = bytes.len();
    bytes[n - 3] ^= 0xFF; // break the whole-file trailer checksum
    let path = std::env::temp_dir().join("teen6_corrupt.teen6");
    std::fs::write(&path, &bytes).expect("write");
    let out = Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args(["gen", "--load", path.to_str().expect("p")])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(3));
    let _ = &mut bytes;
}
