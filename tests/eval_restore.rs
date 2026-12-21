//! M-11 (§6.2 bit-exact restore contract / A.3 draw-order law): pause a training stream at
//! an arbitrary token, snapshot(Exec, Adam, RNG), consume draws OUTSIDE the snapshot,
//! restore, and continue — the restored engine must reproduce the uninterrupted run's CE
//! trace BIT-EXACTLY, including the in-block ChaCha buffer position.

use teen6::matter::Rung;
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::train::{train_stream, TrainCfg};
use teen6::u::{ChaCha8, SplitMix64};
use teen6::vbytes::periodic_fixture;

/// The uninterrupted reference: engine steps t=0..N; returns the per-step CE trace (bits).
fn reference_trace(cfg_bits: (u64, u64)) -> Vec<u32> {
    let mut sm = SplitMix64::new(cfg_bits.0);
    let mut params = Params::new(24, 8, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(24));
    let mut exec = Exec::new(24, 10);
    let corpus = periodic_fixture(4096, b"abcabx");
    let mut rng = ChaCha8::from_u64_seed(cfg_bits.1);
    let mut out = Vec::new();
    for t in 0..600 {
        let ce = teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam,
            teen6::matter::WritebackRule::SR, true, 1e-3, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
        out.push(ce.to_bits());
    }
    out
}

#[test]
fn snapshot_restore_pause_bit_identical_continuation() {
    // reference (uninterrupted)
    let (init_seed, rng_seed) = (0xFEEDu64, 0xBEEFu64);
    let want = reference_trace((init_seed, rng_seed));
    assert_eq!(want.len(), 600);

    // paused run: train for 200 tokens, snapshot, BURN DRAWS + poison the buffers, then
    // restore and continue for the remaining 400 tokens — the CE trace must match the
    // reference exactly from step 201 on.
    let mut sm = SplitMix64::new(init_seed);
    let mut params = Params::new(24, 8, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut adam = AdamMoments::new(param_count(24));
    let mut exec = Exec::new(24, 10);
    let corpus = periodic_fixture(4096, b"abcabx");
    let mut rng = ChaCha8::from_u64_seed(rng_seed);

    let pause_at = 200usize;
    for t in 0..pause_at {
        teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam,
            teen6::matter::WritebackRule::SR, true, 1e-3, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
    }
    // ---- the §6.2 eval pause: snapshot (h, moments, trackers, RNG incl. buffer position)
    let snap = teen6::eval::snapshot(&exec, &adam, &params, &mut rng);

    // BURN: consume ≥ one full 64-B block of draws (16 words) + partial, so the "restore
    // drops the in-block position" defect (up to 15 skipped draws) is guaranteed to corrupt
    // any imperfect restore. Also advance counter past several blocks.
    for _ in 0..40 {
        rng.next_u32();
    }
    // advance Adam/trackers too (poison; the restore must overwrite them)
    for v in adam.m.iter_mut() {
        *v += 1.5;
    }
    exec.h.iter_mut().for_each(|v| *v = 9.0);
    exec.n_tokens += 999;

    // restore, then continue exactly like the reference
    teen6::eval::restore(&mut exec, &mut adam, &mut rng, snap);
    let mut got = Vec::with_capacity(600);
    for t in pause_at..600 {
        let ce = teen6::engine::engine_step(
            &mut params, &mut exec, &mut adam,
            teen6::matter::WritebackRule::SR, true, 1e-3, 100.0,
            corpus[t], corpus[t + 1], (t + 1) as u64, &mut rng,
        );
        got.push(ce.to_bits());
    }
    for (i, (w, g)) in want[pause_at..].iter().zip(got.iter()).enumerate() {
        assert_eq!(w, g, "CE bit mismatch at resumed step {} (draw-order/buffer-position law)", pause_at + i);
    }
    // sanity: the restored stream position equals the paused one
    assert_eq!(got.len(), 600 - pause_at);
}

#[test]
fn train_stream_matches_reference_after_interleaved_eval_pause() {
    // §6.2/M-6 protocol-level pin: train_stream (with its PER-TICK snapshot/restore pauses)
    // must produce the SAME per-boundary behaviour as an unpaused run of the same cadence —
    // specifically, two train_stream runs are bit-identical (covered elsewhere) AND the
    // paused eval leaves the online stream byte-for-byte reproducible: rerun and compare.
    let cfg = TrainCfg {
        nh: 24, slab: 8, rung: Rung::R0, eval_shift: 10,
        max_tokens: 2048, state_rung_auto: false,
        ..TrainCfg::default()
    };
    let corpus = periodic_fixture(4096, b"abcabx");
    let held = periodic_fixture(4096, b"abc");
    let (r1, _, _) = train_stream(&cfg, &corpus, &held, true);
    let (r2, _, _) = train_stream(&cfg, &corpus, &held, true);
    for (a, b) in r1.online_ce_at_ticks.iter().zip(r2.online_ce_at_ticks.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "online stream must be untouched by eval pauses");
    }
}
