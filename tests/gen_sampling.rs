//! Memo-item-5 sampling laws, host-only (no GPU): `Sampling::default()` keeps
//! the pre-change byte-exact behavior, the CTRL penalty is unique-byte exact,
//! greedy never touches the RNG chain, and the identity values of top_p/min_p
//! are no-ops. A tiny freshly seeded deep model exercises the real
//! `deep_generate` path.

use teen6::gen::{apply_repetition_penalty, deep_generate, Sampling};
use teen6::matter::Rung;
use teen6::model::DeepParams;
use teen6::u::SplitMix64;

const PROMPT: &[u8] = b"teen6 gen law";
const N: usize = 32;
const SEED: u64 = 0xBEEF;

fn tiny_model() -> DeepParams {
    DeepParams::new_ex(
        16,
        4,
        2,
        Rung::R0,
        false,
        false,
        &mut SplitMix64::new(0x1A2B3C4D5E6F7081),
    )
}

// (a) rep_penalty 1.0 is a no-op even in greedy: both division and
// multiplication by 1.0 leave the argmax and every logit unchanged, so the two
// runs emit identical byte vectors.
#[test]
fn default_greedy_matches_penalty_1_0() {
    let p = tiny_model();
    let base = deep_generate(&p, PROMPT, N, false, Sampling::default(), SEED);
    let pen1 = deep_generate(
        &p,
        PROMPT,
        N,
        false,
        Sampling {
            rep_penalty: Some(1.0),
            ..Sampling::default()
        },
        SEED,
    );
    assert_eq!(
        base, pen1,
        "repetition penalty 1.0 must be a no-op (default == penalty 1.0)"
    );
}

// (b) The unique-byte CTRL penalty, pinned by hand-built logits: positive
// halves, negative doubles (penalty 2.0), zero stays zero, -inf passes
// through, and a byte appearing twice in the history is penalized exactly once.
#[test]
fn penalty_math_unit() {
    let mut logits = [0.0f32; 256];
    logits[0x62] = 2.0; // 'b': positive, duplicated in history
    logits[0x61] = -2.0; // 'a': negative
    logits[0x63] = 0.0; // 'c': zero
    logits[0x64] = f32::NEG_INFINITY; // 'd': -inf
    logits[0x65] = 7.5; // 'e': outside the history, untouched
    let history = [0x62u8, 0x61, 0x62, 0x63, 0x64, 0x62];
    apply_repetition_penalty(&mut logits, &history, 2.0);
    assert_eq!(logits[0x62], 1.0, "positive logit halves exactly once");
    assert_eq!(logits[0x61], -4.0, "negative logit doubles");
    assert_eq!(logits[0x63], 0.0, "zero logit stays zero");
    assert_eq!(
        logits[0x64],
        f32::NEG_INFINITY,
        "-inf passes through unchanged"
    );
    assert_eq!(logits[0x65], 7.5, "bytes outside the history are untouched");
}

// (c) Greedy consumes none of the RNG stream: two greedy runs that differ only
// in gen_seed must produce identical output.
#[test]
fn greedy_consumes_no_rng_stream() {
    let p = tiny_model();
    let a = deep_generate(&p, PROMPT, N, false, Sampling::default(), 7);
    let b = deep_generate(&p, PROMPT, N, false, Sampling::default(), 99);
    assert_eq!(
        a, b,
        "greedy decoding must not consume gen_rng draws (seed-independent)"
    );
}

// (d) top_p 1.0 is byte-identical to top_p None: the nucleus code skips
// entirely at 1.0 (no renormalization may kick in from float shortfall).
#[test]
fn top_p_1_is_identity() {
    let p = tiny_model();
    let base = deep_generate(
        &p,
        PROMPT,
        N,
        false,
        Sampling {
            temp: Some(1.0),
            ..Sampling::default()
        },
        SEED,
    );
    let tp1 = deep_generate(
        &p,
        PROMPT,
        N,
        false,
        Sampling {
            temp: Some(1.0),
            top_p: Some(1.0),
            ..Sampling::default()
        },
        SEED,
    );
    assert_eq!(base, tp1, "top_p 1.0 must be identical to top_p off");
}

// (e) min_p 0.0 is byte-identical to min_p None: the filter skips entirely at
// 0.0 (the probability floor would be zero anyway).
#[test]
fn min_p_0_is_identity() {
    let p = tiny_model();
    let base = deep_generate(
        &p,
        PROMPT,
        N,
        false,
        Sampling {
            temp: Some(1.0),
            ..Sampling::default()
        },
        SEED,
    );
    let mp0 = deep_generate(
        &p,
        PROMPT,
        N,
        false,
        Sampling {
            temp: Some(1.0),
            min_p: Some(0.0),
            ..Sampling::default()
        },
        SEED,
    );
    assert_eq!(base, mp0, "min_p 0.0 must be identical to min_p off");
}

// (f) Determinism: the same Sampling and seed reproduce the same bytes across
// calls (the RNG chain is a pure function of the seed).
#[test]
fn deterministic_same_seed() {
    let p = tiny_model();
    let samp = Sampling {
        temp: Some(0.9),
        rep_penalty: Some(1.15),
        rep_window: 16,
        top_p: Some(0.9),
        min_p: Some(0.05),
    };
    let a = deep_generate(&p, PROMPT, N, false, samp, SEED);
    let b = deep_generate(&p, PROMPT, N, false, samp, SEED);
    assert_eq!(a, b, "same sampling controls and seed must be reproductive");
}

// (g) The rolling history window defaults to 64 bytes.
#[test]
fn history_window_default_is_64() {
    assert_eq!(Sampling::default().rep_window, 64);
    assert!(Sampling::default().temp.is_none());
    assert!(Sampling::default().rep_penalty.is_none());
    assert!(Sampling::default().top_p.is_none());
    assert!(Sampling::default().min_p.is_none());
}
