//! §6.1 generation: UTF-8 continuation mask contract (shape-only, v4/teen5 convention),
//! warm-bootstrap equivalence + greedy determinism + byte-loop legality.

use teen6::matter::Rung;
use teen6::model::Params;
use teen6::u::SplitMix64;

#[test]
fn utf8_mask_never_torn_sequences() {
    let mut m = teen6::gen::Utf8Mask::new();
    // a lead byte opens 3 pending continuations; only 0x80..0xBF survives while open
    m.advance(0xF0);
    assert_eq!(m.n_cont, 3);
    let mut logits = vec![0.0f32; 256];
    logits[0x41] = 9.0; // 'A' — must be masked out
    logits[0x80] = 1.0;
    logits[0x9F] = 5.0;
    m.apply(&mut logits);
    assert_eq!(logits[0x41], f32::NEG_INFINITY);
    assert!(logits[0x80] > f32::NEG_INFINITY && logits[0x9F] > f32::NEG_INFINITY);
    // three continuations close the sequence; after that 'A' is legal again
    m.advance(0x80);
    m.advance(0x80);
    m.advance(0x80);
    assert_eq!(m.n_cont, 0);
    logits = vec![0.0f32; 256];
    logits[0x41] = 0.5;
    m.apply(&mut logits);
    assert!(logits[0x41] > f32::NEG_INFINITY);
    // depth-independence (teen5 T5/I7 pin): F4 → 3, E0 → 2, C2 → 1
    assert_eq!(teen6::gen::utf8_byte_mask(0xF0), (3, false));
    assert_eq!(teen6::gen::utf8_byte_mask(0xE0), (2, false));
    assert_eq!(teen6::gen::utf8_byte_mask(0xC2), (1, false));
    assert_eq!(teen6::gen::utf8_byte_mask(0x41), (0, false));
}

#[test]
fn bootstrap_cold_equals_zero_start_and_generate_is_deterministic() {
    let mut sm = SplitMix64::new(0x9_101);
    let mut params = Params::new(32, 8, Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let prompt = b"abc".to_vec();
    // cold bootstrap: h0 = 0 (§6.1 mode a)
    let h = teen6::gen::bootstrap(&params, &prompt, None);
    assert!(h.iter().any(|&v| v != 0.0));
    // greedy generation is bit-reproducible across two runs
    let a = teen6::gen::generate(&params, &prompt, 32, false, None, 0);
    let b = teen6::gen::generate(&params, &prompt, 32, false, None, 0);
    assert_eq!(a, b);
    assert_eq!(a.len(), 32);
    // no torn sequences may ever leave the sampler (mask law, shape-only validity)
    let seq = teen6::gen::generate(&params, &prompt, 512, false, None, 0);
    let mut m = teen6::gen::Utf8Mask::new();
    for &byte in &seq {
        assert!(m.n_cont == 0 || (0x80..=0xBF).contains(&byte), "torn UTF-8 at {byte:#04x}");
        m.advance(byte);
    }
}
