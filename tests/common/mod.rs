//! Shared helpers for the teen6 integration tests (host-only utilities).
//!
//! `tests/common/mod.rs` is NOT a test target: cargo only compiles the
//! top-level `tests/*.rs` files as test crates, so a `mod.rs` in a
//! subdirectory is safe to `mod common;` from each of them.

#![allow(dead_code)]

use std::path::PathBuf;

/// Unique-enough scratch directory under the OS temp dir, keyed by the test
/// process id so concurrent/parallel runs never collide.
pub fn temp_subdir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("teen6-it-{}-{tag}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Best-effort scratch cleanup (fails are ignored; leftover files are harmless).
pub fn cleanup_dir(dir: &PathBuf) {
    let _ = std::fs::remove_dir_all(dir);
}

const PHRASE: &[u8] =
    b"the quick brown fox jumps over the lazy dog. PACK MY BOX WITH FIVE DOZEN LIQUOR JUGS 0123456789! ";

/// Deterministic synthetic corpus with real text-like structure: a repeating
/// phrase plus a slow per-"generation" rotation so the byte histogram is not
/// constant over long stretches (h1 < ln(256), h2 < h1).
pub fn synthetic_bytes(len: usize) -> Vec<u8> {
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

/// Resolve the test corpus: `shakespeare.txt` at the repo root when present
/// and large enough, otherwise write the deterministic synthetic corpus
/// (≥ `min_len` bytes) into a temp directory. Returns (path, bytes).
pub fn corpus(min_len: usize, tag: &str) -> (PathBuf, Vec<u8>) {
    if let Ok(bytes) = std::fs::read("shakespeare.txt") {
        if bytes.len() >= min_len {
            return (PathBuf::from("shakespeare.txt"), bytes);
        }
    }
    let dir = temp_subdir(tag);
    let path = dir.join("corpus.bin");
    let bytes = synthetic_bytes(min_len);
    std::fs::write(&path, &bytes).expect("write synthetic corpus");
    (path, bytes)
}
