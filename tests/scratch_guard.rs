//! wave-D scratch-target tombstone guard — host-only, no adapter needed.
//!
//! Law under guard (tests/README.md): the four scratch/tombstone targets
//! `tests/_det_pre.rs`, `tests/_recover.rs`, `tests/_scratch_r2.rs`,
//! `tests/big_probe.rs` are kept COMMENT-ONLY by design — cargo still compiles
//! them as no-op test targets (the `_` prefix provides NO cargo protection, they
//! are named because they are files under tests/), so their emptiness is a
//! DISCIPLINE, not something the build enforces. This target is the enforcement
//! the review asked for (review.md §5): each scratch file must contain ZERO
//! `#[test]` attributes and ZERO `#[cfg(test)]` attributes, so the target can
//! never silently grow a live test bench back again.
//!
//! The reader is byte-exact (substrings over the raw file), so shebangs and
//! comment styles need no handling: the counted substrings are Rust tokens that
//! must not appear anywhere in a comment-only file, whatever its comment style.

const SCRATCH_FILES: [&str; 4] =
    ["tests/_det_pre.rs", "tests/_recover.rs", "tests/_scratch_r2.rs", "tests/big_probe.rs"];

#[test]
fn scratch_targets_are_test_free_tombstones() {
    // the probe itself is non-vacuous: the guard target must have files to read
    // (a deleted scratch file fails the count law below, not silently passes).
    for path in SCRATCH_FILES {
        let bytes = std::fs::read(path)
            .unwrap_or_else(|e| panic!("scratch guard: cannot read {path}: {e} (the tombstone file must exist)"));
        let text = String::from_utf8_lossy(&bytes);
        let n_test = text.matches("#[test]").count();
        let n_cfg_test = text.matches("#[cfg(test)]").count();
        assert_eq!(
            n_test, 0,
            "{path}: found {n_test} #[test] occurrences — scratch/tombstone targets stay comment-only ({n_test} ≠ 0)"
        );
        assert_eq!(
            n_cfg_test, 0,
            "{path}: found {n_cfg_test} #[cfg(test)] occurrences — scratch/tombstone targets stay comment-only ({n_cfg_test} ≠ 0)"
        );
    }
}
