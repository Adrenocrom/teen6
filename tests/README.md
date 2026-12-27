# tests/

Integration tests live FLAT in `tests/` (one file per bench, `cargo test --test <name>`).

- Files starting with `_` (`_det_pre.rs`, `_recover.rs`, `_scratch_r2.rs`) are scratch /
  tombstone benches: they are kept EMPTY after their probe completes and must always stay
  empty (cargo names them but they compile to nothing).
- `big_probe.rs` is a tombstone too.
- The tombstone discipline ("zero tests, comment-only by design") is ENFORCED, not
  merely agreed: `tests/scratch_guard.rs` (and the in-bench copy
  `tests/laws.rs::host_scratch_targets_stay_test_free`) reads those four files and
  fails if either `#[test]` or `#[cfg(test)]` appears in any of them.
- `laws.rs` is the laws bench (the repo's contract, see README "Laws bench").
- `scale.rs` / `big_scale.rs` pin the same laws at n=1024 and the VRAM frontier
  respectively (they rely on `catch_unwind` — see `panic = "unwind"` in Cargo.toml).
- `shakespeare.txt` (repo root) is the public-domain Shakespeare corpus the benches
  read (it opens with *Coriolanus*). The upstream source/edition is not recorded
  in-tree; the text itself is public domain (Shakespeare, d. 1616), but a Project
  Gutenberg edition carries its own license/trademark terms — record the exact
  source URL/edition here before redistributing it.
