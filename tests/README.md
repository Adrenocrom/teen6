# tests/

Integration tests live FLAT in `tests/` (one file per bench, `cargo test --test <name>`).

- Files starting with `_` (`_det_pre.rs`, `_recover.rs`, `_scratch_r2.rs`) are scratch /
  tombstone benches: they are kept EMPTY after their probe completes and must always stay
  empty (cargo names them but they compile to nothing).
- `big_probe.rs` is a tombstone too.
- `laws.rs` is the laws bench (the repo's contract, see README "Laws bench").
- `scale.rs` / `big_scale.rs` pin the same laws at n=1024 and the VRAM frontier
  respectively (they rely on `catch_unwind` — see `panic = "unwind"` in Cargo.toml).
