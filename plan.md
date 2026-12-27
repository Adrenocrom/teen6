# plan.md — integrating ideas.md into teen6 (2026-12-27)

This plan turns the ideas.md improvement catalog (v2, 2026-12-27) into an executed,
wave-sequenced implementation. It follows ideas.md §3's merged roadmap, adjusted for
what is actually adoptable today under the hard laws (bit-exactness, TEENV600 wire,
deferred-route step chain, README exit-code table). Items are tagged with their
ideas.md IDs (F-x / R-x / S-x / F-Ax). Everything here is architecture-neutral;
arch-specific work stays parked in ideas.md §4a.

## 0. Hard constraints every edit must respect

- Bit-exactness: deterministic ChaCha8 + SR draws. No draw-order change, no RNG law
  change, no WGSL numerical change. F-1 (§4 below) is the one kernel edit and is
  provably byte-preserving (split, not reorder).
- TEENV600 wire format: no section, framing, checksum or id change. Adam persistence
  goes to a NEW sidecar file (`.opt`, TEENVOPT1) [superseded at implementation:
  magic = b"TEENVOPT" (8 bytes, no digit), 196 + 8·pc bytes total], never into
  the savefile.
- Deferred-route step chain: exactly 1 encoder + 1 submit + 1 write per step, 33
  dispatches, zero per-step readback (ideas.md F-2 fact). Readback consolidation
  touches only save/sync paths, never the step path.
- Exit codes: 0 ok / 1 usage / 2 no-adapter + runtime I/O / 3 integrity. New failure
  paths must land in this table (sidecar I/O → 2, sidecar integrity → 3).
- Pinned test surfaces: tests/laws.rs (14 benches), tests/scale.rs, tests/big_scale.rs
  (env-gated). [superseded at implementation: big_scale is tuning-knobbed
  (TEEN6_BIG_N/TEEN6_BIG_TOKENS tune, they do not gate; GPU benches self-skip
  without an adapter) and the laws bench is 15 benches, not 14 —
  tests/laws.rs holds 15 #[test] fns (8 host / 7 GPU); wave D (2026-12-27) added 5
  more host pins (F-A1 schedule boundaries, `-h/--help`, RNG-cursor refill
  boundaries, tombstone-target guard, vbytes exact lattice) ⇒ 20 total (12 host /
  8 GPU); the review-2 wave added two more host pins (resume envelope,
  carve-overlap note, Adam-bias saturation) ⇒ 23 total (15 host / 8 GPU), 56 benches across the 7
  live targets plus 4 comment-only tombstones]. Progress-line stderr
  format is a law; the final stdout report line may
  grow ADDITIVE fields only (F-35).
- Repo style: Rust, cargo, no in-tree unit tests (laws bench only), extensive
  code comments as the law documentation.

## 1. Adopt / reject decision table

| Wave | Items | Verdict |
|---|---|---|
| W1 Build & hygiene | F-42 (release profile), F-43 (toolchain pin; drop if it breaks), F-44 (dead recursion_limit), F-25 (buffer/min_u64 dupes), F-27 (codec_lib header redirect), F-28 (tests/README) | adopt |
| W2 Host quick wins | F-5 (indexed dispatch), F-7+F-31 (ETA rate EMA), F-34 (`-h/--help`), F-32 (zero/negative validation), F-30 (heldout-frac warn), F-33 (per-flush save cadence), F-23 (delete `online_last`) | adopt |
| W3 Artifact protection | F-16+F-17+F-36 (hardened loader + pins), F-18+F-19 (atomic saves, surfaced I/O), F-15 (keep-last-K snapshots), F-11 (`reserve_exact`), F-13 (borrow-based load), F-20 (adapter-limit pre-gate), F-21/F-22 (document-only) | adopt |
| W4 Readback & memory | F-8 + F-9 + F-4 (one chunked multi-range readback through persistent staging; delete `read_words`), F-10 (staging cap) | adopt |
| W5 Throughput | F-1 (k7c split: parallel counts + law-order single-lane prefix), F-40 (env-gated step bench) | adopt |
| W6 Resume + LR | S-1/S-2 (`.opt` sidecar, `train --resume`), F-A1 (warmup/decay schedule), F-A2 (schedule B in sidecar) | adopt |
| W7 Verification | F-36/F-37/F-39 pins, resume tests, pruning tests | adopt |
| later/never | F-3 (uniform ring pre-write, parked), F-6/P-a..P-c (arch-specific, ideas §4a), F-12/R-5.1 (mmap, new dep), F-26 (R2 CLI, contradicts README, leave alone), F-29 (TrainCfg split), F-38 (reseat seam test), F-41/R-6.1 (lavapipe CI), R-6.2/R-6.3 (nextest/criterion), R-1.4 (timestamp profiler — stretch only), R-1.5 (wgpu 31), R-2.3/R-3.2/R-5.3/R-5.4 (law amendments), F-A3..F-A10 (LR variants beyond A1/A2), R-6.5 (indicatif, rejected), submit batching/indirect dispatch (rejected, F-2) | not adopted |

## 2. Wave 1 — Build & hygiene [F-42, F-43, F-44, F-25, F-27, F-28]

- `Cargo.toml` `[profile.release]`: `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`,
  and **explicit `panic = "unwind"`** (tests/big_scale.rs catch_unwind ladder breaks
  under abort — keep unwind, make it deliberate). Re-verify with one determinism check
  (laws save/load byte-identity bench) after the bump.
- `rust-toolchain.toml` pinning `stable` + rustfmt/clippy components. If this changes
  the default toolchain and breaks the build in this environment, REMOVE the file and
  record the blocker (F-43 fallback, verified in-wave).
- `src/lib.rs`: drop dead `#![recursion_limit = "512"]` (F-44, wgpu 30 has no need).
- F-25: single private byte-builder for `words_buffer`/`uniform_words_buffer`
  (mod.rs); delete `min_u64` (engine.rs:789) in favor of `u64::min`.
- F-27: one comment line at `src/gpu/shaders/codec_lib.wgsl:15-23` redirecting the
  stale `codec.wgsl` reference to its git tag.
- F-28: `tests/README.md` naming the `_`-scratch convention (`_det_pre`,
  `_recover`, `_scratch_r2`, tombstone `big_probe`).

Verify: cargo build --release clean; full laws bench green (byte-identical save/load).

## 3. Wave 2 — Host quick wins [F-5, F-31, F-34, F-32, F-30, F-33, F-23]

- F-5 `EnginePipelines::dispatch` (mod.rs): replace per-call HashMap string lookup
  with an index computed once (`HashMap<&'static str, usize>` into `Vec<pipeline>`
  built from ENTRY_POINTS). Byte-invisible.
- F-31 driver ETA: rate EMA `rate ← 0.25·new + 0.75·prev` per 128-token tick (format
  law untouched; the statistic is not). Fixes F-7's warm-up skew for free. First tick
  keeps the run-so-far slope as today until the EMA has a value.
- F-23: delete the write-only `online_last` Vec (driver.rs).
- F-34: `-h`/`--help` in any position → USAGE to stdout, exit 0 (`audit_argv` bypass).
- F-32: `--max-tokens 0` rejected (exit 1; today silently remapped); `--gen-temp`
  validated finite and > 0 at CLI (today 0/negative → 1/t = Inf in gen.rs:49).
- F-30 eval: parse `--heldout-frac`; when it differs from the stored carve's implied
  fraction by > 1e-9, print one stderr warning (flag otherwise still ignored — the
  stored carve is law).
- F-33: move the `--save-every N` cadence check from the 128-token tick to the flush
  boundary (honors N exactly instead of lcm(N,128)); document in README.

Verify: laws bench + scale bench green; new CLI usage pins in laws CLI arm.

## 4. Wave 3 — Artifact protection [F-16..F-20 area]

savefile.rs hardening (host-only, no GPU needed):
- F-16 `load`: checked accessors everywhere — replace the raw `rd_u64` (savefile.rs:200
  blind slicing) with bounds-checked reads returning `SaveError::Truncated`;
  `checked_add` on every `20 + len`, `40 + clen + alen`, `o + 4*l` span; bounded walk
  for section-25 `b/b_out` and the s6 cursor arithmetic; length-validate `h1` BEFORE
  first use. A truncated-but-checksum-valid file must return `Err(_)`, never panic.
- F-17: reject `nh > 46 148` (the pinned u32 draw-ceiling width, tests/big_scale.rs:258)
  with `SaveError::RangeViolation` before any `Params::new` allocation.
- F-11 `save`: `out.reserve_exact(model_len)` where `model_len = 129n²/32 + 1583n +
  3212` closed form (tests/big_scale.rs:181 `save_len_model`, slab 64) — kills the
  realloc-copy transient ≈0.5 GB at n=16384.
- F-13 `load`: parse sections as spans `(u32 id, Range<usize>)` over the input slice
  instead of `to_vec()` + `get(id)` clone (today 3 file copies in RAM); build
  `Params`/`Exec` from borrowed views; keep only `exec.h_q` as an owned small copy.

driver.rs / cli.rs:
- F-18 atomic saves: `write_atomic(path, bytes)` = write `{path}.tmp` → `sync_all` →
  rename. Used at BOTH write sites (snapshots driver.rs:241, final driver.rs:262).
  No wire change.
- F-19 surface I/O: snapshot write failure → one stderr line + continue; FINAL save
  failure → `TrainFail::Io` → exit 2 (README runtime I/O). ENOSPC never silent.
- F-15 keep-last-K: default keep the newest 2 `{base}.snapN` (and their `.opt`
  sidecars, Wave 6), prune older after each snapshot write; `--keep-snapshots K`
  (train, K ≥ 1, default 2). Final `--save` artifact is never pruned.
- F-20 pre-gate: after `Gpu::try_new` and corpus load, compare `4·param_count(nh)`,
  the rngd/state/grads spans and `n ≤ 46 148` against `device.limits()` (reuse the
  tests/big_scale.rs gate math) → exit 1 with a precise one-line message BEFORE
  `GpuEngine::new`'s panic path.
- F-21/F-22: comment-only (document the `ensure_stream_window` backstop and the
  intentional f32→f64 mean mixing at the report).

Verify: new host tests — truncated-checksum-valid → Err; corrupted section →
Checksum; huge `nh` → RangeViolation; roundtrip unchanged for valid files
(byte-identity with pre-wave files); snapshot pruning leaves K.

## 5. Wave 4 — Readback & memory [F-8, F-9, F-4, F-10]

`src/gpu/mod.rs`:
- One readback path: `read_ranges(&[(buf, src_word_off, words, out)])` — appends all
  copy requests into the persistent staging through ONE encoder + ONE submit + ONE
  `poll(Wait)` (F-4 batch), chunked so `staging_size ≤ 256 MiB` (F-8 cap: the 13 GiB
  engine + 15.5 GiB staging today OOMs at first n=16384 save) [superseded at
  implementation: 64 MiB chunked staging — src/gpu/mod.rs READBACK_CHUNK_WORDS =
  16_777_216 words; ledger §11]; `map_async` once per
  range batch, then split the mapped view. Re-implement `read_staging_words` on top
  of it; DELETE `read_words` (F-9: one policy, −40 LOC). F-10: staging never grows
  past the cap (chunk instead), reuses persistent buffer otherwise.
- Callers migrated: `sync_host_scratch`, `read_adam`, `read_packed_words`
  (engine.rs) → multi-range through one submit; save wall drops by ~7 poll drains
  and peak VRAM by ~14 GiB at the frontier. Pure transport; no math, no window law.

Verify: laws bench green (identical byte semantics), plus one big-`mv_words` smoke
(if a big adapter is present in CI; else the chunk math is unit-pinned host-side).

## 6. Wave 5 — Throughput: the k7c split [F-1, F-40]

The ONLY kernel edit of this plan, and the single biggest step-time lever at
n ≥ 2048 (ideas.md F-1: one invocation streams every fresh scalar serially — the
Amdahl wall for the 549M-param target).

- `engine.wgsl`: replace the single-lane `k7c_draw_prefix` body with two kernels:
  `k7c_counts` (one lane per pref slot: 4n core, then VOCAB out rows, then b, then
  b_out — lanes = 4n + 258; each writes `pref_raw[slot] = pref_count(fi, r)`) and
  `k7c_prefix` (single lane, inclusive prefix over the 4n+258 counts in the EXACT
  law order, writing `pref[slot]` and `rb[264]`/`rb[270]` as today).
- Bit-exactness argument: counts are order-independent per slot (reads only the
  row's own fresh values); the pinned ascending prefix serialization is unchanged —
  same arithmetic, same order, same bytes. No draw-stream, no `uni`, no K8 change.
- `engine.rs` step chain: dispatch `k7c_counts` with lanes 4n+258 (wg 64) then
  `k7c_prefix` (1,1) in place of the old single dispatch — the 33-dispatch chain
  becomes 34, both in the same encoder/submit (F-2 boundary respected).
- `mod.rs` ENTRY_POINTS: remove `k7c_draw_prefix`, add the two names; keep the
  indexed dispatch from Wave 2.
- F-40: env-gated (`TEEN6_STEP_BENCH=1`) Instant-sum micro-bench of one deferred
  step at n ∈ {256, 3072} printing per-step wall — the regression instrument for
  F-1 and any future fusion, without criterion.

Verify: laws bench byte pins (rb[264]/rb[270] identity, save/load byte-identity,
draw-class accounting at cap/cap±1) plus the F-40 before/after numbers recorded in
the wave report.

## 7. Wave 6 — Adam persistence & resume [S-1, S-2, F-A1, F-A2]

New `src/opt_ckpt.rs` (sidecar `TEENVOPT1`): [superseded at implementation: magic =
  b"TEENVOPT" (8 bytes, no digit), 196 + 8·pc bytes total — closed form pinned in tests/opt_resume.rs]
- Same 20 B section framing (u32 id, u64 len, u32 0, u32 fnv1a32(body)) + 8 B magic
  + u32 trailer; sections: 1 = header {t u64, B u64, nh u64, slab u64}; 2 = m body
  (`8 + 4·pc`); 3 = v body; 4 = stream {ChaCha8 key 32 B, stream_pos u64}.
  Size = 8·pc + 176 B exactly. [superseded at implementation: size = 196 + 8·pc bytes
  exactly (the 176 vs 196 delta is the section framing/magic arithmetic, settled by the
  closed form pinned in tests/opt_resume.rs).] **Checked reads only, exit-3 discipline — the new
  file must not import the rd_u64 panic path** (ideas.md S-1).
- `OptError` mirrors `SaveError` variants; CLI renders exit 3 for integrity, exit 2
  for sidecar I/O.

driver.rs / cli.rs / config.rs:
- Write `{path}.opt` beside every `--save`/`.snapN` atomically (tmp+fsync+rename),
  after the savefile lands; prune with the snapshots (Wave 3 F-15).
- `train --resume PATH`: load the s-file (exit 3 on integrity), require `nh`/`slab`
  match with the sidecar header (else RangeViolation, exit 3), load m/v from the
  sidecar into `AdamMoments` (zeroed copy today's path unchanged when sidecar
  missing: warn once on stderr, continue with m = v = 0 per law 3), `t =
  exec.n_tokens` (s7), and `set_rng_mirror(key, stream_pos)` for the step stream.
  `GpuEngine::new` already takes `&AdamMoments` — zero engine change.
- F-A1 host schedule: `eta(t; eta_peak, B)` — B = 0 disables (bit-identical default);
  W = max(1024, ⌈0.01·B⌉) linear 0→η_peak; stable at η_peak; if B ≥ 8M, linear
  η_peak→0.1·η_peak over the final ⌈0.20·B⌉ then hold 0.1. `η_out = factor · η(t)`
  (eta_out_factor law unchanged). Pure f64 host math recomputed from (t, B) each
  flush — resume-safe by construction.
- F-A2: B persisted in the sidecar header; CLI `--budget N` sets B for a fresh run
  and overrides the stored B on resume (documented precedence).

tests: `tests/opt_resume.rs` — resumed run produces byte-identical savefile + sidecar
vs the uninterrupted run past the snapshot point (n small, GPU-gated); truncated
sidecar → exit 3; mismatched nh → exit 3; missing sidecar → run completes m=v=0.

README updates: verbs table gains `--resume`, `--budget`, `--keep-snapshots`,
`--help`; law 3 note (sidecar restores moments; TEENV600 still never stores them);
law 7 note (`.opt` framing mirrors TEENV600; refused with exit 3).

## 8. Wave 7 — Verification & docs

- `tests/loader_hardening.rs` (host-only): F-16/F-17/F-36 pins — truncated section,
  bad checksum, unknown id, legacy tail, giant `nh`, checked-add overflow probes on
  every span; plus F-37-style roundtrips (save→mutate→load = Err; pack/unpack
  len%4 ∈ {0..3} stays covered by existing pins).
- `tests/opt_resume.rs` (Wave 6).
- CLI integration pins: truncated savefile through the real argv path → exit 3 with
  a named cause (F-39); `-h` → exit 0 (F-34).
- README: new flags, sidecar section, exit-code clarifications, kept laws intact.

## 9. Execution order & delegation

Sequential waves (shared files: driver.rs, cli.rs, engine.rs — no parallel edits):
W1 → W2 → W3 → W4 → W5 → W6 → W7, each delegated to a fresh sub-agent with the
exact anchors from this plan, followed by `cargo build --release` + the laws bench
gate before the next wave starts. Baseline (pre-wave) suite state is recorded first.

## 10. Risk register

- F-1 is the only WGSL edit: guarded by the byte-pin argument + full laws bench.
- Profile bump (F-42) could surface latent UB or timing-sensitive pins: fallback to
  `opt-level = 2` if the suite disagrees.
- `--resume` doubles per-save I/O: F-19 lands first in W3 (ENOSPC surfaced), pruning
  (F-15) caps disk; sidecar I/O stays host-side after `poll(Wait)` — per-submit
  device time untouched (the ~2 s radv budget is per-submission).
- Chunked readback changes save wall positively; no determinism surface (staging is
  transport-only).
- `rust-toolchain.toml` may fight this environment's toolchain: verified in W1,
  kept (stable builds clean with it).

## 11. Execution ledger (2026-12-27) — the plan as executed

All seven waves ran sequentially, one sub-agent per wave, each closed by a
compile + targeted-test gate before the next wave started. Final full-suite state:
**328/329 green — the one red is `gpu_scale_rung_r2_n1024`, the PRE-EXISTING
radv/amdgpu CS-kill ("Parent device is lost") in the known-red R2 arm, reproduced
on the pristine pre-edit tree in isolation before any wave touched a file.**

| Wave | Items | Files | State |
|---|---|---|---|
| W1 | F-42/F-43/F-44/F-25/F-27/F-28 | Cargo.toml, rust-toolchain.toml (kept), lib.rs, mod.rs, engine.rs, codec_lib.wgsl, tests/README.md | done |
| W2 | F-5/F-31(+F-7)/F-34/F-32/F-30/F-33/F-23 | mod.rs (indexed dispatch), driver.rs (rate EMA, per-flush snapshot, −online_last), cli.rs (help, validations, carve note), README | done |
| W3 | F-16/F-17/F-36/F-18/F-19/F-15/F-11/F-13/F-20/F-21/F-22 | savefile.rs (checked total loader, MAX_LAWFUL_NH, model_len+reserve_exact, borrowed spans), driver.rs (write_atomic, prune keep-K, device_pregate, TrainFail::Usage), config.rs, cli.rs, tests/loader_hardening.rs (12 tests) | done |
| W4 | F-8/F-9/F-4/F-10 | mod.rs (`read_ranges`: batched multi-range, 64 MiB chunked persistent staging, ≤1 poll-drain per pass; read_words deleted), engine.rs (sync_host_scratch 5→1, read_adam 2.2 GiB→64 MiB passes, read_packed_words 1 call) | done |
| W5 | F-1 + F-40 | engine.wgsl (k7c_counts @workgroup_size(64), 4n+258 lanes + k7c_prefix single lane; ENTRY_POINTS 41; deferred chain 34 dispatches), mod.rs, engine.rs, tests/step_bench.rs | done — bit-exactness proven by the K7c/cursor/roundtrip/determinism/scale pins |
| W6 | S-1/S-2/F-A1/F-A2 | src/opt_ckpt.rs (TEENVOPT, ckpt_len = 196+8·pc, total checked loader), config.rs (resume/budget), driver.rs (resume arm + set_rng_mirror + schedule_eta + `.opt` sidecar writes + `.opt`-aware prune), cli.rs (—resume/—budget), tests/opt_resume.rs (8 tests), README | done — resume byte-identity proven (savefile AND sidecar byte-equal vs uninterrupted) |
| W7 | F-36/F-37/F-39 pins + docs | README (comment/law-line fixes, sidecar section, exit-code table), loader hardening CLI pin (exit 3, named cause) | done |

W6 deviations (all coherent with the ideas.md §6/§7 text): exec.n_tokens is now
stamped at both save sites (the resume coherence law `ckpt.t == exec.n_tokens`
reads exactly this field; the stale always-0 value had no pin), resume also
validates the CALLER's construction flags (a contradictory --hidden is an
integrity failure, exit 3), and the A-vs-resumed `ce_window` bit-equality was
re-homed to a resumed-run-vs-itself pin (the report mean covers each run's own
rows — the artifact byte-identity carries the determinism law instead).

Not adopted (per §1): F-3/P-a..P-c (arch-specific, §4a), F-12/R-5.1 (mmap, new
dep), F-26 (R2 CLI — R2 is known-red; the README already documents rungs as
construction choices), F-29, F-38, F-41/R-6.1, R-6.2/R-6.3, R-1.4/R-1.5,
R-2.3/R-3.2/R-5.3/R-5.4 (law amendments), F-A3..F-A10, F-24 (law consolidation
docs — a pure comment move, deferred as noise), R-6.5/submit batching/indirect
dispatch (rejected).
