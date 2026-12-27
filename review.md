# review.md — full-project review of teen6, Revision 2 (2026-12-27)

Scope: the whole tree — src/ (lib + bin, 14 modules incl. 3 WGSL shader files, the
41-entry engine module, GPU driver/engine/pack/readback), tests/ (7 live targets,
48 `#[test]` benches — the four `_`-tombstone targets are currently NOT in the tree,
see X.1), README.md, GPU_ONLY_PLAN.md, plan.md, ideas.md, Cargo/rust-toolchain,
shakespeare.txt. Method: four parallel scope-limited reviews (persistence &
integrity · host loop & CLI · WGSL kernels & dispatch · infra/tests/docs) over the
post-Rev-1-fix tree, every load-bearing finding re-verified by hand (file:line) by
the coordinator before recording, and a fresh `cargo build` + full `cargo test` run
performed by the coordinator at review start.

> **Review-session integrity note (read first).** The tree changed *during* this
> review. At session start the coordinator's full suite run compiled and passed the
> four `_`-tombstone targets and both tombstone guards (45 passed / 1 known-red).
> Minutes later, the reviewer probes and the coordinator's own direct probes
> (`Find tests/_*.rs` → empty; `Read tests/_det_pre.rs` → ENOENT) established that
> the four tombstone files were deleted from the tree, and a targeted re-run made
> `host_scratch_targets_stay_test_free` fail with "cannot read tests/_det_pre.rs".
> No git metadata is in-tree to record the deletion. **All per-finding line numbers
> below reflect the tree as re-verified today; run the suite before acting on any
> other document that quotes a pass/fail tally from this session.**

## 0. Verdict

The architecture remains sound, and the Rev 1 fix wave is real and verified in
source: the emptiness/slab/stream_pos refusals, dir-fsync, prune targeting, resume
provenance, the 12/8-law comment rewrites and the new pins all exist exactly as the
fix ledger claims. Both loaders are still total over bytes everywhere probed, the
41-kernel engine's dispatch math re-verifies clean, the exit-code discipline holds
across every save/load/resume branch probed — with the exceptions below.

What this round adds (all new, none in Rev 1):

1. **X.1 [Critical, environmental/process] The four tombstone scratch targets have
   been deleted from the tree**, breaking both tombstone guards unconditionally and
   invalidating any session tally not re-measured now. Smallest, dumbest bug of the
   round — and a proof that the tree needs version control.
2. **The stream-ceiling envelope has two independent unfixed defects** (§2 M.1): a
   resume seam that panics for lawful-shaped cursors within one draw-window of 2³²
   (both Rev-1-era `>= 2³²` guards are inclusive-correct but cap-blind), and a u32
   multiplier-wrap in rng.wgsl's slice-span exit guard in the same band.
3. **The held-out carve and the trained token target are incoherent by design**
   (§2 M.3) — the single most important semantic finding of either review round.
4. Two remaining CLI-lawful red-flag paths (`--len` capacity panic; the
   `max_storage_buffers_per_shader_stage` floor sitting below the module's 33
   storage bindings), the loader's missing slab ceiling, and a long-run Adam
   `powi` truncation (§2 M.2/M.4, §3).

Severity tally (deduplicated across finders, each finding hand-verified):
**1 Critical · 4 Major (6 distinct defects) · 10 Minor · 12 Nit.**
Verified-clean convergence inventory: §5. Prioritized fix order: §6.
Rev 1 statements invalidated by this round or by the fix waves: §7.

---

## 1. X — Critical

### X.1 The four tombstone scratch targets are gone from the tree; both guards now fail unconditionally
- where: the absent files `tests/_det_pre.rs`, `tests/_recover.rs`,
  `tests/_scratch_r2.rs`, `tests/big_probe.rs`; guards at tests/scratch_guard.rs:17–32
  and tests/laws.rs:818–826 (both read the four paths and panic if unreadable).
- claim (verified three ways): `FindTool tests/_*.rs` returns nothing;
  `ReadTool tests/_det_pre.rs` → "No such file or directory"; a live targeted
  `cargo test -- --test-threads=1 scratch` run during this review failed with
  `scratch guard: cannot read tests/_det_pre.rs: No such file or directory
  (the tombstone file must exist)`. The guards' own non-vacuity comments invert:
  what fails is the *read*, not the count law. Consequence: `cargo test` is now
  guaranteed ≥ 2 reds (scratch_guard target + laws.rs host arm), the compile of
  those targets vanishes from the suite, and every earlier session tally
  ("45/1") is stale.
- state reached: unconditional red suite; discipline (comment-only tombstones,
  enforced by test) silently destroyed by file deletion with no VCS to catch it.
- fix (smallest): recreate the four files as comment-only tombstones (any
  comment header consistent with tests/README.md), re-run the two guards +
  the full suite, and record the tree under git so the next deletion is
  attributable. Alternative (if the tombstones are intentionally retired):
  update both guards, tests/README.md, and every doc reference — but under the
  stated discipline, restoration is the minimal fix.

## 2. M — Major (fix after X.1)

### M.1 The stream-ceiling envelope: resume panics within one draw-window of 2³², and rng.wgsl's exit guard wraps there — one band, two independent defects
- where (defect a, panic): src/opt_ckpt.rs:307–311 and the driver mirror both
  refuse only `stream_pos >= 1 << 32`; the resume seam src/gpu/driver.rs:594
  (`set_rng_mirror(key, stream_pos)`) → src/gpu/engine.rs:330–339
  (`sync_rng_mirror` windows the full cap at the restored cursor) →
  src/gpu/mod.rs:357 (`ensure_stream_window(draw_start, want)`) →
  src/gpu/engine.rs:15–27 `panic!` when `draw_start + want ≥ 2³²`.
  where (defect b, wrap): src/gpu/shaders/rng.wgsl:92–96 —
  `let my_first_draw: u32 = block_index * 16u; if (my_first_draw >= win_end) { return; }`.
- claim (both traced): a checkpoint with `stream_pos ∈ [2³² − cap, 2³²)` (cap =
  param_count + n; ~918 784 at n=512) passes both `>= 2³²` guards, passes every
  framing/coherence law, then dies at `set_rng_mirror` with the §A.3 ceiling
  panic — exit 101 on the one path README law 7 promises "exit 3 with one line".
  The uninterrupted run cannot land there because the flush-top reseat
  (driver.rs:691) fires before the window; the resume path reseats the mirror at
  the saved cursor without any cap-aware envelope law. Separately, in the same
  band the rng pass's lane exit tests `block_index * 16u` — a u32 multiply that
  wraps for blocks ≥ 2²⁸: wrapping lanes pass the "past the window" check and
  write ChaCha words derived from far-future blocks into `rngd` slots (silently
  wrong draws consumed by that step; cursor/determinism pins cannot see it since
  cursor arithmetic is self-consistent). Defect b is reachable for any
  draw_start ≥ ~2·cap below the ceiling — including lawful snapshots written
  near the cycle ceiling.
- state reached: (a) exit-101 panic on `--resume` for lawful-shaped artifacts;
  (b) silent wrong draws/weights for resumes near the ceiling band.
- fix (both bit-exact below the band): (a) one cap-aware law at the resume seam —
  after parsing the pair, `if stream_pos + cap >= 2³² { reseat mirror to 0
  (≡ driver.rs:691) } else { set_rng_mirror(key, stream_pos) }` — byte-identical
  to what the uninterrupted continuation does at its next flush head; optional
  second refusal arm `RangeViolation` for `stream_pos ≥ 2³² − cap` with a
  "split the run (§A.2)" one-liner if the team prefers refuse-over-reseat.
  (b) compute `last_block = (draw_start + uni.count − 1) / 16` and guard
  `if (block_index > last_block) { return; }` — algebraically identical to
  `block·16 ≥ win_end` without the multiply (the folded path's guard already
  has this comparison shape).
- NOT a regression of E.2 (which fixed ≥ 2³² itself and is inclusive-correct at
  the boundary) — this is the cap-aware slice that fix did not cover. Two
  reviewers found it independently from the two directions; verified by me at
  every cited line.

### M.2 The loader has no slab ceiling: `slab64 ≈ u64::MAX` overflows the nslab arithmetic inside `savefile::load`
- where: src/savefile.rs:353–357 (only `slab64 == 0` refused) → :360
  `Params::new(nh, slab64 as usize, …)` → src/matter.rs:60
  `let nslab = (cols + slab − 1) / slab;` (unchecked add).
- claim (traced with s1 = (nh=8, slab=u64::MAX, lawful framing/trailer)):
  `256usize + u64::MAX − 1` overflows — debug builds panic inside
  `savefile::load` (totality-law break, pinned by the catch_unwind matrix that
  never probes huge slab); release builds wrap (`nslab` computes as garbage /
  small), and a fully crafted file with recomputed FNVs then loads with
  absurd geometry (R0 silently; R1/R2 panic later at the empty `alpha`).
  `Params::new` runs BEFORE any tensor-span law can catch the shape.
- fix: beside the slab-floor arm, `if slab64 > u32::MAX as u64 { return
  Err(SaveError::RangeViolation); }` — every artifact the CLI could ever have
  written has a u32 slab; nothing lawful refuses. Add the huge-slab arm to the
  loader_hardening matrix (it becomes a one-line bench). Bit-exact for lawful
  inputs.

### M.3 The held-out carve is never coherent with the trained token target — the default run trains *through* "held-out" bytes, and eval reports the result as held-out CE
- where: src/gpu/driver.rs:440–442 (carve from the full corpus; h1/h2 over the
  carve), :600–604 (target = t0 + min(train_len − t0, max_tokens) — independent
  of `cut`), :613 (`heldout_start: cut` into provenance), src/cli.rs:387–405
  (eval walks the stored carve, blind to what was actually trained).
- claim (traced): corpus 1 000 B, default `--heldout-frac 0.1` → cut = 900;
  default `--max-tokens 262144` → target = 999. The train loop feeds pairs
  (0,1)…(998,999) — including every pair inside the carve — then stores
  `heldout_start = 900`, and `teen6 eval` on that artifact walks bytes whose
  training pairs were just consumed. This is the default regime for every
  corpus ≤ ~262 kB *and* every run with `max_tokens ≥ cut`. Nothing lies
  per-line — the target law and the carve law are each internally honest —
  but the product-level promise ("held out", README) is silently false, and no
  stderr line, exit code, or pin distinguishes the in-sample regime.
- state reached: exit 0 everywhere; memorization reported as generalization.
- fix (two levels, choose deliberately):
  (a) honesty-only, bit-exact: once at train time when `target ≥ cut` and once
  in eval when `stored < exec.n_tokens.min(corpus.len())`, print exactly one
  stderr note line (mirroring the F-30 note idiom) — "the carve overlaps the
  trained span; walk CE is (partly) in-sample". Every existing pin's artifacts
  stay byte-identical (their cuts ≫ trained spans).
  (b) hard law (breaking the training byte stream — needs its own decision and
  pin): clamp the fresh target to the carve, `target = min(max_tokens, cut−1)`.
  No existing pin contradicts (b), but it changes trained-stream semantics for
  every small corpus; adopt it as a documented law change, not a quiet fix.
  Either way, state the regime math in README (the carve bounds training only
  when max_tokens < cut).

### M.4 Two remaining CLI-lawful red-flag paths: `gen --len` capacity panic, and the storage-binding floor below the engine module's needs
- where (a): src/cli.rs:433–437 (refuses only 0) → src/gen.rs:105 and :122
  `Vec::with_capacity(n)` — `--len 18446744073709551615` panics
  "capacity overflow" (exit 101); one step below the cliff (2⁴⁰) a terabyte
  allocation aborts or silently hangs (gen has no progress line).
  where (b): src/gpu/mod.rs:44
  `limits.max_storage_buffers_per_shader_stage = …max(16)` vs the engine bind
  group layout's **33 storage buffers** (32 RW + 1; mod.rs:470–529, entries
  capacity allocated at mod.rs:473).
- claim: (a) a flag the CLI hands back as lawful trips a Rust allocation panic —
  the exact class the round-one E-findings closed for train. (b) a conformant
  adapter reporting only the Vulkan per-stage minimum (16; GL-class 8) fails
  `create_bind_group_layout` with a validation error that the fail-fast hook
  (mod.rs:52–54) turns into `panic!("gpu: uncaptured wgpu error (fail-fast,
  G-T1)…")` — startup death with a backtrace instead of the documented
  one-line exit 2. Today's dev adapter reports ≫ 33, which is why the live
  suite never saw it; the floor is a stale constant from a smaller binding set.
- fix: (a) refuse `--len > 1 << 28` at parse (one line, exit 1) — every smaller
  lawful value is bit-identical; (b) raise the floor to `.max(33)` (bit-exact,
  construction-only) and add a graceful refuse arm when even the raised
  request exceeds the adapter's own limit (return None → documented exit-2
  line), so narrower adapters degrade cleanly instead of panicking.

## 3. m — Minor

### m.1 Adam bias correction truncates u64 → i32: `powi(step_index as i32)` flips sign past 2³¹ steps
- where: src/gpu/engine.rs:629–630 (`1.0 - ADAM_B1.powi(step_index as i32)`),
  fed from driver.rs:708 `(t + 1 + i) as u64` with resume `t` unbounded beyond
  the stream-cycle reseat (reseats reset draws, not tokens).
- claim: at `step_index ≥ 2³¹` the cast wraps negative → `bc1/bc2` negative or
  ±inf → Adam moments divide the wrong way → silent wrong-direction updates in
  an (enormous, but lawful and unbounded) run.
- fix: saturate before the cast (`step_index.min(i32::MAX as u64)`) — bit-exact:
  `0.9^k` underflows to 0.0 in f32 at k ≳ 843/3900 (any clamp ≥ ~4 k never
  changes a lawful value); two reviewers converged on this from different sides.

### m.2 `--heldout-frac` accepts NaN/±inf/out-of-range; clamp does not catch NaN; the run silently carves at cut = 1
- where: src/cli.rs:244–246 (plain `pnum::<f64>`, unlike `--eta-core`,
  `--eta-out-factor`, `--gen-temp` which gate finiteness/range) →
  src/gpu/driver.rs:440 `heldout_frac.clamp(0.0, 0.999999)` (NaN survives
  clamp) → :441 `.max(1)` → cut = 1.
- claim: `--heldout-frac nan` (and `2.0`, `-5`) parse Ok, clamp remaps
  silently, h1/h2 and the persisted carve then describe a near-whole-corpus
  "held-out" set including trained bytes — exit 0, no line. Also feeds M.3.
- fix: one gate beside the parse — `if !(f.is_finite() && f >= 0.0 && f < 1.0)
  { eprintln!("--heldout-frac: must be a finite float in [0,1) — got '{v}'");
  return Err(1); }`. Bit-exact for in-range values.

### m.3 Resume at exactly the corpus end (`train_len == t0`) resurrects the I.6 lie
- where: src/gpu/driver.rs:550 — `(corpus.len()−1) < ckpt.t` (strict `<`) lets
  equality through; :600 target == t0; :893–895 fake `ce_window=0.000000` and
  `tok_per_sec = t0/wall` (thousands× inflated).
- claim: I.6 closed "shorter corpus, trained 0 tokens, fake CE" — the boundary
  case (checkpoint at exactly the last pair) survives with the identical
  symptom class, exit 0, and the pair is rewritten byte-identically (no data
  corruption — the lie is in the report only).
- fix: change the guard to `<=` (one character, one line) — bit-exact for every
  continuation with remaining stream, refuses only the exhausted-stream arm.

### m.4 Final-report `tok_per_sec` on a resume divides the absolute target by this session's wall time
- where: src/gpu/driver.rs:895 `let tok_per_sec = … target as f64 / wall_secs`.
- claim: the progress-line rate law already solved exactly this per-tick with
  its t0-seed law (driver.rs:632–641, verified); the final report contradicts
  its own instrument — a resume adding 1 000 tokens to a 100 M-token checkpoint
  prints the headline rate of the *prior* session's work. Exit 0, wrong number.
- fix: `(target − t0) as f64 / wall_secs` — fresh runs unchanged (t0 = 0), so
  every fresh-rate pin keeps its exact value.

### m.5 Four fix-wave law comments have no pin anywhere (unfalsifiable contract lines)
- where: (a) driver.rs empty-corpus usage refusal; (b) opt_ckpt.rs:307–311 the
  `stream_pos ≥ 2³²` law + its driver mirror; (c) savefile.rs:583–585 the
  exactly-once duplicate-section-id refusal; (d) savefile.rs:397 the tensor
  section byte-exact-end law.
- claim (grep-verified): no test in tests/ exercises any of the four arms
  (crafted_section exists and is not pointed at them). In a pins-are-laws repo
  these four contract lines are maintained on trust alone.
- fix: one cheap host arm each in tests/loader_hardening.rs using the existing
  crafted/crafted_section helpers (the empty-corpus arm via CARGO_BIN_EXE_teen6).
  Host-only, no adapter.

### m.6 README/plan bench census misclassifies 3 GPU-gated pins as host: true split is 12 host / 8 GPU (20 total is right)
- where: README.md:92 ("13 host / 7 GPU after wave D…") and plan.md §11 wave-D
  bracket ("⇒ 20 total (13 host / 7 GPU)").
- claim (grep-verified): laws.rs has exactly 8 `gpu_serial()+gpu_or_skip()`
  gated fns (lines 303/304, 336/343, 378, 407/408/415, 453/454/468, 502, 526/527,
  573) — the 13/7 arithmetic was off before wave D and the wave-D additions
  were all host-side. The per-target `#[test]` census (20/8/7/6/4/2/1 = 48)
  re-verifies exactly.
- fix: "12 host / 8 GPU" in both files (and note 48 total benches across the 7
  live targets, pending X.1's tombstone decision).

### m.7 Residual phantom-citation cluster in engine.wgsl (functions named that do not exist)
- where: src/gpu/shaders/engine.wgsl:24 ("engine.rs's engine_step_batch"),
  :17, :1690, :1836 ("the primitive engine_step_gpu keeps …"), :780 and :850
  ("gpu/engine.rs repair_f1_core_grad_row_coverage_n305_two_steps").
- claim (grep-verified): `engine_step_batch`/`engine_step_gpu` exist only in
  this file and the stale GPU_ONLY_PLAN; the only live step route is
  `engine_step_deferred`; `repair_f1_core_grad_row_coverage_n305_two_steps`
  exists in no src or tests file; the dynamic-offsets NOTE (line ~28) is
  contradicted by `has_dynamic_offset: false` at all 8 bind-group-layout
  sites (mod.rs:305–521) — the host writes the current step's whole 64-word
  Uni row at offset 0 per step instead. The *laws* under these names verified
  true; the citations lie — the same class the wave-D rewrite was supposed to
  have swept completely.
- fix: re-anchor all five statements to `engine_step_deferred` /
  per-step `write_buffer` at offset 0 / a real pin name (or delete the pin
  sentence). Comments-only; bit-exact.

### m.8 Stale/self-contradicting notes outside engine.wgsl
- where/claim (all grep-verified): (a) tests/step_bench.rs:39 says the
  stream-window law is "pre-SLICE-SPAN" while laws.rs:167 and scale.rs:163 say
  the same formula is post-SLICE-SPAN ("the 1 << 28 dispatch clamp is
  RETIRED") — one of the two comments is wrong about the same code; (b)
  GPU_ONLY_PLAN.md banner says "6 live test targets" (7 live, and
  tombstone status per X.1); (c) Cargo.toml:14–15 cites catch_unwind at
  tests/big_scale.rs:405 / tests/scale.rs:403 — the live sites are 408 in both
  (and tests/loader_hardening.rs:98–111 also relies on unwind, uncited); (d)
  plan.md §0 line 16 still ships "TEENVOPT1" without the supersede marker its
  §7 twin carries (magic is `TEENVOPT`, 196 + 8·pc).
- fix: four one-line comment/doc corrections.

### m.9 README documents no machine-wide range limits at all
- where: README.md verbs table + exit-codes section; USAGE (src/cli.rs:22).
- claim: the two constants that are *not* device-dependent — `--hidden ≤ 46148`
  (MAX_LAWFUL_NH, arithmetic: pc(46149)+46149 = 4 294 995 388 ≥ 2³², pinned in
  big_scale.rs:267–271) and `--slab ≤ 256` (`array<u32,256>` scratch) — exist
  only as runtime stderr lines a README reader cannot anticipate; both exit 1.
- fix: one clause in the verbs table ("hidden ≤ 46148 (u32 draw ceiling);
  slab ≤ 256"), mirroring how the device-dependent pre-gate is documented.

### m.10 `--resume PATH --budget 0` keeps the stored schedule running against the flag's own documented meaning
- where: src/cli.rs:318–319 (flag text: "0 = the LR schedule off"),
  driver.rs:559–561 (`budget_eff = if fresh > 0 { fresh } else { ckpt.budget }`
  — explicit 0 is indistinguishable from absent on resume).
- claim: fresh `--budget 0` really disables the schedule (bit-identical
  constant path, pinned); resumed `--budget 0` silently continues the stored
  F-A1 schedule — the exact opposite of the inline promise. There is no way to
  turn the schedule off on a resume.
- fix (bit-exact): parse `--budget` as Option<u64> (absent → stored precedence
  per F-A2; `Some(0)` → schedule genuinely off) threaded to budget_eff — or,
  minimally, correct the flag text/README to "0 = off on fresh runs; on
  --resume 0 falls back to the stored budget".

## 4. n — Nit

- n.1 (savefile.rs:431, 442–447) exact-end asymmetry: s25 (`<` instead of `!=`),
  s7 (>40 ok), s8/s9 (>8 ok) tolerate trailing bytes — benign today (all fields
  fixed-offset; round-trip reproduces), but it is the last shape where the
  exact-end discipline is tolerated. Four `!=` one-liners, bit-exact.
- n.2 (savefile.rs:442 + cli.rs:390) `heldout_start` has no bounds law: on 64-bit
  a huge value lands in `min(corpus.len())` → the `== corpus.len()` refuse arm
  (clean); on 32-bit targets `u64 as usize` folds mod 2³² and silently
  re-carves eval. One `> u32::MAX → RangeViolation` law closes it. Bit-exact.
- n.3 (engine.wgsl:479–481) `draw_or_zero` docstring says exit-class scalars
  "never address the window" — the three call sites read `rngd[base + d]`
  before the class check and then ignore it. Reword to "never consume".
- n.4 (mod.rs:569–589) the `bind_group(None)` API binds a 4-word dummy `blog`
  next to k_cursor_log (272-word rows) — no in-tree caller passes None, but the
  public shape is a one-dispatch-away OOB trap. Size the dummy 272 or assert.
- n.5 (engine.rs:358–364) the slice-span law comment justifies the u32 fit via
  "any n ≤ 2²⁹" — false justification (n=2²⁹ ⇒ n_core ≈ 2⁵⁹); the true bound is
  MAX_LAWFUL_NH with a ~4.26 M-word k7-loop margin resting on the width gates.
  Reword to the real chain (bound + margin), conclusion unchanged.
- n.6 (laws.rs:872–877) the F-A1 pin's B == 0 arm asserts
  `schedule_eta_for_pin(t, 0, CONST) == CONST` — tautological against the
  constant it supplies (the wrapper's B==0 arm returns its own argument); the
  strong arms (warmup/decay/hold closed forms) are genuinely exact. Trim the
  comment, or pin the *caller* (a budget-0 train vs the constant-era artifact).
- n.7 (driver.rs:443–446) `nh = if cfg.hidden > 0 {…} else { 512 }` /
  slab-else-64 fallback arms are unreachable (the CLI refuses 0 and overlong
  values are rejected at parse) — dead law-branches that read as behavior.
  Direct bindings + an invariant comment.
- n.8 (Cargo.toml:7–12) the dev-deps comment misexplains why tests redeclare
  pollster ("cannot see the lib's deps"): test targets are separate crates and
  need their own `[dev-dependencies]` entry for `pollster::block_on` — the
  entry is required, the stated reason is wrong cargo folklore.
- n.9 (shakespeare.txt) the ~1 MiB corpus ships with no provenance/attribution
  anywhere (grep: no Gutenberg/source/license line; LICENSE is MIT for code
  only). One provenance block (source + license terms) at the top of the file
  or tests/README.md closes the licensing hole.
- n.10 (plan.md §11 W3 row) "tests/loader_hardening.rs (7 tests)" — it is 8
  (grep). Supersede-stamp alongside m.6/m.8's doc fixes.
- n.11 (laws.rs:769–785) the RNG-cursor pin's law comment promises per-skip
  *pre-read* cursor arithmetic its loop never asserts (the post-read formula
  passes for the chosen skips by modular coincidence; only the skip-64 block
  has an exact pre-read assert). Add the 3-line pre-read assert per skip, or
  trim the comment to what the pin does.
- n.12 (process, no file:line) no VCS metadata in-tree: the mid-review deletion
  (X.1) left no trace. Put the tree under git with the tombstones committed —
  this is the one infrastructure change that would have caught today's accident.

## 5. Verified-clean convergence inventory (probes that passed, both rounds' reviewers + coordinator re-verification)

- **Loader totality (both formats):** checked 20-byte span walk (`checked_add`
  everywhere), per-section checksums over borrowed spans, bounds-proof before
  every allocation, read_vec proves span==body before with_capacity; magic,
  version, duplicate/unknown/legacy ids, eval_shift ∈ [1,63], nh > 46148 and
  slab == 0 refuse clean; trailers/stripped tails/bad framing refused; the two
  exceptions are M.2 and n.1.
- **Exit codes across every save/load/resume branch probed:** pregate → 1,
  runtime I/O → 2, parse/coherence → 3 one-liners, snapshot/sidecar degradation
  one-line each, tmp-removal on failure; no miscategorization found outside
  M.1(a).
- **Write ordering & pruning:** file sync_all → rename → best-effort dir fsync;
  tmp naming matches the prune rank parse; prune never targets the in-flight
  rank's tmp; `.opt` siblings swept-not-counted; `.snap`-less bases stop the
  walk (pinned by gpu_snapshot_prune_sweeps_opt_siblings).
- **Resume coherence matrix:** sidecar↔file nh/slab, CLI↔file
  rung/state/hidden/slab, t == n_tokens, moments == param_count, corpus ≥ t0
  (minus the boundary case m.3), budget precedence, device pre-gate re-run on
  the loaded width — all before any engine allocation; the envelope band they
  share is M.1.
- **GPU dispatch math (all 41 entry points):** workgroup sizes vs dispatch
  extents, ceil-guards, zero-size impossibility, ≤ 65535 at MAX_LAWFUL_NH;
  slab = 1 and slab = 256 (the scratch bound is kept by the CLI+pregate law,
  re-verified) and partial-slab index math in R0/R1/R2; k7c split lane
  partitions exact (4n+258 counts lanes == slot_total, prefix tail verbatim);
  no other geometry-dependent fixed scratch.
- **RNG/stream laws outside M.1(b):** window = cap, cursor += rb[264]+rb[265]
  lockstep with host skip_words, fp32 stale-zero slot, ChaCha8 constants/key/
  counter law vs u.rs, k_rng_folded wrap-safe comparison guard, refill
  boundary pinned.
- **Numeric laws:** f16 RTNE/SR/e4m3/tanh/sigmoid verbatim vs u.rs, ±127
  clamps, trit codec round-trips, documented residuals; the one conversion
  cliff is m.1.
- **Buffer sizing / pack layout:** codes/alpha/mv/grads/rngd/pref/rb/chg/
  mfreq/hq/blog/uni exact; closed forms 129n²/32+1583n+3212 (savefile) and
  196+8·pc (sidecar) pinned; chunked 64 MiB readback, LE decode, map
  alignment, one-readback-per-tick ordering.
- **Host loop & CLI:** --help byte-exact (pinned), flag refusals map to exit 1
  with one line (exceptions: m.2, M.4a), train-loop boundaries and tiny-corpus
  math, F-A1 schedule vs its strong pin arms, snapshot cadence flush∩N|tokens,
  eval/gen laws (greedy default, UTF-8 mask, temp/softcap, F-30 note), report
  f32→f64 promote law pinned (exceptions: m.3 report honesty, m.4 rate).
- **Infra:** `#[test]` census 48 = 20+8+7+6+4+2+1 per target (7 live targets +
  4 tombstones currently absent, X.1); zero tests inside all live-src and
  scratch-guarded files; profile = opt3/thin-LTO/cgu1/panic="unwind" with a
  true catch_unwind justification; deps minimal (wgpu 30.0.2, pollster 0.4
  ×2 with a wrong-but-harmless comment, n.8); toolchain pinned; CLI
  defaults/exit table match README (modulo m.6/m.9).

## 6. Prioritized fix order

1. **P0 (now):** X.1 — restore the four tombstones (or retire the discipline
   deliberately), re-run the suite, put the tree under git (n.12).
2. **P0 (next, all bit-exact):** M.1(a) resume envelope reseat/refuse;
   M.1(b) rng.wgsl comparison guard; M.2 slab ceiling + loader_hardening arm;
   M.4(a) `--len` ceiling; m.3 `<=` guard. Each is ≤ 5 lines plus a bench arm.
3. **P1:** M.3(a) honesty notes + README regime clause (decide M.3(b) target
   clamp separately, with a pin); M.4(b) storage floor .max(33) + graceful
   refuse; m.1 powi saturation; m.2 heldout-frac gate; m.4 report rate.
4. **P2:** m.5 the four unpinned laws; m.6/m.8/m.9/n.10 doc truthing;
   m.7/m.8(a) comment rewrites; m.10 budget semantics (Option route or text);
   n.1–n.11 hygiene.

## 7. Rev 1 claims invalidated (supersede stamps, to keep one source of truth)

- Rev 1 §5 "41 live benches" / "6 live + 4 scratch targets" → 48 benches across
  7 live targets; the four scratch targets are currently absent (X.1) and their
  guards red — re-measure after P0 before citing any tally.
- Rev 1 §5 coverage-gap list ("schedule pins… help path… gen UTF-8 mask…
  prune edges… vbytes — no pin exists") → all of those exist now
  (host_schedule_eta_fa1_boundaries, host_help_flag_exit0,
  host_utf8_mask_and_gen_determinism, gpu_snapshot_prune_sweeps_opt_siblings,
  host_vbytes_h1_h2_laws + host_vbytes_entropy_sanity); §9's own fix table
  already said so.
- Rev 1 §9 "45 green / 1 red" → true at measurement time on the pre-deletion
  tree; the current tree adds ≥ 2 guaranteed reds until X.1 is executed; the
  known-red gpu_scale_rung_r2_n1024 (radv/amdgpu context loss, reproduced on
  the pristine tree) remains environmental and unchanged.
- Rev 1 §2 E-list severities supersede nothing today: every E/I fix re-verified
  present in source (§5); the residual phantom-citation cluster (m.7) and
  exact-end asymmetry (n.1) are the open remainder of those waves, not
  regressions.
