# review.md — full-project review of teen6 (2026-12-27)

Scope: the whole tree — src/ (14 modules incl. 3 WGSL shaders, 41-kernel engine module,
GPU driver/engine/pack/readback), tests/ (6 live + 4 scratch targets), README.md,
GPU_ONLY_PLAN.md, plan.md, ideas.md. Method: four parallel scope-limited reviews
(persistence & integrity · host loop & CLI · WGSL kernels · infra/tests/docs), every
load-bearing finding re-verified by hand against the source before it is recorded here.
One clean `cargo build` check (dev profile) was run; no test suite was executed during
the review.

## 0. Verdict

The architecture is **sound**: the deferred single-pass step chain, the ChaCha8
draw-accounting identities and the save/load round-trip layout were independently
traced end-to-end and hold at every rung (per-rung trace in §6). The persistence
loaders are genuinely total over bytes on the paths probed (checked framing, no
pre-proof allocation, exact-end laws, MAX_LAWFUL_NH enforcement before allocation).
The README's CLI/flag/exit-code table matches the code, and the laws-bench pins it
names match their tests apart from one count drift (§2 E). The build is clean.

The real gaps cluster in four places:

1. **Two reachable crash paths bypass the exit-code discipline** (E.1, E.2) and
   one CLI-lawful geometry silently corrupts writes on the GPU (E.3) — all three have
   tiny, bit-exact, host-side fixes.
2. **A bounded-statistics under-count at n > 1024 under R1/R2** (E.4) — draw
   accounting and weights are unaffected; only the changed-code telemetry truncates.
3. **Law-documentation drift** — 4 stale/contradicted comment blocks in the most
   bit-sensitive file (engine.wgsl), phantom pin citations, phantom host-mirror
   citations, a stale target-product doc, and plan/ideas numerics superseded by code
   (D.1–D.4, C.1). In a comments-as-law repo this is maintenance risk, not cosmetics.
4. **Test-claim drift** — the laws bench is 15 benches, not the documented 14;
   "env-gated big_scale" is a false claim; the `_`-prefixed scratch targets have no
   cargo protection; the F-A1 schedule and the help/eval paths have zero pins (§5).

Severity tally (after de-duplicating finders): **0 Critical · 8 Major · 9 Minor ·
7 Nit**, plus 24 verified-good anchors (§4).

---

## 1. E — Engine-room findings (fix first)

### E.1 [Major] A `--slab > 256` run silently corrupts R1/R2 writeback (CLI-lawful, untested geometry)
- where: src/gpu/shaders/engine.wgsl:1398 & 1414–1425 (R2 trit scratch), src/cli.rs:257–258 (validation), src/gpu/driver.rs:264–302 (pre-gate)
- claim: `wb_row_r1r2`'s R2 arm sizes its per-slab scalar scratch at exactly 256
  (`var trits: array<u32, 256>`), indexed by the slab-local count `hi − lo =
  min(uni.slab, cols − s·slab)`. The CLI accepts any `--slab` (only `== 0` is
  refused) and `device_pregate` gates only `--hidden`; nothing anywhere bounds slab.
  At `--slab 512 --hidden 1024 --matter-rung R2` the scratch is indexed out of
  bounds → WGSL program error whose handling is backend-defined (drop or clamp);
  the stored trit codes and downstream dequant corrupt **silently**.
- impact: real GPU-side corruption on a configuration the CLI hands back as valid;
  every tested geometry (slab = 64, cols ≤ 512) is unaffected, which is why nothing pins it.
- fix (bit-exact, host-only): refuse `slab > 256` at the CLI/pre-gate (one stderr
  line next to the `--slab == 0` check + the same law in `device_pregate`), and
  state the machine law in engine.wgsl's scratch comment. A shader-side slab-loop
  split is the alternative but is not needed once the host gate exists.

### E.2 [Major] A structurally valid `.opt` with `stream_pos ≥ 2^32` panics on resume instead of exit 3
- where: src/opt_ckpt.rs:307 (last payload field, unbounded) → src/gpu/driver.rs:497 → `set_rng_mirror` → src/gpu/engine.rs:15–27 (`ensure_stream_window` `panic!`, via `mod.rs:103`), second panic site `u32::try_from(...).expect` engine.rs:324
- claim: the TEENVOPT loader is total over bytes and the resume coherence block is
  thorough (nh/slab/rung/state/t/moments all refused with exit 3, verified) — but the
  `stream_pos` payload value is never range-checked anywhere. A checksum-valid
  sidecar carrying `stream_pos ≥ 2^32` passes every law, then reseats the RNG mirror
  at a u32-unlawful draw position: exit **101 with a panic** on the one path the
  contract promises "exit 3 with one line". No lawful writer can produce the value
  (the cycle law keeps `true_draws < 2^32` at every save site), so this fires only
  on crafted/bitten-with-valid-checksum input or a future writer bug — exactly the
  class the coherence block exists to refuse cleanly.
- fix: one law in the resume block (or `opt_ckpt::load`: `stream_pos < 1 << 32` →
  `RangeViolation`); every lawful artifact already satisfies it, so it is bit-exact.

### E.3 [Major] Empty `--source` panics instead of a usage refusal
- where: src/gpu/driver.rs:394–396
- claim: for a zero-byte corpus, `cut.min(corpus.len().saturating_sub(1)).max(1)`
  forces `cut = 1`, so `&corpus[cut..]` panics ("range start index 1 out of range
  for slice of length 0") before any exit-code decision. `len = 1` is safe.
- fix: refuse an empty corpus up front (`TrainFail::Usage`, exit 1 — there is
  nothing to train on), or clamp `cut = cut.min(corpus.len())` with a refusal.

### E.4 [Major, bounded] R1/R2 changed-BYTE snapshot truncates at n > 1024 — statistics under-count only (verified; weights and draw law unaffected)
- where: src/gpu/shaders/engine.wgsl:1306 (`rw = min(row_words, 256)`), 1362–1373 (R1 word diff), 1394–1397 (R2 snapshot, "covers every cols ≤ 1024 row"), 1447–1451 (R2 byte diff)
- claim (measured arithmetic): R1 `row_words = ⌈cols/2⌉`, so the snapshot covers
  `min(⌈cols/2⌉,256)·4` bytes — full coverage exactly to cols = 1024; beyond that
  the post-diff silently misses code bytes past byte 1024. R2: `rl = ⌈cols/4⌉ ≤ 256`
  ⇔ cols ≤ 1024. Only hh/hha (cols = n) are affected; hv/ina/out/b/b_out are safe at
  any n. Traced impact: weights are still written correctly (the code writes ride the
  full `⌈cols/4⌉`-word row stride, never the snapshot); the R1 *draw* accounting
  (`chg[8+fi]` / `consumed`) is computed from the slab loop, not the byte diff, so
  the split-sum identity and K7c-prediction == K8b-actual hold at every n.
  Only `rb[256..262] → wb_changes` (savefile s6 telemetry) is understated at n > 1024,
  deterministically (no coherence law and no pin reads this field; "stuck-frac" has
  no in-tree consumer). `MAX_LAWFUL_NH = 46148` makes n = 12288/8192/2048 legal,
  and the R1/R2 tests run at n ∈ {32, 1024} only — the gap is real and untested.
- fix: either chunk the snapshot over the row (ping-pong scratch), or make
  "R1/R2 n ≤ 1024" an explicit geometry law enforced in the pre-gate, or at minimum
  document the 1024 cap at the snapshot sites.

---

## 2. D — Documentation-as-law drift

### D.1 [Minor] Stale retired-F4 comments + phantom pin citations in engine.wgsl
- where: engine.wgsl:980 ("pref counts are zeroed at rung != 0" — false since R-T2:
  the counts now carry the fresh-alpha law, only R2 returns 0), :1045–1049 + :1203–1216
  (rb[270] still described as the K8b "value-blind band base"; K8b reads `pref_at`,
  literally `return pref_at(fi, r)` at :1283), :1610–1614 (tail header still says the
  actuals "are folded INTO rb[264]"; the body records the split), and :1234–1235
  (cites tests/gpu_drift_trace.rs / gpu_rung_parity.rs — these files do not exist; the
  nearest surviving checks are the coarse R1/R2 sums in tests/scale.rs:619–661).
- impact: a future maintainer following these headers re-introduces the exact
  double-count/desync the R-T2 repair closed. Highest-risk docs in the tree.
- fix: rewrite the four blocks to the R-T2 law-order shape; re-point or delete the pin citations.

### D.2 [Minor] WGSL byte-law comments cite host functions that do not exist
- where: engine.wgsl:1106–1107, 1165–1166, 1296, 1322, 1359, 1385, 1464 — the F2
  changed-BYTE law is anchored to "`matter.rs changed_at`" / "`WTensor::writeback_row`",
  but src/matter.rs defines neither (grep: 0 hits). The host mirror died with the
  teen6-full cut; the law now lives device-side + the rb[256..263] replay in engine.rs:758–763.
- fix: re-anchor to the actual twin, or note "host mirror lived in teen6-full (git tag)".

### D.3 [Major] GPU_ONLY_PLAN.md contradicts the shipped tree
- where: GPU_ONLY_PLAN.md:10 ("R0 only", R1/R2 load ⇒ exit 3), :21 ("Zero test files.
  Zero code comments"), §1/§4 ("40-entry kernel plan") — vs README `--matter-rung
  R0|R1|R2`, R1/R2 round-trips pinned (tests/laws.rs:447), ENTRY_POINTS[41]
  (src/gpu/mod.rs:422–463), 6 live test targets, comment-as-law throughout.
- impact: readers believe R1/R2 savefiles are refused and that WGSL is never edited
  (the k7c split landed); the doc misdescribes the product on its first page.
- fix: mark it superseded-by plan.md §11 (one banner), or rewrite its §0/§1 tables.

### D.4 [Minor] plan.md / ideas.md numerics superseded by code
- where: plan.md §5 "staging ≤ 256 MiB" vs §11 "64 MiB chunked" and
  src/gpu/mod.rs:101 (16_777_216 words = 64 MiB); plan.md §7 / ideas.md §6 "TEENVOPT1",
  "8·pc+104 B" vs src/opt_ckpt.rs:53 (`b"TEENVOPT"`, 8-byte magic) and
  tests/opt_resume.rs:159–162 (196 + 8·pc closed form); plan.md §0 "env-gated
  tests/big_scale.rs" (false, see §5) and "14 benches" (false, see §5).
- fix: one "implemented supersede" line per spot; the §11 ledger already carries the truth.

### D.5 [Minor] Snapshot-cadence comment over-claims
- where: src/gpu/driver.rs:686–694: "for save_every ≥ 128 the emitted snapshot set is
  identical to the old behavior" — true iff the flush phase aligns (32 | N); for other
  N the new per-flush set is *denser*, never sparser (e.g. N = 130 samples boundary
  2080 that an every-128 tick misses). README's contract sentence is correct; the
  code comment is a false law.
- fix: restate as "identical iff 32 | N; otherwise denser, never sparser".

### D.6 [Nit] Dead/retired code shrapnel (comment-level cleanup, no behavior)
- engine.wgsl:708–716 (k5_b_softmax's `uni.mode != 0` zsum arm is unreachable — U_MODE
  is written 0 forever at src/gpu/engine.rs:399 — and duplicates k5_b_zsum),
  :1282–1285 (`uni_row_slot` = vestigial alias of `pref_at`), :293 (`row_count` has no
  caller), :1302–1305 (unused `rl`/duplicate rung_row/cols_row locals in the R1 arm),
  :1682 (`G13_KEY0` unused const); write-only reserved uni slots (rows_wb, d_wb_slot,
  p2). engine.rs:435 sets retired slots to 0 — fine, comment-only.

---

## 3. I — Integrity & durability

### I.1 [Minor] `write_atomic` never fsyncs the parent directory after rename
- where: src/gpu/driver.rs:75–92 (rename at :82; the F-18 comment claims "survives a crash")
- claim: tmp → `sync_all` → rename is correct against *torn files* (verified: error
  paths remove the tmp and leave the previous complete artifact), but on ext4-class
  delalloc/journaling backends the rename itself may not be durable without a
  directory fsync — worst case after a crash the newest artifact reverts to the
  previous one. No truncation, no corruption; a one-artifact loss window.
- fix: `sync_all` the parent dir after a successful rename (ignore ENOTDIR/ENOENT); platform-nuance, bit-exact.

### I.2 [Minor] Final `.opt` sidecar failure exits 2 after the savefile already landed — the on-disk pair is integrity-broken but the code is "io"
- where: src/gpu/driver.rs:769–790 (savefile at :773, sidecar at :789–790, both `map_err(TrainFail::Io)`)
- claim: ENOSPC exactly between the two writes leaves a complete-but-moment-less
  savefile on disk (every later resume of it is dead-on-arrival) and exits 2. The
  snapshot site degrades correctly (verified, :732–746); only the final pair
  mis-classifies. Fix options (error-path-only): report "pair broken" and map to
  exit 3, or write the pair tmp-then-tmp and rename sidecar-first. Also note E.2's
  mirror-image law: on *load*, refuse `stream_pos ≥ 2^32` so the pair never panics.

### I.3 [Minor] TEENV600 tolerates duplicate section ids (first-span-wins) — asymmetric with the sidecar loader's exactly-once law
- where: src/savefile.rs:571–576 (`dedup` + membership check only) vs src/opt_ckpt.rs:222–224
  (`present != SECTION_IDS || present.len() != sections.len()` → refuse)
- claim: a checksum-valid file with two id-1 sections parses (first span used via
  `span_of`'s `.find()`). Both loaders are panic-free; this is an acceptance-tolerance
  asymmetry against the "refuse, don't guess" principle. Fix: refuse when
  `present.len() != sections.len()` (valid files have 12 unique ids).

### I.4 [Minor] Tensor sections (ids 20–24) accept trailing bytes past codes+alpha — no exact-end law
- where: src/savefile.rs:388–391 (`b.len() < e2 → Truncated` only) vs s5 (:460–461)
  and s6 (:584–585), which enforce byte-exact ends
- fix: `if b.len() != e2 → RangeViolation` (the save builder emits exactly e2, so valid files are unchanged).

### I.5 [Nit] Prune's in-flight-tmp sweep targets a filename no component ever creates
- where: src/gpu/driver.rs:203–205 (`p.with_extension("tmp")` on `run.bin.snap128`
  yields `run.bin.snap.tmp`, not the actual `run.bin.snap128.tmp` that write_atomic's
  append-at-end naming produces at :76)
- claim: dead line (the enumeration arm already sweeps real `…snap{N}.tmp` leftovers
  as counted candidates); cannot ever delete the final artifact either. Costless fix:
  `remove_file(dir.join(format!("{name}.tmp")))`.

### I.6 [Minor] Resume with a corpus shorter than the saved t0 silently trains 0 tokens and reports a fake CE
- where: src/gpu/driver.rs:526–531 (target = t0) + :792–797 (`mean` over `online_n.max(1)` = 0.0)
- impact: `tokens={t0} ce_window=0.000000` with nothing scored; artifact rewritten
  unchanged. Fix: refuse (`train_len < t0` = integrity) or warn + NaN CE.

---

## 4. Verified-good (independently checked anchors — sample)

- src/savefile.rs:252–331 — the loader's word-reader and the 20-byte framing walk are
  fully checked (`checked_add` advances, body-past-end refusals, per-section FNV over
  a borrowed span) with **no allocation preceding bounds proof** on either walk.
- src/savefile.rs:346–360 — MAX_LAWFUL_NH (46148) + slab floor refuse before `Params::new` allocates.
- src/savefile.rs:507–586 — s6: span computed with checked arithmetic and compared
  *before* `with_capacity` — a huge length word sizes no allocation (no OOM bomb).
- src/opt_ckpt.rs:254–289 — moment reading requires `span == body` exactly before allocation.
- src/gpu/pack.rs:37–40, 157–181 + engine.rs:818–866 — the pad/alpha round-trip closes
  exactly: `alpha_byte_len / rows == nslab` exactly (product divisibility), pads never
  inside a tensor slice, unpadded device→host byte stream joins `rehydrate_wtensor`
  correctly at R1 odd-nh and R2 `nh ≡ 1 (mod 8)` pad cases. (Reviewer lead [2] refuted by arithmetic.)
- src/gpu/driver.rs:441–488 — every resume coherence mismatch arm (sidecar↔file
  nh/slab; CLI↔file nh/slab/rung/state; `ckpt.t == n_tokens`; moments ==
  param_count) fires `TrainFail::Load` → exit 3 (cli.rs:345–347). (Missing piece: the stream_pos range law, E.2.)
- src/gpu/driver.rs:38–54 + tests/laws.rs:191–215 — progress_line is the exact pinned wire format.
- src/gpu/driver.rs:562–599 — cycle_flush = min(⌊(2^32−1)/cap⌋, 32) and the reseat
  envelope close (worst row ≤ 2^32−1); pinned at 30/13/7 for 8k/12k/16k.
- src/gpu/driver.rs:318–344 — schedule_eta verified by trace: ramp strictly `< warm`
  (never exceeds peak), stable exactly at t = warm, absolute-token decay anchoring
  (resume-safe), held tail = 0.1·η (f64 ~1 ulp below the decimal 0.1 — irrelevant at
  the f32 cast), B = 0 ⇒ constant. (Missing piece: zero direct pins, §5.)
- src/gpu/engine.rs:728–771 + engine.wgsl:1853–1873 — replay: `consumed = rb[264] +
  rb[265]`, host `skip_words(consumed)` in exact device-cursor lockstep; k_cursor_log
  copies rb *before* advancing; e_state NaN-seed law; CE ε-clamp.
- engine.wgsl:970–1013 — k7c_counts slot→(fi,r) is the exact inverse of `pref_row`;
  slot_total = 4n + 258 = uni.rows_wb = the driver's lane count, over-dispatch guarded.
- engine.wgsl:1071–1088 vs 1313–1325 — the R1 predicted statistic and the stored
  statistic are byte-identical arithmetic on the same fresh values (prediction ==
  actual by construction — the R-T2 invariant re-derived by trace, both rungs' split
  sums verified at R0/R1/R2).
- engine.wgsl:1824–1837 — k_zero zeroes chg[0..12] and rb[256..271), cursor 271 untouched.
- codec_lib.wgsl:131–191, 33–112, 196–246 vs src/u.rs:239–278, 321–411 — sr class
  ladder, f16 lanes (sub/normal/NaN/min-normal bump), e4m3 encode/decode, stable
  sigmoid: verified 1:1 with the CPU law.
- src/u.rs:47–140 — ChaCha8 block law, LE serialization, st[12] low word,
  skip_words/true_draws cursor semantics consistent, edge n == avail lands clean.
- src/gpu/mod.rs:159–268 — read_ranges laws hold: callee-side resize, zero-word
  early-out (no 64 MiB staging for an empty request), greedy packer cannot exceed the
  cap, zero-word ranges cannot spin the outer loop, per-pass ≤ 64 MiB exactly, staging
  create-once at exactly the cap and never grown.
- src/gpu/mod.rs:422–463, 553–557 — ENTRY_POINTS[41] matches the shader's 41
  `@compute` kernels; duplicate-entry guard fails fast; unknown-kernel panic preserved.
- src/gpu/mod.rs:620–627 — dispatch `wgs = lanes.div_ceil(wg.max(1)).max(1)` with
  kernel-side over-dispatch guards confirmed across the kernel set.
- src/cli.rs:216–244, 340–362 — every README flag parsed with the documented
  defaults; help → stdout + exit 0; failure mapping Io→2 / Load→3 / Usage→1 /
  NoAdapter→2; zero/negative/NaN refusals (except the E.1 slab upper bound).
- src/eval.rs:108–121 + src/gen.rs:12–126 — eval walks only the stored carve with the
  honesty note; gen's UTF-8 continuation mask (0xC2–DF→1, 0xE0–EF→2, 0xF0–F4→3,
  non-continuation −∞), greedy default, separate gen-seed chain, learning-off
  bootstrap — all as README law 6.
- tests/opt_resume.rs:379–436 — resume byte-exactness design is real (savefile AND
  sidecar byte-equality + bit-equal CE + re-run identity), with non-vacuity guards.

---

## 5. Tests & inventory reality

- **41 live benches**: laws.rs 15 (8 host / 7 GPU) · opt_resume.rs 7 (2/5) ·
  loader_hardening.rs 7 (host) · scale.rs 6 (1/5) · big_scale.rs 4 (2/2) ·
  step_bench.rs 2 (adapter-gated n=256; `TEEN6_STEP_BENCH`-gated n=3072). Plus 4
  tombstone targets with 0 tests.
- **README.md:91 says 14 laws benches — it is 15** (grepped `#[test]` count). plan.md
  §0 repeats the stale "14". One-word fix.
- **Env-gating is per-arm only**: step_bench's env knob is the sole gate;
  big_scale's `TEEN6_BIG_N`/`TEEN6_BIG_TOKENS` *tune*, they do not gate. GPU benches
  self-skip cleanly without an adapter (`gpu_or_skip()` / `NoAdapter` macros). plan.md's
  "env-gated big_scale" is a false claim.
- **The `_` prefix provides no cargo protection** (tests/_det_pre.rs, _recover.rs,
  _scratch_r2.rs, big_probe.rs are compiled as no-op test targets purely because
  they are comment-only). tests/README.md says so honestly; the practice remains
  fragile-by-design — recommend a CI guard asserting `tests/_*.rs` and big_probe.rs
  stay `#[test]`-free.
- **Coverage gaps** (no pin exists): schedule_eta's F-A1 boundaries (warmup
  crossing, decay floor+hold, `min(1.0)` clamp, B ≥ 8M arm — only a B=128 warmup
  slice is exercised via resume) · `-h/--help` path · eval's burn-window/NaN law ·
  gen UTF-8 mask · prune_snapshots edge laws · vbytes. The highest-value additions:
  one host-only schedule pin and a `--help` CLI-arm pin.

---

## 6. Appendix — per-rung trace (reviewer-verified)

One compute pass per deferred step (src/gpu/engine.rs:645–722):
k_zero → k_rng_folded → k0(_int8) → k1×7 → k2 → k4_mix/copy → k5a/k5b(mx)/k5b_zsum/
k5e/k5c/k5d → k6_delta → k6_gc_gg_go → k7_adam_out/core → k7c_counts → k7c_prefix
→ K8 set → repair_f2_tail → [K9 at state ≠ fp32] → k_cursor_log.

| Rung | K8 set | rb words written | End-of-step identity |
|---|---|---|---|
| R0 | k8_wb_{hv,ina,hh,hha,out,b,bout} (fp16-law rows) | p[0..256], [256..262] counters, [263], [264]=P, [265]=0, [266..269]=0, [270]=P, [271] cursor | rb[264] == rb[270] == fp16-law P; Σ actuals == 0 |
| R1 | + k8_wb_{hv,ina,hh,hha}_r1r2 (fresh-alpha law rows) | [264]=P+A, [266..269]=per-family actuals == predictions, [270]=P=rb[264]−Σactuals | rb[264] == rb[270] + Σ rb[266..269] exactly |
| R2 | + r1r2 kernels, pref_count ≡ 0, zero draws | [264]=[270]=P (out/b/b_out only), actuals 0 | rb[264]==rb[270]; weights under the Kahan mean\|w\| law |

Cross-dispatch read chain verified end-to-end (every kernel reads only earlier
dispatches' writes; the pre-repair intra-dispatch gc/gg race is gone — k6_gc_gg_go
writes only its own row). Blog bounds lawful at all call sites (flush-local row ≤ 31 < 128).

---

## 7. Recommended fix order

**P0 (tiny diffs, do now):** E.2 (one range law), E.3 (corpus refusal), E.1
(slab ≤ 256 gate), README "14→15" + the §2 D.5 comment fix, I.5 one-line sweep fix.
**P1 (this week):** D.1/D.2 comment re-anchors, E.4 (law-or-chunk decision),
F-A1 schedule pin + `--help` pin, I.2 exit classification, I.6.
**P2 (backlog):** D.3/D.4 doc supersede lines, I.1 dir-fsync, I.3/I.4 loader
exactness, CI guard for scratch targets (§5), remaining nits (resume rate inflation
§3-I.6 sibling finding: `last_tick_tokens` should seed at t0; provenance
`seed_chain`/`heldout_start` carry-through; pre-gate message approximation note;
dead-code sweep §2 D.6).

## 8. Not verified (honest limits)

- No GPU run during review: all G-T-family bit-pins are confirmed as *documented and
  code-consistent*, not re-measured; the radv CS-kill at the R2/1024 rung remains the
  session-recorded red from the plan ledger.
- wgpu 30 `PollType::Wait { submission_index: None, … }` semantics vs the `rx.recv()`
  after `poll(Wait)` (src/gpu/mod.rs:218–228): ordering analyzed, not verified from
  wgpu source; on error the chain fails fast by `.expect` rather than deadlocking.
- Whether naga clamps or drops the E.1 scratch overflow is backend-dependent; the
  recommended host gate sidesteps the question entirely.
- Filesystem durability nuance of I.1 assumes ext4-class journaling; moot on CoW/sync fs.

## 9. Fix ledger (2026-12-27, post-review)

Every finding above was fixed and verified; the suite at the fixed tree reads
**45 green / 1 red**, the red being `gpu_scale_rung_r2_n1024` — the
pre-existing radv/amdgpu CS-kill recorded in §8 and plan.md's ledger, reproduced
in isolation on the pristine tree before any of these edits (all fix waves ran in
parallel; the merged tree was re-compiled and re-verified as a whole).

| Finding | Fix |
|---|---|
| E.1 | slab ceiling `≤ 256` enforced at src/cli.rs (--slab arm, exit 1) AND `device_pregate` (TrainFail::Usage, exit 1); law comment at the `array<u32, 256>` scratch in engine.wgsl |
| E.2 | `stream_pos ≥ 2^32 → RangeViolation` in opt_ckpt::load + a mirror `TrainFail::Load` arm in the resume coherence block (both exit 3; set_rng_mirror untouched) |
| E.3 | empty corpus → `TrainFail::Usage("empty corpus: there is nothing to train on")` (exit 1), up-front before the carve |
| E.4 | law comment at both snapshot/diff sites: coverage ends at cols ≤ 1024 (R1 `⌈cols/2⌉`, R2 `⌈cols/4⌉` ≤ 256); weights and draw accounting ride the full row stride and are unaffected |
| D.1/D.2 | engine.wgsl law blocks rewritten to the R-T2 law-order shape (rb[270] = stored fresh-alpha statistic; split-sum identity; K8b consumes pref_at); phantom citations gpu_drift_trace.rs / gpu_rung_parity.rs / `matter.rs changed_at` / `WTensor::writeback_row` replaced with the real pins (tests/scale.rs rung_arm, laws.rs cursor-lockstep, device-side wb_row_r1r2 + engine.rs rb[256..263] replay); D.6 shrapnel deleted (row_count, G13_KEY0, R1-arm `rl`; uni_row_slot kept — 1 live caller) |
| D.3 | GPU_ONLY_PLAN.md: superseded banner under the title; body verbatim |
| D.4/D.5 | plan.md/ideas.md supersede notes (64 MiB staging, TEENVOPT/196+8·pc, tuning-knobs-not-gates, 20 benches); snapshot-cadence comment corrected to the exact identity condition `128 \| N` (the reviewed "32 \| N" was itself wrong — e.g. N = 64 is denser, as the prune test itself relies on) |
| I.1 | write_atomic fsyncs the parent directory best-effort after a successful rename |
| I.2 | final sidecar failure → `TrainFail::Load("final sidecar write failed after the savefile landed (on-disk pair broken): …")` (exit 3) |
| I.3 | TEENV600 refuses duplicate section ids (`present.len() != sections.len() → RangeViolation`), symmetric with the sidecar loader (which already enforced exactly-once) |
| I.4 | tensor sections (ids 20–24) enforce byte-exact ends (`b.len() != e2 → RangeViolation`) |
| I.5 | prune tmp sweep uses write_atomic's real in-flight name (`<name>.tmp`) |
| I.6 | shorter-corpus resume refused (`train bytes < t0` → TrainFail::Load, exit 3) |
| P2 | provenance carry-through on resume (eval_meta written from the savefile's own s7 — the resumed run's CLI seed never drew); resumed first-tick rate seeded at t0 (this session's slope, no inflation spike); pre-gate message-approximation law note; 5 new host pins (F-A1 schedule boundaries, --help exit-0, tombstone-target guard ×2, vbytes h1/h2) |

Not adopted (reasons): the F-A2/R2 chunked-snapshot rewrite (E.4 alternative) — the
host law is exact, the geometry gap is documented, and shader surgery against a
kernel that the known-red rung already stresses was the wrong trade; k5_b_softmax's
zsum arm deleted — kept for dispatch-arg parity under the pinned U_MODE == 0 law
(comment-only disposition). Byte identity: `gpu_save_load_save_roundtrip_all_rungs`,
`gpu_scale_determinism_n1024`, `resume_byte_identity_n32` and the k7c draw-accounting
pins all stayed green through the series, so the only touched behavioral paths are
refusals (all pre-allocations) and the display-side seed/provenance/durability edits.
