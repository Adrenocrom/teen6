# teen6 code review — 2026-12-28 (post deep-only cut)

## Scope & method

Whole-crate review the day after the legacy one-byte engine was cut (memo.md directive:
"cut the legacy paths"). Two independent delegate passes — GPU layer (`src/gpu/**` +
`src/gpu/shaders/*.wgsl`) and core (`src/*` non-GPU, `tests/`, `Cargo.toml`, `README.md`,
`memo.md`) — followed by supervisor verification: every MAJOR/MINOR line-cited finding was
re-checked against the source (line reads + greps), and the arithmetic findings were
re-derived from code constants, not from the reviewers' sums. One delegate finding was
**refuted** by that re-derivation and is recorded in "Refuted during verification" instead
of the findings list. The suite state at review time: build clean, 38/38 green (33 host +
5 GPU on real hardware).

## Verdict

The deep-only tree is sound. No blocker. The length laws (savefile `model_len`, sidecar v1
`196+8P` / v2 `220+136·ceil(P/64)`, `P_scan = 2L·n² + (2L+513)·n + 256`) all recompute
exactly; the loader is total over truncated/hostile input except one allocation-ordering
gap (F-5); the scan coefficient algebra (forward `(a,b) = (1−gate, gate·cand)`, backward
seed `c = 1−gate(t+1)`, boundary carry through `k_scan_commit_state`) was hand-verified at
c=2 and c=3 against the host recurrence; no legacy remnant survives in `src/`. The real
deficits: **one law-vs-code contradiction in the RNG reseat** (F-1), **the uni table is
exactly full and needs a growth plan before Mamba-2 scalars land** (F-2), **resume silently
mis-trusts a changed `--chunk`** (F-3), a crafted-input robustness gap (F-5), missing pins
for the s5 mirror and the extremes (F-6/F-8), and documentation rot from the cut (F-9 to
F-11). Safe to build the planned section-28 Mamba-2/SSD seam on top of `scan/*` after
F-2/F-7 hygiene.

## Findings

### F-1 [MAJOR] RNG 2³² reseat reuses the key; README's "fresh key" law is not implemented — src/gpu/deep_driver.rs:445-447

```rust
if ge.rng_true_draws() + cap >= (1u64 << 32) {
    let key = ge.key;
    ge.set_rng_mirror(key, 0);
}
```

The cursor is reset to 0 while the stream keeps the same key. README.md:401 states the law
as "the stream reseats (fresh key, cursor 0)". Verified against `src/u.rs` ChaCha8
semantics and `driver.rs:187 resume_stream_start` (which maps a pre-boundary cursor to the
same 0), with these consequences:

- **Resume bit-reproducibility still holds** — a resumed run reseats at the same boundary
  the uninterrupted run did, so the draw stream stays aligned. The uninterrupted-vs-resumed
  identity law the GPU smoke test pins is intact.
- The actual defect is **law divergence + draw-prefix recycling**: with a constant key and
  cursor restart, the stream re-consumes the *same* draw words every ~2³²/cap chunks. For
  q8/SR weighting this reintroduces an unrecorded periodicity (rounding draws repeat across
  reseats) that the documented "fresh key" law was written to prevent, and the reseat event
  itself is not checkpointed anywhere, so a future key-derivation fix will need sidecar
  support to stay resume-identical.
- Long-running q8 sessions are the exposure class, not correctness of the training math.

Fix: derive the reseat key deterministically (run the old key through the host ChaCha8 /
SplitMix64, i.e. make `restart_fresh(key)` real), and persist either a reseat counter or
the derived key + pre-reseat cursor in the TEENVOPT rng section so resumes re-derive the
same chain; alternatively amend README:401 to the implemented law if fresh keys are deemed
unnecessary — but then also document the draw-prefix periodicity.

### F-2 [MINOR] Four uniform words bound-and-written but read by no kernel; UNI_WORDS fully consumed — src/gpu/shaders/deep.wgsl:41/48-51 ↔ src/gpu/deep_engine.rs:316-318

`uni.state_words` (superseded by `hq_stride`), `uni.adam_fmt`, `uni.adam_qblock` and
`uni.scan` (the dispatch split happens host-side by entry-point selection) are populated
every chunk and bound, but no kernel dereferences them — verified by tree-wide grep (zero
read sites in `src/`). Also the fp32 scratch slots `cand/gate/cell/hprev` (u[14]–u[17],
4·n words) are never touched; both engines use the per-(t,l) `acts` slots. The struct pads
`pad5..pad18` (14 words) to exactly `UNI_WORDS = 65`, which `min_binding_size` fixes.

This is the constraint that matters for the planned Mamba-2/SSD spine (section 28): only
~18 free/dead words, and any scalar set beyond that grows `UNI_WORDS` and the binding
gate. Fix: delete the four dead fields and the dead scratch slots now (with their host
fill sites u[40]/u[47]/u[48]/u[50]), keep `pad*` as the Mamba-2 scalar budget, and write
the uni-growth contract down before the spine work starts.

### F-3 [MINOR] Adam update counter not persisted; changed `--chunk` on resume silently corrupts bias corrections — src/gpu/deep_engine.rs:604/674

```rust
updates: exec.n_tokens.div_ceil(chunk as u64),
```

The sidecar carries `t`, `budget`, shape scalars, moments and the rng cursor — but not the
update counter; resume recomputes `updates = ceil(n_tokens/chunk)`, which is exact only if
the resumed `--chunk` equals the original. README:441 documents that the original chunk
must be repeated; nothing enforces it, and a changed chunk drifts `bc1/bc2` silently.
Fix: persist `updates` (TEENVOPT v3 header word or a v2 reserved word) and validate like
the other shape flags; cheap, and it also lets resume refuse rather than recompute.

### F-4 [MINOR] Library entry skips the CLI's `eta_out_factor ≤ 100` cap — src/gpu/deep_driver.rs:355-363 vs cli.rs

CLI validation refuses `eta_out_factor > 100`; the pub `train_stream_gpu(_ex)` path only
coerces non-finite/non-positive values to 100, so a library caller can pass `1e9` and get
an explosive output-layer lr (fed to `uni.eta_out`, `param_lr == 1` rows). Fix: mirror the
CLI cap in `deep_pregate` or the coercion.

### F-5 [MINOR] `read_tensor` allocates the target tensor before validating code/alpha lengths — src/savefile.rs:119-127

```rust
let mut t = crate::matter::WTensor::new(rows, cols, slab, rung);
if clen != t.codes.len() || alen != t.alpha.len() {
    return Err(SaveError::RangeViolation);
}
```

`WTensor::new` allocates `rows · row_len(rung, cols)` bytes *before* the `clen` check. A
crafted TEENV600 file (framing + fnv1a32 are unkeyed, so checksums are recomputable) with
`nh` near `MAX_LAWFUL_NH` = 46,148 passes the s1 gate and then allocates `vec![0u8;
46148²·2]` ≈ 4.3 GB per tensor before rejecting → clean-abort-by-OOM on modest machines.
Plain truncation cannot reach this path (framing walk rejects first), so this is a
crafted-only gap — but it contradicts README's "refused, never ignored" posture. Every
*other* reader path validates `end > b.len()` / exact spans before allocation (verified:
`read_u16_vec`, `read_f32_slice`, `read_bytes`, sidecar `read_vec`/`read_q8_body`).
Fix: compute expected `clen/alen` analytically (`exp_rows·row_len(rung, exp_cols)` and
`exp_rows·ceil(exp_cols/slab)`) and compare against the file's values before constructing
the tensor.

### F-6 [MINOR] The s5 bitwise-mirror law and three loader rejections have zero test coverage — src/savefile.rs:804-831 vs tests/

Verified code: the `StatePayload` classifier (hq-wire-length mismatch), the s5 byte-equality
mirror walk, duplicate-section-id (`RangeViolation`), and the second `LegacyTail` arm
(section 10 carried with a valid 26) are all real, correct — and all unpinned. The
checksum gate converts naive tampering into a `Checksum` error, so the mirror law can only
be exercised by hand-building a frame with recomputed trailer (the technique
`legacy_frames_are_refused` in tests/laws.rs already demonstrates). Given that s5's entire
purpose is tamper/mismatch detection and its classification is documented (README:423-424),
this is the most valuable cheap test the suite is missing. Fix: hand-built frames asserting
`StatePayload` (doctored last hq/h bytes, lengths recomputed), duplicate id, and 10+26.

### F-7 [MINOR] Dead pub API left by the cut — src/u.rs:253, src/state_matter.rs:12, src/eval.rs:80, src/gpu/driver.rs:182

Grep-verified zero callers anywhere in `src/` or `tests/`:
- `u.rs::sr_f16_code` (SR now lives in WGSL)
- `state_matter.rs::state_dequant` (host never decodes hq payloads)
- `eval.rs::deep_forward_ce` (legacy `forward_ce` was removed; its deep twin is residue)
- `gpu::driver::schedule_eta_for_pin` (pin-harness entry, pins rewritten)
- plus `gpu::deep_pack::deep_param_count_of` and the never-read `DeepGpuEngine.host/hq_host`
  bookkeeping dupes of `exec.h_layers`/`h_q_layers`.

In a crate that pins byte laws, dead twin implementations invite divergence (e.g. a
`state_dequant` that assumes different `STATE_SLAB` packing than the WGSL write path).
Fix: delete.

### F-8 [MINOR] Unpinned extremes and the chunk bookkeeping law — tests/laws.rs, tests/gpu_smoke.rs

Validation *rejections* are pinned (`--chunk 4097`, `--layers 65`, `--slab 257`), but the
accepted extremes are never exercised: no savefile round-trip at `--layers 64` (LAWS tops
out at layers=3), none at slab 1 or 256, none at `--chunk 4096`; `eval_shift` bounds
(savefile.rs:788-790) untested; and the headline chunk law ("gradients averaged over C /
Adam bias correction counts updates", README:435-437) has no chunk>1 vs chunk=1 pin beyond
the weak-fallback GPU resume identity at chunk=1. Fix: add layers=64 + slab∈{1,256}
`model_len`/roundtrip LAWS entries, an `eval_shift` bounds unit, and a host-level pin of
`bias_correction = ceil(n_tokens/chunk)` through the pure helper.

### F-9 [DOC] Cargo.toml `panic = "unwind"` comment justifies itself with deleted tests and a nonexistent `catch_unwind` use — Cargo.toml:16-19

The comment names `tests/big_scale.rs`, `tests/scale.rs`, `tests/loader_hardening.rs` — all
deleted with the bench wave — and claims they rely on `catch_unwind`; no `catch_unwind`
exists anywhere in the repo (tree-wide grep matches only this comment). The requirement is
fictional; a maintainer could be misled in either direction. Fix: drop the phantom rows and
state the actual reason (default `unwind` keeps device-loss panics as exit-101 diagnostics).

### F-10 [DOC] README `--layers`/`--mixed-rungs` rows carry legacy-gate phrasing — README.md:189-193

`--layers` row: "The deep engine accepts any count in 1..=64 **with** `--chunk > 1`,
`--mixed-rungs`, `--scan`, or `--adam-state int8`" — reads as a removed ≥2-gate remnant
(lied to about at cli.rs:296-306 / driver.rs:39-43, which accept 1..=64 unconditionally).
`--mixed-rungs` adds "(or the selected rung)" while the code hard-forces R1 for middle
matrices (`model.rs:218`, resume gate `deep_driver.rs:249 expected_mid = R1`). Fix: delete
both conditional fragments.

### F-11 [DOC] memo.md is an unedited pre-cut chat transcript; README points readers into another repo incarnation — memo.md (whole), README.md:57/448

README directs the Mamba-2/SSD seam reader to memo.md, which prescribes `--variant vc`,
`--chunk-size`, and branch advice ("main branch", "hector branch (teen6-min)") for flags and
a repo layout that do not exist in this tree (verified: no `--variant` in src/cli.rs; the
flag here is `--chunk`). The seam *idea* survives verbatim (per-chunk spine, prefix scan as
integration hook, `ensure_stream_window` capacity growth, section-28 payload mirroring
26/27). Fix: prepend a header to memo.md marking it historical and translating its terms
into this repo's, or distill the operative design into a short design note.

### F-12 [NIT] RNG kernel store filtering + lane-0 cursor writes — src/gpu/shaders/rng.wgsl:66-96, deep.wgsl

The ChaCha8 kernel computes the full block per lane and filters ~15/16 stores through a
fixed 16-wide loop (cosmetic); `k_scan_coeffs`/`k_scan_embed`/`k_scan_set_d`/
`k_scan_bwd_init`/`k_scan_grad_norm` advance the shared `cur` cursor via single lane-0
writes inside reduction-shaped kernels — currently safe (full barriers, one writer per
slot), but it is the fragile seam Mamba-2 will grow. Suggested: derive reseat-era store
span per lane, and migrate per-layer cursors into tiny `k_*_set_*` kernels or a reserved
atomic slot so reduction kernels never mutate `cur`.

### F-13 [NIT] `value_slot_ok` / `--help` preemption edge cases — src/cli.rs:46-52, 72-78

`--source -1` (a literal file named "-1") is accepted because any `-`-prefixed token that
parses as f64 passes; `-e`,`-h` fail as "missing value"; the global `-h` scan runs before
flag parsing so `gen --prompt-b -h` prints usage instead of an error. Defensible, but
negative-ish string/path values are second-class; also the `--hidden` u32-ceiling check
runs post-adapter (adapter-less machines get exit 2 instead of 1) while layers/chunk check
pre-adapter. Fix: document or special-case `-`-prefixed *values*, and hoist the nh
constant check to CLI level.

## Refuted during verification

### R-1 "README scan savefile size off by 2,000 B" — FALSE; the README figure is exactly right

A delegate recomputation claimed README:160-162's "scan savefile (n=256, L=4, fp32 state)
is 1,332,216 B" disagrees with `model_len` math (claiming 1,330,216, "a pre-cut
measurement"). Re-derivation from the actual code constants (savefile.rs:357-390
`scan_payload_len`, matter.rs `row_len`, savefile.rs:86 `tensor_blob_len` = 56 + codes +
alpha) at default matter rung **R0/f16** (row_len = 2·cols), n=256, L=4, fp32 state:

- `P_scan(256,4)` = 2·4·65536 + (8+513)·256 + 256 = 786,944 ✓ (matches README's param table)
- s1 32; s5 = 16 + hq 0 + 4·1024 = 1,040; s6 24; s7 40; s8 8; s9 8 (framing 7×20 + magic 8
  + trailer 4 = 252; overhead total 1,304)
- embed blob = 56 + 256·512 + 256·4 = 132,152
- per block: w_in_c 132,152 + w_in_g 132,152 + b 8+512 = 520 + norm 520 + h 8+4·256 =
  1,032 + hq 8 → 266,384; ×4 = 1,065,536
- out_norm 520 + w_out blob = 132,152 (VOCAB=256 rows × n cols, R0) + b_out 520

Payload = 32 + 132,152 + 1,065,536 + 520 + 132,152 + 520 = 1,330,912; + 1,304 =
**1,332,216 = the README figure.** The delegate's own quoted partials also fail to sum to
its claimed payload (1,065,536 + 132,152 + 520 + 132,152 + 520 = 1,330,880 ≠ its asserted
1,328,912) — a two-error arithmetic slip, not a code defect. No README change warranted;
the "needs verification" note on the stale-figure origin is withdrawn.

## Checked-and-clean (merged, spot-verified)

- **Length laws.** `model_len` == documented formula on all shapes; `save().len() == model_len`
  pinned over 5 shape variants (laws.rs:93); sidecar v1 `196+8P` and v2 `220+136·ceil(P/64)`
  recomputed exactly and length-pinned (laws.rs:494-560, `ckpt_len == bytes.len()`); the
  R-1 exercise re-verified the scan figure end-to-end.
- **Scan algebra.** Forward `(a,b)=(1−gate, gate·cand)` matches the univariate chain rule;
  Hillis-Steele doubling covers every c ≥ 1; backward seed `(c,d) = (1−gate(t+1), d_y[t])`
  with c=1 at reversed slot 0 and the t=c-1 slot mapping verified by hand-expansion at c=2,3
  against `eval::deep_forward`; boundary carry `d_hstate[0] = (1−gate_0)·r_0` equals the
  chunk-1 recurrence. Scan vs recurrent differ in final f32 bits by design (association),
  consistent with the law as scoped.
- **RNG windows.** Per-chunk capacity `P(n,L)+L·n` (scan variant likewise) matches the
  tensor composition; `ensure_stream_window`/`adam_bias_corrections` live in `gpu/util.rs`;
  draw-cursor consumption granularity matches `next_u32`; reseat pre-check mirrors the
  boundary; domain-separated q8 draw reuse matches the q8 law; ChaCha8 counter-splitting
  matches `u.rs`.
- **Resource gates.** `DEEP_STORAGE_BUFFERS = 28` matches the BGL and adapter pre-gate;
  `deep_pregate` covers pc+L·n < 2³², adam/q8 bytes, rng window, acts/acts2 vs
  `max_buffer_size`, scan workspaces, slab 1..=256, hidden ≤ MAX_LAWFUL_NH; all u32 index
  expressions stay < 2³² under the gates; `lid()` linearization has margin.
- **Readback.** Staging pass-packing holds `COPY_BUFFER_ALIGNMENT=4` on src/dst offsets,
  whole-buffer maps aligned on wgpu 30, chunking at 64 MiB with a cached staging buffer and
  ordered `map_async`/`poll(Wait)` handshake.
- **q8 Adam kernel.** Workgroup reduction barrier/divergence discipline correct; scale =
  max|·|/127|255 semantics match the host; zero-scale skip exact; bias-correction f32↔u32
  bitcasts lossless; `frac` clamps in range for both domains.
- **Loader totality (non-crafted).** All reads bounds-checked (`rd_u64c`, framing walk,
  `checked_mul`, `end > b.len()` before slices/`with_capacity`, exact-span equality,
  trailing-bytes rejection, duplicate-id and 26+27 exclusion); every `unwrap` preceded by a
  bounds check; `load_savefile` maps all `SaveError`s to exit 3, LegacyTail reachable in
  both arms and pinned by tests (laws.rs:223 + cli_blackbox exit-3).
- **Deep-only consistency.** Single dispatch (main → cli::run → deep driver, no dual
  path); eval/gen use only deep entry points; scan savefiles rebuild empty recurrent
  tensors and `deep_forward` skips them under `!p.scan`; s5 mirror fed from the same exec
  at save and compared bitwise at load (F-6 = missing test, not missing law).
- **CLI contract.** All ranges (hidden ≥1, slab 1..=256, layers 1..=64, chunk 1..=4096,
  heldout-frac [0,1), eta-core >0, eta-out ≤100, save-every ≥1 requiring --save,
  keep-snapshots ≥1, len 1..=2²⁸, gen-temp f32, even-length hex prompt) enforced before
  the engine; unknown-flag refusal; no leftover legacy flags in code, usage or README
  tables (beyond F-10's phrasing).
- **Mamba-2 seam readiness.** The scan coefficient machinery (two-slot (t,i) layout,
  doubling step, emit-time readback, `k_scan_commit_state` boundary hook, backward seed
  convention) transfers directly to a delta-rule `h_t = a_t·h_{t-1} + b_t·x_t` spine;
  section id 28 is free (`CORE_SECTION_IDS` rejects unknowns; sidecar ids live in a
  separate file). Prerequisites: F-2 (uni budget), F-7 (dead twins), and one extra live
  channel decision (a third gradient carrier needs another buffer or aux reuse).
- **GPU test hygiene.** `gpu_smoke.rs` serializes on a poison-tolerant static mutex with
  `gpu().is_none()` gating (documented radv parallel-instance SIGSEGV rationale);
  cli_blackbox uses pid+tag-unique tmpdirs with mkdir-before-write (the known race class
  handled).

## Action plan (ordered, cheapest-first)

1. F-9/F-10/F-11 doc fixes (comment rewrite, README rows, memo.md header) — minutes.
2. F-7 dead-API deletion (5 symbols + 2 fields).
3. F-2 uni-table cleanup (delete 4 dead fields + dead scratch slots, freeze 14 pad words
   as the Mamba-2 budget with a written uni-growth contract).
4. F-5 validate-before-allocate in `read_tensor`.
5. F-1 make the reseat key actually fresh (host-derived) + persist reseat state in
   TEENVOPT, or amend README:401 + document the periodicity; add a multi-reseat q8 pin.
6. F-3 persist `updates` (sidecar v3 word) + validate on resume.
7. F-6 hand-built-frame tests (StatePayload, duplicate id, 10+26) + F-8 extreme-shape
   LAWS entries + chunk-bookkeeping host pin.
8. F-4 mirror the eta_out cap into the library path; F-12/F-13 nits as touched.
