# Core review findings (src non-gpu + tests + docs) — 2026-12-28

## Verdict
The deep-only core is in good shape: the savefile/sidecar writers and readers agree with the
documented length laws on every shape I recomputed (savefile model_len, sidecar `196+8P` fp32 and
`220+136·ceil(P/64)` q8), the loader is total over bytes on every read path except one
allocation-ordering gap, and LegacyTail/exit-3 is genuinely reachable and pinned. The real problems
are documentation rot (a stale `Cargo.toml` comment that justifies `panic="unwind"` with three test
files that no longer exist and a `catch_unwind` dependency nothing has, one stale README size
figure, legacy-gate phrasing in the `--layers` row) plus a handful of unpinned loader laws
(especially the s5 bitwise-mirror `StatePayload` path) and dead helpers left behind by the legacy
cut. No blocker found in the non-GPU half.

## Findings

### F-CORE-1 [DOC] profile.release comment justifies panic="unwind" with deleted tests and a nonexistent catch_unwind use — Cargo.toml:16-18
```
# panic = "unwind" is REQUIRED: tests/big_scale.rs, tests/scale.rs,
# tests/loader_hardening.rs and tests/laws.rs rely on std::panic::catch_unwind for
```
`tests/` contains only `cli_blackbox.rs`, `deep_host.rs`, `gpu_smoke.rs`, `laws.rs`, `common/`
(verified by directory listing). `grep -r catch_unwind` over the whole repo matches only this
comment — no crate, test or source calls `catch_unwind`. The comment also calls `gpu_smoke`
"benches". A maintainer reading this would believe removing `panic = "unwind"` breaks the suite; in
fact it is the default and nothing requires it. The comment is doubly dangerous: it also implies
`panic = "abort"` would be safe to *try* (it wouldn't change any test outcome).
Fix: reword to reality (e.g. "no test uses catch_unwind today; keep unwind so fail-fast device-loss
panics produce exit 101 diagnostics rather than SIGABRT" — whatever the actual intent is), and drop
the three phantom filenames.

### F-CORE-2 [DOC] README scan savefile size disagrees with model_len math by exactly 2000 B — README.md:160-162 (+ src/savefile.rs:589-624)
"…a scan savefile (n=256, L=4, fp32 state) is **1,332,216 B**". Recomputing from
`scan_payload_len`/`model_len`: overhead 8 (magic) + 7×20 (s1,5,6,7,8,9,27 framing) + 4 (trailer)
+ s1 32 + s5 16+4n=1040 + s6 24 + s7 40 + s8 8 + s9 8 + payload
(32 + embed 132,152 + 4·(2·132,152 + 520 + 520 + 1032 + 8) + 520 + 132,152 + 520 = 1,328,912)
= **1,330,216 B**. The other five README figures check out exactly (n=256/L=2 recurrent
1,328,056 ✓, n=1024/L=4 recurrent 34,914,232 ✓, sidecars 5,255,364 and 138,488,004 ✓, int8 +780 ✓,
fp16 +1,536 ✓), so this one reads as a pre-cut measurement that no longer matches the shipped
code. No test pins scan savefile size at n=256/L=4, so nothing catches this drift.
Fix: re-measure or recompute; ideally add a `model_len` laws shape for scan n=256 L=4 (LAWS today
tops out at layers=3) so documented scan sizes are reproducible. (needs verification that the
stale figure came from an earlier format revision.)

### F-CORE-3 [MINOR] read_tensor allocates the target tensor before validating code/alpha lengths — savefile.rs:119-127
```
if slab == 0 || nslab != (cols + slab - 1) / slab { return Err(SaveError::RangeViolation); }
let mut t = crate::matter::WTensor::new(rows, cols, slab, rung);
if clen != t.codes.len() || alen != t.alpha.len() { return Err(SaveError::RangeViolation); }
```
`WTensor::new` allocates `rows·row_len` code bytes before the `clen` check. A crafted TEENV600 file
(per-section fnv1a32 is unkeyed, so an attacker recomputes framing + checksums) with
`nh` near `MAX_LAWFUL_NH` (46,148) and a complete ~24 MB embed section passes the s1 gate, then the
first block tensor triggers `vec![0u8; 46148²·2]` ≈ 4.3 GB allocation per tensor *before* the
length rejection → allocation-failure abort on modest machines. Plain truncation cannot reach this
path (a cut section body fails the framing walk first), so this is a crafted-input robustness gap,
but it contradicts README:341 "refused, never ignored" for savefiles. All *other* reader paths are
safe: `read_u16_vec`/`read_f32_slice`/`read_bytes` and the sidecar's `read_vec`/`read_q8_body`
validate `end > b.len()` (and, for the sidecar, exact-span equality) *before* `with_capacity`.
Fix: derive expected `clen/alen` analytically from exp dims+rung (`exp_rows·row_len(rung, exp_cols)`
and `exp_rows·ceil(exp_cols/slab)`) and compare against the file's values before constructing `t`.

### F-CORE-4 [MINOR] s5 bitwise-mirror law and two loader rejection paths have zero test coverage — savefile.rs:804-831 vs tests/laws.rs
The s5 mirror law ("s5 is the last-layer state mirror… must match bitwise", savefile.rs:817-831)
plus the hq-wire-length mismatch (`StatePayload`, savefile.rs:804-807) are real, correct code, but
no test triggers them: the checksum gate makes single-byte s5 tampering surface as `Checksum`
(laws.rs:checksum_tamper_and_truncation only asserts that), and the mirror mismatch requires a
recomputed-trailer hand-built frame — the technique `legacy_frames_are_refused` (laws.rs:223)
already demonstrates, never applied to s5. Also unpinned: duplicate section ids
(`RangeViolation`, savefile.rs:849-853) and section 10 carried *with* a valid 26 (the second
`LegacyTail` arm at savefile.rs:845-847 — reachable only for a 10+26 file, untested end-to-end).
Given that s5's whole purpose is tamper/mismatch detection and that its `StatePayload` classification
is documented behavior (README:423-424), this is the most valuable cheap test the suite is missing.
Fix: hand-build a valid deep frame with a doctored last hq/h vector (recompute trailer), assert
`SaveError::StatePayload`; likewise duplicate id and 10+26 frames.

### F-CORE-5 [MINOR] dead helpers left from the legacy cut — src/u.rs:253, src/state_matter.rs:12, src/eval.rs:63-91
- `sr_f16_code` (u.rs:253): zero callers anywhere in src/ or tests/ (SR now lives in WGSL).
- `state_dequant` (state_matter.rs:12): zero callers in src/ or tests/ (states round-trip through
  raw bytes; the host never decodes hq payloads).
- `deep_forward_ce` (eval.rs:80): zero callers; `deep_next_state` (eval.rs:63) survives only via
  tests/deep_host.rs:163. The changelog (README:480-481) says the legacy `forward_ce`/`next_state`
  were removed — these deep-prefixed twins are the residue.
Dead public API in a crate that pins byte laws invites divergent second implementations (e.g. a
`state_dequant` that assumes `STATE_SLAB` packing differently than the WGSL write path).
Fix: delete `sr_f16_code`, `state_dequant`, `deep_forward_ce`; keep `deep_next_state` only if you
keep its test (it is a one-line wrapper) or inline that test.

### F-CORE-6 [MINOR] coverage gaps at the accepted extremes and for the chunk law — tests/laws.rs:71-77, tests/cli_blackbox.rs:100-113
Validation *rejections* are pinned (`--chunk 4097`, `--layers 65`, `--slab 257`…), but the accepted
extremes are never exercised: no savefile roundtrip at `--layers 64` (LAWS tops out at layers=3),
none at slab 1 or 256, none at `--chunk 4096` (chunk leaves no savefile trace, so a driver/engine
level check is needed). Also missing is any chunk>1 vs chunk=1 invariance pin: README:435-437's
headline law ("gradients averaged over C; Adam bias correction counts updates") has no test that a
C-chunk run and a 1-chunk run with the same token count agree in bias-correction/update counting —
the closest pin is gpu_smoke's chunk=1 resume identity (weak-fallback law). Finally `eval_shift`
bounds (0/64 rejected, savefile.rs:788-790) have no test.
Fix: add layers=64/slab∈{1,256} model_len+roundtrip LAWS entries; add an eval_shift bounds unit
test; the chunk-invariance law is GPU-shaped — a host test that merely pins
`bias_correction = ceil(n_tokens/chunk)` bookkeeping via any reachable pure helper would still lock
the contract.

### F-CORE-7 [DOC] README --layers row still carries legacy-gate phrasing; "(or the selected rung)" contradicts the forced-R1 code path — README.md:189-190, 193
"`--layers N | 1 | Integer in 1..=64. The deep engine accepts any count in 1..=64 with `--chunk >
1`, `--mixed-rungs`, `--scan`, or `--adam-state int8`." reads like a remnant of the removed ≥2 gate
(there is no such condition anymore — cli.rs:296-306 and driver.rs:39-43 accept 1..=64 unconditionally).
The glossary row "`--mixed-rungs` | … | embedding/head/norms R0/fp16, middle matrices R1/int8
**(or the selected rung)**" implies a selectable middle-rung variant; the code forces R1
(model.rs:218 `let mid_rung = if mixed_rungs { Rung::R1 } else { rung };`) and the resume gate
requires it (deep_driver.rs:249 `expected_mid = R1`). The concrete statements at README:136 and
442-444 are accurate; these two spots mislead.
Fix: delete the conditional clause; drop the parenthetical.

### F-CORE-8 [DOC] memo.md is an unedited chat transcript describing a different repo incarnation — memo.md (whole)
The README points the Mamba-2/SSD seam to memo.md ("…intended integration point for future chunked
SSD/Mamba-2-style spines (see memo.md)", README:57 and 448). The file it lands on is a raw German
LLM conversation about a *different* codebase generation: it prescribes `--chunk-size` flags and a
`--variant vb/vc` CLI and a "hector branch (teen6-min)" (memo.md:14-28, 33-40, 106-116) — none of
which exist here (no `--variant` in src/cli.rs; the flag is `--chunk`; teen6-min is a different
repo). The *seam story itself* is consistent (per-chunk processing exists via `--chunk`, the prefix
scan is the integration hook, `ensure_stream_window` capacity would grow), so the intent survives —
but a reader following the README reference gets branch advice for another repo.
Fix: prepend a short header to memo.md ("historical design chat; flag/branch names predate this
repo; the operative idea is: per-chunk spine + section 27 as the SSD seam") or distill it into a
normalized design note.

### F-CORE-9 [NIT] value_slot_ok / help preemption edge cases — src/cli.rs:72-78, 46-52
`value_slot_ok` accepts any `-`-prefixed token that parses as f64, so `--source -1` (a file named
"-1") works while `--source -e` fails with "missing value"; and the global `-h/--help` scan
(cli.rs:46-52) runs before flag parsing, so `gen --prompt-b -h` prints usage (exit 0) instead of
treating `-h` as a value/missing-value error. Both are defensible choices, but they make negative-ish
values second-class. Also note the width pre-gate runs after adapter creation
(deep_driver.rs:34-59 via driver.rs:51-56), so on adapter-less machines `train --hidden 99999` exits
2 (NoAdapter) rather than 1 — layer/chunk checks correctly run pre-adapter (driver.rs:41-49).
Fix: document the tradeoff or special-case `-`-prefixed *values* for paths/strings; consider running
nh-constant checks (≤ 46148) in cli.rs before the engine like layers/chunk.

## Checked-and-clean
- **Section table vs doc'd model_len formula**: code (savefile.rs:589-624 + payload len fns)
  matches the documented layout exactly; recomputed by hand for n=256/L=2 recurrent (1,328,056 ✓)
  and n=1024/L=4 (34,914,232 ✓), and `model_len == save().len()` is pinned over 5 shape variants
  (laws.rs:93) including mixed+scan+fp16/int8 state.
- **Sidecar length math**: v1 = `196 + 8P` = 8+60+2·(28+4P)+68+4 ✓ recomputed; v2 = `220 +
  136·ceil(P/64)` ✓ recomputed; both exact-length laws pinned (laws.rs:494-533, incl.
  `ckpt_len == bytes.len()`).
- **LegacyTail reachability**: both arms verified (no-26/27 file carrying 20-25 → LegacyTail,
  savefile.rs:694-701; section 10 with a valid 26 → LegacyTail, savefile.rs:845-847);
  `load_savefile` maps every SaveError to exit 3 (cli.rs:180-193); pinned by laws.rs:223 and
  cli_blackbox eval_legacy_savefile_exits_3.
- **Section-id space**: 28+ is free for the planned Mamba-2 payload — unknown ids are rejected
  against `CORE_SECTION_IDS = {1,5,6,7,8,9,26,27}` (savefile.rs:10, 855-857), nothing writes
  above 27, and the TEENVOPT sidecar's ids {1..6} live in a separate magic/framed file; snapshot
  files are separate artifacts.
- **Loader totality on truncated/hostile files** (savefile + opt_ckpt): every read goes through
  bounds-checked `rd_u64c`/framing walk (`end - cur < 20` → Truncated), checked u64→usize casts,
  `checked_mul` before length math, `end > b.len()` before any slice or `with_capacity`, exact-length
  equality checks on vectors/tensors, trailing-bytes rejection (`o != b.len()`), duplicate-id and
  26+27 exclusion. All `try_into().unwrap()`/`from_le_bytes` uses are preceded by bounds checks.
  No panic path found on any truncated input. (Only gap: F-CORE-3's alloc-before-validate.)
- **Deep-only consistency**: main.rs → cli::run single dispatch; no dual dispatch remains; eval/gen
  call only `deep_forward`/`deep_heldout_protocol`/`deep_generate*`; scan savefiles rebuild empty
  recurrent tensors and `deep_forward` skips them under `!p.scan` (eval.rs:47); s5 mirror is fed
  from the same exec at save and bitwise-compared at load.
- **CLI contract**: unknown-flag refusal, missing/malformed values, `-d` alias, bool-flag handling,
  and every range (hidden ≥1, slab 1..=256, layers 1..=64 at three levels: cli/driver/deep_driver,
  chunk 1..=4096, heldout-frac [0,1), eta-core >0, eta-out ≤100, save-every ≥1 and requires --save,
  keep-snapshots ≥1, len 1..=2^28, gen-temp f32-representable, even-length hex prompt) are enforced
  before the engine and match TRAIN/EVAL/GEN flag tables — no leftover legacy flags in code, usage
  string or README table.
- **Byte codecs (u.rs / vbytes.rs / matter.rs)**: RTNE f16, fp8-e4m3 encode/decode, R0/R1/R2
  row packing all exercised bit-exactly via save→load→save byte identity over three rungs;
  ChaCha8 quarter-round/`skip_words`/`restore_from`/`true_draws` invariant `pos ≤ 64` holds;
  h1/h2 entropy laws incl. NaN degenerates and the DPI property are pinned; `row_len` packing
  matches R2 trit nibbles.
- **gpu_smoke static-mutex rationale**: single `static GPU_LOCK: Mutex<()>` with poison-tolerant
  `unwrap_or_else(|e| e.into_inner())` and `gpu().is_none()` gating before any `train_now`
  (the `unreachable!` is defended by callers) — the serialized-instances rationale is documented
  in-situ (driver-level SIGSEGV on parallel wgpu instances).
- **cli_blackbox tmpdir hygiene**: pid+tag unique paths, `create_dir_all` before writes,
  best-effort cleanup, distinct tags per test within one process — the mkdir-before-write race
  class is currently handled; `--source shakespeare.txt` args in these tests are never read before
  the exit-3 path fires.
- **Config docs**: s6 = 24 B `{wb_writes, wb_changes, e_state_ema}` ✓; s7 = 40 B five u64s ✓;
  Exec 9-field shape and `Params { nh, slab, layers, mixed_rungs, deep }` (deep non-Option) match
  README/changelog; param-count formulas `P` and `P_scan` pinned against closed forms, tensor
  sums, and the 2L·n² scan delta (laws.rs:335, deep_host.rs:147).
