# ideas.md — teen6 improvement catalog

Produced 2026-12-27 by a two-agent pass over the tree + web research, merged and
key-claim-verified (k7c single-lane dispatch engine.rs:693, unchecked `rd_u64`
savefile.rs:200, swallowed `fs::write` driver.rs:241/262 — all real).

Status snapshot the ideas build on: 304/304 green, session frontier n=3072
(~0.66 tok/s, ~2 s/step radv CS-kill), target n=16384 ≈ 549M params ≈ 13 GiB
engine. Hard laws: bit-exactness (deterministic ChaCha8 + SR draws), TEENV600
wire format, deferred-route step chain. **[LAW]** = conflicts with a hard law →
needs a GPU_PORT_CONTRACT §11 amendment before any edit. Priorities: P1 = acts on
the 549M-param target now, P2 = protects artifacts / removes caps, P3 = hygiene.

**Update 2026-12-27 (v2):** by decision, all architecture-/backend-specific
optimizations are removed from the active catalog — R-1.1 (PipelineCache,
Vulkan-only), R-1.2 (MemoryHints::Manual, driver-allocator), R-1.3
(binding_array split, Vulkan-verified features) are parked in **§4a** and to be
touched last, if ever. Wave C reduced (§3.4), Wave E unchanged. **§7 — adaptive
learning rates & schedules — appended** (research pass v2; adopt F-A1/F-A2).

---

## 1  Code-review findings (static, verified anchors)

### 1.1 Throughput / per-step device time

**F-1 [P1][M] `k7c_draw_prefix` is a single-lane O(param_count) serial scan every step.**
engine.wgsl:945 (`fn k7c_draw_prefix`), `pref_count` at :1026; dispatched as
`dispatch(..., "k7c_draw_prefix", 1, 1)` (engine.rs:693). One invocation loops
`r 0..n × fi 0..4` calling `pref_count(fi, r)`, which for fp16 families reads
every fresh scalar → at param_count 549M that is a ~2.2 GB stream through one
SIMD lane per token; even at the n=3072 frontier (~21M scalars ≈ 85 MB) it owns
a large slice of the measured 2 s/step. It is the Amdahl wall for n=16384.
Fix (bit-exact by construction): split into `k7c_counts` (one invocation per
pref slot — lanes exist in the `pref` layout) writing counts, then one single
lane doing the inclusive prefix over 4n+258 counts in the exact law order.
Counts are order-independent; the pinned ascending prefix serialization is
unchanged; no draw-stream or `uni` change. Est: the single biggest step-time
reduction at n ≥ 2048; directly raises the frontier rung.
STATUS (W5 2026-12-27): DONE — engine.wgsl now has `k7c_counts`
(@workgroup_size(64), 4n+258 lanes) + `k7c_prefix` (single lane, prefix tail
verbatim); ENTRY_POINTS = 41; deferred chain = 34 dispatches; gates
gpu_rng_first_step_value_class_accounting / cursor_lockstep /
roundtrip_all_rungs / determinism / step_bench_n256 / scale_step_laws_n1024
green. Frontier impact measured by tests/step_bench.rs (TEEN6_STEP_BENCH=1).


**F-2 — host churn per step is already a floor (verified census, do not "fix").**
deferred route per token: 0 `create_buffer`, 0 `create_bind_group` (cached,
engine.rs:472 `bind_g13_cache`), 1 encoder, 1 submit, 1 `write_buffer` (256 B),
34 dispatches in one pass after the W5 k7c split (k7c_counts + k7c_prefix replace
the single k7c_draw_prefix = 33 dispatches pre-W5; ENTRY_POINTS = 41). Keep as-is:
batching steps into one submission would
push per-submit device time past the radv ~2 s kill line (big_scale.rs header).
Do not "optimize" the submit granularity without revisiting this fact.

**F-3 [P3][S] Per-token 256 B uni write could ride the already-allocated
128-row uniform ring** (engine.rs:625; b_uni = LOG_ROWS_CAP×64 words, row 0 only).
Pre-write ≤32 rows per flush (one 8 KiB write) + `has_dynamic_offset: true` on
binding 32; same bytes reach the shader. Measurable only at small n.

**F-4 [P2][S] `sync_to_host` = 8 sequential submit+poll(Wait) round trips with
fresh staging buffers each** (engine.rs:578–768; `Gpu::read_words` mod.rs:92
creates a new MAP_READ buffer + encoder + submit per call). Batch into ONE
encoder + one submit + one poll through the persistent staging. Cuts save wall
by ~7 poll drains and VRAM spikes. Supersedable by F-8.

**F-8 [P2][M] Frontier save can OOM: staging ≈ buffer size while the 13 GiB
engine is resident.** `read_adam` (engine.rs:756) stages 2.2 GiB for m, then
again for v, plus 1.1 GiB codes → peak ≈ 15.2–15.6 GiB on a 16 GiB card; first
`--save` at n=16384 is a coin-flip OOM (surfaces as the uncaptured-error panic).
Fix: chunked readback through the persistent staging, cap ~256 MiB/chunk. Pure
transport, bit-exact. Deletes F-4 with it.

**F-6 [P3][S] Pipelines built without `PipelineCache`** (mod.rs:262 `cache: None`)
— ~40 entry points re-compiled each process start; every test binary re-pays.
**Withdrawn 2026-12-27:** the only lever here was wgpu `PipelineCache`
(Vulkan-only → §4a); the non-arch remainder lives on as F-5.

**F-5 [P3][S]** `EnginePipelines::dispatch` does a HashMap string lookup per
dispatch (33/step, mod.rs:496) — precompute an indexed hot-path array. ns-scale.

**F-7 [P3][S]** first-tick ETA includes warm-up (driver.rs last_tick starts
before first flush) — fixed for free by the rate EMA in F-31.

### 1.2 VRAM / memory

**F-9 [P2][S] Two duplicate readback paths with different policies** —
`read_words` (fresh buffer per call, mod.rs:92) vs `read_staging_words`
(persistent grow-only staging, mod.rs:143). Consolidate on the staging path
(+F-8 chunk cap), delete `read_words`: −40 LOC, one policy.

**F-10 [P3][S]** staging growth `next_power_of_two()` never shrinks, no upper
cap (mod.rs:144) — add the F-8 cap. 

**F-11 [P3][S] Save builds the 1.1 GB wire buffer by repeated `extend`**
(savefile.rs:58–144; realloc-copy peak ≈ 1.6 GB transient). The exact length is
a closed form (`129n²/32 + 1583n + 3212`, already pinned in big_scale.rs) →
`out.reserve_exact(model_len)`. ~0.5 GB transient saved at n=16384.

**F-13 [P2][S] `savefile::load` triples the file in RAM**: every section body is
`to_vec()`d AND `get(id)` clones again (savefile.rs:196–205) → ~3.3 GB transient
at n=16384. Return `Cow<[u8]>`/spans; build `Params` from borrowed views.
~2 GB + load-wall win.

**F-12 [P3][M]** mmap load (`memmap2`) pages the file instead of `fs::read` +
copy chains in cli.rs/savefile.rs — see R-5.1 for the web-verified pattern.

**F-15 [P2][S] `.snapN` snapshots accumulate forever** (driver.rs:241): at
n=16384 each is ~1.1 GB; a long run writes tens of GB that are never pruned.
Keep-last-K or rolling `.snap`/`.snap.prev`.

**F-14 — deliberate non-chase:** `rngd` = param_count+n words and fp32 Adam m/v
residency are the A1-window and Matter-R0 laws. Any true trim (f-matter in f16)
is **[LAW]**.

### 1.3 Robustness / correctness

**F-16 [P1][S] `savefile::load` panics (exit 101) on crafted-but-internally-
consistent input instead of exit 3.** `rd_u64` indexes blindly
(savefile.rs:200 `u64::from_le_bytes(b[o..o+8]…)`, used at :218–224 before the
`h1.len() > 32` check); section-len adds and section-25 `bbytes` walks are
unchecked (:181, :236–241). A truncated-but-checksum-valid section is exactly
what a partial write produces (F-18), and it dies with exit 101 + unwrap spam
instead of the `SaveError` → exit 3 path. Fix: checked accessors +
`checked_add` + bounded `bbytes`.

**F-17 [P2][S] Giant `nh` in a savefile → multi-TB alloc abort** (savefile.rs:221):
reject `nh > 46 148` (the pinned u32 draw-ceiling n-max) with `RangeViolation`.

**F-18 [P2][S] Saves are not atomic** — `std::fs::write` truncates in place
(driver.rs:241 snapshots, :262 final save); a crash mid-write loses a multi-day
run's only artifact. Fix: `{path}.tmp` → fsync → rename. No wire change.

**F-19 [P2][S] `let _ = std::fs::write(...)` swallows I/O errors** (driver.rs:241/262):
ENOSPC silently discards the artifact. eprintln + degrade (snapshot: continue;
final save: exit 2 = runtime I/O per the usage table).

**F-20 [P3][S]** Pre-gate `--hidden`/`--slab` against the adapter at startup
(4·param_count > max_buffer_size or n > 46 148 → exit 1 with a precise message)
instead of dying via the uncaptured-error panic after corpus load
(mod.rs:67–70; big_scale.rs already implements this gate — reuse it).

**F-21 [P3][S]** `ensure_stream_window` abort (engine.rs:31) is correct as a
backstop; document, don't soften.

**F-22 [P3][S]** f32 mean → f64 report mixing (driver.rs:337) is intentional and
byte-pinned; comment it, don't change it.

**F-23 [P3][S]** `online_last` Vec is write-only (driver.rs:222) — delete or
report window quantiles from it.

### 1.4 Structure / dead code

**F-24** engine.wgsl ~1845 LOC carrying 4 review-wave archaeologies; consolidate
law docs into `docs/gpu_laws.md` (code discipline unaffected). Rename
`RB_WORDS: usize = 271 + 1` → `LOG_ROW_WORDS = 272` (slot semantics 256..271 are
law-critical).
**F-25** duplicate bodies: `generate`/`generate_warm` (gen.rs:97–144),
`words_buffer`/`uniform_words_buffer` (mod.rs:70), `min_u64` (engine.rs:750).
**F-26** GPU-only-build dead/ambiguous: `state_matter::state_writeback` is
test-reference only (keep, `#[doc(hidden)]`); `Exec` s6 wire fields persisted
but never read (TEENV600 law: keep wire); `EnginePipelines::bind_group` wrapper
never called — delete; CLI exposes `--matter-rung R2` while R2 is known-red —
reject loudly or document.
**F-27** codec_lib.wgsl header cites the deleted `codec.wgsl` as pinned
reference (:15–23) — one-line redirect to a git tag.
**F-28** tests/big_probe.rs is an empty tombstone; add tests/README naming the
underscore-scratch convention.
**F-29** TrainCfg carries gen-only fields set to `None` by cmd_train (config.rs) —
decouple or derive(Default).

### 1.5 CLI / UX

**F-30 [P2][S] `--heldout-frac` parsed and silently ignored by `eval`**
(cli.rs:328, `_heldout_frac`): either remove the flag + USAGE or warn when it
differs from the stored s7 carve. Zero-law.
**F-31 [P2][S] ETA rate = 2-point slope per 128-token tick** (driver.rs:303–317);
switch to a rate EMA (`rate ← 0.25·new + 0.75·prev`) — the *format* is the law,
the statistic is not; also halves the F-7 warm-up skew.
**F-32** inconsistent zero-handling (`--max-tokens 0` remaps, `--len 0` rejects)
+ `--gen-temp 0`/negative unvalidated (gen.rs:49 → 1/t = Inf): make all of it
exit 1 at CLI.
**F-33 [P3][S]** `--save-every N` cadence is lcm(N,128) because the check rides
the tick (driver.rs:317): check per flush instead, and document.
**F-34** `-h/--help` → print USAGE, exit 0 (currently audit_argv rejects).
**F-35** report line could carry `hidden`, `rung`, `state`, `save_path`,
`reseats=K` (additive; the pinned progress-line surface is untouched).

### 1.6 Test / verification gaps

**F-36** pin the hardened-load contract after F-16/F-17: truncated-
checksum-valid section → `Err`, not panic; huge `nh` → `RangeViolation`.
**F-37** proptest targets (host-only): pack/unpack roundtrip incl. len%4∈{0..3};
save→mutate→load must be `Err(_)` (hammers F-16); RNG window at cap/cap±1;
`skip_words` across refill boundaries (extends the single pinned offset).
**F-38** cycle-flush reseat lacks a GPU-side seam test: force `set_rng_mirror`
near the ceiling, pin log rows around the seam vs host ChaCha8.
**F-39** CLI-level truncated-load integration (exit 3, message names cause).
**F-40** micro-bench one deferred step at n∈{256,3072} (no criterion needed;
Instant sums) so F-1/F-4 regressions become visible without the full suite.
**F-41 [L-effort]** lavapipe CI lane for the n=32 laws set — see R-6.1.

### 1.7 Build / tooling

**F-42 [P2][S]** `[profile.release]` is `opt-level = 2` only → add
`lto = "thin"`, `codegen-units = 1`; **keep `panic = "unwind"` explicitly**
(scale.rs:403 + big_scale.rs:405 `catch_unwind` — `panic = "abort"` would break
the frontier ladder). `opt-level = 3` safe for host paths; re-run one
determinism bench after bumping.
**F-43** add `rust-toolchain.toml` (pinned stable + clippy/rustfmt) and a
clippy `-D warnings` pass; `cargo-machete`: deps already minimal.
**F-44** `#![recursion_limit = "512"]` (lib.rs:1) is dead on wgpu 30 — drop or
justify.

---

## 2  Web-research proposals (evidence-fetched; researcher honesty note at §5)

### 2.1 wgpu platform (exists today in 30.0.2 / 31)

**R-1.1 — REMOVED from the active catalog 2026-12-27 (arch-specific).**
`PipelineCache` is Vulkan-only; parked in §4a. (Was: persist compiled pipelines
across process starts via `create_pipeline_cache` +
`pipeline_cache_key(&adapter_info)`; cold-start-only gain, no per-step effect.)

**R-1.2 — REMOVED from the active catalog 2026-12-27 (arch-specific).**
`MemoryHints::Manual` tunes the driver's device-memory allocator behavior;
parked in §4a. (Was: suballocated blocks for the many small staging/readback
buffers of the 13 GiB engine; backend may ignore hints, harmless.)

**R-1.3 — REMOVED from the active catalog 2026-12-27 (arch-specific).**
`binding_array<storage>` split relies on Vulkan-verified wgpu features; parked
in §4a. It remains the only wgpu-sanctioned bypass of the per-binding 2^31−1
`max_buffer_size` (Features BUFFER_BINDING_ARRAY + STORAGE_RESOURCE_BINDING_ARRAY,
PR #6138 example) — i.e. the prerequisite rung for VRAM-bound n>15k, gated on a
GPU_PORT_CONTRACT §11 amendment and on Wave T beating the ~2 s/submit kill.

**R-1.4 TIMESTAMP_QUERY + wgpu-profiler — per-kernel measurement of the 33-chain.**
`Features::TIMESTAMP_QUERY(_INSIDE_PASSES)` verified; `wgpu-profiler` (links
wgpu-30 types) gives nested scopes (`scoped_compute_pass`), `resolve_queries`,
`end_frame`, `process_finished_frame(queue.get_timestamp_period())`, chrometrace
output. Wrap the deferred route's kernels under `--profile-kernels` (gated off by
default; zero math change) → turns the single 2 s/step number into a ranked
kernel table; the prerequisite before F-1 and any fusion work.
EVIDENCE: docs.rs/wgpu_profiler; docs.rs Features.

**R-1.5 wgpu 30→31 migration notes (verified breakers).** v31 coalesces the
per-write barriers of `queue.write_buffer` into ONE per batch (#10319 — the
deferred route does 1 write/step, so modest), but `DeviceDescriptor` gains a
REQUIRED `default_queue: QueueDescriptor` and `Queue::submit` returns
`Option<SubmissionIndex>` — the literal at mod.rs:43–50 will not compile without
edits. Worth doing only with a reason (e.g. R-1.5a barrier coalescing if the
route ever grows batched writes).
EVIDENCE: wgpu CHANGELOG (raw fetched).

**R-1.6 [non-recommendation] indirect dispatch / DispatchIndirectArgs:** the
chain is serial and dependent; sizes are known host-side. No benefit — do not
try it as a magic fix. EVIDENCE: docs.rs util index.

### 2.2 Kernel-chain reduction & surviving the ~2 s per-submit kill

**R-2.1 Measure, then fuse (measure-before-merge).** With R-1.4's table:
fuse adjacent kernels only if each fused kernel consumes the identical RNG-draw
window in the identical order (G-T13 byte law preserved by construction).
F-1's k7c split is the one fusion that needs no draw-order reasoning.
LAW-ENCLOSED (registration precondition) beyond that.
**R-2.2 Operational survival law (verified):** the kill is per-submission,
NOT per-process — fresh devices recover (big_scale ladder relies on this;
wgpu's own CHANGELOG documents timeout-bounded `PollType::Wait` fixes for slow
drivers). Keep per-submit work below the threshold; no env knob is required.
**R-2.3 Persistent-kernel / single-dispatch whole-recurrence merge:** direction
correct (subgroup ops exist in 30: SUBGROUP + SUBGROUP_BARRIER), but no
web-verified numbers for per-dispatch overhead or a WGSL persistent-recurrence
pattern at 549M params — engineering track, **[LAW]** (draw-order + RTNE/SR),
gate on R-1.4 measurements. Not promised 10×; expect µs-scale per-dispatch
savings × 33.
**Honest gap:** RADV_DEBUG/AMD_DEBUG/amdgpu watchdog knob names NOT verified —
uncited deliberately.

### 2.3 Deterministic RNG / stochastic rounding

**R-3.1 ChaCha8 law stays** (host Rustcrypto `ChaCha8Rng` with
`SerializedRngState` exists for the CPU parity path; draws = word d%16 of block
d/16 remains). EVIDENCE: docs.rs/chacha20.
**R-3.2 Philox4x32 swap [LAW-CONSTRAINED]:** exists (`philox` crate), plausibly
GPU-cheaper per block, but zero verified GPU-throughput data and it redefines
the draw law + full STEP-0 re-capture. Documented future option only.
**R-3.3 SR micro-cost:** no verified numbers for SR on RDNA-class GPUs this
session — measure via R-1.4 scopes instead. (Draw-batching per slab already a
local law.)

### 2.4 Byte-level / tiny-LM training SOTA

**R-4.1 minGRU parallel-scan insight (arXiv:2410.01201):** minGRUs are fully
parallelizable in training yet teen6's k1_decode_hh loops j<n per lane — a
scan-style schedule is a research-track second route **[LAW]** (would not be
bit-identical without replicating math order). Paper fetched.
**R-4.2 RWKV-7 (arXiv:2503.14456):** constant-time-per-token reference +
released 0.19B/0.42B checkpoints; use as an eval-side quality yardstick, not a
fork target (different recurrence). Paper + code fetched.
**R-4.3 Already-in-repo (do not rediscover):** eta_out split, zero-init W_out,
logit softcap C=30, unigram-attractor diagnosis — local laws, no new proposal.
**Honest gap:** BLT / MambaByte / Muon not re-verified this session (rate-limited
search); prior-session skill citations treated as hearsay here.

### 2.5 Checkpoint / load ergonomics

**R-5.1 memmap2 + bytemuck bulk parse.** mmap the file (0 upfront copy), FNV
over mmapped slices, `cast_slice` bulk-walk instead of per-u32 reads. TEENV600
untouched; load of multi-GB files from tens-of-seconds parse to page-in
seconds. Combines with F-13. EVIDENCE: docs.rs memmap2, bytemuck.
**R-5.2 zerocopy alternative** (checked `try_transmute` per section) — pick
R-5.1 or R-5.2, not both. EVIDENCE: docs.rs/zerocopy.
**R-5.3 zstd/lz4_flex optional `.tez` container [LAW — new container layer,
not inside TEENV600 framing]:** only matters at n≥8k (frontier n=3072 file is
~43 MB). Keep out of the minimal build by default. EVIDENCE: docs.rs zstd,
lz4_flex.
**R-5.4 CRC32c/BLAKE3 swap [LAW → only in a TEENV700 amendment]**; crc32fast is
SIMD-accelerated (doc'd) — ~2–5× checksum, but the framing is a law. Do not
silently change.
**R-5.5 Atomic saves via tempfile::Builder(...).suffix(".tmp").persist** or the
bare tmp+fsync+rename of F-18. EVIDENCE: docs.rs tempfile.
docs.

### 2.6 Scaffolding / CI

**R-6.1 lavapipe/noop-backend CI [L-effort]:** wgpu's own CHANGELOG documents
lavapipe as a maintained target (v31 removed a `SHADER_F16_IN_F32`
downlevel flag that existed *only* for broken old llvmpipe/lavapipe) and a noop
dummy device when no GPU exists (v24) — precedent for a host-only CI lane
running the n=32 laws set. Caveat fetched from Features: lavapipe is NOT a bit-
exact RADV stand-in for the 2-ulp tanh pins → CI asserts relative thresholds,
real GPU asserts bytes. EVIDENCE: CHANGELOG + Features docs.
**R-6.2 cargo nextest + nextest-metadata** for parallel, machine-readable suite
tallies (replaces hand tallies). EVIDENCE: docs.rs/nextest_metadata.
**R-6.3 criterion benches** (`Throughput::Elements/Bytes`, n∈{512..3072}) — or
the dependency-free F-40 variant; criterion's `Measurement` trait could later
wrap timestamps. EVIDENCE: docs.rs/criterion.
**R-6.4 proptest roundtrip fuzz + cargo-machete** in CI (GH Action exists,
v0.10.1). EVIDENCE: docs.rs/proptest, docs.rs/cargo-machete.
**R-6.5 [non-recommendation] indicatif/log:** keep the law-pinned manual `\r`
line and the one-line stderr discipline; a third-party bar would re-derive ETA
and re-risk the pinned stderr bytes. EVIDENCE: docs.rs/indicatif (reviewed,
declined).

---

## 3  Merged roadmap (max-value, execution order)

1. **Wave T (throughput):** R-1.4 profile scopes → measure the 33-chain per
   kernel; implement **F-1** (k7c split: parallel counts + law-order prefix);
   re-pin step time via F-40. This is the only finding that acts on both the
   2 s/step ceiling and the 549M-param target directly.
2. **Wave A (artifact protection):** **F-18+F-19** atomic saves + surfaced I/O
   errors, **F-15** keep-last-K snapshots, **F-16+F-17+F-36** hardened loader
   (checked reads, nh bound, pinned tests).
3. **Wave R (readback & memory):** **F-8+F-9+F-4** one chunked persistent
   readback path; **F-11** reserve_exact save; **F-13** Cow-based load (+
   R-5.1 mmap when justified).
4. **Wave C (cold start):** **F-5** indexed pipelines
5. **Wave E (resume):** sidecar `.opt` + `train --resume` (§6) — after Wave R
   (chunked readback) and Wave A (surfaced I/O errors).
6. **Wave LR (learning rate):** §7 adopts — **F-A1** warmup/decay host schedule
   + **F-A2** schedule position in `.opt`; then measure-first F-A10/F-A4.
7. **Wave B (build & UX coda):** **F-42** lto/codegen-units/**panic=unwind
   explicit** + toolchain pin; **F-31** ETA rate EMA; **F-30**, **F-32–F-35**,
   **F-34** --help.
8. **Last / gated (§4a, arch-specific, if ever):** P-a PipelineCache, P-b
   MemoryHints, P-c binding-array split; amendments R-2.3/R-3.2/R-5.3/R-5.4,
   R-4.1 research track, R-6.1 CI lane (effort L).

## 4  Rejected / do-not-rediscover

- Per-step submit batching, submit-granularity "optimization" (F-2 fact).
- indicatif/log/pretty-log adoption (R-6.5).
- Indirect dispatch (R-1.6).

### 4a  Parked architecture-specific optimizations (touched last, if ever)

Removed from the active catalog 2026-12-27 by decision: backend-specific work
does not go before the architecture-neutral backlog. Nothing below is wrong —
each item was web-verified for wgpu-30 on this machine's stack — only the
priority is revoked (wgpu is Vulkan here, which is exactly why these are parked
as arch-specific):

- **P-a PipelineCache** (was R-1.1/F-6): persistent shader-cache blobs
  (`create_pipeline_cache` + `pipeline_cache_key(&adapter_info)`,
  `fallback: true`, version-coupled filename); gain is cold-start only, zero
  per-step effect.
- **P-b MemoryHints::Manual** (was R-1.2): suballocated device-memory blocks
  against staging/readback fragmentation in the 13 GiB engine; backend may
  ignore hints (harmless).
- **P-c binding_array-of-storage split** (was R-1.3): the only wgpu-sanctioned
  bypass of the per-binding 2^31−1 `max_buffer_size`
  (BUFFER_BINDING_ARRAY + STORAGE_RESOURCE_BINDING_ARRAY; PR #6138 example);
  splitting Adam m/v halves. Unlocks VRAM-bound n>15k; gated on a
  GPU_PORT_CONTRACT §11 amendment **and** on Wave T first beating the ~2 s
  per-submit kill.
- Adjacent platform note, parked with them: wgpu 30→31 upgrade (v31 makes
  `default_queue: QueueDescriptor` REQUIRED and `Queue::submit` returns
  `Option<SubmissionIndex>`; mod.rs:43–50 will not compile unchanged).
- Adam m/v quantization ("R3 moments") — exists in no law, invented math.
- CRC32c/BLAKE3 inside TEENV600 framing (checksum swap without amendment).
- Chasing `rngd`/f-matter/Adam fp32 residency trims without §11 amendments.

## 5  Honesty / verification state

- All §1 file:line anchors were re-verified in-source this session (spot-checked:
  engine.rs:693, savefile.rs:200, driver.rs:241/262).
- §2 URLs were fetched by the research agent as listed in its SOURCES section;
  claims marked "search-snippet only" (one storage-split calculator) are not
  load-bearing.
- NOT verified (leave as hypotheses, measure first): per-dispatch µs overheads,
  Philox GPU throughput, SR micro-cost on RDNA.

---

## 6  Adam persistence & resume (question: "can we store the Adam weights within the model?")

**Answer: not yet — today NOTHING of the optimizer is stored, and `train` has
no `--load` at all.** Recommended shape: a **sidecar checkpoint file**, not a
change to TEENV600.

**S-1 [P2][S] Inventory + the free m/v on hand.** Verified anchors: the GPU
keeps both moments as dedicated f32 buffers `b_m`/`b_v` (engine.rs:218–222;
`mv_words = param_count` f32 words each, engine.rs:159); the bias-correction
counter `t` is host-only (driver.rs:199–209; bc1/bc2 injected as uniform bits
engine.rs:640–643 — the GPU never sees `t`). `savefile::save` writes 12
sections (ids 1,5,6,7,8,9,20–25; whitelist savefile.rs:8) — zero optimizer
state; `load` returns `(Params, Exec, EvalMeta)`. `cmd_train` always rebuilds
and **zeroes** Adam (`AdamMoments::new(param_count(nh))`, driver.rs:94–95; no
`--load` in TRAIN_FLAGS, cli.rs:30). Ironically the m/v are **already synced to
host at every save site** (`sync_to_host` → `read_adam`, driver.rs:235/253 →
engine.rs:756–762) and then discarded. The loss is pinned as documented
behavior (laws.rs:486–505: "moments never persisted ⇒ m = v = 0 after load").
`savefile.rs:200`'s unchecked `rd_u64` panic (F-16) is the loader discipline a
new checkpoint file must NOT import.

**S-2 [P2][M] Sidecar `<stem>.opt` + `train --resume` — size math.**
Sidecar framing = same 20 B section pattern (u32 id, u64 len, u32 0, u32
fnv1a32(body)) + `t` u64 + `m`,`v` bodies (`8+4·pc` each) + trailer ⇒ **8·pc+104 B** [superseded
at implementation: magic = b"TEENVOPT" (8 bytes, no digit), 196 + 8·pc bytes total — closed form
pinned in tests/opt_resume.rs]:

| | n=4096 (pc 36,704,512) | n=16384 (pc 549,470,464) |
|---|---|---|
| savefile (wire) | 74,120,332 B | 1,108,069,516 B |
| sidecar bytes | +293,636,200 B | +4,395,763,816 B |
| write @2 GB/s (both) | 0.184 s | 2.75 s |

Caps fact discovered by the audit: the per-buffer 2^31−1 `max_buffer_size`
kills `m`/`v`/`grads`/`rngd` at **n ≥ 16,193** in `GpuEngine::new`
(4·pc(16,192) = 2,147,319,296 fits; 4·pc(16,193) = 2,147,581,456 crosses) —
so "Adam inside the model at n=16384" is doubly impossible on this adapter;
**12288 / 8192 are the frontier rungs for sidecar+resume tests**. Chunked
readback (step 1 below) is a prerequisite only near the cap; the final-save
site needs **no new readback** (m/v already on host).

Cheap extra restorations: `t` is derivable from persisted `exec.n_tokens`
(s7, savefile.rs:126–132; driver restarts `t=0`, driver.rs:124); the
step-stream cursor is data-dependent and NOT reconstructible from `n_tokens`
(engine.rs:657–660) — persist it in the sidecar or lawfully restart-at-0 per
§A.1 (driver.rs:157–168); `r_gate_tick` (savefile.rs:351) also restarts at 0.

Options table (O1 = recommendation):
- **O1 sidecar** — +8·pc+104 B, zero wire-law change (byte-pinned corpus stays
  green: big_scale.rs:273–284/326/480, scale.rs:360–400/465–470/670/729,
  laws.rs:384/458–486/687–733 incl. `CORE_SECTION_IDS` :733), no readback cost.
- **O2 in-file "ADAM" section** — +8·pc+~124 B; touches the section-whitelist
  law and there is no version field (unknown ids refused, savefile.rs:357) ⇒
  only safe as an opt-in variant; loader must accept both shapes.
- **O3 f16/bf16 m,v** — +4·pc+104 B; lossy ⇒ breaks bit-exact resume; already
  rejected as moments-quantization (§4). No.
- **O4 merge m,v into the params buffer** — 0 bytes; zero benefit (already
  resident; file stores f16 codes) and breaks the k7 slot law
  (`slot = uni.n_out + i`, engine.wgsl:921/:905–941), pack.rs offsets and
  BIND_ORDER (engine.rs:551+). No.

Implementation order:
1. `src/gpu/mod.rs`: `read_words_chunked` (≤256 MiB chunks through the
   persistent staging), delete `read_words` — = F-8/F-9/F-10 (Wave R).
2. new `src/opt_ckpt.rs` (or savefile.rs): magic `TEENVOPT1` [superseded at implementation: magic = b"TEENVOPT" (8 bytes, no digit), 196 + 8·pc bytes total — closed form pinned in tests/opt_resume.rs], shared 20 B
   framing + FNV-1a32 trailer; sections `t` u64, `m`, `v`, `stream_pos` u64
   (LE f32 = bit-exact); **checked reads**, exit-3 discipline (no `rd_u64`
   panic path).
3. `src/gpu/driver.rs`: write `.opt` beside every `--save`/`.snapN` via
   tmp+fsync+rename (F-18), surface I/O errors (F-19: snapshot → eprint+
   continue, final → exit 2), keep-last-K pruning (F-15).
4. `src/cli.rs`: `train --resume PATH` — s-file + sidecar, assert `n` match
   (huge-`nh` bound F-17), feed `AdamMoments` straight into `GpuEngine::new`
   (**engine.rs:302–303 already takes `&AdamMoments` — zero engine change**),
   set `t = exec.n_tokens`.
5. tests: resume ⇒ byte-identical savefile + bit-equal CE vs uninterrupted;
   truncated `.opt` → exit 3; giant `nh` → `RangeViolation` (F-17/F-36 pins).

Risks: ENOSPC — land F-19 *before* doubling per-save I/O; radv kill budget —
keep sidecar I/O host-side after `poll(Wait)` (per-submission device time
untouched) and mind snapshot cadence lcm(N,128) (F-33); +2.8 GiB disk per
snapshot tick at 16k ⇒ pruning mandatory. Placement in §3: step 1 = Wave R,
steps 2–3 = Wave A, step 4 = new "Wave E (resume)" between 3 and 4.

---

## 7  Adaptive learning rates & schedules — research pass v2 (2026-12-27)

**Repo correction first (in-source verified):** the GPU k7 path is pure Adam —
`m = 0.9m + 0.1g; v = 0.999v + 0.001g²; dw = lr·mh/(sqrt(vh)+1e-8)`
(engine.wgsl:830–930) with **no weight decay and no gradient/update clipping
anywhere** (grep across src/ and tests/). Host config is `ADAM_B1=0.9,
ADAM_B2=0.999`; LR is written per step into uniforms `uni.eta_core`/`uni.eta_out`
(slots 11/12 of the 55-word `Uni`) from host-side constants (driver.rs:58–66,
engine.rs:404–405), with `eta_out_factor=100` giving the readout its own LR.
Any schedule is therefore a pure host-side multiplier on those two uniforms —
k7 update math is untouched, so existing laws tests stand.

### F-items

- **F-A1 [P1] Warmup + decay as host-side functions of the persisted token index.**
  Linear warmup 0→η_peak over W tokens; stable phase; linear decay to
  0.1·η_peak over the final ~20% for large budgets (WSD shape). Pure f64 host
  math in driver.rs; resume-safe by construction (recomputed from `t`).
  https://arxiv.org/abs/2404.06395 (MiniCPM/WSD) · https://arxiv.org/abs/2610.16518
  (optimal-cooldown theory) · https://arxiv.org/abs/2405.15682.
- **F-A2 [P2] Schedule position in the `<stem>.opt` sidecar (Wave E).**
  Persist token budget B beside `t/m/v/stream_pos`; η(t)=f(t,B) is
  bit-reproducible. Local: ideas.md §6 S-2. Aligns with the laws.rs resume arm
  (moments reset ⇒ first-window boost law).
- **F-A3 [P2, later] Schedule-Free AdamW.** No schedule state at all —
  resume-friendly by design — but strong LLM evidence lives at ≥1000 tokens/param
  (https://arxiv.org/abs/2405.15682; https://arxiv.org/abs/2605.19095 finds naive
  SF needs fixes to scale), and TEENV600 runs far below that (§: undertrained
  regime), where peak-hold wins.
- **F-A4 [P2, k7-touching — new law tests] C-AdamW cautious mask.
  Multiply the update by mask(update·m̂ > 0). One line in k7, zero memory.
  https://arxiv.org/abs/2411.16085.
- **F-A5 [P3, k7-touching] Adam-atan2 (ε-free).** https://arxiv.org/abs/2407.05872.
- **F-A6 [P3, memory-shape change] AdEMAMix second EMA.** +95% token efficiency
  at 1.3B/101B tok; costs one extra f32 buffer (+4·pc ≈ +2.1 GiB at n=16384).
  https://arxiv.org/abs/2409.03137 · https://arxiv.org/abs/2502.02431 ·
  https://arxiv.org/abs/2611.29588.
- **F-A7 [P3, buffer-slot change] Adafactor factored v.**
  https://arxiv.org/abs/1804.04235. **Factoring only v does NOT move the
  2^31−1 cap rung**: m (plain momentum, required by Adam-style bias correction)
  alone is ≈2.19 GB at n=16384 > 2.147 GB; at n=12288 (m≈1.24 GB) either fits
  after factoring. Momentum-not-v carries quality at scale:
  https://arxiv.org/abs/2607.19058.
- **F-A8 [P3, per-param LRs ⇒ k7 change] μP/muTransfer.** Zero-shot HP transfer
  13M→350M, 40M→6.7B within 7% of tuned cost (https://arxiv.org/abs/2203.03466);
  per-layer LR/init multipliers required; https://arxiv.org/abs/2407.05872 shows
  SP + per-layer LRs can match μP.
- **F-A9 [P3, plausibility only] Muon hybrid.** Matrices on Muon,
  embeddings/head/scalars on Adam (https://arxiv.org/abs/2502.16982;
  https://arxiv.org/abs/2507.20534). Newton–Schulz is matmul-heavy — per-token
  dispatch at 0.66 tok/s likely breaches the ~2 s radv budget.
- **F-A10 [P3] Prodigy as one-shot LR estimator.** Run at n=1024, freeze the
  estimated η_peak into the laws-pinned runs.
  https://arxiv.org/abs/2306.06101.

### Ranked table

| rank | item | expected gain | impl cost | determinism/law risk | verdict |
|---|---|---|---|---|---|
| 1 | warmup+decay host schedule (F-A1) | mod-loss at fixed B; peak-LR sweeps much cheaper | host-only, hours | none (existing laws hold) | **adopt** |
| 2 | schedule position in `.opt` (F-A2) | bit-exact resume with schedule | host-only, Wave E | none | **adopt** |
| 3 | Prodigy estimator (F-A10) | better η_peak than the guess | moderate (grad-norm readback) | host-only | measure-first |
| 4 | C-AdamW mask (F-A4) | consistent pretraining speed-up | one k7 line | **new law tests** | measure-first |
| 5 | Adam-atan2 (F-A5) | robustness, no ε | k7 change | **new law tests** | later |
| 6 | SF-AdamW (F-A3) | schedule-free resume | full k7 rewrite | **new law tests**; regime mismatch | later |
| 7 | μP transfer (F-A8) | peak LR n=1024→16384 | per-param LRs + init laws | **new law tests** | later |
| 8 | AdEMAMix (F-A6) | long-horizon token efficiency | +4·pc buffer | buffer-slot laws | later |
| 9 | Adafactor-v (F-A7) | v-factors free VRAM at 12288; no 16384 help | slot/BUF rewrite | buffer-slot laws | later |
| 10 | Muon (F-A9) | ~2× efficiency, if scale holds | WGSL NS matmuls | 2 s-budget risk | later |
| 11 | Lion | ~25% optimizer VRAM (drop v) | k7 rewrite + sign(0) tie law | **new law tests**; batch-size-sensitive | never (for now) |

### Concrete recipe (recommended)

Let B = total token budget (persisted). W = max(1024 tok, ⌈0.01·B⌉) tokens
linear 0→η_peak; stable phase at η_peak (TEENV600's undertrained regime — the
bulk of training); decay only if B ≥ ~8M tokens: linear η_peak→0.1·η_peak over
the last ⌈0.20·B⌉ tokens, then hold 0.1·η_peak. η_out = 100·η(t) (factor
unchanged). Persist in `.opt`: `t`, `B`, `m`, `v`, `stream_pos`. Host-only /
law-safe: F-A1, F-A2. k7-touching ⇒ new law tests: F-A3/F-A4/F-A5/F-A8/F-A9/
Lion. Memory-shape ⇒ buffer-slot law changes: F-A6/F-A7.

### Honesty markers

- Chinchilla (2203.15556) and GPT-3 (2005.14165) exact recipes (2k-step warmup,
  cosine to 10%) not re-fetched this session — treat the 20%/10% decay
  fractions as convention, not law.
- StableAdamW update-norm clipping (arXiv:2311.03448) not verified this
  session; only Adam-atan2 (2407.05872) and Adafactor's update clipping
  (1804.04235) confirmed.
- Kimi K2's AdamW-class split (embeddings/LM-head/scalars) is from the tech
  report, unread; corroborated only via modded-nanogpt records.
- μP per-layer formulas (2203.03466 body) unread; mapping onto TEENV600's
  e4m3/f16-matter init and zero-init projections unquantified.
- ScheduleFree+ (2605.19095) is a single-author 2026 preprint; no independent
  replication found.
- The repo's β2 is 0.999, wd=0.01 does not exist in the GPU path (verified
  in-source above) — corrections to earlier session claims.

---

## 8  Review-2 fix wave (2026-12-27) — landed fixes + follow-up suggestions

Landed in this pass (all bit-exact for lawful inputs; final full-suite tally:
55 passed / 1 failed — the failure is the pre-existing environmental
`gpu_scale_rung_r2_n1024` radv/amdgpu context loss, which review.md §7 already
records as known-red):

- **X.1** restored the four comment-only tombstone targets (`tests/_det_pre.rs`,
  `_recover.rs`, `_scratch_r2.rs`, `big_probe.rs`) so both scratch guards read
  real files again. The tree is now under git (n.12 is satisfied externally).
- **M.1(a)** `driver::resume_stream_start` — the cap-aware resume envelope:
  a restored cursor in the top `cap` draws of the u32 cycle reseats to 0 with
  the saved key instead of tripping `ensure_stream_window` (exit 101). Pinned
  host-side by `host_resume_stream_envelope_law`.
- **M.1(b)** rng.wgsl's slice-span exit now compares block indices
  (`block_index > last_block`) instead of the wrapping `block_index * 16u`, so
  far-future blocks can no longer pass the exit test near 2^32.
- **M.2** savefile (and, symmetrically, opt_ckpt) refuse `slab64 > u32::MAX`
  before `Params::new`'s unchecked `cols + slab − 1`; pinned by
  `loader_huge_slab_refused_before_alloc`.
- **M.3(a)** train/eval each print one stderr note when the trained span reaches
  the stored carve ("walk CE is (partly) in-sample"); eval side pinned by
  `cli_eval_carve_overlap_note`. **M.3(b) is deliberately NOT applied** — see
  S-8.1.
- **M.4(a)** `--len > 2^28` is a parse refusal (exit 1), not a
  `Vec::with_capacity` panic; **M.4(b)** the storage-binding floor is now the
  engine's real 33, with a graceful exit-2 refusal below it.
- **m.1** Adam `powi` exponent saturates at `i32::MAX` (bit-exact: f32
  underflow makes every lawful value identical), pinned by
  `host_adam_bias_correction_saturates`; **m.2** `--heldout-frac` is
  gated finite/[0,1) at parse in both train and eval; **m.3** the
  exhausted-stream resume refusal is `<=`; **m.4** the final report divides
  `target − t0` by session wall time.
- **m.5** the four previously unpinned laws now have arms: empty-corpus usage
  refusal (CLI), `stream_pos >= 2^32` (opt_ckpt), duplicate-section-id and
  tensor exact-end (savefile). **m.6–m.10 / n.1–n.11** doc, comment and
  exact-end hygiene landed as review.md describes; n.2's raw-word bounds check
  was extended to `eval_shift`, the s5 `h_q` length, the s6 f32-vec lengths,
  the s25 b-span length and `plen` (2^32-aliased values can no longer truncate
  into lawful shapes on 32-bit targets).
- **S-8.3** `RngPipeline::dispatch` now no-ops on `count == 0` (the host mirror
  of the WGSL guard), so the `last_block` arithmetic cannot underflow.

Follow-up suggestions (not implemented here):

- **S-8.1 [P1][decision] M.3(b) hard target clamp.** The honesty notes make the
  in-sample regime visible but do not change it. The hard law
  `target = min(max_tokens, cut−1)` would make the carve genuinely held out,
  but it changes the trained byte stream for every corpus ≤ ~262 kB and needs
  its own documented law change + pin (no existing pin contradicts it). Decide
  deliberately; do not land it as a quiet fix.
- **S-8.2 [P2][S] m.10 Option-typed `--budget`.** The text now documents that
  an explicit `--budget 0` on resume falls back to the stored B, but there is
  still no way to turn a resumed schedule off. Parse `--budget` as
  `Option<u64>` (absent → stored precedence; `Some(0)` → schedule off) and
  thread it through `TrainCfg`/`budget_eff`; update the four test constructors
  and `resume_absent_budget_uses_sidecar_budget` to distinguish absent from 0.
- **S-8.4 [P3][S] eval `--heldout-frac` in the README verbs table.** The flag
  is accepted (and now range-gated) but the table only lists `--source`.
- **S-8.5 [P2][M] near-ceiling GPU seam test for M.1(b).** Extends F-38: seat
  the mirror at `2^32 − 2·cap`, run one step, and compare the consumed draws
  against host ChaCha8 — the wrap defect was invisible to cursor/determinism
  pins because cursor arithmetic is self-consistent.
- **S-8.6 [P3][S] nh==0 loader symmetry.** `savefile::load` refuses
  `nh > MAX_LAWFUL_NH` but not `nh == 0`, while `opt_ckpt::load` refuses both;
  a crafted nh=0 savefile therefore loads but can never be resumed. Add the
  `nh64 == 0` arm (no lawful writer emits it — the CLI refuses `--hidden 0`)
  and a loader_hardening arm.
