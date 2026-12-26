# teen6

> **The name, briefly:** TEEN stands for **T**opological **E**nergy-**E**quilibrium
> **N**etwork, the acronym from the original spec v1.0 (`spec_v_1_0.md`) — a
> self-organizing graph with no spatial coordinates, trained by energy relaxation
> (equilibrium propagation) instead of backprop. The **UTF8** suffix arrived in
> spec v2.0 to mark the byte-level stance (256 raw bytes, no tokenizer), and the
> **6** is simply the spec's major version. (Spec v6 itself is a family break —
> a minGRU/RWKV-7 recurrent spine — but keeps the TEEN-UTF8 umbrella name.)

`teen6` is a Rust implementation of the **TEEN-UTF8 spec v6.0** — a per-token recurrent, byte-level language model that learns **online** (single-pass, over a live stream) with **quantization-while-learning as a first-class law**. Vocabulary is 256 raw bytes; there is no tokenizer, by spec decree. Two inference/learning backends exist: a CPU reference implementation that is the ground truth of every numeric law, and a WGSL/wgpu GPU backend that reproduces the CPU engine bit-exactly where the math is exact (pinned on real hardware, an AMD Radeon RX 9070 XT / RADV / Vulkan).

**Contents**

1. [What it is / design verdict](#1-what-it-is--design-verdict)
2. [Quickstart](#2-quickstart)
3. [CLI usage](#3-cli-usage)
4. [Exit codes](#4-exit-codes)
5. [Backends](#5-backends)
6. [The batched GPU stream and the stream-ceiling law](#6-the-batched-gpu-stream-and-the-stream-ceiling-law)
7. [Honest performance](#7-honest-performance)
8. [Evaluation, persistence and robustness features](#8-evaluation-persistence-and-robustness-features)
9. [Tests](#9-tests)
10. [Documentation pointers](#10-documentation-pointers)
11. [Remaining limits](#11-remaining-limits)
12. [Project history and verification method](#12-project-history-and-verification-method)


## 1. What it is / design verdict

`teen6` implements the TEEN-UTF8 v6.0 spec (`spec_v_6_0.md`, 1,632 lines, the binding specification) as a
per-token recurrent language model and online learner over raw byte streams. The vocabulary is the **256
raw bytes** — tokenization is deliberately deferred by spec law, so there is no tokenizer anywhere in the
crate. Two variant spines ship: the minGRU-style gated recurrence (`--variant va`, the default) and the
RWKV-7 generalized delta-rule state learning (`--variant vb`, §3.4, implemented CPU-side for
train/gen/eval — see §11 for its documented scoping).

Design verdict, law by law (each item is implemented and pinned by tests; see the Tests section):

| Design element | Shipped form |
|---|---|
| Vocabulary | 256 raw bytes; UTF-8 continuation mask in generation so no torn sequences are emitted (§6.1) |
| Spine | minGRU-style per-token-gated recurrent state (§3.1, variant V-A, default); **RWKV-7 delta-rule V-B (§3.4) implemented on the CPU path**: the state S_t learns by the generalized delta rule and stores f16 (SR/RN) — the audited N²·2 B VRAM row (V-B scoping in §11) |
| Weight matter ladder | R0 = FP16 weights with **stochastic-rounding (SR) writeback** by default; int8 (RTNE) and ternary/2-bit (TWN) rungs R1/R2 exist as code and tests; rung is a **start, not a free choice** (§7), forced rungs are logged §4.7 G-weight interrupts — `--force-rung R0|R1|R2` (case-insensitive) sets that START rung (wave E), refused on the `--variant vb`/`--backend gpu` routes; **the §4.7 gated mid-run upgrades (R0→R1→R2) live as of wave H1** on the CPU V-A route: the `src/ladder.rs` driver (G-weight 16-tick window + G-CE +2% budget, the R0→R1 stuck-frac <1% extra with the per-window streaming measurement, the R1→R2 R0-ablation parity extra, the mandatory §4.4 one-rung revert, the §4.4 state-gate weight-stability coupling, and the savefile ladder-state persistence) — never on the V-B/GPU routes (scope refusals) |
| State matter + R_gate | quantized state rungs (fp32 default posture; fp16+SR, int8+SR rungs) with the **R_gate scheduler**: a 16-scheduled-eval-tick window with a +2 % G-CE budget and a **mandatory revert** on a state-error spike; `--state-rung auto` is default-on |
| Optimizer | Adam with moments in high precision, never quantized, never persisted (§A.2: m ← 0, v ← 0 on load, first-window boost documented) |
| Readout | zero-init `W_out` with a separate 100× readout learning rate and a logit softcap (C = 30, default-on, **with its Jacobian** in the gradient path; generation never caps) |
| Growth | dissonance-instrumented mitosis (split) and pruning with cooldown law, **half-capacity initialization (§5.2: N_init = N_max/2 at a fresh model — 256 active/256 free headroom at config #1; odd N_h floors)**, per-wave dedupe of free columns, pool-exhaustion as a logged no-op counter (persisted); the §5.5 θ pair is set by the `calibrate` verb (C_cal walk → θ_split/θ_prune printed + echoable via a subsequent calibrated run) — `--struct-theta` is the reproduce-only §A.1 knob |
| Instrumentation | decay-EMA online CE instrument, stuck-fraction writeback counters, ‖W_out‖₁ escape instrument with the 2^21-token P1 guard |

Everything above is pinned by named tests; the quantization-while-learning design is documented in the
research verdict `paper.md`. Every claim in this table resolves to specific test names in the Tests
section below.

## 2. Quickstart

Build and run locally (no GPU needed for the CPU reference backend, which is the default):

```sh
cargo build --release

# Train online on a corpus and print eval rows + gates (CPU backend, default):
cargo run --release -- train --source shakespeare.txt --max-tokens 65536

# Generate from a savefile:
cargo run --release -- train --source shakespeare.txt --save model.teen6 --max-tokens 65536
cargo run --release -- gen --load model.teen6 --prompt-text "to be" --len 128

# Evaluate held-out perplexity of a savefile on a corpus:
cargo run --release -- eval --load model.teen6 --source shakespeare.txt

# Inspect the audited VRAM table for the config geometry:
cargo run --release -- vram

# Run the test suite (255 tests; GPU pins skip gracefully when no adapter is present):
cargo test
```

Corpora must be at least 4 KiB (`train` returns exit 1 below that floor). The repo's own fixture,
`shakespeare.txt`, is orders of magnitude larger and satisfies it as-is.

## 3. CLI usage

Verbs and flags exactly as printed by `teen6 help` (source: `src/cli.rs`):

```text
teen6 — TEEN-UTF8 v6.0 (quantised online byte-stream learner)

verbs:
  train    --source PATH [--max-tokens N] [--heldout-frac 0.1]
  gen      --load PATH [--prompt-b hexbytes | --prompt-text S] [--len N] [--gen-temp T] [--gen-softcap]
  eval     --load PATH --source PATH [--eval-every k]
  gates    --source PATH [--gate p0|p2|p3|p4]
  damage   --source PATH
  vram     [--hidden N] [--slab N]
  calibrate --source PATH [--calibrate-source PATH]  (§5.5; CPU-path; the walk runs at
                      §7 config #1 EXACTLY — a non-#1 effective config is refused exit 1
                      with the fix command named, wave I D-D11)
  p5-compare --source PATH [--tokens N] [--seed U64] [--config first|mid|max]
                      (§6.4 P5 research run: mitosis-growth (arm M) vs fixed-size
                      (arm F) over the SAME stream/seed/budget; NOT a gate; defaults
                      PINNED --tokens 65536 --seed 7 --config first (D-P5-2); CPU
                      V-A only (D-P5-3 refusals: --backend gpu / --variant vb /
                      --track-* / --young-matter / --gates / --damage / save+load;
                      no savefile tails — the research harness is ephemeral))

common flags:
  --hidden N --slab N --eta-core F --eta-out-factor F --eval-every k
  --writeback sr|rn --seed U64 --softcap on|off --force-rung R0|R1|R2
  --variant va|vb    (§3.4 spine: va = V-A minGRU default; vb = RWKV-7 delta-rule V-B;
                      implemented for `train` on the CPU backend only)
  --track-eprop | --track-force | --track-decoll   (Annex C learning tracks, opt-in,
                      CPU-path only; eprop ⊕ decoll mutually exclusive; force composes
                      with either; track state is per-session, never persisted)
  --force-dt N       (Annex C.2 RLS update interval in tokens; default 1)
  --track-decoll-adamax  (Annex C.3: the readout Adam group swaps to AdaMax with the
                      published DECOLLE constants lr 1e-9 / β1 0 / β2 0.95)
  --state-rung auto|fp32|fp16|int8   (§4.4 R_gate mode; default auto)
  --gpu-batch N                      (GPU route: 0 legacy per-token, 1 deferred, N>=2 batched; default 16; CPU route ignores)
  --config first|mid|max   (§7 preset rows: first = nh 512/slab 64/W_eval 2^14/warmup 65536,
                      mid = 1024/64/2^15/131072, max = 8192/128/2^16/262144; the preset
                      overrides ONLY its §7-listed topology+eval fields — an explicit
                      --hidden/--slab/--eval-every/--warmup/--variant beats it; the LR
                      pair is NEVER preset, §7 preset governance — logged one row)
  --matter-run R0    (§7 rung-column knob: R0 is the accepted explicit-default
                      restatement (logged); R1/R2 are §4.7-gate-driven only (the wave-H1
                      driver exists) and are REFUSED exit 1 as a START choice —
                      --force-rung remains the logged CLI override)
  --young-matter     (§5.4 age-differentiated matter maturity, default off, wave H2:
                      units with age_act < A_young = 25,600 tokens [NEW-default,
                      independent of --age-min] are held ONE RUNG FINER than the
                      global rung while it is R1/R2 — the §4.1-registered exception.
                      Lawful on the CPU V-A train route at rung ≥ R1 (--force-rung R1|R2
                      start, the §4.7 gates, or a resumed young savefile): REFUSED
                      exit 1 at R0 (the §5.4 vacuous law), on --variant vb, on
                      --backend gpu, and on gates/damage/calibrate (train-session
                      scope); a loaded young-matter savefile REQUIRES the flag)
  --warmup N --cooldown-tokens N --age-min N   (§5.2/§5.3 growth thresholds in TOKENS;
                      defaults 65536/51200/25600; logged warmup override row)
  --k-split N --k-prune N                      (the §5.2/§5.3 per-tick event budgets;
                      defaults 8/8)
  --save-every N     (§7 persistence row: TEENV600 snapshots every N streamed tokens,
                      "<save>.snap<token>"; needs --save PATH; CPU train route only;
                      counted in the report row; default off)
  --reset-rates | --reset-trackers   (§A.1 reset class, WITH --load only: the optimizer
                      timers (m,v) / the §5 trackers + m re-derive at the load point,
                      logged §4.7 interrupt lines + run-log rows; the §5.2 counters are
                      persisted truth and are NOT cleared; refused on a cold run)
  --freq-lr          (§4.5 Zipf LR shaping, optional OFF by default: η_b = η/√(f_b+0.01)
                      per token on the input-side core maps W_hv/W_inα, from the §2.1
                      frequency tracker (m, n); the readout factor law unchanged)
  --backend cpu|gpu   (train only; Phase C1: the per-token engine step on device)
  --calibrate-source PATH  (§5.5: optional dedicated calibration corpus; the calibrate
                      walk itself is config-locked to §7 config #1 — D-D11)
  --struct-theta S,P  (§5.5 REPRODUCE-ONLY: must match the loaded savefile's calibrated
                      echo bit-for-bit; a single-value form is retired — refused;
                      ad-hoc overrides are not a sanctioned mode; calibrate --struct-theta
                      is refused on a calibration pass)
  --gen-seed U64      (§6.1/§7: train persistS the chain seed to savefile [8]; the gen verb
                      composes its generation chain = [8] XOR the CLI term — the CLI term is
                      --gen-seed when present on gen, else --seed; the greedy decode consumes
                      no draws (chain-invariant); default 0)
  --hidden N | -d N   (-d is the §7 alias of --hidden; byte-identical)
  --load PATH --save PATH   (--load on TRAIN is the §A.1 warm resume: weights, scales,
                      trackers and eval state from the savefile; Adam m,v ← 0 (not
                      persisted); SR seed + t from the file; shape mismatch = exit 3;
                      composes with the reset knobs above)
```

(Quoted per wave F from `src/cli.rs` USE with light elision; the verb block above now
matches the shipped CLI after wave D — `calibrate` exists, §5.5 calibrated θ is printed
by the `calibrate` verb and only reproducible via `--struct-theta S,P` (the ad-hoc
single-value form is retired, D-D7), `--calibrate-source` chooses a dedicated corpus.)

All verbs accept the common flags; `--backend gpu` is **train-verb-only** — `gen`/`eval`/`gates`/`damage`
are forward-only walks and stay on the CPU (documented contract scope, not an omission). `--variant vb`
(V-B, §3.4) is implemented for **`train` on the CPU backend only**: a `--variant vb --backend gpu`
request is refused with exit 1, and `gates`/`damage` refuse the variant (V-B scope: train/gen/eval). The `calibrate` verb runs the §5.5
structural-constant protocol (C_cal walk → θ_split/θ_prune + the degeneracy record printed; the pair is
persisted only via a subsequent calibrated `train --save` echo). A
VB `--save` file carries the delta-rule state (additive savefile section [10], magic "VB01") and is
routed to the VB generation/eval walks by `gen`/`eval`.

**Annex C learning tracks** (spec Annex C, README §11 item 2 — the shipped-with-scoping form):
three opt-in per-session CPU-path tracks on the V-A spine — `--track-eprop` (C.1 eligibility-trace
three-factor core), `--track-force` (C.2 FORCE/RLS diagonal-P readout replace, composes with either
core track, `--force-dt N` for a coarser RLS interval) and `--track-decoll` (C.3 local fixed random
readout; `--track-decoll-adamax` optionally swaps the readout Adam group to AdaMax with the published
DECOLLE constants). With no track flag every run is byte-for-byte the pre-Annex-C behaviour
(bit-identity pinned against a pre-change golden in `tests/annexc_tracks.rs`). Interplay:
`--track-eprop --track-decoll` is refused with exit 1 (mutually exclusive; both replace the core
credit assignment); any track flag with `--backend gpu` is refused with exit 1 (CPU-path only);
`gates`/`damage` refuse track flags. Track state (traces, FORCE w/p, B/G) is per-session, never
quantized, never persisted; gen/eval on a track-trained savefile work unchanged.

## 4. Exit codes

Per §A.1 discipline, as implemented in `src/cli.rs` (`run()` returns the process exit code) and pinned
by `tests/cli_exit_codes.rs`:

| Code | Class | Examples (all code paths) |
|---|---|---|
| 0 | success | verbs completing normally |
| 1 | usage/config | no args, unknown verb, `--eta-core x`, missing `--source`, bad `--backend` value, `--backend gpu` parse errors, `--variant vb --backend gpu` (V-B is CPU-path only; refused with a reason line), `--track-eprop --track-decoll` (Annex C mutual exclusion), any `--track-*` with `--backend gpu` (tracks are CPU-path only), `gates`/`damage` with `--track-*` or `--variant vb` (train-session scope), corpus smaller than 4 KiB, **any unrecognized `--flag` on any verb (the wave-E parser-honesty audit: `unknown flag: --xyz` naming the flag)**, a known value-flag whose value slot holds another flag or is empty (`missing value: --xyz`; e.g. `--gen-temp --softcap`), `--force-rung` with a missing/bogus value (`--force-rung R1` with `r1|r2` case-insensitive is lawful), `--force-rung` on the `--variant vb` or `--backend gpu` train routes (the V-B/GPU streams ship the R0 matter), the retired single-value `--struct-theta F` ad-hoc form and any `--struct-theta` on a cold run / uncalibrated savefile / calibration pass (the §5.5 reproduce gate — wave D, D-D7) |
| 2 | runtime I/O | unreadable `--source` file, `--save` write failure (`gen --len 0` also returns 2), **`--backend gpu` with no usable GPU adapter/device** (contract §5 exit law: one clear line on stderr, the 1/2/3/5 discipline unchanged) |
| 3 | savefile integrity / gate-data integrity | `gen`/`eval` on unreadable or corrupt `--load` file (bad magic, corrupt checksum), a vacuous P0 gate fixture (< 2^12 burn-in → explicit message, exit 3) |
| 5 | assertion-class internal invariant failure only | reserved; no data-dependent condition exits 5 (a tripping preregistered gate is a *report* — the run completes, the row is emitted, exit 0) |

Note on lineage: the spec's Annex A.1 also nominates "4 = adapter/GPU failure" as a slot; this tree
implements the GPU_PORT_CONTRACT.md §5 exit law instead, which maps adapter absence to **exit 2** and
keeps the crate's own 1/2/3/5 discipline (the code comment header in `cli.rs` preserves the old 4-slot
lineage as a comment, while the USAGE line and all tested paths use 2). Exit 4 is not produced by this
binary.

## 5. Backends

**CPU reference (`--backend cpu`, the default).** Scalar, deterministic, ChaCha8-seeded. It is the spec
truth: every numeric law (rounding, draw order, gating) is defined by this implementation, and the GPU
backend is contract-bound to reproduce it. The CPU stream addressing is u64 and has no stream ceiling
(long runs live here, see below).

**GPU (`--backend gpu`, train verb only).** A WGSL/wgpu (wgpu 30) port of the per-token engine step
(§3.5) and the quantization laws (§4.2/§4.3 SR), bit-exact where the math is exact and documented
bounded parity where a libm-vs-naga transcendental lowering differs (single ulp residuals; the pinned
parity bar is abs/rel ≤ 2e-3 with several bit-exact classes, e.g. RTNE f16 codes, SR writeback codes on
identical draws, RNG windows in u32 lockstep). wgpu is a **normal dependency, deliberately not
feature-gated** — an untested feature-gated path is the defect class this crate exists to avoid
(`GPU_PORT_CONTRACT.md` §0).

- Adapter used for every verification pin: **AMD Radeon RX 9070 XT (RADV GFX1201) (Vulkan)**. All GPU
  test pins were hardware-executed on that adapter.
- No adapter / unusable device → the train verb prints one clear line and exits 2 (the CPU backend
  remains the default and always works).
- Adapterless environments: every GPU test **skips gracefully** (eprintln + return, never panics).
- CI discipline without a CI runner: set `TEEN6_REQUIRE_GPU=1` to convert every skip into a hard
  failure (the "hard gate"). A canary test (`rt4_require_gpu_env_canary_pin_executes_under_env`) runs a
  trivial GPU pin under the env var and a structural audit
  (`rt4_require_gpu_gate_present_in_all_skip_helpers`) verifies all 4 gate sites carry the law. There
  is **no wired CI runner** in this tree (no `.github/`); the env gate + canary is the delivered
  substitute.
- GPU-resident: per-token engine step, RNG window generation, SR writeback, state requantization, Adam
  moments (never persisted). CPU-resident: init, structural ticks (§5), R_gate scheduling decisions,
  eval orchestration, savefile, CLI.

## 6. The batched GPU stream and the stream-ceiling law

**`--gpu-batch N` semantics** (GPU route only; the CPU route ignores the knob; default **16**, from
`src/cli.rs` USE and `TrainCfg.gpu_batch`):

| Value | Route | Behaviour |
|---|---|---|
| 0 | legacy per-token sync | One submit + per-step readbacks per token; the byte-for-byte Phase-C1 loop. |
| 1 | deferred | One submit per step, **no per-step readbacks**; a zeroing/RNG-folding pass per submit; replay/flush every 32 clamped tokens. |
| N ≥ 2 | batched | N tokens per (chunked) submission with **boundary clamping** — no batch spans a structural (TEVO), eval-window or target boundary; a device-resident stream cursor; ONE readback per batch; in-order host replay. Batches > 128 rows are capped, not an error; submissions are chunked to ≤ 16 passes (the RADV submission budget). |

All three routes are **provably bit-exact equivalent** on CE bits, packed Q-code bytes, wb counters, EMA
state and savefile bytes — pinned by hardware-executed tests on the real adapter, including a
P0-style falsifier (a different-seed run must diverge, so the equality can not be vacuously true).

**The stream-ceiling law (hard, release-on).** The CPU's ChaCha8 draw-stream counter is u64, but every GPU
device-side addressing of that stream is u32 — so `draw_start + count` must stay under 2^32. This is
enforced as a fail-fast host law (`gpu::engine::ensure_stream_window`) at every device-dispatch
chokepoint: RngPipeline dispatch, mirror-sync seams, and the batched/deferred drivers' B-row lookahead.
When the window would cross the ceiling, the engine **panics with a remedy-naming message** (run the
budget on the CPU backend, or split the run via savefile checkpoints). At the §7 config-#1 geometry, the
~9·10^5 draws/step cap means the ceiling arrives at **≈ 4.7k tokens** of stream — long runs belong on the
CPU backend or must be checkpoint-split. The WGSL u32 cursor add that would silently wrap is unreachable
by construction under this law and is documented as a silent-corruption site in the shader header.

## 7. Honest performance

Every number below is measured with the identical memory layout and code generation: **opt-level-2
codegen (`[profile.release] opt-level = 2`)** at **config #1 geometry (n=512, slab=64), 200 steps**, on
the AMD Radeon RX 9070 XT (RADV) adapter. Dev-profile reference numbers exist in the project's
measurement history and are deliberately **not** quoted here — cross-opt-level comparisons are
meaningless and forbidden in this project.

| Arm (all rows opt-level-2, n=512/slab=64, 200 steps) | tok/s |
|---|---|
| CPU backend | 47.9 |
| GPU, `--gpu-batch 1` (deferred; engine-level best) | 17.4 |
| GPU, `--gpu-batch 0` (legacy per-token sync; engine-level) | ≈ 16.8 |
| GPU, batched routes, `--gpu-batch` 8–128 (engine-level) | 16.1 – 16.5 (flat) |
| GPU, batched routes 0–128 (driver-level incl. construction) | 13.4 – 14.3 (flat) |

**The honest verdict: the GPU backend is NOT faster than the CPU backend here.** At config-#1 the best
GPU route reaches ≈ **0.36×** the CPU rate (17.4 vs 47.9 tok/s). Batch size does not help: the batched
rows are flat across 8–128. **Wave L's measured decomposition (2026-12-26, BUILD_NOTES §10b D-L-4)
corrects the earlier "host dispatch loop" reading**: the per-dispatch HOST encoding is noise (the
[instrumented] ~496 ns/dispatch × 33 dispatches/row ≈ 0.03 % of the wall), while **the wall is the
boundary readback's blocking poll-drain — the DEVICE-SIDE execution of the per-row 33-kernel serial
chain** (≈ 97 % of the batched wall at the [instrumented] n=512 profile); the same decomposition put
the deferred route's per-step bind-group creation at ≈ 0.18 % (that re-creation is now cached, wave-L
OPT-2). Batch geometry cannot remove a serial per-row kernel chain — hence the flatness. The +3.5 %
step from batch=0 to batch=1 (16.8 → 17.4) is within the ±5 % run-to-run noise band — a sync-storm
reduction, not a tuning result. (The instrument's own static count: EXACTLY 33 dispatch encodings
per row at (R0, fp32) — the older "43 dispatches" cite is the mixed-rung head count whose enumeration
counts 33 at fp32, the k9 slot skipped.)

Next levers (documented, none implemented): **kernel-graph-level fusion** of the per-step serial
kernel chain (a non-additive change, outside the current GPU contract's additive-only scope — wave-L
REGISTERED it as the wave-L2 plan with its contract-amendment precondition, BUILD_NOTES §10b D-L-5),
**GPU-side structural events and eval walks** (structural ticks, R_gate decisions and eval orchestration are
CPU-resident today), and **multi-token kernels** (compute several tokens per dispatch instead of one).

Finally, the ceiling: a GPU run is also **capped in length** — the stream-ceiling law (§6 above) ends a
config-#1 GPU run at ≈ 4.7k tokens (the u32 device stream window). Long training runs belong on the CPU
backend, or must be split via savefile checkpoints. Between the 0.36× rate and the 4.7k-token GPU
budget, the CPU backend is the honest default for training at this scale.

## 8. Evaluation, persistence and robustness features

**Interleaved held-out evaluation.** While training online, every scheduled eval boundary (W_eval,
default 2^14 bytes) pauses the online stream, snapshots (engine state, Adam moments, RNG chain including
the exact in-block ChaCha buffer position, CE EMA), walks one W_eval slice of held-out data forward-only,
**restores bit-exactly**, then consults the R_gate. The online stream is byte-for-byte untouched by the
pauses (pinned). Reference lines H₁ (unigram) and H₂ (joint bigram, the spec §6.2 law) are printed
alongside.

**Pause/restore bit-identical.** A snapshot → arbitrary draw burn → restore → resume produces a
continuation identical in CE bits to the uninterrupted run (the M-11 pin pauses at t=200, burns 40 draws,
restores, continues 400+ tokens; `eval_restore.rs`, `gpu_closeout.rs` and the G-T13 checkpoint
cursor-reseat pin cover the seam at three levels).

**Structural machinery.** Dissonance-instrumented mitosis (split) and pruning with cooldown law:
candidate gating over dissonance trackers, age-differentiated maturity, T_cool cooldowns for parent AND
child, per-wave free-column dedupe, pool exhaustion as a logged persistable no-op counter. Through the
GPU backend, structural events stay CPU-applied (Q-code writes via the host) — see Remaining limits for
the batched-route caveat.

**Damage/repair benchmark** (`damage` verb): per damage class and per-% damage, reports the CE spike
(nats), recovery time constant τ_rec and whether learning continues, over the held-out reference.

**Preregistered gates** (`gates --gate p0|p2|p3|p4`): P0 = bit-reproducibility of the eval protocol over two
independent runs (non-vacuously: fixture must exceed the 2^12 global burn-in, else exit 3); P2 = SR vs
RN writeback A/B on real independent training runs with the online-final-4-ticks metric and the measured
stuck fraction; P4-H = hypothesis-H damage probe. **P3 is LIVE as of wave G2** (`gates --gate p3`):
the §6.4 P3 row reads (i) sustained escape over a real driver run, (iii) the measured-VRAM-peak
±2 % band (9,100,942 … 9,472,410 at config #1 — on this harness the measured peak is honestly
NOT-DECIDABLE with the §6.5 fallback: the computed table + band are published, never substituted) and
(iv) the measured wall-time/byte row of the §6.5 COST block; a failed gate is reported failed (§A.1).
P1 remains the in-crate escape instrument, now at the **at-escape-tick** ‖W_out‖₁ read (§6.4 "by that
tick", D-G2a; the end-of-run read stays as the pre-G2 row) with the 2^21-token budget law. The audited
VRAM totals + the full §6.5 COST block (bytes/param storage + data, MFLOPs/byte, wall-time/byte,
tokens/s, VRAM w/ the P3 band) are printable via `vram`.

**Persistence.** Savefile format **TEENV600** (`b"TEENV600"` magic; u32 section ids + u64 lengths + LE
payloads; per-section checksums + a whole-file trailer checksum). Persisted: shapes/rungs/config echo,
all quantized weight families, channel scales, biases, state at its rung, trackers and instruments,
RNG chains, eval-carve metadata, run-log digest. **Not persisted**: Adam m/v (m ← 0, v ← 0 on load — a
documented first-window boost), the fixed random broadcast/readout matrices (deterministic reinit from
the persisted seeded-RNG pair). save→load→continue reproduces the uninterrupted trace bit-exactly for
the resumed window (pinned).

## 9. Tests

**271/271 green** (post-wave-H2: the wave-H1 256 + 8 `src/young.rs` pins +
7 `tests/cli_young.rs` CLI pins, with the cli_knobs young-matter pin's arms honestly
refreshed; measured under the full `cargo test` run with the hardware GPU pins
re-executed on the RX 9070 XT), compile with 0 errors and 9 pre-existing benign lint
warnings, on the AMD Radeon RX 9070 XT (RADV GFX1201) (Vulkan)
adapter (GPU tests skip-graceful without one; `TEEN6_REQUIRE_GPU=1` turns skips into
failures). **Wave I (2026-12-23) brings the suite to 284/284** (was 273 post-H2; +11:
  lib 104→107 (the calib D-D11 comparator + src/p5.rs's 2 harness pins), calib_cli 9→12
  (the D-D11 gold + the refusal arm + the gate-order arm, the walk pins re-dressed at #1),
  p5_compare 5 (new; the other 21 groups unchanged), details below) — the
wave's STEP-0 calibrate gold (both invocations stdout-FNV 4044715167, bit-identical
pre/post-change modulo the additive D-D11 echo) and the wave-H no-default-change proofs
all held. **Waves J + K brought it further: 291 (wave-J calibration/CE-conditionality
pins) → 300/300 (wave K's +4 vram_probe pins + +3 zz_wavek_step0_probe pins, +2
supervisor-tallied vram_probe legs)** — the supervisor-verified full-suite number at
wave-K close. **Wave L (2026-12-26) brings the suite target to 304/304** (pending the
supervisor's full run; +4: the wave-L step0 latch/identity probe 1 + the lib dispatch-
record slot-pairing/dims pin 1 + the lib bind-cache source pin 1 + the gpu_codegen
WGSL-text lockstep pin 1; every targeted byte-law/regression filter ran green this
session — see task.md's wave-L ledger) with the wave-L STEP-0 byte-identity probe
GREEN post-edit (the OPT-1/OPT-2 caches byte-invisible). Breakdown by
test-file group, per `BUILD_NOTES.md` and the `#[test]` inventory (the per-group
counts below remain the wave-H2 snapshot; the wave-I/J/K/L deltas are named in the
updated rows):

| Group | Count | What it pins |
|---|---|---|
| lib (unit, `src/`) | 104 (96 + 8 wave-H2; **+2 wave-L: the D-L-2 dispatch-record slot-pairing/dims pin + the D-L-3 bind-cache source pin → 109 at the supervisor's count**) | f16 RTNE hand tables, fp8-e4m3 tables, SR unbiasedness/support/martingale laws, R1/R2 (int8 α, TWN) laws, state rung SR roundtrips + e_state, param-count + audited VRAM table pins (9,286,676 B strict, P3 band 9,100,942 … 9,472,410), b_out log-uniform init, R_gate transitions, d_out all-256 law, softcap Jacobian, H₁/H₂ laws, CE-window law, mitosis cooldowns + pool-exhaustion no-op, **§5.2 half-capacity init law (N_init = 256 of 512; odd-N floor) + the REAL-RUN mitosis birth pin (fresh-model run, no hand edits, wave-A)**, P0/P2 real-probe wiring, ChaCha8 restore, RNG draw-table laws, **wave-C damage/replay units (trained-point CE law, ReplayStore cadence/F(d), P4 (i)/(ii)/P4-H — D-C1..C10)**, **§5.5 calibration units (nearest-rank percentile hand ref, degeneracy fallback, THZ0-echo layout laws, θ-source rows — D-D1..D-D10)**, **Annex C: TrackCtx::reset law (adaptive zeroed / fixed B,G kept), the 786,432-trace memory coverage law, the §4.3 zero-point no-draw quirk (D-A16)**, **wave-G2 §6.5 cost-row units (MFLOPs d=512 anchors 2.0972/12.06 bit-pinned, the d=4096 column + ×36/×8/×40 factors, bytes/param rows, the full cost_rows law) — D-G2a..D-G2f**, **wave-H1 §4.7 ladder units (src/ladder.rs 11 + src/train.rs 5: the §4.2 α-re-derivation law exact, the R1→R2 TWN-on-dequantized-int8 no-scale-inheritance law, the RTNE(dequant) revert golden, the G-CE budget boundary via ce_within_budget, the stuck-frac ≥1%-block/<1%-promote arms, the parity promote + the D-VH-5 refusal, the realized-revert arm, the R0-bottom restart class, the window/top-rung hygiene, the weight_stable coupling shape, the driver wiring/counters, the shared-interrupt-site reset law, the single-window stuck equality, the forced-R1 in-run refusal, the WLAD roundtrip + warm-resume continuation, the §4.4 coupling blocked/satisfied arms, the revert-precedes-gating order — D-VH-1..14)**, **wave-H2 §5.4 young-matter units (src/young.rs 8 — D-VY-1..13)**, **wave-L §gpu dispatch units (src/gpu/mod.rs 2: the D-L-2 slot-pairing + dims domain, the D-L-3 cache-source law — D-L-1..5)** |

| `cli_exit_codes.rs` | 13 | exit 1/2/3 mapping, η_out ≤ 100 law, P0 non-vacuity + vacuous→exit-3, `vram` audited totals, V-B CPU train exit-0, V-B GPU refusal exit-1, V-B gates/damage refusal exit-1 |
| `eval_restore.rs` | 2 | snapshot/restore bit-identical continuation; interleaved eval leaves the online stream untouched |
| `gen_utf8.rs` | 2 | UTF-8 mask never emits torn sequences; cold bootstrap + greedy determinism |
| `gpu_batched_stream.rs` (G-T13) | 8 | three-way batch 0/1/16 stream equivalence (bit-exact), boundary clamping with zero structural events, eval pauses across batch positions, checkpoint cursor-reseat continuation, fresh-promotion K0 row law, batch sweep final-byte identity, the G-T13 perf sweep artifact, **the stream-ceiling hard law panic + lawful near-ceiling roundtrips** |
| `gpu_closeout.rs` | 8 | CLI `--backend gpu` end-to-end smoke, exit-2 no-adapter message, savefile-through-GPU structure + byte law, eval pause/restore through the GPU, structural event CPU-applied Q-codes bit-equal, int8-state step lockstep, C2 perf pair, R1 zero-slab transition draw law |
| `gpu_codegen.rs` | 13 (12 + 1 wave-L) | every WGSL entry point compiles; golden-window/packing RNG laws; SR-f16 GPU bit-exactness (4096-value + edge classes); f16/e4m3 GPU codec tables vs host; parity tanh ≤ 2 ulp; sigmoid/softcap-Jacobian spots; **+1 wave-L: the D-L-2 dispatch-record/WGSL-text lockstep pin (the host records == engine.wgsl's own @workgroup_size per entry, adapterless)** |
| `gpu_drift_trace.rs` | 2 | 64-step n=512 R0 drift trace; r1-int8-weights + int8-state trace with bounded CE walk |
| `gpu_engine_parity.rs` | 5 | one-step CPU-vs-GPU parity (n=16, R0/SR/softcap), 8-step GPU determinism bit-identical, fp16-state draw lockstep + e_state, RNG draw lockstep fp32, load/restore roundtrip |
| `gpu_ladder_climb.rs` | 2 | full R_gate ladder climb fp32→FP16+SR through the live GPU scheduler at n=512; mandatory revert restores posture bytes |
| `gpu_rung_parity.rs` | 4 | R1 one-step byte parity; R1 four-step residual band; R2/TWN step-1 bit-exact + zero draws; R1 sync load roundtrip |
| `ci_gpu_gate.rs` | 3 | TEEN6_REQUIRE_GPU canary; 4-site structural audit of the hard gate; release-profile perf pair (both backends, n=512 + n=32) |
| `reference_loop.rs` | 3 | §3.5 loop-order equivalence vs a hand-rolled reference; bit-identical two-run trace; learning moves CE below uniform |
| `savefile_roundtrip.rs` | 7 | bit-exact roundtrip (codes, trackers, RNG ids), moments-not-persisted, bad-magic + corrupt-checksum rejection (CLI exit 3), tracker-section bit identity, non-default eval_shift roundtrip, **the §5.5 calibrated-θ `THZ0` echo §A.2 roundtrip + absence-byte law (wave-D)** |
| `vb_variant.rs` | 10 | §3.4 V-B law pins: S₀=0 one-step hand reference (S₁ = k̃⊗v, f16 exact), delta-rule contraction (‖S‖ stabilizes, readout aligns with the stored value, CE beats ≈uniform), transition spectral radius ≤ 1 (power-iteration ‖G‖₂ over 64 random draws), training smoke (CE < H1+0.5, W_out moved, state matter changes, wb_writes includes the N² sweep), P0 two-run bit identity (CE bits + state codes), savefile [10] roundtrip (vb flag + s_q bits + s_state dequant bits + loaded-state forward bit identity), held-out protocol non-vacuity (8 KiB > 2^12 burn-in) + burn-in NaN law, greedy generation determinism + UTF-8 mask law, [NEW-default] constants + decay-band (0.6065, 1) over all 256 bytes, fixed-projection purity/distinctness, gates/damage refusals live in `cli_exit_codes.rs` |
| `annexc_tracks.rs` | 27 | Annex C law pins: mutual-exclusion CLI refusal (exit 1 + greppable), track-off bit-identity against the pre-refactor golden (engine 3-step CE bits + matter/state/adam digests + the full train-stream mean/last/final-4/wb row) + the wrapper==impl(None) identity, eprop 2-unit trace hand reference (ψ asymmetry + one-hot src + recurrent h_prev law + bias traces), B sparse-binary shape (exactly 2 nonzero/row, ±1) + determinism/seed-distinctness + sparse==dense row product, the EXACT three-factor pipeline (traces + all 5 core spans' realized codes vs an Adam-twin fed +L·ε̄), FORCE first-step e⁺ identity (exact bits), diagonal-P rank-1 manual twin + the zero-init W_out mirror law + the b_out §3.3-path single-step identity, DECOLL G frozen across 100 live steps + the e^G-fed core (≠ W_outᵀ) with the readout codes == the §3.3 twin, AdaMax two-step hand reference + readout-only swap (cores equal across arms), eprop/decoll/force(+dt)/adamax end-to-end smokes with two-run bit identity, gpu/gates/damage refusals, CLI savefile roundtrip + gen/eval on a track-trained run |
| `damage_replay.rs` | 2 | wave-C CLI end-to-end: the `damage` verb over the TRAINED model (32 event rows, finite trained-point means, never NaN), F(0) bit law + the §6.3 F(d) table rows + per-row population disclosure, the four P4 rows in `gates --gate p4` |
| `cli_knobs.rs` | 15 | wave G1 (the §7 knob table): per-flag §7 laws (`--config` preset governance + explicit-beats-preset, `--matter-run` R0-logged/R1-R2-refused — the R1/R2 refusal reason refreshed wave-H2 to name the EXISTING H1 driver, the `--young-matter` R0-vacuous refusal in its D-VY-1 wording, `--warmup/--age-min/--k-split/--k-prune/--cooldown-tokens` growth thresholds, `--save-every` snapshots, `--freq-lr` Zipf law, train `--load` warm resume + reset knobs, `--gen-seed` XOR chain, the `-d` alias) + **the STEP-0 no-default-change proof: the flagless train/gen runs are byte-identical to the pre-wave-G1 hard-coded reference row (incl. the lib instrument bits `0x3f94a9ac`)** + **the wave-H1 STEP-0 savefile-hash form (the pre-edit artifact 60,908 B / 0x39818b7f)** |
| `cli_young.rs` | 7 | wave H2 (§5.4): the D-VY-11 route-scope refusals (V-B/GPU via the young flag — the exact wrapped LADDER/YOUNG messages), the gates/damage/calibrate train-session-scope refusals, the D-VY-10 resume law (the flagless young-load refusal exit 1 + the unarmed file's lawful flagless resume), the YNGM savefile roundtrip (maturity bits + fine-rung tensors byte-exact + the additive-tail shape), the forced-R1 armed real run (exit 0 + the arm log + the persisted armed posture), the gen dispatch liveness (a young-row rewrite moves the gen walk's state evolution — the D-VY-13 read law) |
| `behavior_programs.rs` | 9 | wave G2 (§6.5 cost rows + P3 revival + the behavior programs): **§5.3 pruning law** (all-four-conjuncts deactivate, one-conjunct survival per arm, K_prune cap, tracker/row/bias-clear invariants, **prune-before-mitosis same-tick freed-slot reuse**), **§5.3 synaptogenesis** (+0.01 top-K_syn links + θ_syn filter over the birth's outgoing column — the wave-A birth pin's complement), **§6.2 sustained escape** (the completing-3-run minimality from the escape point + the §6.4 P1 **AT-ESCAPE-TICK** ‖W_out‖₁ read — D-G2a, the golden 32-byte-cycle fixture) with a non-escaping control, **the P3 revival** (§6.4 predicate well-formed; (iii) measured-peak honestly NOT-DECIDABLE on this harness — never a fake pass; the ±2 % band edges 9,100,942 … 9,472,410 enforced; the θ sentence preserved), **the §6.5 cost rows** (spec-pinned MFLOPs anchors **2.0972 / 12.06** bit-pinned; the d = 4096 column 75.5/412.2 + the ×36/×8/×40 factors cross-pinned; bytes/param storage 2.0 at R0; the MEASURED denominators; VRAM computed 9,286,676 + the published band + the honest un-measured-peak disclosure), the `vram` verb's additive `cost …` block, the `gates --gate p3` report row, and the wave-G1 report-shape continuation law (cost fields additive, legacy fields untouched) |
| `calib_cli.rs` | 12 | §5.5 CLI (wave-D + the wave-I D-D11 config-fidelity law): `calibrate` θ rows + degenerate fallback row (re-dressed at §7 config #1 — the pre-D nh-8 posture IS a non-#1 refusal arm under D-D11), `--struct-theta` reproduce gate (cold / uncalibrated / mismatch / the RETIRED single-value form all refused exit 1 — D-D7), loaded-echo priority (exercised lib-side, D-D9), bit-identical calibration reruns, **D-D11: the STEP-0 byte-identity gold (the `--config first` AND the default-path calibrate stdout = the pre-wave-I capture rows + the ONE additive echo line; both pre-I golds were FNV-equal), the non-#1 refusal arm with the exact fix command (exit-first, no walk), the parse-class/CLI-priority/struct-theta order law, the #1 default ≡ --config first row equality** |
| `parser_honesty.rs` | 10 | wave-E flag governance: unknown-flag exit 1 NAMING the flag on every verb, missing-value class (flag-shaped/empty value slots), negative-number tolerance, the §A.1 `--force-rung` law (r1/r0 cold-train accept + interrupt line + report rows + R1-start VRAM table + R0 ≡ default byte identity, vb/gpu route refusals), ReplayStore live-API law; **the gates/calibrate `--force-rung`-knownness arm honestly re-dressed under D-D11 (the interrupt line still logs — the flag stays KNOWN — and the walk refusals as non-#1)** |
| `cli_ladder.rs` | 5 | wave H1 (§4.7): **the STEP-0 savefile-hash + report-row no-default-change proof (the pre-edit binary's artifact: 60,908 B, FNV-1a 0x39818b7f — the D-VH-9 no-tail compat law)**; the two EXACT ladder-scope route refusals (V-B, quoting §3.4/§2.3-row-4 "R0 only"; GPU, quoting GPU_PORT_CONTRACT §5) via a loaded R1 rung savefile; the D-VH-8 CLI-priority × loaded-rung mismatch refusal; the CPU-route R1 warm resume (train --load + gen walk on the R1 codes) |
| `p5_compare.rs` | 5 | wave I (§6.4 P5 research harness, src/p5.rs D-P5-1..3): the byte-identical two-invocation determinism law (the ONE filtered machine row = `measured wall:`), the delta row + parseable CE columns, the arm-F fixed-size shape (zero births/prunes/noops/tick-rows; end-N = N_max) vs arm-M's full T_evo cadence rows + the arms' IDENTICAL eval-tick counts (the shared §6.2 law), the exact D-P5-3 refusal wording set (gpu/vb/×4-track/young-matter/gates-damage/save-load-save-every + the tokens/T_evo floor + the unknown-flag audit class), the PINNED D-P5-2 defaults row + the preset echo ordering, the knobs-flow law (seed and tokens consumed in BOTH arms), the open-growth law (arm M births under --warmup 1 --age-min 1 while arm F stays fixed) |
| `vram_probe.rs` | 4 | wave K (the measured-VRAM-peak instrument, src/vram_probe.rs D-K-1..D-K-5): the available-arm hardware-executed pin (the opt-in `vram --vram-sample` measured session on the real adapter — the additive row's byte shape, the mechanism name, the band edges, the lawful verdict strings, plausibility-pinned peak), the DEFAULT-path no-row law (D-K-5: knob absent ⇒ NO measured row, never a fake number), the band-verdict mapping at the exact audited edges (lib twin), and the train-route cadence law (D-K-4: the opt-in report field exists / the default is None + the sampler's bit-stream-neutrality proven bitwise over the paired runs' CE series) |
| `zz_wavel_step0_probe.rs` | 1 | wave L (the STEP-0 latch, tests/zz_wavel_step0_probe.rs D-L-1): the ONE latch/byte-identity test — the PRE-edit binary parks `target/waveL_step0_before.txt` (never rewritten) with three deterministic lanes (the flagless default train transcript; the p5-compare two-arm digest with the machine row excluded; the GPU two-route driver digest — deferred ≡ batched bits asserted in-process), every later run re-captures and asserts BYTE-EQUALITY — the wave-L OPT caches proven byte-invisible |
| `zz_wavel_dispatch_probe.rs` | 0 | wave L's retired [temp] measurement probe (the comment-stub class): the ONE honest instrumentation pass produced `target/waveL_dispatch_probe.txt` (the D-L-4 decomposition; the [temp] src edits fully reverted before delivery) |
| `smoke_train.rs` | 1 | the §6.2 smoke demonstration run (CE below the uniform reference) |

**Disclosed: five 0-test placeholder targets exist** — `tests/a_probe_scratch.rs`,
`tests/probe_scratch.rs`, `tests/g1_baseline_capture.rs`, `tests/zz_golden_probe.rs` and
`tests/zz_wavel_dispatch_probe.rs` are
valid-but-empty integration targets (Phase-B1 comment stubs, kept because no tool existed to
delete a Cargo test target cleanly; `zz_golden_probe.rs` is the Annex C round's retired
golden-capture probe, whose captured values live hard-coded in `tests/annexc_tracks.rs`;
`g1_baseline_capture.rs` is the wave-G1/wave-I STEP-0 capture probe, reverted to a
provenance stub after its pins landed — the wave-I capture transcripts park at
`target/step0_calibrate_golden.txt` (the pre-I binary's calibrate goldens, both
invocations stdout-FNV 4044715167) and `target/step0_calibrate_golden_4k.txt`, values
hard-coded in `tests/calib_cli.rs`) — and `zz_wavel_dispatch_probe.rs` is wave-L's
retired [temp] dispatch-decomposition probe (its transcript
`target/waveL_dispatch_probe.txt` is quoted into BUILD_NOTES §10b; the [temp] src
instrument fully reverted) plus wave-F's `tests/docs_consistency.rs` (3 pins on the
doc artifacts). The three G-era placeholders contribute 0 tests and are honest dead weight,
not hidden coverage.

## 10. Documentation pointers

| File | Role |
|---|---|
| `spec_v_6_0.md` | **The binding specification** (TEEN-UTF8 v6.0; the law this crate implements, incl. Annex A CLI/savefile/GPU contracts and §7 configs). Older revisions `spec_v_1_0.md` … `spec_v_5_1.md` document the lineage. |
| `paper.md` | The research verdict the spec instantiates: online learning on byte streams, quantization-while-learning, tokenization deferred (with source-verification markers [V]/[N]/[M]). |
| `GPU_PORT_CONTRACT.md` | The binding GPU port contract: buffer/layout law, RNG-draw law, codec laws, kernel list, parity contract (G-T1…T13), close-out state, the G-T13 batched-stream addendum + stream-ceiling law. |
| `BUILD_NOTES.md` | The per-finding build/repair log: adversarial-review rounds, every repair with its pin, deviations registry, the R-T1…R-T4 rounds, the G-T13 round, smoke rows, test inventory. |
| `shakespeare.txt` | Sample corpus (~5.3 MiB) for the quickstart. |

## 11. Remaining limits

Honest accounting; each item is verifiable in the repo:

1. **V-B (RWKV-7 delta-rule, §3.4) is implemented CPU-side** under documented scoping: train/gen/eval
   only (gates/damage refuse), no GPU route, no §5 structural machinery and no R_gate state ladder (S_t
   lives at a fixed f16+SR posture — the audited N²·2 B VRAM row; in VB mode the P2 per-step write
   count is param_count + N², the state sweep joined the weight sweep), ξ/α/ρ/LN parameters fixed at
   [NEW-default] constants (1.0 / 0.5 / 0.1 / γ=1, β=0, ε=1e−5) rather than learned, and W_hh/W_hha
   receive zero gradients in VB mode (they still walk the Adam spans and writeback sweep).
2. **Annex C learning tracks are implemented (CPU-path, opt-in, per-session)** under
   documented scoping: `--track-eprop` / `--track-force` / `--track-decoll` exist as CLI
   flags (spec Annex C; `src/annexc.rs` holds the per-session state + a full
   deviations/interpretations registry, `src/engine.rs` the track seams, `--force-dt`/`--track-decoll-adamax` the sub-knobs). Scoping mirrors item 1: **CPU-path only** (`train
   --backend gpu` + any track flag → exit 1), gates/damage refuse the flags (exit 1),
   eprop ⊕ decoll mutually exclusive (exit 1), track state never quantized/never
   persisted (B/G rebuild deterministically from the seed; `--force-dt` defaults 1), and
   the C.2 **untested-design honesty note** (FORCE-on-softmax-categorical-LM) is printed
   as a one-time stderr line whenever `--track-force` is armed — the spec's own
   mandatory sentence. The default run (no flags) is bit-identical to the pre-Annex-C
   binary (golden-pinned).
3. **No CI runner is wired** (no `.github/`). The delivered substitute is the `TEEN6_REQUIRE_GPU=1`
   env hard gate + canary + 4-site structural audit (§5 above). Any runner wiring is future work.
4. **A real structural event through the batched GPU route is untested**: the G-T13 boundary-clamping
   pin exercises the full clamping/boundary machinery with **zero** events firing (in-budget fixtures
   cannot reach the warm-up threshold), and G-T12 pins the CPU-applied event path at the primitive
   route only. The batched repack+reseat path at a REAL firing event is a documented residual.
   (Post-wave-A the CPU real-run birth path is pinned — see §9's `real_run_mitosis_…` pin — but the
   GPU-batched route's real-event coverage still stands as this residual.)
5. **The GPU stream ceiling caps run length**: config-#1 GPU runs cannot exceed ≈ 4.7k tokens of stream
   (u32 device addressing, hard law, remedy-naming panic). Long runs must use `--backend cpu` or be
   split via savefile checkpoints.
6. **GPU throughput is ≈ 0.36× CPU at config-#1** (opt-level-2, §7 numbers): the wall is the per-row
   33-kernel serial device chain (wave-L's measured decomposition corrected the earlier
   host-dispatch-loop reading — BUILD_NOTES §10b D-L-4); until kernel-graph fusion lands (wave-L's
   registered wave-L2 plan, contract-amendment precondition — D-L-5), the GPU backend's honest value
   here is bit-exactness parity and hardware pinning, not speed.
7. **Four 0-test placeholder targets** (`a_probe_scratch.rs`, `probe_scratch.rs`,
   `zz_golden_probe.rs`, wave-L's retired `zz_wavel_dispatch_probe.rs`) remain in the test tree
   (disclosed in §9).
8. **Spec §4.7 R_gate window at the default cadence** (the 2^18-token default `max_tokens` stream): the
   ladder-climb end-to-end at the full default stream length is exercised by pins at reduced n/geometry
   (`gpu_ladder_climb.rs` runs n=512 with a scripted fixture), while the full 2^18-token default-cadence
   run remains beyond the measurement budget (documented in BUILD_NOTES residuals).
9. **libm-vs-naga transcendental residual**: GPU non-bit-pinned paths carry a documented single-ulp
   bounded parity residual (amplified through the coarse R1 int8 lattice into a bounded CE walk; the
   draw lockstep itself stays exact — pinned). Post-wave-B re-measurement (2026-12-22, RX 9070 XT,
   dev profile, full-grid runs): tanh parity **max 2 ulp** (8 194-point |x| ≤ 8 grid,
   `gt6_parity_tanh_grid_2ulp` at its ≤ 2-ulp bar — max at the |x| = 0.365 grid-edge crossover
   point, zero points beyond 2 ulp), sigmoid **max rel 9.48e-7** (8 194-point [-20, 20] grid,
   `gt6_sigmoid_rel_1e6` at its ≤ 1e-6 bar), fp16-state e_state EMA relative diff **9.06e-5**
   (`int8_state_pin`, ≤ 1e-4 bar), int8-state **0** (bit-equal host EMAs). **Wave-J addendum
   (2026-12-23)**: the §A.3 identity-multiply calibration probe landed (D-J-1, `tests/gpu_calib.rs`
   + `./target/gpu_calib_probe.txt`) — the kernel constants are now MEASURED per compilation unit
   (tanh worst 2 ULP with the ±1.0 identity drives BIT-EXACT, sigmoid gate-window ≤ 2 ULP, sigmoid
   deep-negative-tail rel 1.23e-6 ≤ 1e-5), and the R1 CE residual outside the 2e-3 budget is
   REGISTERED with its causal isolation (D-J-5, `./target/gpu_dj5_isolation.txt`): two channels of
   one root cause (the per-unit ≤ 2-ulp forward band; the fresh-value int8 tie-flip walk, whose
   longer-window amplification instances set the 2e-2 band) — the walk-band 2e-2 figure is the
   CEILING, the short-window measurement being 1.13e-7; not deterministically closable without
   bit-identical fresh values in-kernel (the A.3 pin-structure violation). Also wave-J: the
   dynamic-offset const-assert (D-J-2, the adapter's min alignment MEASURED 32 B) and the FMA
   audit table (D-J-3, engine.wgsl header) — see GPU_PORT_CONTRACT §10.
10. **Revert/calibration seams without a live trigger fixture**: the mandatory-revert law is pinned
    (ladder climb + byte-exact posture restore) and the G-CE-triggered seam exists, but no dedicated
    fixture drives a revert *via a CE spike during a live GPU run*; likewise §6.3 replay-based F(d)
    estimation and §5.5 theta calibration are not exercised end-to-end (documented in BUILD_NOTES
    residuals).
11. **The §4.7 weight-ladder (wave H1) is CPU-V-A-only**: the driver lives on the CPU V-A train
    route; the V-B/GPU routes carry scope refusals (src/ladder.rs LADDER_SCOPE_* messages, pinned)
    and no driver. The R1→R2 climb requires the IN-RUN R0 ablation reference (a run that starts at
    R1 — forced or loaded without an in-run reference — refuses the climb loudly, "not decidable
    in-run"); the carried references persist only with a realized §4.7 WLAD savefile tail (a
    no-event resume restarts the ladder window conservatively); and no default-config run byte
    changes anywhere while a run cannot reach the 16-tick gate (the wave-H1 STEP-0 savefile-hash +
    report-row pins prove it). The GPU-side ladder machinery (a device-side weight repack at a
    live gate) remains out of scope — the GPU fixes matter at its construction rung (contract §5).
12. **The §5.4 young-matter machinery (wave H2) is CPU-V-A-only; the §6.4 P5 research
    harness IS BUILT (wave I, `p5-compare`, src/p5.rs D-P5-1..3)**: the consumed §5.4
    law ships (src/young.rs, D-VY-1..13 — the per-unit rung
    dispatch at every dequantize/SR-writeback site, maturation, mitosis born-young, the ladder
    double-move, the YNGM tail); the V-B/GPU routes and gates/damage/calibrate carry scope
    refusals (D-VY-11, pinned). The P5 comparison runs as the flagged, un-gated
    `p5-compare` research verb (the fixed-size arm = N_init N_max with the structural
    machinery fully disabled — the D-P5-1 operationalization; defaults pinned, CPU V-A
    only, the young-matter refusal wording registered, the run ephemeral — no savefile
    tails). The harness IS the mitosis-growth-vs-fixed-size research run the §6.4 table
    names; it is NOT a gate and emits no gate rows. The armed engine's
    second full-shape young copy is an ADDITIVE VRAM cost disclosed outside the audited
    flag-off `vram_table_bytes` table (D-VY-3a — the table and every pin unchanged); the
    armed run's maturation log rides the structural-tick cadence (no separate sub-tick
    instrument); and a young savefile loaded WITHOUT the flag is refused exit 1 (the
    CLI-priority restatement law, D-VY-10) rather than auto-armed.
13. **The §5.5 calibration walk is config-locked to §7 config #1 (wave I, D-D11)**:
    a non-#1 effective calibrate config is refused exit 1 with the exact fix command
    named (the §5.5 "with §7 config #1 exactly" law as a loud gate). Honest residual
    of the preregistered protocol: the walk at TRUE config #1 costs the nh-512
    geometry (the wave-D nh-8 CLI tests became config-#1 walks or refusal arms —
    the per-test budgets grew accordingly, disclosed per pin), and C_cal stays
    min(2^20, corpus−1) (a shorter corpus keeps the protocol shape with the D-D1
    shortfall disclosure — never a fake 2^20 claim).
14. **The p5-compare comparison is a PRINTED research table, not an analysis engine**:
    the delta row is a plain M-minus-F arithmetic of the two runs' own instruments
    (f32, no statistical treatment), the wall row is a machine-dependent measured row
    (excluded from the byte-pinned stdout), and the harness leaves NO artifact (no
    savefile, no log file — the run log lives in the returned P5Arm structs, visible
    only to lib callers; the CLI shows the stdout render only). Interpretation of the
    ΔCE direction/strength is the researcher's job — the harness only prints the
    comparison honestly (the D-P5-2/D-P5-3 posture).
15. **The wave-K measured-VRAM instrument is OPT-IN and NOT a default-path
    measurement** (D-K-1..5, src/vram_probe.rs): the fdinfo sampler runs only behind
    `--vram-sample` / `TEEN6_VRAM_SAMPLE=1` (the CLI composes flag ∨ env and passes
    the decision explicitly — a lib surface never reads the env), its measured DELTA
    peak rides the D-K-2 delta law (the raw fdinfo residency includes ~192 MiB of
    wgpu-allocator block reservation + driver overhead — MEASURED, hence the
    measured 223,715,328 B delta peak at config #1 vs the 9,286,676 B computed
    table = "OUT OF BAND (ABOVE)" verdict, which is the HONEST reading of the
    overhead-inclusive measurement, never a fake within-band pass), and a host
    without the fdinfo surface (or a default-path run) keeps D-G2f's honest
    NOT-DECIDABLE arm unchanged (the STEP-0 latch pair proves the default path
    byte-identical). The cross-node residual (other amdgpu GPUs' fds of the same
    process enter the summed residency as a measured constant) is disclosed in
    D-K-1. GPU_PORT_CONTRACT is untouched (no bit-stream/dispatch change).
16. **Wave-K measured facts are artifacts, not code** (the gpu_dj5_isolation
    precedent): `target/wavek_k1_k3_probe.txt` + `target/wavek_gpu_fdinfo_probe.txt`
    park the host-capability probe + the wgpu-30 non-exposure measurement; the
    D-K-3 finding (the public `wgpu::Device` exposes no VRAM/memory-budget query;
    `memory_budget`/`VK_EXT_memory_budget` live only inside wgpu-hal's vulkan/dx12
    backends) is quoted in BUILD_NOTES §10 with the measured numbers.

## 12. Project history and verification method

The crate was built against the binding spec through iterative phases and then subjected to **adversarial
review**: a full review round (7 blockers / 8 majors / 6 minors — all re-verified against the tree, none
rejected, all fixed with regression pins), a second acceptance round (5 findings), a GPU review repair
wave, and the R-T1…R-T4 + G-T13 verification rounds. The verification method is deliberate: **every pin
that claims hardware status was executed on the real adapter** (AMD Radeon RX 9070 XT, RADV GFX1201,
Vulkan), vacuity guards are built into the tests themselves (different-seed falsifiers, non-NaN
requirements, fixture-size laws so gates cannot pass emptily), and measurements carry their build-profile
label — the project's history includes a documented measurement-poisoning incident (a cross-profile
performance comparison), and the labeling discipline in §7 exists so it can never recur. The measurement
instrument (a temporary `[profile.dev] opt-level=2`) was reverted after use; the shipped tree keeps the
stock profiles with release at opt-level 2.

<!-- ENDOF README -->