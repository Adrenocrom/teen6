# BUILD_NOTES.md — teen6 engineering notes

This file is the crate's per-finding engineering log: what the build expects, every
repair with its pin, the deviations/interpretations registries, the verification
rounds (Phase C2 GPU close-out, the GPU review repair wave, R-T1…R-T4, G-T13), the
smoke/perf evidence rows and the test inventory. It exists because ~20 source and
doc files cite it by name — from `src/matter.rs` ("deviation D-twn, BUILD_NOTES")
to `README.md` §9/§10 and `GPU_PORT_CONTRACT.md` §0/§4/§6/§8 — and because
`tests/cli_exit_codes.rs::exit_train_bad_eta_is_1` uses THIS file as the `train
--source` corpus for the η-validation pin (§A.1: the source must exist and be ≥ 4 KiB
so that exit 1 is the *eta* verdict, not the missing-source or too-small-corpus
verdict). Wave F of task.md restored it; `tests/docs_consistency.rs` now pins its
consistency duties (see §12).

The hierarchy of law, for the avoidance of doubt:

- `spec_v_6_0.md` is the binding specification (§3–§8 the model, Annex A the
  CLI/savefile/GPU contracts, §7 the configs).
- `README.md` is the user-facing description (and, per the standing task.md process
  law, README over-states; audit claims against source and pins).
- `GPU_PORT_CONTRACT.md` is the binding contract for the WGSL backend (G-T1…G-T13).
- `task.md` is the completion backlog with the per-wave ledger.
- `BUILD_NOTES.md` (this file) is the *log*: where the decisions were made visible
  when nothing else could carry them. Where this file and the code disagree, the
  code + its pin win and this file is to be corrected — never padded to match.

## 1. Build, run, verify

- **The gate law**: `TEEN6_REQUIRE_GPU=1 cargo test`. Without the env var the GPU
  pins skip gracefully (adapterless environments must stay usable — contract §0/§5
  skip law); with it, every GPU skip becomes a hard failure. This is the delivered
  CI substitute (`tests/ci_gpu_gate.rs`: canary `rt4_require_gpu_env_canary_pin-
  executes_under_env` + the 4-site structural audit
  `rt4_require_gpu_gate_present_in_all_skip_helpers`); no CI runner is wired
  (no `.github/`).
- **Hardware**: every GPU pin quoted in this file was executed on the AMD Radeon
  RX 9070 XT (RADV GFX1201) (Vulkan) adapter.
- **Suite counts at this writing**: 203/203 green post-wave-E (73 lib + 27
  annexc_tracks + 10 vb_variant + 13 cli_exit_codes + 10 parser_honesty + 9
  calib_cli + 2 damage_replay + 12 gpu_codegen + 8 gpu_closeout + 8
  gpu_batched_stream + 5 gpu_engine_parity + 4 gpu_rung_parity + 3 ci_gpu_gate +
  3 reference_loop + 7 savefile_roundtrip + 2 eval_restore + 2 gen_utf8 + 2
  gpu_drift_trace + 2 gpu_ladder_climb + 1 smoke_train — the components add to
  exactly 203), plus wave-F additions in `tests/docs_consistency.rs` (3 pins;
  the η pin is strengthened in place, no new test). Wave F ran the full gate;
  the measured post-wave-F counts are recorded in §10 and in task.md.
- **Lint baseline**: exactly 9 pre-existing benign lib warnings. Waves C/D/E
  restored the count to 9 (a wave-C rewiring removed one, a wave-D test initializer
  re-added the class); every wave is held at zero new warnings — the standing bar.
- **Determinism / P0 law**: the CPU reference is the single source of numeric
  truth, ChaCha8-seeded, no wall-clock, no float atomics on the GPU side; two runs
  from the same seed must be bit-identical (pinned per driver). `gates --gate p0`
  may only PASS when at least one non-NaN tick pair is compared (an explicit
  vacuous-P0 fixture exits 3 with a message — never a silent vacuous pass,
  `cli_exit_codes.rs::gates_p0_compares_at_least_one_non_nan_tick_pair` /
  `gates_p0_vacuous_fixture_exits_3_with_message`).

## 2. Test inventory (what README §9 points at)

The authoritative source of per-target counts is `cargo test` itself and the
`#[test]` inventory; the table below mirrors it (counts as of the wave-E suite,
203/203; wave F adds `docs_consistency.rs` — see §12):

| Target | Tests | Laws the pins enforce |
|---|---|---|
| lib (unit, `src/`) | 78 | f16 RTNE hand tables, fp8-e4m3 tables, SR unbiasedness/support/martingale laws, R1/R2 (int8 α, TWN) laws, state rung SR roundtrips + e_state, param-count + audited VRAM table pins (9,286,676 B strict; P3 band 9,100,942 … 9,472,410), R_gate transitions, d_out all-256 law, softcap Jacobian, H₁/H₂ laws, CE-window law, **§5.2 half-capacity init (N_init = 256 of 512 at config #1; odd-N floor — D-mask-init) + the real-run mitosis birth pin (wave A)**, ChaCha8 restore + draw-table laws, **§5.5 calibration (percentile hand ref, degeneracy fallback, echo layout, θ-source rows — D-D1..D-D10)**, Annex C units, **wave-C damage/replay units (trained-point CE law, ReplayStore cadence, P4 predicates — D-C1..C10)**, **wave-G2 §6.5 cost-row units (the d=512 MFLOPs anchors 2.0972/12.06 bit-pinned; the d=4096 column 75.5/412.2 + the ×36/×8/×40 footnote factors; bytes/param rows; the full cost_rows law — src/cost.rs D-G2a..D-G2f)** |
| annexc_tracks.rs | 27 | Annex C law pins incl. the track-off bit-identity golden (values live hard-coded in the file; captured by the retired zz_golden_probe), mutual-exclusion/gpu/damage refusals, AdaMax reference |
| vb_variant.rs | 10 | §3.4 V-B law pins (hand refs, contraction law, spectral radius, savefile [10], UTF-8 mask, held-out non-vacuity) |
| cli_exit_codes.rs | 13 | §A.1 exit-class mapping (0/1/2/3), η-core validation, η_out ≤ 100, P0 non-vacuity/vacuous exit-3, vram audited totals (918,272 params / 9,286,676 B strict), the V-B scope refusals |
| parser_honesty.rs | 10 | the wave-E flag-governance audit: unknown-flag exit 1 naming the flag on all 7 verbs, missing-value class, negative-number tolerance (D-E2), the `--force-rung` START-rung law incl. the R0 ≡ default byte-identity and the vb/gpu route refusals (D-E notes in the file header) |
| calib_cli.rs | 9 | §5.5 CLI: `calibrate` rows + degenerate fallback, `--struct-theta` reproduce gate (cold/uncalibrated/mismatch refused, the retired single-value form refused — D-D7), echo-priority arm exercised lib-side (D-D9), bit-identical calibration runs |
| damage_replay.rs | 2 | wave-C CLI end-to-end: 32 event rows, F(0) bit law + F(d) table, the four P4 rows |
| gpu_codegen.rs | 12 | every WGSL entry point compiles; RNG golden-window/packing laws; SR-f16 GPU bit-exactness; f16/e4m3 codec hand-tables through the kernels (G-T5); **parity tanh ≤ 2 ulp (wave-B restrengthened bar)**; sigmoid ≤ 1e-6 rel; softcap-Jacobian spots |
| gpu_closeout.rs | 8 | G-T9 CLI `--backend gpu` end-to-end + the exit-2 no-adapter message, G-T10 savefile-through-GPU + eval pause/restore, G-T12 structural event CPU-applied bit-equality, G-T11 int8-state lockstep, the C2 perf pair, the R1 zero-slab transition draw law, **int8_state_pin at its 1e-4 e_state bar (wave-B restrengthened)** |
| gpu_batched_stream.rs | 8 | G-T13: three-way batch 0/1/16 bit-equivalence, boundary clamping (zero events in-budget — the documented real-event residual), eval pauses across batch positions, cursor-reseat continuation, fresh-promotion K0 row law, the batch sweep, **the stream-ceiling hard law (panic + lawful near-ceiling roundtrip)** |
| gpu_engine_parity.rs | 5 | G-T2 one-step parity (n=16, R0/SR/softcap), G-T8 GPU-vs-GPU determinism (bit-identical), G-T11 fp16-state draw lockstep + e_state, the load/restore roundtrip |
| gpu_rung_parity.rs | 4 | R-T2: R1 one-step byte parity + step-1 CE ≤ 2e-3 abs; R1 four-step residual band; R2/TWN step-1 BIT-EXACT + the D-twn zero-draw law at every step; the sync-load roundtrip at the 2e-2 residual band |
| ci_gpu_gate.rs | 3 | R-T4: the TEEN6_REQUIRE_GPU canary, the 4-site gate audit, the release-profile perf pair (CPU/GPU n=512 + the n=32 pair) |

| gpu_drift_trace.rs | 2 | R-T1 = contract G-T7: the 64-step n=512 R0 drift trace (`gt7_drift_trace_n512_r0_fp32state_64_steps` — CE series ≤ 1e-3 abs, plateau law, checkpoint CE rel ≤ 1e-3) and the 32-step R1/int8 trace (`gt7_drift_trace_r1_int8weights_int8state_n512_32_steps` — draw-lockstep every step, step-1 parity ≤ 1e-6, bounded-chaos walk) — **the G-T7 gap is CLOSED; both arms execute on the hardware (§7 of this file)** |
| gpu_ladder_climb.rs | 2 | R-T3: the full R_gate ladder climb fp32→FP16+SR through the LIVE GPU scheduler at n=512; the mandatory-revert posture restore (post-revert byte law, post-climb parity at the G-T7-class bound) |
| reference_loop.rs | 3 | §3.5 loop-order equivalence vs an independently-written reference step; two-run bit identity; learning moves CE below the uniform ln 256 |
| savefile_roundtrip.rs | 7 | §A.2 roundtrip identity + moments-not-persisted + bad-magic/checksum exit 3 + tracker-section identity + non-default eval_shift + the §5.5 `THZ0` echo roundtrip (wave D; 6 pre-wave-D + 1) |
| eval_restore.rs | 2 | snapshot/restore bit-identical continuation; interleaved eval leaves the online stream untouched |
| gen_utf8.rs | 2 | UTF-8 continuation mask never emits torn sequences; cold bootstrap + greedy determinism |
| smoke_train.rs | 1 | the §6.2 smoke demonstration run (§4's row) — CE below the uniform reference on the deterministic fixture |
| cli_knobs.rs | 14 | wave G1: the §7 knob laws per flag + the STEP-0 no-default-change proof (the flagless train/gen report/generation rows are the pre-wave-G1 hard-coded reference bytes; the lib §0 bits pin incl. `0x3f94a9ac`) |
| behavior_programs.rs | 9 | wave G2: §5.3 pruning conjuncts/cap/invariants + the revolving door; §5.3 synaptogenesis +0.01 links + θ filter (the birth side rides wave-A's pins); §6.2 sustained-escape criterion + the §6.4 P1 AT-ESCAPE-TICK L1 (D-G2a; the golden 32-byte-cycle fixture, ~66 s) with a non-escaping control; the P3 revival well-formed + honest-unmeasurable pin; the §6.5 cost-row pins (anchors bit-pinned, measured rows plausibility-pinned); the vram/gates-p3 CLI surfaces; the wave-G1 report-shape continuation law |
| docs_consistency.rs | 3 | wave F: BUILD_NOTES.md must exist + cite every D- registry id (the anti-drift pin, §12); GPU_PORT_CONTRACT §8 must not carry a stale G-T7 "NOT BUILT"; the eta-validation message pin (CLI stderr class) |

Disclosed placeholders (unchanged since Phase B1): `tests/a_probe_scratch.rs`,
`tests/probe_scratch.rs`, `tests/zz_golden_probe.rs` are valid-but-empty targets;
no delete tool existed and no Cargo wiring needs unwinding (see §11 file-tree note).

## 3. Smoke and perf evidence rows (quoted from ./target)

The tests park exact stdout files in `./target` (a gitignored build dir) so this
log can quote them verbatim without committing volatile numbers:

- `target/smoke_stdout.txt` — from `smoke_train.rs` (`--hidden 32 --slab 8
  --max-tokens 12288 --seed 42` on the 64 KiB cycle32 fixture):
  ```
  online CE (mean, nats): 0.806335
  online CE (last 1024 tokens, nats): 0.001159
  online CE (final 4 eval ticks, nats): 0.166970
  H1 = 3.465734  H2 = 3.465734 (held-out nats)
  H1-escape (sustained): true
  P1: PASS | escape: true @ 7168 tokens (2^21-guard: true); ||W_out||_1 = 33221.765625
  growth: births=0 prunes=0 noops=0 state-rung=Fp32 ||W_out||1=33221.765625 stuck-frac=0.093990
  theta-source: interim (§5.5 calibrated protocol pending; θ_split=0.05 θ_prune=0.01)
  VRAM computed (config #1 table, nh=32 slab=8): 280820 B
  ```
  Note the `theta-source: interim` row — the wave-D θ-source disclosure lives in
  every run since wave D (D-D10).
- `target/wave_c_damage_evidence.txt`:
  `[wave-C damage] trained-point pre CE = 0.239280 nats < fresh random-init CE =
  3.742436 nats (256-token pre-window, nh=12, max_tokens=4096)` — wave C removed
  the fresh-untrained-model defect (D-C1/D-C2).
- `target/wave_c_p4_evidence.txt`:
  `[wave-C P4] trained-bench means (learning on, code-randomization): SR τ_rec =
  131072.000 tokens ≤ RN τ_rec = 131072.000 tokens (P4-H pass = true, nh=4,
  max_tokens=512)` — the 4-unit fixture pins the cap law (both arms at the τ cap;
  D-C9).
- `target/wave_c_replay_evidence.txt`: `segs=1 orig_mean(learn-on)=0.000000 nats …
  F learn-on = [+0.000000, +0.000000, +0.000002, …]` — the real F(d) signature on
  the 3-cycle fixture (learning resumes; learn-off ≈ 0; D-C7 disclosure rows).

Perf: the C2/R-T4/G-T13 rows are in §7. Every perf number here carries its build
profile — the measurement-poisoning incident (a cross-profile comparison in the
project history) is the reason for the explicit profile labels.

## 4. Draw-lockstep law (the parity tests' consumed-draw derivation)

The `tests/gpu_engine_parity.rs` fixtures re-derive the step-1 consumed draw count
by RUNNING the step and reading `rng.true_draws()` (`cpu_d_key_count`) — the count
is never hard-coded in a test. The law being mirrored: the CPU ChaCha8 consumes
exactly `param_count(nh)` draws per learning step (§4.3 writeback: one per written
scalar, family order hv→ina→hh→hha→out rows r-ascending, j-ascending, then biases
core-b then b_out) plus `n` more when the state rung ≠ fp32 (state SR); at R2 the
matrix families consume ZERO extra draws under the batch law (D-twn), and a `0.0`
SR write consumes NO draw (§4.3 zero-point quirk, D-A16 — pre-existing, documented
here and in `src/annexc.rs`, never "fixed"). The GPU path's device window must
consume the exact same words per step — the lockstep assert at every R-T1 step is
the enforcement (a desync there is a draw-bookkeeping bug caught at its step).

## 5. GPU port (the contract §6 honest-scope duty)

What is GPU-resident vs CPU-resident: per-token engine step, RNG window
generation, SR writeback, state requantization, the batched-stream log replay and
the Adam moments live ON the device (moments never persisted, §A.2); init,
structural ticks (§5), R_gate scheduling, eval orchestration, savefile and the CLI
stay CPU-side. The Q-code/alpha buffers are buffer-authority on the GPU (the byte
streams are the savefile's own byte streams + the §1 layout pad rule; padding
bytes are layout-only, never compared, never savefiled).

Key documented decisions:

- **wgpu 30 ships as a NORMAL dependency, not feature-gated** (contract §0): an
  untested feature-gated path is the defect class this crate exists to avoid; the
  pre-port budget-cut wording ("behind the `gpu` feature") is retired with this
  note.
- **The limit law (contract §4's `measure, pick one`)**: chosen = RAISE the limit —
  `Gpu::try_new` raises `max_storage_buffers_per_shader_stage` to ≥ 16 and
  requests it (`src/gpu/mod.rs::try_new`); the 32-slot bind group stays one
  bind group. The dynamic-offset batched route rides wgpu CORE offsets on binding
  32 (no extra feature).
- **The RN rejection law**: v1 GPU path hard-rejects `rule == RN` with a clear
  error — the CLI default and all live paths are SR (contract §4 K8). RN stays a
  CPU-side P2 A/B instrument.
- **The f32-vs-f64 decomposition equivalence proofs** (contract §3): the SR
  f16-code kernel uses f32 decomposition of the CPU f64 form (|w|/δ exact in the
  normal binade; frac exact; the comparison carries); `rtne_u64` → `rtne_f32` on
  the scalar is equivalent because qf < 16 with ≤ 3 mantissa bits — the tie
  decision is identical; the proofs live in the shader headers.
- **The libm-vs-naga residual**: WGSL tanh/sigmoid are NOT parity-grade
  out-of-the-box; the crate ports the piecewise parity-tanh (0.35-crossover
  Taylor leg + exp-form, exact ±0/±1) and the stable two-sided sigmoid. The
  Phase-A2 refinement note (`codec.wgsl`): the exp-form `2/(1+exp(-2·x)) − 1` was
  replaced by the `e = exp(−2x)`, `(1−e)/(1+e)` shape in the crossover band — the
  numerator `1 − e` is Sterbenz-exact there, landing ≈ 1–2 ulp closer to libm
  tanhf; same contract form, lower measured ulp (max 2 ulp over the 8194-point
  grid, §7).
- **G-T13 batched stream**: the device-resident cursor `rb[271]`, the b_log row
  table, the folded RNG kernel, dynamic-offset uniforms, the RADV submission
  budget (≤ 16 passes/submission), the 272-word rb law and the stream-ceiling
  hard law (`ensure_stream_window`, release-on panic naming the remedy; the u32
  cursor add that would silently wrap is documented as a silent-corruption site in
  the WGSL rb-layout header, unreachable by construction under the law). Full
  notes: §9 below and `GPU_PORT_CONTRACT.md` §9.

## 6. Deviations & decisions — the MASTER INDEX

The in-code registries are AUTHORITATIVE: each D- id's home file carries the full
text and is where a contradiction is resolved. This index MUST be kept in sync
with them; the subset of ids grep-derivable from src/ + tests/ is enforced by
`tests/docs_consistency.rs` (§12) — a missing id in this file fails the build's
test suite. One line of law-summary per entry; the home files carry the detail.

Core-matter + engine registries:

- **D-alpha** — per-(row, slab) alpha slot stores ONE byte, an e4m3 (bias 7) code
  of max|w|/127 (saturating RTNE); a linear int8 alpha cannot hold the sub-unity
  scales §4.2 requires; the audited 1-byte-per-scale counts preserved exactly.
  (Homestead note: `src/matter.rs` header + `src/u.rs` cite it here; the int8
  STATE scale bytes ride the same e4m3 convention per `src/state_matter.rs`.)
- **D-twn** — R2/TWN writeback is governed by the §4.2 batch law per (row, slab)
  (Δ = 0.75·mean|w| per slab; α = mean|w| over nonzeros), which consumes ZERO RNG
  draws on the matrix families at R2 — the value-blind "band" is retired; the GPU
  K8b consumes stream words only through the K7c law-order prefix. Pins:
  `gpu_rung_parity.rs` R-T2 zero-draw law; `src/matter.rs` + `engine.wgsl` carry
  the note.
- **D-init** — the seeded small-input-row init `params.seed_input_rows(&mut sm,
  0.05)` is the [NEW-default] shared init law: IDENTICAL draw-chain order on the
  CPU trainer, the VB trainer and the GPU trainer seed (train.rs:215, vb.rs:774,
  gpu/train.rs:144 — the identical `0.05` law).
- **D-core-bias** — the core gradient path folds BOTH pre-activation gradients
  onto the shared core bias row (the per-path traces summed pre-fold); the WGSL
  kernel documents the identical fold (engine.wgsl "both pre-activations" law).
- **D-softcap-grad** — the §3.2 softcap Jacobian is a TRAINING-ONLY gradient-path
  law; generation never caps.
- **D-mask-init** — `src/model.rs` (wave A): `mask_h` inits to the FIRST
  ⌈nh/2⌉-of-half active units, i.e. §5.2 N_init = N_max/2 (integer floor for odd
  N_h); restores one full birth-wave of growth headroom; `src/train.rs` documents
  the headroom/counting laws (256 free at config #1; non-power instances).
- **D-struct-burn** — `src/engine.rs` (wave A): `structural_tick`'s empty-trigger
  early return once skipped the §5.1 per-tick age/cooldown burn (age frozen),
  making conjunct (3) of the mitosis law unreachable; fixed as fall-through —
  every warm tick burns, per the §5.1 cadence.
- **D-rgate-weights** — `src/r_gate.rs`: the weight rung is fixed at the §7
  config-#1 START rung for the shipped stream; the G-weight WINDOW requirement is
  implemented as the "zero unscheduled interrupts in the window" arm
  (r_gate_tick counter) + the same-rung constant assertion; at a single rung the
  "same rung for 16 ticks" conjunct is vacuous and its real content is the
  interrupt-free window. Reconciled with the wave-E CLI override in `src/cli.rs`
  (`--force-rung` sets the START rung; the mid-run §4.7 gated ladder remains the
  wave-G driver item).
- **D-rgate-gce-ref** — `src/r_gate.rs`: the G-CE pre-transition reference =
  the held-out CE at the FIRST tick of the candidate window (posture is fp32
  pre-gate, so the reference is honestly measured at the current ungated state
  rung).

Annex C registry — `src/annexc.rs` (the interpretations live in-code; tests
`tests/annexc_tracks.rs` consume them):

- **D-A1** — B/G seeding resolution: "deterministic reinit on load from the
  persisted seeded-RNG state" => the training-session XOR-seeded generators
  (B/G seed constants in the file); never persisted, rebuildable.
- **D-A2** — B topology draw order: row-ascending; per row two DISTINCT column
  indices and two draws of the signs (exactly 2 nonzeros/row).
- **D-A3** — C.1 trace span coverage: ONLY the 4 core weight tensors + the 2 bias
  paths (the 786,432-trace memory estimate excludes readout rows at n=512).
- **D-A4** — C.1 ψ asymmetry + bias: ψ implemented EXACTLY as the spec prints it;
  always-on src = 1 for the shared core bias.
- **D-A5** — single effective η: Δw = −η_core·L·ε̄ feeds the shared Adam group
  (the spec's separate LR phrasing collapses into the group arm).
- **D-A6** — trace precision: ε̄/P traces are fp32 (the spec's fp16-class,
  precision-critical trace form carried in fp32 storage).
- **D-A7** — C.2 RLS bypass-Adam reading: FORCE trains the linear W rows by RLS
  and BYPASSES Adam entirely there; readout stays the §3.3 Adam arm (b_out rides
  the bias pathway; the core spans are untouched by FORCE).
- **D-A8** — FORCE target: f_k = one-hot target component of y_{t+1}
  (the §3.2 surrogate).
- **D-A9** — FORCE α: α = n (hidden size), p_k(0) = 1/α (the spec's P(0) = I/α).
- **D-A10** — FORCE update order + cadence: per class the w step consumes the
  PRE-update error; `--force-dt` runs RLS every Δt-th token.
- **D-A11** — C.3 G generator: entries (next_f32_unit() − 0.5)·2·DECOLL_G_SIGMA,
  row-major 256 × n, FROZEN.
- **D-A12** — C.3 core fed gradient: fed_grad[c][j] = −e^G_c·P_j uniformly over
  ALL FOUR core spans; the shared bias folds 2·(−e^G) via the always-on src.
- **D-A13** — AdaMax substitution + scope: --track-decoll-adamax swaps ONLY the
  readout Adam group to AdaMax (published DECOLLE constants: lr 1e-9, β1 = 0,
  β2 = 0.95); cores stay on plain Adam.
- **D-A14** — interplay/scoping: --track-eprop ⊕ --track-decoll MUTUALLY
  EXCLUSIVE; any track flag × --backend gpu refused; gates/damage refuse tracks
  (train-session scope); tracks compose only via --track-force.
- **D-A15** — session scoping: TrackCtx constructed at run start by train_stream;
  reset zeroes only the ADAPTIVE state (fixed B/G survive).
- **D-A16** — the pre-existing §4.3 zero-point draw quirk (a 0.0 SR write consumes
  NO draw): documented, never changed (the wave-D §4.3 law restates it as the
  no-write-of-zero law; the pin lives in annexc_tests).

Wave-C damage/replay registry — `src/damage.rs`:

- **D-C1** — bench budget: §6.3 names NO token budget of its own; the bench
  trains on the driver's own max_tokens law (the trained model, once).
- **D-C2** — snapshot + Adam: the bench snapshots (params, exec) — the live
  end-of-run objects — and clones them per event; Adam m,v ride the §A.2 load
  posture (zero at the trained point; warmed by the pre-window walk).
- **D-C3** — pre-damage CE: the spike form's 256-token pre-window is adopted as
  the pre-damage CE (§6.3 names no pre-window length).
- **D-C4** — τ window: recovery window = W_eval = 2^eval_shift tokens
  (horizon-capped by the §6.3 cap 2^17; capped events count AT the cap — D-C9).
- **D-C5** — RNG wires: every walk draw consumes the crate's §4.3 ChaCha8,
  seeded from pure functions of (cfg.seed, role, segment, ladder slot); the
  shared event chain is seeded cfg.seed ^ 0xD4C0_3333; walk step indices continue
  the mid-stream timeline.
- **D-C6** — replay cadence: the bench trains WITH the driver's own scheduled
  eval pauses disabled (empty held-out) — no §6.2/R_gate arm rides the bench run;
  the §6.3 "sampled every 16 scheduled eval ticks" cadence is REPLICATED on the
  trained window instead.
- **D-C7** — F protocol: orig = the d=0 replay walk at the trained snapshot;
  F(d) = CE_d − CE_0 over the §6.3 ladder d ∈ {2^15..2^21}; distances beyond the
  stream collapse onto the deepest reachable checkpoint (disclosed per row).
- **D-C8** — arms: "Replays run twice" => learning-on AND learning-off;
  orig_ce = the learning-ON arm's d=0 row.
- **D-C9** — P4 aggregation: mean τ_rec and the (ii) ratio count capped events AT
  the cap (the shipped arm's drop-the-capped-rows bias is fixed); P4's rule axis
  is FIXED SR; the (ii) "quantized-matter+SR" arm rides the §4.4 STATE rung
  (FP16+SR posture).
- **D-C10** — real-model law: the trained exec may carry grown mask/tracker
  state; §6.3's quirks (R0 low-byte-odd; kill-most-used zeroes only W_hv) are
  SPEC LAW — confirmed, never "fixed".

Wave-D calibration registry — `src/calib.rs` (+ the train.rs/savefile/cli seams):

- **D-D1** — corpus stream: C_cal = the caller's stream's first min(2^20, len−1)
  tokens walked by the REAL trainer (learning on; `--calibrate-source` offers a
  dedicated corpus); warmup excluded per the §5.2 trigger boundary (t > 2^16).
- **D-D2** — statistic: per structural tick, the per-unit MAX of D_act over the
  tick's Exec (the per-tick collapse of the per-unit §5.1 quantity), recorded
  only for t > 2^16.
- **D-D3** — percentile rule: nearest-rank (sorted-ascending sample, index
  round((p/100)·(n−1)), saturating) — exact + bit-reproducible; θ_split := p99.9,
  θ_prune := p1.0.
- **D-D4** — noise floor: "the machine noise floor" := 64×f32::EPSILON (the
  concrete reading of §5.5); degeneracy = p99.9 < 10× that.
- **D-D5** — degenerate fallback θ source: the interim constants 0.05 / 0.01 +
  `degenerate = true` (recorded in the echo and the run log).
- **D-D6** — calibrated-θ echo: persisted in savefile section [1] as the optional
  trailing 28-byte "THZ0" block (θ pair + recorded n + degenerate + the raw
  percentiles); uncalibrated saves are BIT-IDENTICAL to the pre-wave-D layout
  (no savefile byte changes for a caller who never calibrates); truncated echo =
  corrupt → exit 3, never a silent partial-echo load.
- **D-D7** — --struct-theta retirement: the OLD ad-hoc θ_prune := θ_split/5
  single-value mode is REMOVED; the knob is REPRODUCE-ONLY — accepted exactly when
  it matches the f32 bits of the LOADED savefile's calibrated echo; cold/
  uncalibrated/mismatch ⇒ exit 1 with the §5.5 message (ad-hoc overrides are not
  a sanctioned mode).
- **D-D8** — P3+ enforcement point: "must be regenerated before a run that uses
  it" is enforced at the run's θ-source row + p3_backbone's θ-source check (the
  echo arms the run; corpus_len is derivable from source + seed, not carried).
- **D-D9** — echo priority without the knob: a loaded calibrated echo arms the
  run's θ EVEN WITHOUT --struct-theta (the CLI-priority pattern: the savefile
  beats the built-in default; logged once).
- **D-D10** — the θ-source log row: BOTH θ regimes log exactly ONE θ-source row
  per run ("theta-source: interim|calibrated (…)") — the honest provenance line
  you see in §3's smoke row.

Wave-E parser-honesty notes (the registry lives at the pins):

- **D-E2** — `tests/parser_honesty.rs`: a bare value-flag (`--force-rung` with no
  value) is the MISSING-VALUE exit-1 class (the generic parser law; negative
  NUMBERS stay legal values — `--gen-temp -1.0` parses). The file-header D-notes
  record the per-pin reading; the §A.1 vs D-rgate-weights reconciliation lives in
  `src/cli.rs` (`--force-rung` = the CLI START-rung override; the mid-run gates
  are the wave-G driver item) and in the gates p0/p2 test doc (p0's internal
  fixture is the one R0-hardcoded arm — disclosed; cfg-consumers keep the force).

Wave-G1 §7-knob registry — `src/cli.rs` (the header carries the full texts; the
engine/train seams carry the consumption notes):

- **D-G1** — `--config first|mid|max`: the §7 preset overrides ONLY its listed
  topology/eval fields (nh, slab, cadence, warmup; the §7 preset-governance law's
  "never silently set the LR pair"); explicit flags re-read AFTER the preset beat it
  (§A.1 CLI-priority); the echo row logs the fields + the governance sentence.
- **D-G2** — `--warmup/--cooldown-tokens/--age-min/--k-split/--k-prune`: the §5
  constants table denominates all three time constants in TOKENS ("t_warm = 2^16
  tokens" / "T_cool = 400·T_evo = 51,200 tokens" / "A_min = 200·T_evo = 25,600
  tokens"); the burn cadence is the §5.1 per-structural-tick law (D-struct-burn).
  Resolution of the wave-A open question: the CLI knobs set the THRESHOLDS (tokens),
  the burn cadence stays per tick — `engine::GrowthBounds` carries the bundle
  (field-for-field the historical constants at default; `structural_tick_bounded`).
- **D-G3** — `--matter-run R0`: the §7 rung column's knob. R0 = the accepted
  explicit-default restatement (a logged row); R1/R2 REFUSED exit 1 ("R1/R2 only via
  §4.7 gates; --force-rung is the override" — the §4.7 gate drivers are the wave-G
  ladder item; never a silent R0 start).
- **D-G4** — `--young-matter`: §5.4's consumed law needs the global rung ≥ R1 AND the
  per-unit rung read/write paths (neither exists in the shipped crate: §4.1
  rung-uniformity holds in every dequant/write path; R1 matter rides the §4.7 gates,
  wave-G). At R0 the §5.4 sentence itself calls the exception "vacuous"; a run with a
  silently-vacuous/inert flag would be a fake-noop — the flag is REFUSED in both arms
  (exit 1 with the §5.4 wording). Full machinery = the wave-G ladder driver item.
- **D-G5** — `--save-every N`: the §7 row names no unit; the driver counts streamed
  tokens, so N = the token interval (clamped ≥ T_evo; snapshots ride the structural
  tick block). Snapshots = regular TEENV600 saves `<save>.snap<token>` (digest slot
  0; the final --save carries the log digest). Refused without --save; refused on the
  GPU/VB routes (no snapshot seam). `TrainReport.save_every_snapshots` counts (0
  default-path).
- **D-G6** — `--reset-rates/--reset-trackers`: §A.1's reset class ("re-derive the
  affected timers from the CLI values and log the event" + §4.7's interrupt set).
  Lawful ONLY with --load (the §A.1 sentence: "--load never resets t ... unless
  --reset-rates/--reset-trackers ask otherwise") — refused exit 1 on a cold run.
  Applied AT THE LOAD POINT: --reset-rates zeros Adam m,v (fresh by §A.2 anyway —
  logged §4.7 line); --reset-trackers zeros age/cooldown/D_act/D_gate/m + logs the
  interrupt + run-log row (the §5.2 counters are persisted truth, NOT cleared; the
  R_gate window resets).
- **D-G7** — `-d` = the §7 alias of `--hidden` ("Hidden N_h | `--hidden` / `-d`
  | 512"). Normalized to the canonical spelling BEFORE the audit and every reader
  (the bare-`-d` missing-value message names `--hidden`; the negative-value law
  holds; the alias is byte-identical: `-d 32` ≡ `--hidden 32`).
- **D-G8** — `--freq-lr` (§4.5, off by default): η_b = η/√(f_b + 0.01) with f_b =
  m[b]/n (the §2.1 tracker (m, n)); applied to the INPUT-side core maps W_hv/W_inα
  only (the §4.5 η_b is per-byte; the recurrent W_hh/W_hhα spans + the shared bias
  and the readout factor law keep the plain rate); read BEFORE the step's own
  tracker increments (a token does not raise its own rate). `engine::eta_zipf` is
  the law's helper (pinned); off-by-default = bit-identical (the §0 pin).
- **D-G9** — `--gen-seed`: the §6.1 generation RNG's seed (never the SR stream) +
  the §7 row default 0. A train --gen-seed N persists [8] = N (the chain seed); the
  generation chain = [8] ⊕ the CLI term (--gen-seed when present, else the historical
  --seed 0x5EED6) — the §A.1 CLI-priority pattern as the composed XOR law. The greedy
  decode consumes no draws (chain-invariant, §6.1).
- **D-G10** — train `--load` warm resume (§A.1 verbatim): savefile::load provides
  (params, exec, meta); the engine REPLACEs the fresh init (weights/scales/trackers/
  eval state; SR seed + t + tick counters from the file); AdamMoments fresh (m,v ← 0,
  documented first-window boost); on shape/dtype/checksum mismatch abort exit 3 (the
  nh geometry must match the run's --hidden). The timeline continues (base_t = the
  file's n_tokens; the θ/warmup rows + P1 windows read the global token axis); an
  explicit --eval-every re-shapes the loaded ring. No default-path bytes change (the
  §0 pin). Warm-gen: cmd_gen passes the LOADED exec.h as warm_h (§6.1(b) — the
  bootstrap(warm_h) seam; the V-B arm keeps its S_t walk).
- **D-G11** — the train-verb --load × §5.5 echo interplay: the wave-D §A.1
  echo-priority already arms the θ from the LOADED savefile; the D-D7 reproduce gate
  runs BEFORE the resume replaces the engine and now refers to the train verb's own
  --load (the same file the resume consumes) — no further change.

Wave-G2 §6.5-cost registry — `src/cost.rs` (the header carries the full texts; the
train.rs / gates.rs seams carry the consumption notes):

- **D-G2a** — P1 L1 AT-ESCAPE-TICK (the audit's last P1 note): §6.4 P1 gates
  "instrumented ‖W_out‖₁ > 1e−2 BY THAT TICK"; the §6.2 wording makes the
  ESCAPE-TICK read the gate-relevant value while the END-of-run read (the audit's
  end-of-run finding) STAYS as the pre-G2 report row — the report now carries BOTH
  (`w_out_l1_at_escape: Option<f32>` + the `w_out_l1_rows` provenance naming which
  read is which; the at-escape value is recorded exactly at the sustained-escape
  completing boundary `sustained_escape_tick`). `p1_within_budget` consumes the
  at-escape read when present (the end-of-run fallback only for pre-G2 callers);
  the rows are never conflated.
- **D-G2b** — the §3.5 wall seam (§6.5 "wall-time/byte: a measurement, never a
  prediction"): two `std::time::Instant` reads around the existing step loop of
  `train_stream_g`; the measurement is ADDITIVE (consumed by nothing in the engine
  chain — the flagless/default path keeps its wave-G1-pinned byte-identity; the
  measured row is plausibility-pinned only, never bit-golden). Measured rows ride
  the CPU driver; the GPU/V-B routes carry NO seam and print the explicit
  un-measured disclosure (`cost_rows_unmeasured`).
- **D-G2c** — bytes/param, BOTH SENSES (§6.5 row set): "bytes/param (storage,
  Q-matter)" = 2 B/param at R0 / 1 B at R1/R2 at the rung reached (the §2.3
  column law `bytes_per_param_storage`); "bytes/param (data)" = stream bytes ÷
  active parameters at end of run — with the denominators MEASURED by the driver
  (the streamed token count; the mask-active unit count × per-unit params + the
  always-live 256-bias), `bytes_per_param_data`.
- **D-G2d** — MFLOPs/byte, table-carrying (§6.5 "never re-derived ad hoc"): the
  d = 512 anchors are the spec-pinned constants **2.0972** (inference/forward) and
  **12.06** (training total, the printed line-sum 12.0615 ≈ 12.06 with the file's
  0.92/0.07 SR-read pair kept); a d ≠ 512 instance recomputes FROM SHAPES by the
  §3.6 footnote's own law ("recomputed from shapes"), cross-pinned to the printed
  d = 4096 column (75.5 / 412.2 within the table's rounding) and to the printed
  ×36/×8/×40 factor relations. The ×36/×8/×40 shape factors are the footnote's
  own tabulated values at d = 4096 — the anchors + factors are the table's; no
  ad-hoc constant ever replaces a spec value (the 2.097152-vs-2.0972 / 412.1700
  -vs-412.2 deltas are the table's own rounded-printing band, disclosed in the
  row).
- **D-G2f** — measured-VRAM-peak UNAVAILABLE (the honest row): the P3 (iii) arm's
  "measured VRAM peak" cannot be measured on this harness — the wgpu §A.3
  buffer-usage query is "not exposed today — it is not a P3 VRAM peak"
  (GPU_PORT_CONTRACT) and the crate carries no process-metric reader — so the
  computed §2.2 table + the ±2 % band are PUBLISHED (`p3_band_lo/hi`, config #1
  9,100,942 … 9,472,410) and are NEVER substituted for the measured peak;
  `p3_backbone` prints (iii) NOT-DECIDABLE with the unavailability reason and the
  full-law pass is false (never a fake pass; law 7).
- **D-G2e** — cost-row reporting surface: the §6.5 COST block rides (1) the
  additive `TrainReport.cost_rows`/`cost_measured` fields (the CLI stdout stays
  BYTE-IDENTICAL to the wave-G1-pinned 15-row report — the no-default-change
  pins of cli_knobs.rs stayed green UNTOUCHED) and (2) the existing `vram`
  verb's tail (additive `cost …` rows; contains-based pins hold) + the revived
  `gates --gate p3` row (the P3 COST/VRAM/MFLOPs publication rows). The train
  report's 15-row pre-wave contract is untouched.
- **D-G2g** — the UN-MEASURED-ROUTE disclosure (`cost_rows_unmeasured`): the
  GPU/V-B train routes carry no wall seam (no clock, no save path in their
  drivers); every MEASUREMENT row prints the explicit un-measured reason with
  the spec-pinned/computed rows still exact — never a fabricated number (law 7).

Wave-H1 §4.7-ladder registry — `src/ladder.rs` (the header carries the full texts
with the verbatim spec quotes; the driver seams carry the consumption notes; the
r_gate.rs D-rgate-weights note carries its wave-H1 update):

- **D-VH-1** — the four uniform weight-matter families W_hv/W_hh/W_inα/W_hhα
  (the §2.1 rows carrying the R1/R2 arrows); W_out stays R0 (the §2.1 readout
  row has no R1/R2 dtype arrow; §4.1 rationale item 4's fp32 readout) and the
  1-D bias families stay their §2.1 FP16 carriers (§4.2 defines no 1-D bias
  ladder law).
- **D-VH-2** — the consult order at a scheduled tick: the STATE gate first
  (the pre-wave call sequence), the ladder consult after; both orders delay a
  same-tick state promotion identically (§4.4's "at its target rung for the
  full window" cannot hold at the transition's own tick).
- **D-VH-3** — the §4.4 G-weight coupling read
  (`ladder_weight_stable`): window ≥ 16 at the same rung OR the top rung
  (the ladder's hygiene zeroing must not deadlock the state gate); a blocked
  state promotion is a silent no-op that does NOT reset the state window
  (the conjunct re-evaluates at every completed-window moment); a ladder G-CE
  restart DOES reset it; GPU route = always true (matter fixed at the
  construction rung, GPU_PORT_CONTRACT §5); forced-R1 starts wait for their
  own 16 in-run ticks; forced-R2 = top rung.
- **D-VH-4** — the stuck-frac LAST-window streaming measurement: the wb
  counters' deltas between consecutive scheduled boundaries (the pre-wave
  instrumentation is per-run cumulative); the report carries
  stuck_frac_last_window (additive field; 0.0 when no tick completed).
- **D-VH-5** — the R0-ablation reference: armed at every R0 eval tick (at the
  R0→R1 promotion it holds the promotion tick's CE — the last R0 eval tick);
  a forced-R1 / persisted-without-refs R1 run has none ⇒ the R1→R2 climb is
  REFUSED loudly ("requires the R0 ablation reference; not decidable in-run").
- **D-VH-6** — the R1→R2 parity read: this boundary's held-out CE vs
  w_r0_ref × (1 + 2%), reusing r_gate's ce_within_budget (the crate's one G-CE
  predicate; never duplicated).
- **D-VH-7** — the G-CE arm's realized/candidacy split: candidacy violation =
  refuse-and-restart (window reset, reference carried — the r_gate GCERestart
  mirror); REALIZED violation = the §4.7 mandatory one-rung revert (the §4.4
  asymmetry; the demoted rung's reference re-arms at the revert tick); R0 =
  the bottom rung (restart class); NaN/None-safe exactly like r_gate; the
  candidacy reference arms at the window's first tick (D-rgate-gce-ref's rule,
  live for the ladder).
- **D-VH-8** — CLI-priority × loaded rung: an explicit --force-rung that
  conflicts with the LOADED savefile's weight rung is refused exit 1 (a matter
  rung is not a timer: honoring it would need a lossy load-time re-quantization
  outside the gated mechanic; resume at the savefile's rung is the path).
- **D-VH-9** — the savefile compat law: the §4.7 WLAD tail (32 B) of section
  [6] ([magic][w_gate_tick u64][flags: realized/gce_ref/r0_ref][ref bits])
  written EXACTLY when a promotion is realized in-run — default-path saves keep
  the pre-wave bytes (the THZ0/V-B-absence precedent); the loader accepts
  pre-wave files (defaults) and clears realized at the R0 rung; references
  persist only with the tail (a no-event resume restarts the window).
- **D-VH-10** — a scheduled GATE promotion is NOT an interrupt (the §4.7
  unscheduled set's enumeration): a weight transition resets ONLY the weight
  counter; both counters reset at exactly the shared interrupt sites.
- **D-VH-11** — the "(SR verified)" conjunct: the writeback-rule check (an
  --writeback rn P2 arm never passes the stuck-frac extra; a P2 ablation run
  stays at its start rung).
- **D-VH-12** — the transition mechanics: dequantize (exact) → re-quantize at
  the target rung with FRESH scale re-derivation via matter.rs's own
  quantize_row into a fresh WTensor (no new quantize code; the re-allocation
  route the task sanctions; Adam moments and the state matter untouched).
- **D-VH-13** — the R1→R0 revert re-quantization is lossy (the dequantized
  int8 lattice values land as RTNE f16 within one local ulp) — the registered
  cost, pinned by the RTNE(dequant) golden.
- **D-VH-14** — the ladder consults at EVERY scheduled eval tick
  (independent of the state gate's auto/manual posture; the top rung's
  per-tick hygiene zeroing; R3 is the state machinery's rung, never the
  ladder's).

## 7. Perf numbers (C2 close-out + R-T4 + G-T13; profile-labeled)

Method (the R-T4 release-profile resolution): `std::time::Instant` around the
engine-step loop alone, 4 warmup steps excluded, one n=512/slab=64 run per
backend + the n=32/slab=8 small-geometry pair, 200 measured steps. The C2 rows
were dev-profile; R-T4 re-quoted release (`cargo test --release`).

- C2 dev profile (`target/c2_perf.txt`, 2026-12-20): n=512/slab=64 CPU 6.0 /
  GPU 16.6 tok/s; n=32/slab=8 CPU 186.2 / GPU 132.7 tok/s.
- R-T4 (`target/rt4_perf.txt`): n=512 CPU 6.0 / GPU 16.5; n=32 CPU 186.1 /
  GPU 131.9 (the README §7 quotes the release-profile figures at their own
  label).
- G-T13 (`target/gt13_perf.txt`, driver-level incl. construction / engine-level):
  batch 0: 4.3 / 16.1; batch 1: 4.4 / 17.5; batch 8: 4.3 / 16.1; batch 16: 4.3 /
  16.0; batch 32: 4.3 / 16.3; batch 64: 4.3 / 16.4; batch 128: 4.3 / 16.5;
  CPU 6.1. Honest verdict: NOT ≥2× — the readback storm is gone but the ~43
  dispatches/step host dispatch wall stands at config #1 (kernel-graph fusion is
  the documented next step, outside the contract's additive-only scope). README
  §6/§7 carry the same numbers with the same labels.
- Parity residuals (this adapter, measured): parity tanh max 2 ulp at
  x = −0.36523438 (`rtb_gt6_max_ulp.txt`, gt2_count = 0 points above 2 ulp);
  sigmoid max rel 9.482402131416422e-7 (`rtb_sigmoid_max_rel.txt`); fp16-state
  e_state EMA rel 9.056268e-5 (`rtb_estate_fp16.txt`, ≤ 1e-4 bar); int8-state
  0.0 — bit-equal host EMAs (`rtb_estate_int8.txt`). These are the post-wave-B
  numbers README §11.9 mirrors.

## 8. Phase C2 close-out + the GPU review repair wave (2026-12-20)

Close-out state at C2: G-T1..T12 PINNED (95/95 at the close; 100/100 after the
repair wave — +5 repair pins, no pre-existing assert weakened); G-T7 was then the
one deliberate §5 gap (drift argued from G-T2 + G-T8 instead of a dedicated trace
test). **Wave F corrects the record: G-T7 shipped as `tests/gpu_drift_trace.rs`
(R-T1) — the §2 inventory row + the R-T1 band notes below, or the contract §8 as
of wave F.** The repair-wave findings and their pins:

- F1: core-gradient ROW starvation at n > 256 (the reviewed constant-256 dispatch
  starved rows ≥ 256) — falsified, fixed, and turned into the permanent pin at
  n = 305 (`src/gpu/engine.rs` F1 pin, "falsifier-turned-pin").
- F2: the changed-code count is changed CODE BYTES (the whole-row word-snapshot
  diff); `repair_f2_tail` copies chg[0..7] → rb[256..263]; the F2 dead-slot fix
  (a ghost read carried the zero of step 0 forever) is pinned inside the engine
  module (`engine.rs::f2_…`).
- F3/F5/F6 are host-side/docs: F3 became the stream-ceiling hard law (§9);
  F5/F6/F10 are the qualifier notes below.
- F4: the R1/R2 matrix families' draw consumption is the K7c LAW-ORDER prefix —
  K7c zeroes pref counts at rung ≠ 0; the retired rb[270] value-blind band is
  gone; R-T2 pins the law at every rung.
- F7: G-T9's exit-2 arm executes only adapterless (documented scope).
- F8: the K7 EMA new-weights are HOST-INJECTED exact shapes (uni.p4/p5; the
  3/111-ulp parse deltas documented in the K7 header).
- F9: G-T2's CE wording "within 1e-5 rel (observed bit-identical this adapter)".
- F10: the C2 perf numbers were dev-profile and are now re-quoted at release
  (R-T4 row in §7).
- F5 QUALIFIER: every PINNED G-T row is an ON-DEVICE pin that skips gracefully
  without an adapter; `TEEN6_REQUIRE_GPU=1` turns skips into hard failures. No CI
  runner is wired — the contract's skip-graceful law is the status (§1's gate law
  is the substitute).
- Accepted deviations (2 at C2, unchanged): (1) an in-memory GPU eval pause/
  restore CARRIES the Adam moments (§A.2 m=v=0 is a SAVEFILE-load law only —
  G-T10b + G-T12 pin both forms); (2) the R_gate ladder CLIMB end-to-end at full
  spec scale — resolved by R-T3 (`gpu_ladder_climb.rs`: the climb + mandatory
  revert through the LIVE scheduler at n=512, on hardware), so only the
  full-default-stream-length cadence remains a budget note (README §11.8).

The R-T1/R-T3 measured shape notes (for the record, all hardware-executed):

- R-T1 R0 arm (`gt7_drift_trace_n512_r0_fp32state_64_steps`): CE series max ≤ 1e-3
  abs (the contract bound), checkpoint CE rel ≤ 1e-3, the logits max-ABS walk
  ≈ 3e-3/checkpoint (the SR lattice ties flip through the 100×-LR readout group —
  the CE is scale-invariant to it), h ≈ 1e-5 max-abs over 64 steps; plateau law
  guards the runaway class (last-drift ≤ 12× the early-mean + 1e-6 floor).
- R-T1 R1 arm (`gt7_drift_trace_r1_int8weights_int8state_n512_32_steps`): the
  R1 chaotic-amplification law — draw LOCKSTEP exact at EVERY step, step-1
  one-step parity ≤ 1e-6 (G-T2 class; observed 1.05e-7), the CE series grows as
  bounded chaos (each fresh-value exp-lowering tie flip = ±1 whole alpha step on
  the coarse int8 lattice), h/e_state instruments stay finite; the step-2 CE of
  the R-T2 sync-load roundtrip carries the 2e-2 residual band.
- R-T3: post-climb stream parity at the G-T7-class bound (max_rel ≤ 1e-3), the
  scheduled-tick cadence identical through the promotion, and the mandatory
  revert restores the posture bytes bit-exactly.

## 9. G-T13 batched-stream round (the notes the contract §9 cites)

The batched GPU train stream (contract §9's layout law: the 272-word rb, b_log,
k_zero/k_rng_folded/k_cursor_log, dynamic-offset uniforms, the ≤ 16-pass RADV
submission budget) shipped with its full note set living in
`tests/gpu_batched_stream.rs` + the contract §9. The deviations THIS file holds:

- The t_warm budget law: in-budget fixtures (a few hundred tokens ≪ t_warm =
  65536) CANNOT fire a real structural event; the boundary-clamping pin therefore
  exercises the clamp law with ZERO events and the event-fire case is pinned via
  the --state-rung override posture change at a batch boundary. The real-event
  batched repack+reseat path remains the documented C1/G-T12 residual (README
  §11 item 4).
- The stream-ceiling law (F3 verifier round): `draw_start + count < 2^32` is a
  HARD host law at every device-dispatch chokepoint (RngPipeline dispatch, the
  mirror seams, the batched/deferred drivers' B-row lookahead, the cursor-write
  message); the panic releases-on and names the remedy (CPU backend or a
  savefile-checkpoint split). At config #1 the ceiling lands at ≈ 4.7k tokens of
  stream — pinned by
  `gt13_stream_ceiling_hard_law_panics_and_lawful_high_position_roundtrips`.

## 10. Status (2026-12-22) — waves A–E of task.md, and what remains

Waves A–E are DONE in the working tree (committed per-wave per the task.md
ledger; the tree at wave F carries waves A–E uncommitted as the ledger
describes — the host folds or splits them; the per-wave messages are in
task.md's ledger).

- **A (§5.2)**: mask_h inits half-capacity (N_init = N_max/2, odd-N floor:
  D-mask-init) ⇒ 256 free growth headroom at config #1; the en-route
  D-struct-burn fix restored the per-tick burn so the real-run birth law fires.
  Pins: `init_law_half_capacity_n_init_is_n_max_over_2`,
  `real_run_mitosis_no_hand_edited_mask_half_capacity_birth`. 163/163 (+2),
  zero golden recaptures.
- **B (GPU pins re-strengthened)**: `gt6_parity_tanh_grid_2ulp` back at its ≤ 2
  ulp bar (measured max 2 ulp at x = −0.3652 — 0/8194 points above) and
  `int8_state_pin` at ≤ 1e-4 (measured 9.06e-5 fp16-state relayed through the
  host EMA; the int8 arm is 0.0, bit-equal). Both temp-instrument leaks closed;
  README §11.9 carries the re-measured numbers. No kernel change.
- **C (§6.3)**: damage-on-trained-model (the fresh-random-init defect gone —
  D-C1/D-C2), ReplayStore F(d) wiring (64 × 1,024 B store, the 16-scheduled-tick
  cadence, F(0) bit law), P4 (i)/(ii) implemented verbatim next to P4-H. Pins +9
  (src/damage.rs 7 + tests/damage_replay.rs 2). 172/172, lints 9.
- **D (§5.5)**: the calibration protocol — C_cal 2^20 real-trainer walk
  (D-D1), per-tick D_act recording (D-D2), nearest-rank p99.9/p1.0 (D-D3),
  degeneracy fallback (D-D4/D-D5), the 28-byte THZ0 echo + reproduce-mode
  --struct-theta (D-D6/D-D7), the θ-source rows (D-D10). Measured on the
  68 KiB 'abcdefg' fixture: p99.9 = 6.101240, p1.0 = 6.001748 (non-degenerate;
  the interim 0.05 sits ~2 decades below the measured distribution — the §5.2
  lesson-1 prediction confirmed). Pins +21 (11 lib + 8 calib_cli + 1 savefile
  echo). 193/193, lints 9, zero golden recaptures.
- **E (parser honesty + force-rung)**: every verb path rejects unknown flags
  (audit before dispatch); missing-value class; negative numbers legal;
  `--force-rung R0|R1|R2` is the REAL §A.1 START-rung law (interrupt line + rung
  named; refused on the vb/gpu routes); ReplayStore::sample removed (zero
  callers); p3_backbone stays DEAD until wave G (§6.5 cost rows). Pins +10
  (tests/parser_honesty.rs). 203/203, lints 9, zero golden recaptures.

What remains (wave G + residuals): the §7 CLI knob completion (--config,
--matter-run, --young-matter §5.4, --warmup, --cooldown-tokens, --age-min,
--k-split, --k-prune, --save-every, --reset-rates/--reset-trackers, --gen-seed,
-d, train --load warm-resume, --freq-lr), the warm-gen bootstrap(warm_h) seam,
P1 L1 at the escape-tick, pruning/synaptogenesis/sustained-escape test pins, and
the §6.5 cost rows that make p3_backbone live. GPU residuals in README §11: the
real-event batched-route coverage (§9 above), identity-multiply calibration,
no dynamic-offset const-assert, the implicit FMA audit, the conditional CE
bit-identity — the standing throughput lever (0.36× CPU wall at config #1) is
task.md's orthogonal residual. The post-wave-F measured counts are recorded in
the task.md F entry (206/206 with docs_consistency; the wave-E 203 plus the 3
docs pins).

## 11. File tree notes (the contract's "documented in BUILD_NOTES file tree")

The two Phase-B1 probe-stub targets (`tests/a_probe_scratch.rs`,
`tests/probe_scratch.rs`) and the retired golden probe (`tests/zz_golden_probe.rs`
— its captured values live hard-coded in `tests/annexc_tracks.rs`, file quoted in
`target/golden_probe.txt`) are intentionally LEFT IN: at C2 there was no tool to
delete a Cargo test target and no Cargo wiring to unwind; they contribute 0 tests
(disclosed in README §9). Evidence files parked under `./target/` (gitignored):
`c2_perf.txt`, `rt4_perf.txt`, `gt13_perf.txt`, `smoke_stdout.txt`,
`golden_probe.txt`, `rtb_gt6_max_ulp.txt`, `rtb_sigmoid_max_rel.txt`,
`rtb_estate_fp16.txt`, `rtb_estate_int8.txt`, `wave_c_damage_evidence.txt`,
`wave_c_replay_evidence.txt`, `wave_c_p4_evidence.txt`. The wave-C/D/E evidence
writers park their exact rows there so this log can quote without inventing.

Notices that live here because no other doc could lawfully carry them:

- §4 K8's "document in BUILD_NOTES": the GPU path hard-rejects RN (§5 above).
- §6's duty: fulfilled by §5 ("GPU port") of this file.
- The R-T4 perf-method note + the profile labels (§3/§7).
- The wgpu 30 non-feature decision (§5 above; contract §0).
- README §9's test table and this §2 share one inventory; wave F's
  docs_consistency pin (§12) keeps BUILD_NOTES ↔ registries honest; README §9's
  counts were reconciled to 203 + these 3 in the same wave.

## 12. Docs-consistency pins (wave F)

`tests/docs_consistency.rs` enforces three things, because documentation here is
a pinned artifact, not prose:

1. **The anti-drift pin**: BUILD_NOTES.md exists AND cites every grep-derivable
   D- registry id (the const list = exactly the ids catalogued in §6: the
   core/rgate ids, D-alpha/D-twn/D-init/D-core-bias/D-softcap-grad, the Annex C
   D-A1..D-A16, the damage D-C1..C10, the calibration D-D1..D-D10, the
   parser-honesty D-E2, the wave-G1 §7-knob D-G1..D-G11, and the wave-G2 §6.5-cost
   D-G2a..D-G2g). The in-code registry
   is authoritative; this index is the
   map. A new registry id added in code MUST land in this file — the pin fails
   the suite otherwise.
2. **The §8 staleness pin**: GPU_PORT_CONTRACT.md §8 must not claim G-T7 is
   "NOT BUILT" — G-T7 shipped as tests/gpu_drift_trace.rs (both hardware-
   executed arms). A future edit reintroducing the stale line fails the suite.
3. **The eta-pin path pin**: `tests/cli_exit_codes.rs::exit_train_bad_eta_is_1`
   now asserts the config-class `config error (…)` stderr line as well — proving
   the eta-validation path (BUILD_NOTES.md present ⇒ the exit-1 is the η verdict)
   now that this file exists; the exit code is unchanged.
