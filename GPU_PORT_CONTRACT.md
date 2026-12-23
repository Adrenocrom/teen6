# GPU Port Contract — teen6 WGSL backend (binding for all port phases)

Ground truth: CPU reference at `./src` (60/60 tests green). Target: WGSL/wgpu-30 GPU
backend reproducing the per-token engine step (§3.5 steps 1–7) with the quantization laws
(§4.2/§4.3 SR) BIT-EXACT where the math is exact, and documented bounded parity where a
libm-vs-naga lowering differs. CPU remains source of truth for: init, structural tick
(§5), R_gate scheduling decisions, eval orchestration, savefile, CLI.

Non-goals: performance tuning (one rough steps/sec measurement, no gate), V-B, Annex C,
GPU-side eval walks (CPU `eval.rs` unchanged).

## 0. Module + dependency placement
- New files: `src/gpu/mod.rs` (wgpu plumbing, buffers, dispatch), `src/gpu/shaders/*.wgsl`
  (embedded with `include_str!`), `src/gpu/pack.rs` (CPU<-→GPU byte packing), parity tests
  in `tests/gpu_parity.rs` (+ `tests/gpu_codegen.rs` for shader-compile pins).
- wgpu 30 ships as a NORMAL dependency (not feature-gated): the BUILD_NOTES "behind `gpu`
  feature" wording came from the pre-port budget cut; an untested feature-gated path is the
  disease this crate exists to avoid. Document this decision in BUILD_NOTES.
  Toolchain risk (skill `wgpu30_toolchain_fmt_internals`): nightly rustc + thiserror 2.0.x
  can fail with `fmt_internals` E0658 inside naga. Fix hierarchy: (1) `rustup default
  stable` / absolute stable rustc via `.cargo/config.toml` `[build] rustc`; (2) rustflags
  `-Z crate-attr=feature(fmt_internals)` + allow internal_features; (3) pin thiserror 2.0.x.
  If nothing works, fall back to feature-gating + document (last resort only).
- All GPU tests SKIP gracefully when no adapter (`request_adapter` fails → eprintln + return,
  never panic) — contract from `webgpu_compute_rust_parity` skill.

## 1. Buffer + layout law (byte-exact with savefile where it matters)
- ONE u32-words storage buffer holds ALL Q-codes: families hv, ina, hh, hha, out, b,
  b_out (base offsets in a uniform, in this order, each family byte-stream = CPU
  `codes`/`bias` bytes concatenated family-row-major) + ONE u32-words buffer for all
  alpha bytes (packed 4 bytes per word, LE, family order: hv, ina, hh, hha, out, then
  state alpha region). f16 codes: two per u32, LE (word = code[j] | code[j+1]<<16).
- ROW-ALIGNMENT PAD RULE: when a family row's byte length is odd, pad one zero byte so
  words never straddle rows. Padding bytes are layout-only (never compared, never
  savefiled; unpack strips them and must reproduce the CPU byte stream exactly).
- `pack.rs`: `pack_codes(families) -> Vec<u32>` + `unpack_codes(&[u32], layout) -> bytes`
  with roundtrip pins per rung (R0/R1/R2) incl. an odd-row-length rung (R2 with cols%4≠0
  and a slab-boundary row) and the odd `n + nslab` int8-state case (pad state alpha region
  to even).
- State: `h` f32 buffer + `h_q` u32-words buffer (packed per the state rung with the same
  pad rule) + uniforms carry the state rung enum (0=fp32, 1=fp16SR, 2=int8SR).
- Adam moments m, v: f32 buffers, GPU-resident, never persisted, m=v=0 after load (§A.2).

## 2. Rng-draw law (§4.3/A.3) — bit-exact, parallel-generatable
- The CPU ChaCha8 stream consumes EXACTLY `param_count(nh)` draws per learning step
  (writeback: one per written scalar, family order hv→ina→hh→hha→out rows r-ascending,
  j-ascending; then biases core-b then b_out) plus `n` more when the state rung ≠ fp32
  (state SR). Draw d of the stream is word d%16 of ChaCha8 block d/16 — blocks are
  independent, so the whole per-step window is GPU-parallel-generatable.
- Kernel K_rng: one invocation per 16-word block; outputs the u32 window
  [draw_start, draw_start + param_count + n_state) into a `rng_draws` buffer; advances a
  u32-word draw counter. `next_f01(draw) = (draw >> 8) as f32 * 2^-24` (exact, 2^24 is a
  power of two).
- Parity pin G-T3: GPU window == CPU `ChaCha8::next_u32` window bit-for-bit (u32 equality)
  for a seeded 10k-draw prefix including a counter-block rollover boundary.
- ChaCha8 quarter rounds = plain u32 wrapping add/rotate/xor — implement exactly
  (`st` layout: "expand 32-byte k" constants at st[0..3], key at 4..11, counter 64-bit LE
  at 12/13, st[14] = st[15] = 0; 4 double rounds; output = w[i] + st[i], LE words).

## 3. Codec laws in WGSL (all exact; G-T4/G-T5 must be 100%, not statistical)
- `f16_to_f32`: bit path (sign<<16 | ((112+e)<<23) | (m<<13); subnormal normalize; e==31
  passthrough). No loops needed except subnormal normalize — plain shifts are exact.
- `f32_to_f16_rtne`: port the CPU bit path 1:1 (i32 exp arithmetic, subnormal RTNE branch
  with `>>`/mask/tie-even bit, 0x400 carry bumps). WGSL has no u64 and needs none.
- `sr_f16_code(w, draw)`: port using f32 decomposition — EQUIVALENCE PROOF required in the
  shader's header comment: for |w| in normal binade k, delta = 2^(k-10) is representable;
  q = |w|/delta ∈ [1024, 2048) needs ≤ 11 mantissa bits ⇒ exact in f32 (CPU used f64);
  frac = q - floor(q) exact; comparison `<` same. Subnormal branch: q = |w|·2^24 < 1024
  exact. NaN→0x7E00-class, Inf→Inf, ±0, k>15 saturation, binade carry — all preserved.
- e4m3 encode/decode: port the CPU path; `rtne_u64(qf)` → f32 `rtne_f32(qf)` (equivalent:
  qf < 16 with few mantissa bits, half-way tie decision identical). G-T5 pins the exact
  u.rs hand tables (`fp8_e4m3_pins`, `f16_rtne_table_pins` values) on the GPU kernel.
- Sigmoid: `1/(1+exp(-x))` for x≥0, `e^x/(1+e^x)` else (stable form, both sides).
- Parity tanh (skill law: WGSL tanh is NOT parity-grade): piecewise — series Σ for |x|<0.35
  (x + x³/3·(-1)... implement the exact same polynomials the teen crate shipped: series for
  |x|<0.35, exp-form 2/(1+exp(-2x))−1 else, exact ±0; asserted ≤ 2 ulp vs libm over a grid).

## 4. Kernel list (per §3.5, one-step-truncated; K numbering used by tests)
Per token step (single `queue::submit` batch per step acceptable; `wgpu_submit_fold_pattern`
ring is LATER optimization, not required):
- K1 `decode`: materialize fp32 w_hv/w_ina/w_hh/w_hha/w_out/b/b_out from codes+alphas
  (exact laws incl. R1/R2 per-slab alpha; R2 trit decode `code_trit`).
- Onehot operand handled as the COLUMN SELECT of the byte x (uniform byte x_t): s_i =
  b_i + W_hv[i][x] + (W_hh·h_prev)[i]; gate pre-act uses W_ina[i][x] + (W_hha·h_prev)[i].
- K2 `gemv_candidate` + K3 `gemv_gate`: per-row dot; γ = 2/3 candidate normalization ON
  BOTH sides (CPU uses `s` unnormalized inside tanh(γ·s)); tanh piecewise; gate = stable
  sigmoid. Writes cand, gate (and the pre-activation sums for grad use: the CPU saves NO
  pre-acts; grads recompute h̃/g terms from cand/gate only — port the same identities:
  gc = delta·g·(1−c²); gg = delta·(c − h_prev)).
- K4 `mix`: h_new = (1−g)⊙h_prev + g⊙cand; d_act/d_gate EMA rows (γ=0.95 per §2.2/§5.1);
  d_out = elementwise |p−y| EMA needs p (after K6) — SPLIT: d_out update goes in K6.
- K5 `readout`: logits_pre = b_out + W_out·h_new (row-major 256 rows over n), then softcap
  (z = tanh(s/30)·30; flag in uniform), then streaming softmax + CE + resid
  (resid[k] = (p[k] − y[k])·jac[k] with jac = 1 − (z/C)², factor 1 when off) computed
  in ONE kernel per k with a two-pass readback pattern: pass A computes mx (single
  workgroup reduce of 256 is fine), pass B computes p/resid/CE-scalar (workgroup atomicAdd
  u32 on a CE-accumulator is FORBIDDEN for the CE float — compute CE per-token on CPU from
  the readback p (1×256) — the CPU engine computes CE from p exactly like this: keep the
  per-token scalar math host-side to avoid fp-atomic divergence).
- K6 `grad_core`: delta_i = Σ_k W_out_f[k][i]·resid[k] (W_out^T GEMV; fp32 decode w_out
  reuses K1 scratch); gc/gg identities; go (n_out span: rk·h_new row k, and go[bias]=rk);
  then the d_out EMA (all 256, M-13 law).
- K7 `adam`: one elementwise kernel over the core group with lr=eta_core and one over the
  readout group with lr = eta_core·100 (two dispatches or a range uniform; bias-corrected:
  bc1 = 1 − pow(b1, t), bc2 = 1 − pow(b2, t) with the uniform step index t (u32) — for
  t ≥ ~2000 both are 1.0 exactly on both sides; ε = 1e-8 inside the sqrt+ε addend
  (CPU: vh.sqrt() + 1e-8 — SAME expression shape); constants b1=0.9, b2=0.999 in-shader).
- K8 `writeback`: re-quantize all families (row per invocation) with SR (draws indexed
  d = rowbase + j) or RN (uniform flag; RN only used by P2's A/B which stays CPU-side —
  GPU path may hard-assert rule==SR in v1 and reject rule==RN with a clear error, since
  the CLI default and all live paths are SR; document in BUILD_NOTES). Consumes the
  wb range of rng_draws in order; accumulates changed-code counts per family into a u32
  storage counter (integer atomics allowed) that readback sums per run for the P2
  instruments. The int8-alpha recompute + TWN batch laws at R1/R2: port `quantize_row`
  EXACTLY (per-slab max, e4m3 encode at writeback, R1-SR floor+Bernoulli variant, R2
  Δ=0.75·mean|w| per slab then α = mean|w| over nonzeros via a workgroup reduce; f64
  accumulators on CPU vs f32 on GPU: mean|w| over 64 elements must use pairwise/Kahan
  order-invariant accumulation? NO — use ascending-k order over the slab with an f32
  accumulator and REQUIRE parity ≤ 1e-6 of alpha; document that the R2 law tolerates this
  because both sides quantize to the same e4m3/trit lattice at the pinned tolerances).
  R0-only in v1 is NOT acceptable — the rung ladder must exist, gated by tests per rung.
- K9 `state`: state writeback when rung ≠ fp32 (fp16 SR per element with n draws; int8
  per-slab alpha = e4m3(max|slab|/127) + SR floor+Bernoulli per element; e_state =
  sqrt(err2)/sqrt(norm2) via two workgroup reduces, one workgroup of n threads),
  e_state EMA update (0.999) in-shader; h buffer updated by K4 already; h_q written here.
  Also the state rung's e_state feeds the CPU R_gate at tick boundaries via readback.
- K10 `inst`: ce_decay EMA (0.995), m_freq[x]++ (atomic i32), counters (n_tokens, wb).
Uniform: n, slab, nslab, rung, state_rung, rule, softcap flag, eta_core, t, x_t, x_t1,
family base offsets. Limits: request adapter.limits() raised
(`max_storage_buffers_per_shader_stage` ≥ 16) or split bind groups per kernel — measure,
pick one, document.

## 5. Parity contract (tests, all skip-graceful adapterless; GPU tests under
`TEEN6_REQUIRE_GPU=1` turn skip→fail for CI discipline — teen5 precedent)
- G-T1 every .wgsl entry point compiles fail-fast at device creation (create_shader_module).
- G-T2 one-step engine parity CPU-vs-GPU (n=16, slab=8, R0, SR, softcap ON, seeded):
  cand/gate/h_new/logits/p within max(abs ≤ 1e-4, rel ≤ 1e-4); Q-code buffers equal as
  DEQUANTIZED VALUES within one local ulp; CE within 1e-5 relative; Adam fp32 arrays within
  1e-4. Documented cause of any residual: libm-vs-naga transcendental lowering only.
- G-T3 rng window bit-exactness (u32 equality, incl. block rollover).
- G-T4 SR law 100% code-parity on IDENTICAL inputs (bit-equal fp32 array + identical draw
  array ⇒ identical codes; asserts the §4.3 law survives the f32 decomposition proof).
- G-T5 codec tables from u.rs tests re-run through the GPU kernels (exact equality).
- G-T6 parity-tanh ≤ 2 ulp vs f32::tanh on a grid (|x| ≤ 8, 4097 points) + gate/sigmoid
  ≤ 1e-6 rel.
- G-T7 32-step trace: GPU-run stream vs CPU-run stream of engine steps — online CE series
  max abs diff ≤ 1e-3 AND both runs' CE < 4.5 evidence bar on the periodic fixture;
  drift explanation documented (bounded by SR lattice spacing; SR keeps updates unbiased).
- G-T8 GPU determinism: two GPU runs from the same seed produce BIT-identical CE traces
  (f32::to_bits; no atomics on floats by design).
- G-T9 `--backend gpu` smoke: full CLI path runs the 12288-token fixture and CE < 4.0.
- G-T10 savefile roundtrip THROUGH the GPU backend: save after N GPU steps → CPU load →
  Q-codes bit-equal (unpack strips padding), trackers/h synced at the boundary, moments
  zero. Eval pause/restore path (`eval.rs` Snapshot) still works with GPU-resident h:
  snapshot reads the h/h_q buffer at the boundary, restore writes it back.
- G-T11 state rung Fp16Sr on GPU: draws consumed per step = param_count + n (lockstep
  vs CPU reference consuming exactly that), e_state within 1e-4 of CPU, R_gate sees
  the same e_state at a tick.
- G-T12 structural ops stay CPU-side: a structural tick through the GPU backend applies
  rows/cols via `queue.write_buffer` (pack row → write at the row's packed offset) and
  passes G-T2-style one-step parity AFTER the structural event (bit-exact Q-codes after
  the event since the event is CPU-applied: assert code equality exactly there).
- Exit codes: `--backend gpu` with no adapter → exit 2 with a clear one-line message; the
  crate's 1/2/3 discipline (§A.1) is unchanged.

## 6. Honest-scope documentation duty
BUILD_NOTES.md gains a "GPU port" section: what is GPU-resident vs CPU-resident, the pad
rule, the f32-vs-f64 decomposition equivalence proofs, the libm parity residual, perf
numbers both backends at n=512 (one measurement each, no gate), and the unverified list
updated. Update skill `teen6_build_state` at close (supervisor does this).

## 7. Write protocol (MANDATORY for sub-agents)
Per skill `subagent_incremental_file_write_protocol`: never compose a whole new file in one
shot > 200 lines. Skeleton + `<!-- ANCHOR -->` tail, then one SearchAndReplace per section,
CompileTool after each anchor-filled file. Tests after kernels; never batch > 2 file-writes
without compiling.

## 8. Close-out (Phase C2, 2026-12-20)
- §5 final: G-T1..T6, G-T8..T12 **PINNED** (95/95 tests green at C2 close; 100/100 after the GPU-review
  repair wave of the same day — +5 repair pins, no pre-existing assert modified; status table + pins in
  BUILD_NOTES "GPU port close-out" + "Repair wave"); **G-T7 was, at C2, the one deliberate §5 gap — argued
  from G-T2 + G-T8 instead of a dedicated test; wave F corrects the record (2026-12-22): G-T7 is BUILT +
  SHIPPED.** The multi-step cross-backend CE-trace now exists as `tests/gpu_drift_trace.rs` (R-T1) with
  both arms hardware-executed on the RADV adapter and green:
  `gt7_drift_trace_n512_r0_fp32state_64_steps` (n=512/slab=64, R0/Fp32, 64 steps — the contract's full
  G-T7 bound: online CE series max abs ≤ 1e-3, checkpoint CE rel ≤ 1e-3, plateau/no-runaway law, RNG
  draw-lockstep asserted at EVERY step) and `gt7_drift_trace_r1_int8weights_int8state_n512_32_steps`
  (n=512, R1 int8 weights + int8 state, 32 steps — draw-lockstep every step, step-1 one-step parity at
  the G-T2 bound, the drift asserted a bounded-chaos walk). BUILD_NOTES "Status" + the R-T1 notes carry
  the recorded bands; BUILD_NOTES's Unverified list no longer holds G-T7.
- **F5 QUALIFIER (GPU review repair wave, 2026-12-20)**: every G-T2..T12 row marked PINNED is an
  **ON-DEVICE pin that skips gracefully without an adapter** (contract §0/§5 skip law). The
  `TEEN6_REQUIRE_GPU=1` knob turns those skips into hard failures for CI discipline (honoured in
  `tests/gpu_closeout.rs gpu_guard`, `tests/gpu_engine_parity.rs gpu_or_skip`,
  `src/gpu/engine.rs gpu_or_skip`, and `tests/gpu_codegen.rs codec_gpu`) — **no CI runner is wired in
  this tree** (the environment-dependent status is the contract's skip-graceful law, not a CI gate).
- Repair-wave rows annotated per finding: G-T9's exit-2 arm executes only adapterless (F7; the wave-E
  parser-honesty audit added the sibling CLI-path pin `gt9_exit2_no_adapter_message_and_discipline`
  in tests/gpu_closeout.rs, which is exercised on every run that has no GPU — CPU-only runs execute
  it); G-T12's
  arm (a) event-bit-equality is a no-op fixture (the moments-carry law is covered indirectly by the
  post-event CE/ulp parity; a real firing event remains Unverified) (F6); G-T2's CE exactness wording
  is "within 1e-5 rel (observed bit-identical this adapter)" (F9); the perf numbers are dev-profile
  (F10). See BUILD_NOTES "Repair wave (GPU review round)" for the per-finding → fix → pin table.
- Accepted deviations (1 active at this revision): (1) eval-pause moments law — an in-memory GPU eval pause/restore CARRIES
  the Adam moments; §A.2 m=v=0 is a SAVEFILE-load law only (G-T10b + G-T12 seams pin both forms). The former deviation (2)
  — "the R_gate ladder CLIMB through the live GPU scheduler stays end-to-end unverified at spec scale (fp32→FP16 promotion
  never witnessed on-device; promoted-posture steps + repack are pinned)" — is RESOLVED by the R-T3 round:
  `tests/gpu_ladder_climb.rs` executed the full ladder climb fp32→FP16+SR through the live scheduler at n=512 on the
  hardware, green, plus THE MANDATORY-REVERT law through the live driver (the scheduler's other mandatory arm, r_gate.rs
  RevertEState ē_state-spike: pre/post-revert matter codes + alpha BIT-EXACT, post-revert step parity at the G-T2 bound).
  A revert TRIGGERED BY A CE SPIKE during a live GPU run stays unpinned (README §11 item 10); the full-default-stream-length
  run remains a measurement-budget note (README §11 item 8).
- §6 perf (one rough measurement per backend, no gate, dev profile, RX 9070 XT radv): n=512/slab=64
  CPU 6.0 vs GPU 18.8 tok/s; n=32/slab=8 pair CPU 185.3 vs GPU 94.1 tok/s (readback/dispatch-bound
  at small n). Evidence: tests/gpu_closeout.rs `c2_perf_…` + ./target/c2_perf.txt.
- Hygiene: cli.rs unused `SplitMix64` import removed; the two B1 probe-scratch placeholder targets
  (tests/a_probe_scratch.rs, tests/probe_scratch.rs) are 0-test comment stubs LEFT IN (no delete
  tool / no Cargo wiring to unwind; documented in BUILD_NOTES file tree); no shader, test-pin, or
  kernel-logic edits; lib warnings 11 → 10 (only the in-scope import removed).

## 9. G-T13 throughput addendum (batched GPU train stream, 2026-12-20)

**rb layout law extension**: rb grows 271 → 272 words with ONE additive slot —
**rb[271] = the DEVICE-RESIDENT stream cursor** (the host mirror's true_draws
equivalent). No legacy kernel reads it. Written (re-seated) at EVERY mirror-seam
path — the audit enumerated: (1) fresh `GpuEngine::new` init, (2) `set_rng_mirror`
(the eval GpuBoundarySnap restore seam), (3) `load_from_host` (the structural-event
+ savefile-load seam), (4) the post-structural `reseat_device_cursor()` public seam
(the host mirror lands at the post-event stream AFTER load_from_host — the cursor
follows that final value). Advanced per step by the additive `k_cursor_log` kernel
(`rb[271] += rb[264] + rb[265]`). NOT zeroed per step (a running register; k_zero
zeroes exactly the legacy 15 slots 256..270).

**b_log (binding 33)**: 272 × B_max words (B_max = LOG_ROWS_CAP = 128; batch sizes
> 128 are CAPPED, not an error). Per batched/deferred step, k_cursor_log copies the
WHOLE 272-word rb into row `uni.p16`. Batch boundary: ONE persistent-staging
readback of the used rows (Gpu::read_staging_words — grow-once staging, reused;
the primitive path's read_words per-call staging is untouched), then the host
replays the primitive's per-step bookkeeping IN ORDER (consumed → skip_words → the
e_state EMA law → wb counters → the CE), BEFORE any boundary logic.

**Per-step additive kernels** (40 = the 37 legacy + k_zero/k_rng_folded/
k_cursor_log; the primitive engine_step_gpu pass is UNCHANGED):
- `k_zero`: chg[0..12] + rb[256..270] (the legacy 15-slot law; the fp32-state
  stale-rb[265]-zero asymmetry preserved EXACTLY — do not "fix").
- `k_rng_folded`: the folded RNG — ChaCha8 core verbatim (rng.wgsl shape, parallel
  one invocation per 16-word block over workgroup_size(16)); draw_start read from
  the DEVICE cursor rb[271], count from Uni.p6, key from Uni.p8..p15 (additive pad
  slots; the primitive path leaves them 0). The separate RngPipeline host-draw_start
  dispatch stays for the primitive/legacy path.
- **NO k_activate**: WGSL cannot write a uniform binding — the batched route's
  per-row Uni variation rides WGPU DYNAMIC UNIFORM OFFSETS on binding 32 (a
  wgpu CORE feature): the host pre-writes the B × 64-word Uni row table into
  b_uni once per batch; step i's dispatches carry the dynamic offset i·256 B; every
  kernel reads `uni` UNCHANGED (zero rename, zero layout change). EnginePipelinesDyn
  (the +dyn BGL mirror, same 40 entry points) + bind_group_dyn(+256 B binding size)
  + dispatch_dyn(row_off) realize it.

**gpu_batch semantics** (TrainCfg.gpu_batch, CLI --gpu-batch; default 16; the CPU
route ignores it): 0 = the legacy per-token sync path (byte-identical C1 loop);
1 = deferred (one submit per step, NO per-step readbacks; flush/replay every 32
clamped tokens); N ≥ 2 = batched (N tokens per (chunked) submission). Boundary
clamping law: effective = min(N or 32, TEVO − t%TEVO, weval − t%weval, target − t,
128) — no batch spans a structural/eval boundary; the boundary blocks run at the
batch's LAST token on the FULL post-replay tracker state. Dispatch law: ONE
compute pass PER STEP (the per-step kernel order = the primitive plan byte-for-byte;
the +dyn offset rows), grouped into submissions of ≤ 16 passes (the RADV submission
budget: 32 rows × 43 dispatches in one submission hang the CS; queue submission
ORDER preserves cross-step sequencing; the boundary readback still waits for the
whole batch).

**Pins** (tests/gpu_batched_stream.rs, all hardware-executed, the GPU-lock law):
three-way stream equivalence (batch 0/1/16 — CE bits, packed bytes, wb counters,
EMA, savefile bytes); boundary clamping at the TEVO/weval windows across 3 TEVO
windows (test 2 = gt13_boundary_clamping_zero_event_ticks_bit_exact; ZERO
events fire in-budget — t_warm ≫ budget — the real-event batched repack+reseat
path remaining the documented C1/G-T12 residual)
(TrainReport.gpu_batch_len_log accessor); eval-pause tick positions/CE bits +
post-pause stream parity; the checkpoint-continuation cursor-reseat pin; the
fresh-promotion K0 row law; the 8-size batch sweep. Bit-exactness bar: any
batch-vs-legacy intermediate difference is a DEFECT (the design guarantees it —
no arithmetic order changes). Plus the F3 stream-ceiling pin
(gt13_stream_ceiling_hard_law_panics_and_lawful_high_position_roundtrips: the
lawful near-ceiling batched+primitive step roundtrips with cursor lockstep; the
crossing batch panics with the law's message under a hook-safe catch_unwind).

Perf (opt-level-2 instrument, reverted; full 118 suite green under it): driver-level
13.2/13.9/12.8/12.8/12.9/12.9/13.0 tok/s for batch 0/1/8/16/32/64/128; engine-level
(construction outside the clock) 16.9/17.5/16.1/16.1/16.3/16.3/16.4; CPU 47.1.
Honest verdict: NOT ≥2× — the readback storm is gone but the per-token HOST
dispatch loop (43 dispatches × the +dyn set_bind_groups per step) is the wall at
config-#1; the documented next step is kernel-graph fusion OUTSIDE this contract's
additive-only scope. BUILD_NOTES "G-T13" holds the full notes + deviations.

**Stream-ceiling law (F3, verifier round 2026-12-20)**: the ChaCha8 spec draw-
stream is conceptually unbounded (the host mirror is u64), but the DEVICE window
addressing is u32 — the §A.1 device-window law: `draw_start + count` must stay
< 2^32. This ceiling is now a HARD, fail-fast host law —
`crate::gpu::engine::ensure_stream_window(draw_start, want)` panics (release-on,
not debug-only) naming the remedy whenever a window budget would cross 2^32,
enforced at every device-dispatch chokepoint: (a) `RngPipeline::dispatch` (the
legacy primitive's window + every `sync_rng_mirror`/mirror-seam caller), (b)
`sync_rng_mirror`'s old release-silent `debug_assert` superseded by the hard law
on (a)'s shared path, (c) the batched/deferred drivers `engine_step_batch_dyn`
/ `engine_step_deferred` (the B-row batch lookahead `want = rows·cap`, cap =
params_count + n — a conservative upper bound since win = min(⌈cap/16⌉·16, cap)
≤ cap, checked against the batch's starting cursor = the host mirror's
`true_draws()` = rb[271] by the reseat law), plus the upgraded
`write_device_cursor` try_from message. Unreachable by construction: at the
§7 config-#1 geometry the per-step cap is ~9·10^5 draws, so a 2^18-token
max_tokens run crosses the ceiling at ~4.7k tokens — a lawful budget never
reaches it mid-run without the CPU-backend remedy (`--backend cpu`) or a
savefile-checkpoint split (§A.2); the WGSL u32 add in `k_cursor_log` that
would have wrapped silently is unreachable by construction under this law
(documented as a silent-corruption site in the WGSL rb-layout header if the
host law is ever relaxed).

## 10. Wave-J addendum — the GPU Annex A.3/A.4 residual closure (2026-12-23)

The five completion-audit residuals are closed as REAL MEASUREMENTS + pins (the
registries live in BUILD_NOTES §6 "Wave-J GPU-Annex registry", D-J-1..D-J-5 +
D-J-3-A..E; the artifacts: `./target/gpu_calib_probe.txt`,
`./target/gpu_dj5_isolation.txt`). Test-law rows refreshed:

- **Calibration-probe row (D-J-1; tests/gpu_calib.rs)** — the §A.3
  "GPU-calibrated constants" identity-multiply probe is BUILT + HARDWARE-EXECUTED:
  parity tanh ≤ 2 ULP on the probed dyadic set (30×0-ULP, 3×1-ULP, 1×2-ULP; worst
  2 ULP at the 0.35-crossover dyadic x = −0.375; the A.3-mandated tanh(±1.0)
  identity drives are BIT-EXACT 0 ULP), sigmoid gate-window (x ≥ −10) ≤ 2 ULP
  (measured max 1 ULP), sigmoid tail (x < −10) max rel 1.231e-6 (pinned ≤ 1e-5;
  the naga-vs-libm expf per-compilation-unit lowering, inside the spec's own 2e-3
  value-parity ceiling for the σ path). The identity-multiply channel (a·1.0)
  is BIT-EXACT on all 34 probed operands through a delivered probe kernel. The
  engine composition unit is covered by the VERBATIM-clone identity law (an
  always-on registry asserts codec.wgsl's parity-fn text identity inside
  codec_lib.wgsl — a moved site or divergent constant fails loudly). Feed table:
  tanh/sigmoid → bit-pinned SR-lattice + CE paths; K5b exp + K7 sqrt → value-
  parity paths (their G-T2/G-T6 budgets are the law; the K7 sqrt has no
  1.0-identity drive site — registered honest scope, D-J-1).
- **Dynamic-offset law (D-J-2; src/gpu/mod.rs + tests/gpu_calib.rs
  gpu_dyn_offset_align_law_row_sliced_dispatch)** — the §A.4 const-assert landed
  at the binding-32/EnginePipelinesDyn definition site: two compile-time
  `const _: () = assert!` gates (the row step == 64·4 == 256 B and its
  multiple-of-the-alignment-class law, in lockstep with the WGSL Uni struct +
  engine.rs UNI_WORDS/row_off) + a runtime-at-build adapter check in
  `build_bgl_dyn` (a non-dividing min alignment fails LOUDLY at BGL construction
  with the remedy named). MEASURED: the RADV GFX1201 adapter's
  `min_uniform_buffer_offset_alignment` = **32 B** — the A.4 "256-B-class
  adapter" phrasing was an assumption, corrected here (any min ∈ {32, 64, 128,
  256} is lawful for the row·256 stride; 192/384-class would be refused at
  build). The hardware pin demonstrates the row-sliced geometry: a real
  has_dynamic_offset bind group (binding size exactly one 256-B row) dispatches
  the identity probe at offsets [0, 256] over a 2-row table — each row's slice
  returns its OWN row tag (misalignment would read the neighbour's tag).
- **FMA rule (D-J-3 + D-J-3-A..E; the audit table lives in
  src/gpu/shaders/engine.wgsl's header)** — the §A.4 pinned-path audit is DONE,
  as a DOCUMENTED audit (zero code changes): D-J-3-B/C/D (the R1/int8 writeback,
  the RTNE codecs, the K5 softmax/CE) are contraction-free BY SHAPE (no a·b+c
  chains exist on those paths); D-J-3-A (the K4 mix) and D-J-3-E (the row dots)
  are contraction-CAPABLE and there is NO WGSL spelling that forbids fusion
  (no fma() builtin in the WGSL/naga surface; temporized lets do not bind ACO) —
  their pinned-path guarantees are carried by the value-parity pins (G-T2), the
  GPU-vs-GPU bit-identity pins (G-T8/G-T10b) and the CONTROLLED-step byte arms
  (R-T2 step-1 bit-exact through the real chains on this unit), NOT by a
  spelling rewrite (which would change the measured bit streams — the forbidden
  pin-weakening class). Value-parity paths may contract freely within the 2e-3
  budget (the spec's own sentence, noted per row in the audit table).
- **CE conditionality (D-J-4; tests/gpu_engine_parity.rs)** — the §A.3 pin-3
  wording stands precisely as the TWO-RUN G-T8 law (two GPU runs, same seed,
  bit-identical — MEASURED). The CPU-vs-GPU CE bit-identity is INPUT-CONDITIONAL
  and now PINNED both ways: (i) identical fresh fp32 inputs → CE bits BIT-EQUAL
  (0 ulp; the conditional guarantee's positive arm); (ii) the perturbation class
  (the R1/int8 fresh-value walk) FLIPS the CE bits (measured, non-vacuous: steps
  {3, 4} of a 4-step window on the n=64/slab=8 fixture; max CE rel within the
  2e-2 R-T2 band; draw lockstep exact every step). Mechanism registered: the
  perturbation rides the D-J-1/D-J-3-E ≤ 2-ulp forward band → the SR lattice tie
  flips (the spec ~676 deterministic-tie law, given the fresh bits) → ±1 whole
  lattice step → the CE bits walk bounded (the G-T7 R1 class). No mechanism fix
  (extending the guarantee would need host-f64 fresh-value mirrors in-kernel —
  the A.3 pin-structure violation; see D-J-5).
- **The R1 CE residual row (D-J-5; tests/gpu_rung_parity.rs
  rt2_r1_ce_residual_causal_isolation_state_vs_codes)** — the outside-the-2e-3
  R1 CE residual is REGISTERED with its causal isolation (free walk vs CPU-byte-
  re-seated walk; `./target/gpu_dj5_isolation.txt`): free max CE rel
  1.1303729507972093e-7 (bits divergent at steps {3, 4}); the re-seated arm
  IDENTICAL — the residual rides the FORWARD-VALUE channel (the same D-J-1/D-J-3-E
  per-unit ≤ 2-ulp constants), with the fresh-value BYTE channel (SR tie flips →
  the int8-lattice amplification) the dominant one at longer windows (its
  measured 1.99e-2 step-2 instance set the 2e-2 band; the G-T7 R1 32-step-class
  is the chaotic-amplification precedent). The honest correction: the "2e-2" cite
  is the walk-band CEILING, not a persistent per-window value — short windows
  measure far inside 2e-3. The 2e-3 budget is not deterministically mettable on
  this adapter without bit-identical fresh VALUES in-kernel (host-f64 mirrors —
  the A.3 pin-structure violation); NO kernel-math rewrite attempted; the
  residual is a documented two-channel property of the operation, measured.
