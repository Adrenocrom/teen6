# teen6-min — plan for the minimal GPU-only variant

# teen6-min — plan for the minimal GPU-only variant

> **SUPERSEDED by src/gpu/** — this was the build-phase plan for the GPU-only carve-out. R1/R2 ARE shipped
> (README `--matter-rung R0|R1|R2`, round-trip pins in tests), 41 entry points exist
> (src/gpu/mod.rs ENTRY_POINTS[41], 41 @compute kernels), the k7c counts/prefix split landed in the
> shader, and the tree is comment-as-law with 7 live test targets (+ 4 comment-only
> tombstone targets). Read plan.md §11 (execution
> ledger) and review.md instead. Retained below verbatim as history.

Written 2026-12-26 from a full read of every `*.md` / `*.txt` in the repo plus a source survey
(README, BUILD_NOTES, GPU_PORT_CONTRACT, spec v1.0–v6.0, paper.md, gpu_improvements.txt,
dynamic_entropy_patching.txt, all of src/ and tests/). The tree is green (300+/300+ per task.md,
wave-L state); **zero tests were run** and **no source file was modified** — deletions are marked
for you (§7), because this session cannot delete files.

---

## 0. What teen6 is (one paragraph)

A per-token recurrent byte-level language model (256 raw bytes, no tokenizer), trained online in a
single pass with quantization-while-learning as the core law: minGRU-style gate/candidate spine
(V-A), FP16+SR (stochastic-rounding) weight matter, fp32 math/logits/Adam moments (never persisted),
ChaCha8-seeded SR draws, online CE, TEENV600 savefile. The CPU path is the bit-exact reference; the
GPU path (`src/gpu/`, wgpu 30 + WGSL) implements the entire per-token step on device with three
provably bit-equivalent routes (legacy per-token sync, deferred, batched-dynamic-offset).

## 1. Target product: `teen6-min`

| Aspect | Decision |
|---|---|
| Verbs | `train`, `eval`, `gen` — nothing else |
| Backend | GPU only. The `--backend` flag disappears; no adapter ⇒ exit 2, one clear line |
| Train route | **deferred route only** (`engine_step_deferred`): one submit/step, no per-step readback, replay every 32 tokens. Measured *faster* than batched-16 (18.02 vs 16.30 tok/s, wave-L D-L-4) and much simpler: no `EnginePipelinesDyn`, no dynamic-offset law (D-J-2), no dispatch table (D-L-2) |
| Matter | **R0 only** (FP16 weights, RTNE, SR writeback) — this *is* the spec's centerpiece law (§4.2/§4.3, E[ΔW_q]=ΔW). R1/R2 device support removed; loading an R1/R2/VB savefile ⇒ exit 3 |
| Growth | **Off.** Fixed N_h. §5 mitosis/prune/calibration/young-matter and §4.4/§4.7 R_gate/ladder dropped (a fixed-N, R0-only run is an expressly sanctioned spec posture — config #3 note) |
| In-run eval | Dropped (no mid-stream snapshot/restore pauses). Online CE window still reported (it is the loss). Held-out carve is computed and stored (savefile §7) so `eval` is a post-hoc host walk from the file |
| State | fp32 storage (the R_gate-free default), fp32 math everywhere, Adam m,v fp32 device-resident, m=v=0 after load |
| Gen | Unchanged behavior: UTF-8 continuation mask, greedy default, `--gen-temp` on a **separate** `--gen-seed` chain, softcap off |
| Savefile | `TEENV600` core sections [1][2][3][4][5][6][7][8][9]; THZ0/WLAD/YNGM/VB01 tails and [10] removed (old full-crate files still load; loading a young-armed/laddered file in min-build is fine — tails ignored? **no: refuse politely exit 3** to stay honest) |
| Exit codes | 0 ok / 1 usage+unknown-flag rejected (keep the tiny argv audit — it is 30 lines and prevents silent flag swallowing) / 2 no-adapter + runtime I/O / 3 savefile integrity |
| Comments/tests | **Zero test files. Zero code comments.** Safety-critical `panics` stay as code (§5). One short README is the only doc |
| Numerics files | `src/gpu/shaders/{rng,codec_lib,engine}.wgsl`, `codec.wgsl` deleted (test-only). **WGSL is not edited for math** in stages 1–3 |

### 1.1 Quantization-while-learning status in min (explicit, so it can't be misread)

The **law itself is kept** — it is not on the deletion list:
- kept: FP16-quantized weight matter written back through the unbiased SR rule **every training step**
  (spec §4.2/§4.3, E[ΔW_q] = ΔW — the "if you quantize anything during online learning, quantize the
  writeback rule" fact); no fp32 master copy — matter *is* the storage; Adam m/v fp32, never
  quantized, never persisted; ChaCha8 one-draw-per-scalar SR stream.
- dropped: the deeper **rungs** of the ladder (R1 int8 / R2 ternary / R3 int8-state) and the rung
  *transition* machinery (`ladder.rs`, R_gate, young/ladder re-quantizers) — matter is constructed at
  R0 and stays at R0. That deletes rung optionality, not quantized learning: per-step reads still
  dequantize, writes still SR-quantize.
- also dropped: state-side quantization (min stores h in fp32) and the V-B fast-weight f16 posture
  (`vb.rs` deleted wholesale).
- deeper rungs (verified from source 2026-12-26): the deferred route is **already rung-generic end
  to end** — reads: `dequant_one` dispatches per block kind via `fam_rung(fi)` → `uni.rung`
  (engine.wgsl:258); writeback: `match self.rung` already arms `k8_wb_{hv,ina,hh,hha}_r1r2` for
  R1/R2 in the deferred pass (engine.rs:934–956); state: `--state-rung int8` already drives
  `k9_state_i8` + `k0_h_load_int8` on gpu; pack/savefile: TEENV600 round-trips R1/R2 and int8-state
  (pinned unit tests in pack.rs). The earlier "port the α-recompute" note was stale — k7c/k8 already
  recompute slab alphas fresh per writeback (spec §4.3 R1 law). The only blockers are CLI policy
  (`--force-rung` refused on gpu, cli.rs:1225) and GPU_PORT_CONTRACT §5 ("matter fixed at
  construction rung") — a 2-line relaxation each. Feasibility details → §1.2.

## 1.2 Option B — "rungs-kept" variant (if deeper rungs are wanted)

| Scope kept | Extra LOC vs min | What it takes |
|---|---|---|
| R1 int8 / R2 TWN / R3-state as **fixed start choice** | ≈ +800 (total 6.5–8k) | skip stage 4 entirely; skip the stage-3 matter.rs/state_matter.rs trims; savefile accepts R1/R2 + int8-state payloads (VB01 still refused exit 3); one CLI flag `--matter-rung R0\|R1\|R2` as *construction* rung (it just feeds `Params::new(..., cfg.rung, …)`, gpu/train.rs:148); `--state-rung fp32\|fp16\|int8` stays, fixed. Zero new kernel/pack code; §7 rm of `r_gate.rs` moves to optional. |
| Mid-run rung transitions (ladder/r-gate promotion) | ≈ +400–1,200 more | keep `ladder.rs` core (`promote_weights`, gate arms) + `auto` state rung (r_gate.rs, +150). **Not recommended** — pure transition machinery, the surface the min cut exists to remove. |
| Adam m/v int8 ("R3 full") | +300–500 **new** law | exists in no spec and no kernel (spec §2.1: moments "fp32, never quantized, never persisted"). Inventing math — **rejected**. |

Verification (no suite; extends §6): one 2048-token train at `--matter-rung R1` and one at `R2`,
each run twice → byte-identical savefiles, CE finite/descending; `eval`/`gen` on those savefiles.
This re-covers what the deleted `gpu_rung_parity` test covered, per rung.

Risk note: R1/R2 GPU in-train writeback was never CLI-exercised, only test-pinned. With the suite
gone, the per-rung smokes above are the only net — but the kernels stay byte-frozen from the stage-0
tag (`teen6-full-pre-min`), so residual risk is wiring, not math.

## 2. Why this shape (evidence anchors)

- Deferred route is the fastest and simplest: wave-L measured wall 11.10 s vs 12.27 s batched-16;
  the batched route's infrastructure (40-slot `EnginePipelinesDyn`, 256 B row-offset alignment law,
  dispatch-record table) exists *only* for it. Deleting batched deletes ~400 host LOC + D-J-2/D-L-2.
- R1/R2 were never reachable through the GPU CLI anyway (`--force-rung` refused on gpu; matter fixed
  at construction rung); the ladder/young/calib/damage/p5/gates/vram modules are CPU-V-A-only.
- All three GPU routes are pinned bit-equivalent, so collapsing to one loses nothing.
- The gen/eval verbs are already forward-only host walks over dequantized `Params` — no engine step
  exists in them, so they need no GPU work to survive the cut.

## 3. File disposition

### 3.1 KEEP untouched (math-bearing — correctness is inherited from the green suite)
- `src/gpu/shaders/rng.wgsl` — ChaCha8 window kernel (G-T3 bit law)
- `src/gpu/shaders/codec_lib.wgsl` — f16 RTNE / e4m3 / parity-tanh / sigmoid helpers (bit laws)
- `src/gpu/shaders/engine.wgsl` — the 40-entry kernel plan (diet in optional stage 4 only)
- `src/gpu/pack.rs` — buffer layout authority + pad rule
- `src/u.rs` **(trim: delete `p_stuck`, `phi`, `erfc_ahs`, `h_phi_unused`, u64-stick analytics kept by nothing)**
- `src/matter.rs` (keep WTensor/RTNE/SR; keep int8/TWN quantizers *inside stage 3*, delete in stage 4)
- `src/state_matter.rs` (fp32/default state; int8-state arms trim with the rung)
- `src/gen.rs`, `src/eval.rs` **(eval.rs trim: delete `snapshot`/`restore`/`sustained_escape*`; keep `forward_ce`/`next_state` host walk)**
- `src/vbytes.rs` (keep `h1_unigram`/`h2_bigram` phase rows; delete `h2_conditional`, `synthetic_fixture`)
- `src/model.rs` **(trim: delete `Params.young`, `Exec.echo`, calibration/θ fields, ladder fields)**
- `src/savefile.rs` **(trim: delete THZ0, WLAD, YNGM tails, section [10] "VB01")**
- `Cargo.toml` (wgpu 30 + pollster stay NORMAL, un-feature-gated — contract §0 law), `Cargo.lock`, `LICENSE`, `.cargo/config.toml` (stub, rewrite to empty)

### 3.2 TRANSFORM (rename/merge for readability; content rules per stage)
- `src/train.rs` → `src/config.rs` (only `TrainCfg`, `TrainReport`, `struct_tick_log_line`, `w_out_l1`; all `train_stream*`, p1/p2 instruments deleted) — also absorbs `src/engine.rs`'s surviving constants (`TEVO, GAMMA_CAND, ADAM_B1, ADAM_B2, CE_DECAY, CORE_LEN, OUT_LEN`); the rest of `engine.rs` (the CPU step: `engine_step{,_impl}`, `adamax_step`, `softcap_jacobian`, `update_d_out`, structural halves) is deleted
- `src/eval.rs` keeps its host walk; its engine-pause half merges into nothing (deleted)
- `src/gpu/train.rs` merged into `src/gpu/engine.rs` boundary? No — keep `src/gpu/driver.rs` = today's `src/gpu/train.rs` minus `boundary_blocks!` eval/structural arms, minus `TrackExec`/`GpuBoundarySnap`/`sync_posture`, minus `MatterSnapshot` (no rung repack)

### 3.3 DELETE — CPU route and aux features (see §7 for the marked list)
- `src/annexc.rs` (§C tracks), `src/vb.rs` (§3.4 V-B), `src/gates.rs`, `src/damage.rs`, `src/calib.rs` (§5.5; its `Calibration` type-entanglement dies with the model.rs/savefile.rs trims), `src/p5.rs`, `src/young.rs` (type-entangled: `Params.young` + YNGM tail dies in 3.1 trims), `src/ladder.rs` (WLAD + GPU-route refusal constants: inline a one-line refusal message in cli), `src/vram_probe.rs`, `src/cost.rs` (the report's cost block is dropped — the two measured rows were CPU-wall instruments), `src/r_gate.rs`, `src/vbytes.rs` extras, `src/vb.rs`, `src/state_matter.rs` int8 arms
- `src/gpu/mod.rs` trim: `EnginePipelinesDyn` class (≈789–1090), `cpu_rng_window` + its tests, `UNI_ROW_ALIGN_BYTES` dyn asserts
- `src/gpu/engine.rs` trim: `engine_step_gpu` legacy loop (~764–930), `engine_step_batch_dyn`, both `dispatch_writeback*`, `uni_table_words`, `dispatch_state_tail_dyn`, `read_adam`? (keep — cheap load introspection? delete), all `#[cfg(test)]` modules incl. `gpu_or_skip` (no tests ⇒ no skip helper)
- `src/gpu/mod.rs` trim codec entry points? Keep `EnginePipelines` 40-entry list as-is in stages 1–3 (entries unused but compiled — zero risk); stage 4 may shrink
- `src/cli.rs` trim: verbs `gates|damage|vram|calibrate|p5-compare`; flags `--variant, --backend, --force-rung, --matter-run, --young-matter, --warmup, --cooldown-tokens, --age-min, --k-split, --k-prune, --save-every?(keep, host-only trivial), --reset-*, --freq-lr, --track-*, --gpu-batch, --matter-run, --calibrate-source, --struct-theta, --eval-every?(dropped with in-run eval), --vram-sample`; keep: `--source, --max-tokens, --heldout-frac, --hidden/-d, --slab, --eta-core, --eta-out-factor, --writeback?(drop: SR is the law; RN was the CPU P2 instrument → constant), --seed, --softcap?(drop; training softcap default-on, gen always off → delete flag), --save, --load, --prompt-b, --prompt-text, --gen-temp, --gen-seed, --gen-softcap?(drop), --save-every(optional keep)`

### 3.4 DELETE — docs and tests (all of them; see §7)
- Tests: all 34 files in `tests/`. Docs: `BUILD_NOTES.md`, `GPU_PORT_CONTRACT.md`, `README.md` (rewritten, §5), `paper.md`, `spec_v_1_0..6_0.md` (7 files), `task.md`, `gpu_improvements.txt`, `dynamic_entropy_patching.txt`. Their load-bearing *content* survives in §5 of this file + the new README.

## 4. Stages (each ends with a compile gate; no test suite anywhere)

**Stage 0 — tag the full build.** `git tag teen6-full-pre-min` (the working tree must stay recoverable). No code change.

**Stage 1 — the cut (biggest diff, zero math risk).**
Delete every file in §3.3/§3.4 except the WGSL and `gpu/pack.rs`. Fix the compile seams mechanically:
- `src/lib.rs`: new module list (`gpu`, `model`, `matter`, `state_matter`, `savefile`, `config`, `eval`, `gen`, `vbytes`, `u`, `cli`)
- `src-cli.rs`: verb match = 3 arms; the two GPU-refusal constants inlined where the ladder/young validators were
- `src/gpu/driver.rs`: `boundary_blocks!` collapses to "save-every + end-of-run"; delete the eval-pause & structural arms, `TrackExec`, `sync_posture`, `MatterSnapshot`, `r_gate` calls; driver loop becomes: decode window → `engine_step_deferred` → every 32 steps `replay_deferred_rows` → at target: final flush, `sync_to_host`, report (CE window, wall, tokens/s, H1/H2 rows), optional save
Fix all `dead_code` warnings as they appear (they are the leftover-seam detector). **Gate: `cargo build` clean, zero warnings.**

**Stage 2 — route unity (the only behavioral edit).**
In `src/gpu/mod.rs` / `src/gpu/engine.rs`: delete `EnginePipelinesDyn`, `engine_step_gpu`, `engine_step_batch_dyn` and friends; `GpuEngine` keeps `engine_step_deferred` (+ `bind_with_g13_cached`, `k_zero`/`k_rng_folded`/`k_cursor_log`, `replay_deferred_rows`). `TrainCfg.gpu_batch` gone. RNG-window law, `ensure_stream_window` (§9 ceiling panic), ChaCha8 mirror, readback paths: **untouched**. **Gate: build clean + manual run M1+M2 (§6).**

**Stage 3 — host slim & savefile diet.**
Apply every §3.1 trim (model/savefile/u/eval/vbytes), merge `train.rs`→`config.rs` with the engine constants, delete the CPU step bodies from `engine.rs` (its remainder moves to `config.rs`), R0-only savefile (refuse rung≠R0/armed tails/VB exits 3), `--writeback` constant→SR. **Gate: build clean + M3.**

**Stage 4 — optional WGSL / matter diet (highest risk — only with M4 available).**
Delete from `engine.wgsl` + `ENTRY_POINTS` + matter.rs: `k0_h_load_int8`, `k9_state_i8`, `k8_wb_{hv,ina,hh,hha}_r1r2`, int8/TWN quantize paths, e4m3 helpers if truly dead (`e4m3` is FP8-state only — confirm zero refs in `codec_lib` callers). WGSL errors surface only at *runtime* pipeline creation (naga compiles on `Gpu::try_new`), so this stage needs the §6 runs, not `cargo build`. Skip freely — the variant is complete without it.

**Stage 5 — README rewrite (the only doc).** One page: build, the three verbs, exit codes, §5 invariants as a plain list. No comments in code — if a constant needs a "why", it gets a descriptive name, not a `//`.

## 5. Invariants that MUST survive the cut (the knowledge that was in comments/tests)

1. **RNG law (§2 contract):** ChaCha8 consumes exactly `param_count(nh)` draws/step; draw d = word d%16 of block d/16; parallel-window generation bit-equal (G-T3); `ensure_stream_window` fail-fast at the u32 ceiling (≈4.7k tokens at N=512) — the panic message names the remedies.
2. **SR writeback (§4.3):** `w_q = ⌊w*/δ⌋·δ + δ·Bernoulli(frac)`; RTNE f16; bits 1:1 with the WGSL `codec_lib` helpers; α recomputation (R1) gone in min.
3. **Dtypes (§4.6):** fp32 math/logits/CE/Adam; never an fp32 master weight copy — matter *is* the storage; moments m,v fp32, never persisted, m=v=0 after load.
4. **Parity numerics in WGSL:** parity-tanh (series <0.35 / exp-form ≥0.35) ≤2 ulp; stable sigmoid; RTNE by bit manipulation, never WGSL `round`.
5. **Softcap:** tanh(logits/30)·30 training-only (default on), off at generation (its Jacobian gradient law is folded inside the k-kernels — do not "simplify").
6. **Gen protocol (§6.1):** prompt bootstrap with learning off (no SR draws; freq tracker m still advances), UTF-8 continuation mask (lead 0xC2–DF⇒1, 0xE0–EF⇒2, 0xF0–F4⇒3 pending; non-continuation logits −∞), greedy default, temp sampling on the separate `--gen-seed` chain.
7. **Savefile (§A.2):** `TEENV600`, per-section framing `[u32 id][u64 len][payload]` + checksums; load → m=v=0 first-window boost is the documented behavior; resume = load + continue (SR seed + tick counters from the file).
8. **No-adapter:** exit 2, one clear line, before any partial state exists.
9. **Adam bias-correction constants** `ADAM_B1/ADAM_B2` and `GAMMA_CAND = 2/3` live in the kernel uni table — they move host-side into `config.rs`, never change value.

## 6. Verification WITHOUT the test suite (manual, minutes, not the 35-min suite)

- `M1` `cargo build --release` — clean, zero warnings (the seam detector).
- `M2` GPU smoke (needs the RX 9070 XT): `teen6 train --source tests-corpus --max-tokens 2048 --hidden 32 --slab 8 --save /tmp/m1.teen6` → CE finite, descending over windows, exit 0. Run twice: byte-identical savefile (determinism law survives).
- `M3` `teen6 eval --load /tmp/m1.teen6 --source <heldout>` finite CE; `teen6 gen --load /tmp/m1.teen6 --prompt-text "ab" --max-tokens 64` twice → identical bytes; once with `--gen-temp 1.0 --gen-seed 7` → non-degenerate.
- `M4` (stage 4 only): repeat M2/M3 after the WGSL diet; CE at M4 must be bit-identical to M2 (kernels removed must be provably dead code paths).
- Optional (only if you want one net before deleting the reference): `TEEN6_REQUIRE_GPU=1 cargo test --test gpu_engine_parity` (~2 min) still passes at stage 0 — *before* stage 1, never after.

## 7. MARKED FOR YOU TO DELETE (single copy-paste)

```sh
git rm -r --cached . && git add .   # only if you want a clean split commit first
rm -rf tests
rm -f  src/annexc.rs src/vb.rs src/gates.rs src/damage.rs src/calib.rs src/p5.rs \
      src/young.rs src/ladder.rs src/vram_probe.rs src/cost.rs src/r_gate.rs \
      src/train.rs src/engine.rs \
      src/gpu/shaders/codec.wgsl
```
(test files beyond the listed src files also referenced: `tests/` covers all 34 targets — deleted wholesale above. `src/gpu/shaders/codec.wgsl` is test-only; the engine module uses `codec_lib.wgsl` only. Keep: `src/gpu/{mod,pack,engine,train}.rs`, `src/gpu/shaders/{rng,codec_lib,engine}.wgsl`, `src/{lib,main,cli,model,matter,state_matter,savefile,eval,gen,vbytes,u}.rs`, `GPU_ONLY_PLAN.md` this file, `Cargo.toml/lock`, `LICENSE`, `.cargo/config.toml`.)

## 8. Expected result shape

| File | ≈ LOC | Role |
|---|---|---|
| `src/main.rs` + `src/cli.rs` | 250 | 3 verbs, flag parse+audit, exit discipline |
| `src/model.rs` / `matter.rs` / `state_matter.rs` | 900 | Params/Exec/WTensor/RTNE/SR (R0-only) |
| `src/savefile.rs` | 350 | TEENV600 core sections |
| `src/eval.rs` / `gen.rs` / `vbytes.rs` | 400 | host forward walk, generate, H1/H2 rows |
| `src/u.rs` | 350 | ChaCha8 + f16/int8/TWN codecs |
| `src/gpu/mod.rs` | 550 | device + RngPipeline + EnginePipelines (40 entries) |
| `src/gpu/pack.rs` | 400 | layout/pack/unpack + pad rule |
| `src/gpu/engine.rs` | 900 | GpuEngine + deferred step + mirrors |
| `src/gpu/driver.rs` | 400 | the training loop |
| `src/config.rs` | 150 | cfg/report + kernel constants |
| shaders | ~1.5k | untouched math |
| **total** | **≈5–6k** | vs current ~15k src + ~7k tests |

The only remaining "comment-like" artifact is §5 of this file → copied verbatim into the final README, then this plan file is deleted by you too.
