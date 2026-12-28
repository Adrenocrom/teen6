# mingru-metal — Improvement Roadmap (faster learning · bigger scale · better results)

Research date: 2026-12-28. Grounded in the actual code (`src/gpu/*.wgsl`, `src/gpu/driver.rs`,
`src/opts.rs`) plus current best-practice research (Muon arXiv:2502.16982, MiniCPM4 WSD,
Mamba-2 block size scaling, Dettmers' QLAW/VRAM analysis, dispatch-overhead study
arXiv:2604.02344). Baseline: ~26.1 B/param (fp32 Adam) / 20.1 B/param (q8 sidecar);
8 GB → n≈3,900 (L=4) today, q8+scan → n≈6,300.

## ⚠️ Prerequisite (do FIRST)

README "Tests" still teaches `cargo test --test laws|--test scale|--test big_scale`,
but those three targets **don't exist** (`tests/` has only the 6 deep/scan/q8 targets).
The RNG-law pins (24,832 first-step draws, window capacity, init count/order) are
currently **unenforced by `cargo test`**. Several changes below (init σ, EMA, clip) are
safe only under those laws → **restore laws/scale/big_scale test targets before touching
anything RNG-adjacent.**

Also: resume with a different `--chunk` is silently accepted and shifts the Adam
bias-correction semantics (update count = ceil(n_tokens/chunk)) → add a loud warning.

## 1. Learn faster / better results

### P0 — cheap, do now
1. **Turn on the existing `--budget` (WSD schedule).** Already implemented and correct
   (`driver.rs::schedule_eta`: warmup max(1024, 1%B) + decay to 0.1η over the last 20%
   when B ≥ 8M) — but it **defaults OFF and no README recipe uses it**. Zero code; just
   the README recipe.
2. **Decoupled AdamW weight decay**, λ≈0.01–0.05 (MiniCPM4: 0.01@2B / 0.1@8B+).
   One term in `k_adam`/`k_adam_q8` + a `Uni` pad word. Sidecar-neutral, RNG-safe.
   Note: `k_writeback` keeps `w` in pure fp32 registers (32-bit layout untouched) →
   decoupled decay costs ~ nothing there, and q8 needs **no** fp32→u8 round-trip.
3. **Global grad-norm clipping.** One huge chunk gradient currently goes through
   q8/e4m3 **stochastic rounding** → permanent big weight jump. Norm-reduce kernel
   between backward and Adam (norm in fp32 out of `k_writeback`).
4. **Width-scaled init σ = min(0.05, 1/√n).** Today σ=0.05 constant gives gate
   pre-activation std ≈ n·0.05² = **2.6 at n=8192** → saturated, untrainable gates at
   LARGE; σ was inherited from width-independent R0 rungs. Draw *counts* unchanged →
   RNG laws hold.
5. **Adam ε 1e-8 → 1e-6** on q8/deep paths: v̂ is quantized at ~1/255 relative steps,
   ε=1e-8 does nothing.
6. **Chunk 16–64 + η_core 2–5e-4 for deep stacks** (the documented recipe is
   conservative). Update-count law stays chunk-size-independent (bias correction now
   = ceil(n_tokens/chunk)).

### P1
7. **Weight EMA** (decay 0.999, publish at validation snapshots); EMA is compatible
   with resume sidecar laws if not persisted. One extra buffer + reuse of `k_writeback`
   for the EMA update.

### The big bet — Muon (research-confirmed)
For the hidden 2n×D matrices: orthogonalized updates via Newton–Schulz, ~1.35×
sample-efficiency at NanoGPT scale (arXiv:2502.16982; 2–5× fewer steps vs Lion/Adam;
Keller Jordan's #Speedrun: 94% GPT-2 acc in 3.3 min vs 17 min with AdamW). Newton–Schulz
= 3–5 GEMMs per step in bf16 — pure WGSL work, no PyTorch needed. **Keep AdamW on
embedding + head** (the standard practice). Per-matrix fp32 staging ~ 2n·D·4 B per
matrix (batched, not simultaneous).

### Research-confirmed UNHELPFUL for this design (don't do)
- **Dropout** — little overfit pressure (single-pass) + new RNG draw sites violate
  the window laws.
- **Label smoothing / z-loss** — next-token CE on raw chars has no target-noise regime.
- **Weight tying** — rewrites `param_count`, both sidecar `pc` laws and the RNG window;
  embedding and head play distinct roles here (n×256 / 2n×256), asymmetry is fine.
- **Gradient accumulation** — mathematically subsumed by larger `--chunk` on a single
  stream (batch=BPTT window).
- **Multi-epoch** — 1 pass is a design invariant; Shakespeare is 1M tokens, deep stacks
  overfit even single-pass.
- Full Muon-everywhere **or full 8-bit optimizers everywhere** — research rejects both
  extremes: Muon only on hidden matrices, 8-bit only where precision is safe
  (m/v yes, master weights no at char-CE LR).
- Blelloch scan for the affine associative scan — Hillis–Steele is <1% of scan cost
  (the ping-pong double-buffering is already right).

## 2. Scale bigger (VRAM math)

Current B/param: fp32 Adam ≈ 26.1 (w 4 + adam 8 + b_param 4 + activation cache
~7.4 + eval pings 2.2 + misc ~0.5); q8 ≈ 20.1.

1. **[P0] Use `--adam-state int8` everywhere.** −23% VRAM, −74% sidecar. Ships today.
2. **[P1] `b_param_lr` u32 → bitmap.** It's a 0/1 flag costing 4 B/param. −15% VRAM,
   ~1 h work, zero law impact.
3. **[P1] Delete the redundant `a_in` slab.** `a_in(t,l) = a_in(t,l−1) + a_cell(t,l−1)`
   exactly (bit-exact recompute in backward). −16.7% of activation VRAM. Same for
   scan-mode `a_hprev` (derivable from the scan pairs). Also cache `scan_ds_dq` once
   instead of 2·c recomputes (−15% backward FLOPs).
4. **[P1] fp32 Adam moments resident in host RAM (8 B/param) + memmap corpus**
   (`memmap2` instead of whole-file `std::fs::read`) + streamed sidecar save. Removes
   host-RAM ceilings for multi-GB corpora. Research (QLAW): 16-bit optimizer states are
   a "clear win"; host-RAM residency is the right next step.
5. **[P2] bf16(u16)/f16 activation cache** behind an opt-in flag (SHADER_F16 exists on
   RDNA; **WGSL has no bf16**). −50% activation cache, not bit-exact → tolerance tests,
   default off. Same family: activation checkpointing of the scan (store only per-chunk
   (A,B) pairs). Dettmers: quantize only activations for the *cache*, never for the
   master weights.

Result: ~26 → ~15 B/param (slab fixes + bitmap + q8) → 8 GB fits roughly
**n≈6,300 recurrent / n≈8,000 scan**.

## 3. Wall-clock faster

1. **[P0] Split single-lane O(n) kernels** — `k_rmsnorm_fwd`, `k_final_norm`,
   `k_softmax`, `k_bwd_final_norm`, `k_bwd_norm` run at `@workgroup_size(1)` (one
   thread doing the whole width loop!). Keep **only the order-sensitive reductions**
   serial (host-parity laws pin the summation order), run the elementwise write loops
   at `workgroup_size(64)`.
2. **[P0] Fix the atomic hot spot.** `k_writeback` does ~P `atomicAdd(&draw_cursor[0],1)`
   on **one address** per chunk → workgroup-local count, one atomic per workgroup
   (bit-identical).
3. **[P0] Fuse `k_adam` into `k_writeback`** — deletes one full redundant pass over `w`
   (~10% of step time at large P).
4. **[P1] Scan-mode weights are re-read c(=64)× per chunk** (`k_scan_coeffs` +
   `k_scan_bwd_dnorm` read 2L(2n·D+n²) per step ×2) → 16 GB of weight DRAM traffic per
   chunk at c=64/n=4096/L=4 vs 250 MB needed. T-tile with one lane per weight row
   (bit-exact).
5. **[P1] 3 submits + 1 blocking poll per chunk** → fold RNG into the main pass (the
   legacy path already has the `k_rng_folded` pattern!) and defer the CE/cursor
   readback → enables double-buffering (submit N+1 while N runs). Mamba-2 research:
   block-size scaling = the cheap wall-clock multiplier for exactly this workload.

## Recommended order

1. README `--budget` + chunk/η preset sweep (zero code, immediate effect)
2. Restore laws/scale/big_scale test targets (unlocks the RNG-adjacent items)
3. Weight decay + grad clip + ε + init σ (one kernel pass, all sidecar-neutral)
4. Bitmap `b_param_lr` + `a_in` slab recompute (VRAM)
5. Single-lane kernel split + cursor atomic fix + Adam fusion (speed)
6. EMA (quality)
7. memmap corpus + host-RAM Adam moments (scale)
8. Muon on hidden matrices (big bet, biggest quality-per-step lever)
