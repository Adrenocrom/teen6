# GPU review findings (src/gpu + shaders) — 2026-12-28

## Verdict
The GPU layer is in good shape for its stated contract. The 28-buffer binding scheme, the
uni-table word map, the scan coefficient algebra (both its forward chain-rule derivation and
its backward seed/carry conventions), the gradient averaging, Adam bias-correction counting,
and the RNG draw-window arithmetic all check out against the actual code, the host parity
paths (`src/eval.rs`, `src/u.rs`) and the savefile/sidecar laws. I found **no blocker**. The
two items that matter before building Mamba-2 on top of `scan/*`: (1) the 2^32 stream reseat
reuses the *same* key, which silently breaks bit-reproducibility of q8 runs after a reseat and
contradicts the documented "fresh key" law; (2) `UNI_WORDS` is fully consumed at 65 words with
`UNI_WORDS − 6` of the 65 words actually written but never read by any kernel — the uni table
and the dead scratch slots need a plan before you add Mamba-2 scalars.

## Findings

### F-GPU-1 [MAJOR] RNG reseat reuses the same key; reseat decision is not checkpointed — src/gpu/deep_driver.rs:445-447
When the next chunk's draw window would cross 2^32, the driver reseats the stream by resetting
the cursor to 0 while **keeping the previous key** (`ge.set_rng_mirror(key, 0)`). The README
law explicitly says the reseat uses a *fresh* key ("the stream reseats (fresh key, cursor 0)"
— README.md:401-404), so the implementation diverges from its own documentation. Consequences,
concretely: the WGSL q8 rounding helpers derive *both* moments' uniforms from the single word
at raw index `i`, `q8_sr_uniform(rngd[i], Q8_DOMAIN_M)` / `(rngd[i], Q8_DOMAIN_V)` (domain
separation via the multiplier mix is correct in itself), so after a cursor-reset the *same
draw words* feed the moment updates again. Because q8 rounding is a discontinuous function of
the draw, a resumed q8 run (which cannot know a reseat happened) no longer reproduces the
uninterrupted run bit-for-bit — it is a silent determinism break (not data corruption).
Evidence:
```rust
if ge.rng_true_draws() + cap >= (1u64 << 32) {
    let key = ge.key;
    ge.set_rng_mirror(key, 0);
}
```
Fix: derive the reseat key deterministically from the old one (e.g. run the old key through
the host's ChaCha8/SplitMix64) *and* persist either the reseat counter or the derived key +
the pre-reseat cursor in the TEENVOPT rng section; a resumed session can then re-derive the
same key chain. Alternatively document q8 runs as single-window-only and refuse to reseat
under `--adam-state int8`.

### F-GPU-2 [MINOR] Four uniform words bound and written but read by no kernel; UNI_WORDS is exactly consumed for growth — src/gpu/shaders/deep.wgsl:41/48-51 ↔ src/gpu/deep_engine.rs:316-318
`uni.state_words`, `uni.adam_fmt`, `uni.adam_qblock` and `uni.scan` (u[40], u[47], u[48],
u[50]) are populated every chunk and bound into the uniform buffer, but no kernel in
deep.wgsl dereferences them (`uni.state_words` was evidently superseded by `uni.hq_stride`;
the scan/dispatch split is done host-side by choosing different entry points, so `uni.scan`
never needed to exist). The struct pads `pad5..pad18` (14 words) balance out to exactly
`UNI_WORDS = 65`, which the uniform binding's `min_binding_size` fixes. Additionally the fp32
scratch slots for `cand/gate/cell/hprev` (u[14]–u[17], 4·n words of `scratch`) are never
written or read — leftovers from a design where those lived in scratch; the recurrent and scan
paths both use the per-(t,l) `acts` slots instead.
```wgsl
    state_words: u32, ..., adam_fmt: u32, adam_qblock: u32, adam_nblocks: u32, scan: u32,
```
This matters for the planned Mamba-2 spine: the table has 14 truly free pad words and 4 dead
"reserved" words; anything you add beyond ~56 bytes grows `UNI_WORDS` and touches the binding
size. Fix: delete the dead fields and the dead scratch slots now (host fill sites
u[40]/u[47]/u[48]/u[50] and the 4·n scratch shrink), keep `pad*` for Mamba-2 scalars.

### F-GPU-3 [MINOR] TEENVOPT stores no Adam update counter; a changed `--chunk` on resume silently corrupts bias corrections — src/gpu/deep_driver.rs:287-293 + src/gpu/deep_engine.rs:615
`updates` is restored as `exec.n_tokens.div_ceil(chunk as u64)`, and `bc1/bc2` are computed
from it (`adam_bias_corrections(update_index)`). The sidecar header carries `t`, `budget`,
`nh`, `slab`, the moments and the rng cursor — but not the update counter. The recompute is
exact only when the resumed `--chunk` equals the original one; there is no stored field to
check against, so a silently changed chunk drifts Adam's bias corrections with no error.
```rust
updates: exec.n_tokens.div_ceil(chunk as u64),
```
(README documents "the original --chunk must be repeated", but nothing enforces it.) Fix:
persist `updates` in the rng/header section of TEENVOPT v3 (or a reserved word of v2's h1) and
validate like the other shape flags.

### F-GPU-4 [MINOR] Library entry skips the `eta_out_factor ≤ 100` cap the CLI enforces — src/gpu/driver.rs:159-171 vs src/gpu/deep_driver.rs:355-363
The CLI validates `0 < eta_out_factor ≤ 100`, but `train_stream_gpu(_ex)` (the pub library
entry) does not re-validate; the driver's coercion only handles non-positive/non-finite
values:
```rust
let eta_out_factor: f32 = if cfg.eta_out_factor.is_finite() && cfg.eta_out_factor > 0.0 {
    cfg.eta_out_factor as f32
} else { 100.0 };
```
So a library caller passing `eta_out_factor = 1e9` gets an explosive output-layer learning
rate with no refusal (`eta_out = eta_core·factor` feeds `uni.eta_out` and lands on
`param_lr == 1` rows only). Fix: mirror the CLI cap in `deep_pregate` or the coercion.

### F-GPU-5 [NIT] Dead pub exports after the legacy cut — src/gpu/driver.rs:182-185, src/gpu/deep_pack.rs:447-449, src/gpu/deep_engine.rs:245-246
- `schedule_eta_for_pin` has no caller in src/ or tests/ (it was the pin-harness entry).
- `deep_param_count_of(params)` has no caller (callers use `crate::model::deep_param_count(_scan)`).
- `DeepGpuEngine.h_host` / `hq_host` are assigned in `new()` and `sync_to_host()` and never
  read — pure bookkeeping duplication of `exec.h_layers`/`h_q_layers`.
These are dead code, not legacy remnants; remove them (the task's leftover-legacy sweep is
otherwise clean, see below).

### F-GPU-6 [NIT/PERF] ChaCha8 kernel: every lane computes the full 16-word block and post-filters — src/gpu/shaders/rng.wgsl:66-96
`workgroup_size(16)` with one block per lane, then a 16-iteration store loop that writes only
the in-window draws (typically 15/16 stores filtered out, more at window edges). Each lane
also computes the full 20-round ChaCha for its block (that part is fine; the waste is the
fixed 16-wide store loop per lane rather than a per-lane 1-word slot). Cost is bounded by
`(pc + L·n)/16` blocks per chunk; at n=512/L=1 that is ~65k redundant predicate evaluations —
small but free to tighten (each lane knows its 16 global draw offsets; store only ones inside
`draw_start..win_end` — which it currently does — the point is the loop is per-lane over all
16 instead of one word). Cosmetic; no correctness risk.

### F-GPU-7 [NIT] Layer/scan counter coupling: single-lane writes to shared `cur` slots — src/gpu/shaders/deep.wgsl:1055-1060, 1288-1296, 1400-1413
`k_scan_set_d` (lane 0 advances `cur[14..16]`), `k_scan_coeffs`/`k_scan_embed` (lane 0 writes
`cur[10]`/`cur[1]`), `k_scan_bwd_init` (lane 0 sets `cur[14]=1, cur[1]=cur[10]`) and
`k_scan_grad_norm` (`if i == 0u { cur[10] = cur[1] - 1u }` inside a 64-lane reduction kernel)
all rely on one invocation of one workgroup to move the per-layer cursor that the next
dispatch reads. This is currently safe (full barrier between dispatches; single writer per
slot), but the correctness of the engine now hinges on a handful of lane-0 writes in
reduction-shaped kernels. A Mamba-2 spine will grow these. Fix (with F-GPU-2's uni growth):
migrate the per-layer/scan-step cursor into a tiny uniform or a dedicated 1-word atomic
slot updated by their own `k_*_set_*` kernels, so reduction kernels never mutate `cur`.

## Checked-and-clean
- **Adapter gate / bindings.** `DEEP_STORAGE_BUFFERS = 28` matches both the 28 storage
  entries + 1 uniform in the BGL and the adapter pre-gate (`max_storage_buffers_per_shader_stage
  ≥ 28`; the gate then requests `max(adapter, 28)` — no over-request). All bindings are
  entire-buffer with no dynamic offsets, so there are no stale-offset hazards; the two prepared
  bind groups differ only in swapping `scan0`/`scan1`.
- **Uni table word map.** Field-by-field match between `uni_words` (u[0]..u[50]) and the WGSL
  `Uni` struct (65 words); offsets u[13..19] (7 slots of n), u[21..25] (l·n + 4), u[27..31]
  (5·c·l·n) and u[33..35] (c·l, c·l+c·n, +c) all agree with `act_off`/the aux layout; u[37..39]
  = 256/512/768 constant regions match. `u[12]=0` (stream base), `u[20]=0`, `u[26]=0`,
  `u[32]=0`, `u[36]=0` = the c·l·n-block and out-buffer bases.
- **Scan coefficients (forward).** `(a,b) = (1-gate, gate·cand)` is the correct univariate
  chain-rule form for the scan arch (candidate/gate are input-only; `(∂h_{t-1}, ∂h_t) =
  h_prev·a, gate·cand` at h_t). Doubling coverage: `steps` reaches `2^steps ≥ c`, and
  Hillis–Steele `if t >= d` produces full inclusive prefixes for every c ≥ 1; the `scan0/scan1`
  ping-pong plus the emit-time readback reconstruct `h_t` and `h_{t-1}` (t=0 uses the chunk
  boundary `h_state[l]`, written by `k_scan_commit_state` from t=c-1 and read by the next
  chunk's `k_scan_emit` before any overwrite). `k_scan_embed` clears only `a_in`, so
  `a_cell/a_hprev` are rewritten by emit before their consumers run.
- **Scan coefficients (backward).** Seed pairs `(c,d) = (1-gate(t+1), d_y[t])` with `c=1` at
  reversed slot 0 (t=c-1) — correct: the scan's affine form makes `r_t` the seed at t and the
  reversed slot k maps to `t = c-1-k` in *every* reader (dnorm/grads/grad_bias all recompute
  `k = chunk-1-t`). Boundary carry: `d_hstate[t=0] = (1-gate_0)·r_0` where `r_0` is read at
  reversed slot c-1 — the fully accumulated adjoint — matching chunk-1 recurrence (verified by
  hand-expansion at c=2 and c=3, forward against `eval::deep_forward`'s (1-gate)·h_prev + gate·cand).
  The scan-state `hprev` used by `scan_ds_dq` is emitted (never stale) as checked above.
- **Chunk-1 equivalence.** `k_scan_commit_state` reproduces the recurrent engine's
  `k_state_wb`-visible state source (`h_state` from the final t), and the first chunk's
  `k_scan_emit` consumes it; gradient averaging and Adam/SR are single events per chunk in
  both paths. Note: scan vs recurrent are bit-different in the last f32 bits (different
  multiply-add association), which is acceptable — the law is exactness of the scan as math,
  not bitwise parity with the recurrent engine.
- **Gradient / Adam / RNG arithmetic.** `g[i]/f32(chunk)` in both `k_adam` and `k_adam_q8`;
  updates restored as `ceil(n_tokens/chunk)` (exact when `--chunk` is repeated — see
  F-GPU-3 for the unchecked case); bias corrections bitcast f32↔u32 round-trip losslessly
  (bits preserved end-to-end). Draw windows: per-chunk capacity `P(n,L) + L·n` /
  `P_scan(n,L) + L·n` matches the tensor composition (scan omits exactly the two recurrent
  n·n matrices — `deep_param_count_scan` and `build_layout` agree); the `rng_state_base`
  mirror regenerates at the *true* cursor each chunk; the draw-cursor consumed-words skip
  matches `next_u32` granularity; reseat pre-checks in the driver mirror
  `ensure_stream_window`'s boundary exactly.
- **RngPipeline coverage.** `gid.x = 16·wgid + lane` spans `[0, 16·s)` per chunk round with a
  stride of `16·s` (contiguous, complete for any `n_blocks`); per-lane exit is monotone in
  the block index, so the loop terminates; the ChaCha8 constants/quarter layout match
  `src/u.rs::quarter` (rotate decomposed into shift-pairs since naga lacks `rotate`);
  `st[12..15] = (counter_lo, 0, 0, 0)` matches the host's counter-splitting.
- **k_adam_q8 numeric protocol.** Scale reduction: `red_m[lane] = abs(mm)`, `red_v[lane] = vv`
  with pad lanes contributing 0; barrier discipline (write → barrier → tree stride 32 → …
  → barrier → scale publish → barrier → code pack) is divergence-free (`lane < stride` is
  uniform per workgroup; no data-dependent break near a barrier). `sm ≠ 0 ⇒ every active v̂ >
  0 ⇒ the `v_hat > 0` write gate is vacuous; zero-scale blocks skip exactly the writes that
  would be zero anyway. `mm/vv` skip the EMA decay only for inactive (padding) lanes, whose
  codes/scales never enter the sidecar with nonzero dequantized values. `q8_sr_code`'s
  `frac` clamp + up-clamp keeps both domains in range. Domain separation (`Q8_DOMAIN_M/V`)
  reuses the same per-parameter word without growing the window (matches the README q8 law).
- **Writeback kernels.** R0: `draws_f16` counts exactly the values `sr_decompose_f32` maps
  into the f16 lattice; store_code_f16 writes the low half-word in-place (byte lanes 0-1 when
  even, 2-3 when odd — row-word parity is guaranteed by the even row-word padding in
  `deep_pack`). R1: e4m3 alpha `mx/127`, q clamp ±127 with the same `0.9999999` frac clamp;
  `af == 0` branch floors to 0; `mx/127` matches `quantize_row`'s semantics. R2: Kahan sums
  (delta = 0.75·mean|w|, alpha = mean of |nonzero|) mirror `quantize_row` in f64 on the host —
  the GPU path round-trips weights bit-exactly through save/load so this cannot drift in-place.
- **Staging readback.** `COPY_BUFFER_ALIGNMENT = 4` holds: src/dst byte offsets are always
  word-multiples (`src_byte = word·4`, `dst_byte = slot_word_base·4`). The whole-buffer map
  `0..pass_bytes` has base 0 (any MAP_ALIGNMENT on wgpu 30 holds) and a length that is a
  multiple of 4; `pass_bytes > 0` is guaranteed by the non-empty slot loop. Chunking at
  `READBACK_CHUNK_WORDS` (16 Mi words = STAGING_CAP_BYTES 64 MiB) handles readbacks larger
  than the staging cap; the persistent staging buffer is cached and re-created only on a size
  mismatch. `map_async` + `poll(Wait)` + channel handshake is ordered per pass.
- **hq stride math.** `state_bytes_of` (2n for fp16; n + ⌈n/64⌉ for int8) equals
  `state_wire_len_of` and the byte-granular atomic updates keep word-padded tails intact
  (never written after init, so trailing pad bytes stay 0 and `unpack_bytes_le` reproduces
  wire layouts exactly); `hq` buffer sizing (`layers·state_words` words, min 1) and the
  `sync_to_host` spans agree.
- **Savefile integrity interaction.** s5 (last-layer mirror) bitwise check, the {1,5,6,7,8,9}
  + {26|27} section law, and the load-path refusals are consistent with what the GPU layer
  writes (the deep/scan payloads always carry full per-layer h + hq of the recorded rung, so
  the s5 equality check cannot false-fail); resume shape checks (layers/mixed/scan/nh/slab/
  matter-state/moments/q8 count) all match the engine's reconstruction.
- **Resource gates.** `deep_pregate` covers: pc + L·n < 2^32, adam bytes (fp32 4·pc, q8
  68·⌈pc/64⌉), rng window bytes, acts (6·c·L·n·4) and acts2 (c·(L+n+1+256)·4) vs
  max_buffer_size, the u32 activation offsets (cln, acts2_words), scan workspaces (2·c·n,
  c·(n+256)), slab ∈ 1..=256 (the R2/WGSL `slab-const-256` scratch), hidden ≤ MAX_LAWFUL_NH.
  All u32 index expressions in the engine stay below 2^32 under these gates (incl. `lid()`
  linearization: x = 65535·wgs-range, y ≤ 1024 ⇒ max lid < 2^32 with margin).
- **Kernel inventory.** 48 unique ENTRY_POINTS (duplicated-entry assert in place), every
  dispatch site resolves by name through the index map (panic on unknown — fail-fast), and
  all entry names exist in deep.wgsl.
- **Legacy cut.** Grep sweeps found **no** references in src/ to `GpuEngine`,
  `EnginePipelines`, `engine.wgsl`, the pack families, `WritebackRule`, `state_writeback`,
  `peek_modules`, `peek_layers`, `seed_fresh`, or `param_count(nh)`; `pack.rs` contains only
  the `bytes_word` codec; driver.rs retains only shared helpers, the usage validation, and
  the two entry points (all still used) — plus the one dead pin export (F-GPU-5).
- **Naga rules.** No `u64`/`i64`/`rotate`/`pack2x` anywhere in the three WGSL files; literal
  suffixes are `u`/`f` compliant; workgroup arrays are 64-lane; loop bodies in the hot kernels
  avoid data-dependent early breaks inside barrier regions; the q8 tree reduction avoids the
  bool-heavy non-uniform control flow that trips radv's shader-compiler SIGILL.
- **Mamba-2 seam scan (requested).** The coefficient machinery is reusable as-is: the
  per-(t,i) two-slot layout `(a,b)` (scan_src idx/idx+1), the doubling step (works for any C),
  the emit-time state readback, `k_scan_commit_state` as the boundary hook, and the backward
  seed convention `(c,d) = (a_{t+1}, d_state)` with `c := 1` at the deepest slot all transfer
  directly to the delta-rule form `h_t = a_t·h_{t-1} + b_t·x_t` (b_t replaces gate·cand; add a
  `x_t`-weighted emit for the `+ b·x` term and a per-row B/x channel — `aux` currently carries
  d_y and frees up after softmax+emit). Non-blockers but plan for: (a) `UNI_WORDS` has 14 free
  pad words (F-GPU-2), (b) the `cur` cursor slots (F-GPU-7), (c) the two-buffer ping-pong
  supports one coefficient pair per (t,i) — a third live channel (e.g. d as a separate
  gradient carrier) needs another buffer or aux reuse.
