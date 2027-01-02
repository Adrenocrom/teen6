# teen6 — a tiny GPU-trained byte-level online language model

teen6 trains a language model **online on a GPU**: one optimizer step per byte
(or per small chunk), a 256-byte vocabulary (every possible byte, **no
tokenizer**), fp32 math. The network is a stack of pre-RMSNorm residual minGRU
blocks (`--layers`, default 1; `--chunk 1` = per-byte online). Weights live in
quantized "matter" form (R0/fp16, R1/int8, R2/ternary per-slab): R0/R1
writeback uses unbiased stochastic rounding, R2 deterministic ternary
quantization, **no fp32 master copy**. Adam is fp32 or block-scaled q8
(`--adam-state int8`). Only **`train` needs a GPU adapter**; **`eval` and
`gen` are host-only** walks over a saved model.

| Verb | GPU needed? | What it does |
|---|---|---|
| `train` | yes | Trains online from a raw byte file; optionally writes checkpoints. |
| `eval` | no | Scores the held-out tail recorded in a savefile. |
| `gen` | no | Generates continuation bytes from a savefile. |

## Architecture: one deep engine

The legacy one-layer engine and its savefile sections (20–25) were removed;
this build is **deep-only**. Every train run — including `--layers 1` — runs
the same descriptor-driven GPU engine (WGSL `deep.wgsl`): byte embedding →
`L` pre-RMSNorm residual minGRU blocks (`x = x + minGRU(RMSNorm(x))`, `--chunk
C` bytes per BPTT chunk and Adam/SR update) → final RMSNorm → 256-way head.
Savefiles carry a self-describing payload — section **26** (recurrent), **27**
(scan) or **28** (ssd/Mamba-2), exactly one of the three — plus metadata
sections; legacy savefiles are refused (exit 3).

`--scan` opts into the scan-compatible architecture: candidate and gate are
**input-only** (the two recurrent `n×n` matrices per block are omitted), so
each chunk is evaluated by an exact parallel prefix scan over per-step affine
coefficient pairs — not an approximation. `--ssd` opts into the SSD/Mamba-2
spine: a per-head (multi-scale) decay gate `a_{t,i} = sigmoid(w_ssd_a_row_i·x̃ +
b_ssd_a[i])` and projections
`B_t, C_t` (p-wide) plus `X_t`, with a p×n state matrix `S` per layer,
evaluated chunk-parallel over the same section-27 coefficient machinery
(`--dstate` sets `p`, default 16, range 1..=256). `--scan` and `--ssd` are
mutually exclusive.

## Quickstart

```sh
cargo build --release

# Train on the bundled Shakespeare corpus (any non-empty byte file works).
target/release/teen6 train --source shakespeare.txt --save run.bin

# Evaluate the held-out tail recorded in run.bin.
target/release/teen6 eval --load run.bin --source shakespeare.txt

# Generate 64 continuation bytes after a text prompt.
target/release/teen6 gen --load run.bin --prompt-text "ROMEO:" --len 64
```

Deep/scan shapes add flags to `train` (examples below). `--save PATH` writes
**two files** that belong together:

- `PATH` — the TEENV600 savefile: weights, per-layer recurrent state,
  metadata. All `eval` and `gen` need.
- `PATH.opt` — the TEENVOPT sidecar: Adam moments, RNG key + cursor, schedule
  state. `--resume` loads both; a missing sidecar is an I/O error (exit 2).

`gen` prints **only the continuation bytes** as lowercase hex (the prompt is
not echoed). Decode with `xxd -r -p`, or pass `--raw` for raw bytes on stdout
(the default stays hex). `-h`/`--help` (anywhere in argv) prints the usage
line and exits 0.

## Concepts glossary

| Term | Meaning |
|---|---|
| **hidden** (`n`, `--hidden`/`-d`) | Model width: the per-layer state dimension (default 512). Not a layer count. |
| **layers** | Stacked pre-RMSNorm residual minGRU blocks (default 1, range 1..=64). |
| **chunk** | Bytes per BPTT chunk / optimizer + SR update (default 1 = per-byte online, range 1..=4096). Adam bias correction counts updates, so LR meaning is chunk-size independent. |
| **slab** | Quantization group: columns sharing one scale (default 64, range 1..=256). Not a layer or context window. |
| **matter rung** | Weight storage: `R0` fp16, `R1` int8 per-slab, `R2` ternary per-slab. Math is fp32. `--mixed-rungs`: embedding/head/norms stay R0/fp16. |
| **state rung** | State storage: `fp32`, `fp16`, or `int8` (block-scaled slab-64, stochastic rounding). The savefile carries the fp32 state **per layer** plus a per-layer quantized payload for fp16/int8; math is fp32. |
| **CE** | Cross-entropy in nats per predicted byte (natural log). Lower is better. |
| **savefile vs sidecar** | TEENV600 (`PATH`): weights/state/metadata. TEENVOPT (`PATH.opt`): Adam moments (fp32 v1 or q8 v2) + RNG key/cursor. Resume needs both; eval/gen only the savefile. |
| **scan mode** | Scan-compatible architecture: input-only candidate/gate, exact parallel prefix scan, savefile section 27. |
| **online training** | Adjacent byte pairs in file order; no shuffling, no epochs, no tokenizer. |

## Throughput (measured, radv/integrated GPU, n=512 L=1 fp32)

The per-chunk training step is one submitted GPU encoder. At the default
`--chunk 1` that is ~24 dispatches **per byte** (L=1 recurrent spine), so the
default run is **dispatch-bound**: the GPU idles between the small kernels
while the host encodes and submits. Measured on this tree (2026-12-30):

1. **The rate "ramps" over the first ticks, then is flat.** The `[train]`
   line's `tok/s` is an EMA (`0.25·new + 0.75·old`), so early windows print a
   low smoothed value while the *instantaneous* rate is already steady
   (measured per-tick instantaneous rates are flat to ±1% after ~15 ticks at
   20000 tokens; the smoothed line starts ~40% low). This display ramp is
   **not** a training slowdown: all GPU buffers are allocated once at engine
   start; nothing grows per token; no snapshot, readback or reseat occurs
   without its flag.
2. **Absolute tok/s is raised by chunking.** `--chunk C` amortizes the ~24
   dispatches and the decode/zero/Adam/writeback chain over C bytes (one Adam
   update and one SR writeback per chunk — the documented chunk law). Measured
   at the default width: chunk 16 → **+54%** (887 vs 576 tok/s). On the
   `--ssd` spine the lever compounds with the **chunk-parallel backward**
   (12 launches per layer, O(1) in C; the per-t ds-recurrence walks t in
   registers bit-exactly — the CE loss trace and all saved artifacts are
   byte-identical to the serial backward, pinned by
   `gpu_ssd_state_commits_match_the_host_mirror`; 8192-token sweep): chunk
   1/2/4/8/16/32/64 → 566 / 1104 / 2099 /
   3844 / 6618 / 9867 / **14833 tok/s** (26× the recurrent default). Past 64
   the argmax keeps moving: 128/192/256/512 → 23.2k / 28.7k / 32.5k / **35.9k
   tok/s** (c=1024 sags to 32.7k). `--dstate` p at the sweep argmax → p=4
   1.07× / p=16 (default) / p=64 0.63×; per-layer cost is now ≈flat, but
   larger `--layers` still costs (L=2 0.62×, L=4 0.37× at c=512). **Quality
   caveat, measured:** larger chunk is NOT CE-neutral on this spine at a
   fixed token budget — argmax-row CE 4.02 @ c=512 vs 3.62 @ c=64 (3.97 @
   c=1); a chunk retune trades speed for worse CE per token (it is the
   documented mini-batch trade-off, now with numbers). The default stays
   per-byte online; cross-spine at c=64 L=1: ssd ≈ scan ≫ recurrent
   (14834 / 14850 / 922 tok/s).

Snapshot cadence (`--save-every N`) measured **≈ nil average-rate cost** here
(561 vs ~561 tok/s at the same 8000 tokens with and without cadence 512):
each boundary pays one synchronous device readback (~1.3 MB fp32 Adam) and
the artifact I/O runs on a writer thread (prune included), so slow disks no
longer stall the loop. Snapshots remain opt-in; the final `--save` pair is
written once, after the loop, on the main thread.

## Data preparation

Any **non-empty raw byte file** is a valid corpus; teen6 trains on adjacent
pairs `(byte[t], byte[t+1])` in file order.

- `--max-tokens` counts **training steps (byte pairs)**, not a context length
  (the recurrent state carries information forward; there is no window
  preset).
- `--heldout-frac` (default `0.1`) records a **held-out tail** carve in the
  savefile (`heldout_start`); `eval` walks that tail of `--source`.
- Training does **not** stop at the carve: when the run target reaches the
  carve (`target >= heldout_start`), train prints an in-sample warning.
  `eval` prints its note only when the carve starts *strictly before* the
  recorded trained end, so at exact equality train can warn while eval stays
  silent.

**Concrete example:** a 100,000-byte corpus carves at byte 90,000;
`--max-tokens 80000` keeps the eval genuinely held out:

```sh
target/release/teen6 train --source corpus.bin --max-tokens 80000 --save run.bin
target/release/teen6 eval --load run.bin --source corpus.bin
```

Eval normally uses the training source; the savefile's **stored carve wins**
and `--heldout-frac` on `eval` only controls the mismatch note.

## Model and training configuration examples

These are **starting points, not quality guarantees**; throughput and VRAM
depend heavily on GPU, driver, and corpus.

```sh
# SMALL — quick experiments
target/release/teen6 train --source shakespeare.txt \
  --hidden 256 --slab 64 --layers 2 --chunk 16 \
  --matter-rung R0 --state-rung fp32 --max-tokens 32768 --save small.bin

# DEFAULT — hidden 512, one block, per-byte online (all flag defaults)
target/release/teen6 train --source shakespeare.txt --save run.bin

# BIG — wider
target/release/teen6 train --source shakespeare.txt \
  --hidden 1024 --slab 64 --layers 4 --chunk 16 \
  --max-tokens 65536 --save big.bin

# DEEP — mixed rungs, 8-bit Adam
target/release/teen6 train --source shakespeare.txt \
  --hidden 256 --slab 64 --layers 4 --chunk 16 --mixed-rungs \
  --adam-state int8 --max-tokens 32768 --save deep.bin

# SCAN — scan-compatible architecture (section 27)
target/release/teen6 train --source shakespeare.txt \
  --hidden 512 --slab 64 --layers 4 --chunk 32 --scan \
  --max-tokens 65536 --save scan.bin
```

`--mixed-rungs` stores embedding/head/norms in R0/fp16 and middle matrices in
R1/int8; `--adam-state int8` writes a v2 sidecar and is legal at any
`--layers` in 1..=64.

## Parameter counts

```
P(n,L)      = 4L·n² + (2L + 513)·n + 256    (recurrent blocks, section 26)
P_scan(n,L) = 2L·n² + (2L + 513)·n + 256    (scan blocks, section 27)
P_ssd(n,L,p) = L·(n² + 3·n·p + 7·n + p) + 513·n + 256   (ssd blocks, section 28)
P_patch(n,L,p) = P_ssd(n,L,p) + (L−2)·((13n²)/4 + n)    (patched ssd, section 28)
```

The `P_ssd` per-layer term is `n² + 3·n·p + 7·n + p`: `w_ssd_x` (n×n) plus the
three p×n tensors `w_ssd_b`/`w_ssd_c`/`w_ssd_a` (3·n·p), the item-2 conv taps
`w_conv` (n×4) with the carried `b`/`norm_g`/`d_skip` (7·n) and the per-head
bias `b_ssd_a` (p). `P_patch` adds its term only on a `--patch-every` build
with `--layers ≥ 3` (where patching is lawful): the interior layers `1..=L−2`
are patched, and each patched layer carries `W_patch n·(n/4)` + `D n·2n` +
`W_d n·n` + the `d_0` bias = `(13n²)/4 + n` extra parameters (n even ⇒ exact;
pinned: `P_patch(16,5,4,P=2) = 13828`).

`P_scan` omits the two recurrent `n×n` matrices per block — exactly `2L·n²`
fewer parameters. `P_ssd` carries the per-head gate: `w_ssd_b` (p×n), `w_ssd_c`
(p×n), `w_ssd_x` (n×n), `w_ssd_a` (p×n, one row per head — exact-zero rows at
init) and `b_ssd_a` (p logits, one per head; ladder init S4D-log) plus the D
skip vector (n) per block. `tests/laws.rs` pins all three formulas against the
tensor composition, and the GPU pack layout's Adam lane universe equals
`P_ssd` (slot 4 = `b_ssd_a` is a real trained 1·p R0 tensor — the layout and
the savefile law agree, so resume validates).

## CLI spine flags

```sh
target/release/teen6 train --source shakespeare.txt \
  --hidden 512 --slab 64 --layers 4 --chunk 32 --ssd --dstate 16 \
  --max-tokens 65536 --save ssd.bin

# RATE MODIFIERS — one per build: patch pooling (item 4) or SWA interleave (item 3).
target/release/teen6 train --source shakespeare.txt \
  --hidden 512 --slab 64 --layers 8 --chunk 16 --ssd --dstate 16 \
  --patch-every 4 --max-tokens 65536 --save patched.bin
target/release/teen6 train --source shakespeare.txt \
  --hidden 512 --slab 64 --layers 8 --chunk 32 --ssd --dstate 16 \
  --swa-every 4 --swa-window 256 --max-tokens 65536 --save swa.bin
```

SWA flag rules (`--swa-every N`, `N` in `1..=16`; `--swa-window W`, `W` in
`16..=1024`): presence of `--swa-every` turns SWA on (the master switch) and
interleaves one hybrid SWA layer at every position `l` with
`l % N == N − 1` (`N = 1` ⇒ every layer); `--swa-window` sets the unified
causal window `W`, requires `--swa-every`, and a plain `--ssd` train without
these flags stores the collapse pair `(0, 0)` (never refuses). The SWA build
needs an even `--hidden ≥ 8`, and the GQA head-group law — whenever an SWA
layer is active, `h_q % h_kv` must be `0` — is refused at CLI parse (both
flag orders), at the device pregate, and at savefile load. Both flags are
refused with `--scan` and off the ssd spine; the section-28 header records
the pair.

Patch flag rules (`--patch-every P`, `P` in `1..=64`; presence turns patching
on, ssd-spine only): refused together with `--ssd`-less builds, `--scan`, and
`--swa-every` (at most one layer-rate modifier); requires `--layers ≥ 3`
(byte stem 0, patched interior layers 1..=L−2, byte decoder L−1), an even
`--hidden ≥ 4` (the patch width `q = n/4` needs `n` even) and `--chunk ≥ P`
(a chunk shorter than P has no patch tokens). `P` need not divide `--chunk`:
the trailing partial group of a chunk pools over the bytes it actually holds
(the zero-arm group law — the only chunk rule is the ≥ P floor). Adds
`(13n²)/4 + n` parameters per patched layer (`P_patch` above).

`--ssd` is mutually exclusive with `--scan`; `--dstate` (default 16, range
1..=256) is the SSD state dimension `p` and requires `--ssd`. Repeated value
flags take the FIRST occurrence (`--seed 5 --seed 9` ≡ `--seed 5`; pinned by
tests/cli_swa.rs). Evaluation and generation need no flags — the spine and
`p` are recorded in the savefile.

## Size reference

Measured (R0/fp32 matter, `--slab 64`, fp32 state):

| Config | Parameters | TEENV600 savefile | `.opt` sidecar (v3) |
|---|---:|---:|---:|
| n=256, L=2 | 656,896 | 1,328,056 B (~1.27 MiB) | 5,255,380 B (~5.01 MiB) |
| n=1024, L=4 | 17,310,976 | 34,914,232 B (~33.3 MiB) | 138,488,020 B (~132.1 MiB) |

More measured deltas at n=256, L=2: `int8` state adds **780 B**, `fp16` state
**1,536 B** to the savefile; a scan savefile (n=256, L=4, fp32 state) is
**1,332,216 B**. Other matter rungs change the savefile size (R1/R2 code and
alpha bytes differ). Layout (from `model_len` in `src/savefile.rs`): magic
8 B + 7 section framings (20 B each) + fnv1a32 trailer 4 B + s1 32 B + s5
(16 B + last-layer state payload) + s6 24 B + s7 40 B + s8 8 B + s9 8 B + the
deep payload (per tensor: 56-byte header + code bytes + alpha bytes; plus
per-block bias/norm/state vectors). R0 codes are 2 B/value, R1 1 B/value, R2
2-bit packed; alphas are one fp8-e4m3 byte per slab row.

The sidecar is exactly `212 + 8·P(n,L)` bytes for fp32 Adam (v3 sections
`{1,2,3,4}`) and `236 + 136·ceil(P(n,L)/64)` for q8 (v3 sections
`{1,4,5,6}`); at n=256, L=2 that is 5,255,380 and 1,396,140 bytes — verified.
Legacy v1/v2 sidecars (`196 + 8·P` and `220 + 136·ceil(P/64)`) still load.

## Train flag reference

### Data and run length

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--source PATH` | required | Non-empty raw byte file to train on. |
| `--max-tokens N` | `262144` | Integer ≥ 1. Training steps (byte pairs); on `--resume` means **additional** tokens. |
| `--heldout-frac F` | `0.1` | Finite float in `[0,1)`; the tail fraction recorded as the carve. |
| `--seed S` | `388822` | Decimal `u64` (the default is `0x5EED6`). |

### Model shape and storage

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--hidden N`, `-d N` | `512` | ≥ 1. Pre-gate: ≤ 46148 (u32 draw-stream ceiling) and within the device's `max_buffer_size`. |
| `--slab N` | `64` | `u32` in `1..=256`; quantization group size. |
| `--layers N` | `1` | Integer in `1..=64`; every count runs the same deep engine. |
| `--chunk N` | `1` | Integer in `1..=4096`; bytes per BPTT chunk / optimizer update; 1 = per-byte online. |
| `--mixed-rungs` | off | Boolean flag (no value): embedding/head/norms R0/fp16, middle matrices forced to R1/int8. |
| `--scan` | off | Boolean flag (no value): input-only candidate/gate with an exact parallel prefix scan; savefile section 27; must match on `--resume`. |
| `--ssd` | off | Boolean flag (no value): the SSD/Mamba-2 spine (per-head decay gate, B/C/X projections, D skip; p×n state per layer); savefile section 28; mutually exclusive with `--scan`; must match on `--resume`. |
| `--dstate N` | `16` | Integer in `1..=256`; the ssd state dimension `p`. Requires `--ssd` (refused off that spine); recorded in section 28 and validated on `--resume`. |
| `--swa-every N` | none | Integer in `1..=16`; presence turns SWA on (the master switch, ssd-spine only). Interleaves one hybrid sliding-window attention layer at every position `l` with `l % N == N−1`. Needs even `--hidden ≥ 8`; the derived GQA geometry must satisfy `h_q % h_kv == 0` (head-group law; both flag orders refused, and the device pregate + savefile load refuse a crafted geometry too). Refused with `--scan`. |
| `--swa-window N` | none | Integer in `16..=1024`; the unified causal window `W` of the interleaved SWA layers (RoPE + GQA). Requires `--swa-every` (a plain `--ssd` train collapses the window to 0, never refuses). Recorded in the section-28 header. |
| `--patch-every N` | none | Integer in `1..=64`; `P` = the pooled patch length in bytes; presence turns patching on (ssd only). Refused with `--scan`, `--swa-every`, or off the ssd spine; requires `--layers ≥ 3` (interior layers `1..=L−2` patched), even `--hidden ≥ 4` and `--chunk ≥ P` (`P ∤ chunk` is lawful — the partial tail group pools over the bytes it holds). Adds `(13n²)/4 + n` parameters per patched layer (`P_patch` above). |
| `--matter-rung R` | `R0` | Case-insensitive `R0`, `R1`, or `R2`. |
| `--state-rung S` | `fp32` | Case-sensitive `fp32`, `fp16`, or `int8`. |

### Optimization

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--eta-core F` | `1e-4` | Finite float > 0. Base/core learning rate. |
| `--eta-out-factor F` | `100` | Finite float, > 0 and ≤ 100. Output LR = `eta-core · factor` (default `1e-2`). |
| `--budget N` | `0` | `u64` token budget `B` for the F-A1 schedule; `0` = off on fresh runs (resume precedence below). |
| `--adam-state F` | `fp32` | `fp32` or `int8` (any `--layers`): block-scaled 8-bit Adam, 64-parameter blocks, one f32 scale per moment per block, int8 `m`/u8 `v`, stochastic rounding. Sidecar v3 (q8); must match on `--resume`. |

### Checkpoints

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--save PATH` | none | Writes `PATH` and `PATH.opt`; without it no artifact is written. |
| `--save-every N` | none | Integer ≥ 1; requires `--save`. Snapshot cadence at internal flush boundaries. |
| `--keep-snapshots K` | `2` | Integer ≥ 1. Keeps the newest K snapshot pairs; the final pair is never pruned. |
| `--resume PATH` | none | Resumes from `PATH` plus `PATH.opt`; shape flags must match (exit 3 on mismatch). |

Value tokens that start with `-` are accepted only when they parse as a
number (so `--source -1` reads a file literally named `-1`); `-h`/`--help`
anywhere in argv prints usage and exits 0.

## What train prints

Progress is a `\r`-updated stderr line, emitted once at least 128 tokens have
passed since the previous tick:

```text
[train] t/target tok  pct% ce X ema Y rate tok/s eta H:MM:SS
```

The final stdout report is one line:

```text
tokens=... ce_window=... wall_secs=... tok_per_sec=... h1=... h2=...
```

`ce_window` is the mean online training CE over the current session's rows;
`tokens` is the absolute position (including earlier sessions on resume);
`h1`/`h2` are the unigram/bigram entropies (nats) of the carve of the current
invocation's source.

## Checkpoints, snapshots, and resume

**Artifact pair.** `--save` writes `PATH` (TEENV600) and `PATH.opt`
(TEENVOPT) atomically: write `PATH.tmp`, `fsync`, rename over the
destination, best-effort parent-dir sync. A failed final write is fatal; a
failed snapshot write is reported and the run continues.

**Snapshots.** With `--save-every N`, a snapshot is written at each internal
flush boundary whose absolute token count is an exact multiple of `N`
(`PATH.snapN`, `PATH.snapN.opt`) — **not** an exact every-N-tokens
guarantee. `--keep-snapshots K` prunes the oldest pairs (`.opt` siblings are
swept with their snapshot and not counted separately); the final pair is
never pruned; pruning is skipped for extension-less `--save` paths.

**Resume.** `--resume` loads `PATH` plus `PATH.opt` and assumes the **same
source stream** (the corpus must extend past the checkpoint's token
position). Mismatch is exit 3. Most shape flags are *not* stored — repeat
them (v3 sidecars additionally record chunk geometry and the Adam update
counter):

- `--hidden`, `--slab` must match the savefile and sidecar header.
- `--layers`, `--chunk`, `--mixed-rungs`, `--scan`, `--ssd`, `--adam-state`
  must match the deep savefile/sidecar (`--scan` ↔ section 26 vs 27 vs 28;
  `--ssd` ↔ section 28; `--adam-state` ↔ fp32 vs q8 sections);
  `--state-rung` and `--matter-rung` are checked too. On section-28 files the
  recorded `--dstate` must match as well (exit 3).
- Chunk geometry **is stored** in v3 sidecars: a changed `--chunk` is refused
  and the Adam update counter resumes exactly. Legacy v1/v2 sidecars carry
  neither, so they fall back to `ceil(n_tokens / chunk)` and require the
  original `--chunk` to be repeated.

On resume, `--max-tokens` means **additional** tokens; the stored carve and
provenance carry forward, and `--save` may name a new artifact path:

```sh
target/release/teen6 train --source shakespeare.txt \
  --resume run.bin --layers 2 --chunk 16 \
  --max-tokens 16384 --save run-continued.bin
```

**Budget precedence on resume:** an explicit `--budget N` with `N > 0` wins;
an absent flag, or explicit `--budget 0`, falls back to the budget stored in
the sidecar.

## Evaluation

```sh
target/release/teen6 eval --load run.bin --source shakespeare.txt
```

Both `--load` and `--source` are required; eval is host-only.

- The **stored carve wins**: eval walks the tail of `--source` from
  `heldout_start`; `--heldout-frac` only controls the mismatch note.
- If the stored carve leaves no bytes in this source (e.g. `heldout_start` ==
  source length), eval fails with exit 2.
- If the carve starts before the recorded trained end, eval notes the walk CE
  is (partly) **in-sample** (see Data preparation for the equality edge vs
  train).
- Burn-in is an absolute offset into the held slice: the first 4096 bytes are
  walked but not scored, so a held slice of ≤ 4096 bytes yields `CE NaN`.

Output lines:

```text
tick N CE X (H1 Y)
```

`N` is the window index; `CE` the mean cross-entropy over the scored part of
that window; the parenthesized `H1` is **CE minus the held-slice unigram
entropy** (a delta; negative beats the unigram baseline).

## Generation

```sh
target/release/teen6 gen --load run.bin --prompt-text "ROMEO:" --len 128
target/release/teen6 gen --load run.bin --prompt-b 6162 --len 64 --gen-temp 0.8

# Anti-loop combo for a model that already loops (memo item 5, on an existing savefile):
target/release/teen6 gen --load max.bin --prompt-text "ROMEO:" --len 256 \
  --gen-temp 0.9 --repetition-penalty 1.15 --min-p 0.05
```

- `--load` required; host-only. The recurrent state is bootstrapped from the
  savefile's per-layer states (warm path when the layer count matches, zeros
  otherwise); `--cold-start` always takes the zeros path.
- `--prompt-text STR` uses the string's bytes; `--prompt-b HEXBYTES` is an
  even-length hex byte string and **takes precedence**; neither given, the
  prompt is the single byte `0x61`. `--prompt-b ""` parses lawfully (zero
  bytes) and yields the **uniform-logits bootstrap** — an all-zeros 256-bin
  logit vector with zero prompt-state, so greedy emits `0x00` as the first
  byte.
- `--len N` defaults to `64`, range `1..=2^28`, counting generated bytes only.
- Decoding is **greedy by default** (`--gen-temp F`, finite `> 0`, enables
  temperature sampling); on exact logit ties greedy keeps the **lowest byte
  index** (strict comparison, first-seen argument max wins). All sampling
  controls default off, so the no-flag output is unchanged.
- Sampling pipeline, in order: UTF-8 mask → repetition penalty → temperature
  softmax → min-p → top-p → one RNG draw (greedy consumes none):
  `--repetition-penalty F` (finite `≥ 1.0`; `1.0` = off) is the CTRL-style
  penalty over the bytes in a rolling history window, `--rep-window N`
  (`1..=4096`, default `64`) is that window's length in bytes,
  `--top-p F` (`(0, 1]`; `1.0` ≡ off) is nucleus sampling and `--min-p F`
  (`[0, 1)`; `0` = off) keeps only probabilities `≥ max_prob · min_p`.
- `--cold-start` bootstraps the recurrent states to **zeros** instead of the
  savefile's per-layer states (even when the layer count matches), stopping
  topic contamination from the training-tail state.
- Sampling seed = savefile `gen_seed` XOR the chain term (`--gen-seed U64`
  wins, then `--seed`, then `388822`).
- With every control at its default, sampled output is byte-identical to
  the pre-`--repetition-penalty`/`--top-p`/`--min-p` behavior (same seed, same
  one-draw-per-byte chain; greedy consumes none).
- `--raw` writes raw bytes instead of lowercase hex; a closed pipe (`head`)
  ends with exit 0.
- A UTF-8 continuation mask is applied while sampling: lead bytes `C2–DF`,
  `E0–EF`, `F0–F4` require 1, 2, or 3 continuation bytes, and
  non-continuation logits are masked to `-inf` meanwhile.

## Exit codes and troubleshooting

| Code | Meaning |
|---:|---|
| `0` | Success. |
| `1` | Usage error, unknown/malformed flag, or a configuration the device refuses (e.g. the width pre-gate). |
| `2` | No GPU adapter, or runtime I/O error. |
| `3` | Savefile/sidecar integrity failure. |

Common issues:

- **No adapter (exit 2):** `train` needs a wgpu GPU-compute adapter; `eval`
  and `gen` do not. A missing `--resume` sidecar is also an I/O error (2).
- **Corrupt savefile/sidecar (exit 3):** bad magic, checksum mismatch,
  truncation, unknown sections, and payload/geometry violations are refused,
  never ignored; the sidecar loader is total over bytes (exit 3, no panic).
- **Legacy savefile (exit 3):** one-layer sections 20–25 or section 10 are
  refused (deep-only), as are the older `THZ0`/`WLAD`/`YNGM`/`VB01` formats.
- **Impossible width (exit 1):** the pre-gate refuses `--hidden` above 46148
  and widths whose deep RNG window `(P(n,L) + L·n)·4` B (ssd:
  `(P_ssd(n,L,p) + L·p·n)·4` B), BPTT activation
  cache `6·chunk·L·n·4 + chunk·(L + n + 1 + 256)·4` B, Adam window
  (fp32 `4·P` or q8 `68·ceil(P/64)` B), scan/aux workspaces
  (`2·chunk·n + chunk·(n + 256)` words on `--scan` **and** `--ssd`), the ssd
  workspace (`2·chunk² + chunk + 3·chunk·L·p + 2·chunk·L·n + L·n +
  (p·n + n + 3p + 2) + chunk·L·p·n` words), or `--slab` outside 1..=256
  exceed `max_buffer_size`/the u32 ceilings. Lower the offending flag.
- **Resume mismatch (exit 3):** repeat the saved shape flags; sidecar/savefile
  coherence (counters and parameter count) is checked.
- **Device loss:** some driver failures are fail-fast panics (often exit 101)
  rather than clean exit codes; R2 is the least-exercised matter rung on GPU
  paths.

## Learning-rate schedule (F-A1)

`--budget B` enables a host-only schedule multiplying the learning rate (the
output rate is always `eta_out_factor · eta(t)`); `t` is the absolute
1-indexed token position:

- **`B = 0`:** schedule off; `eta(t) = --eta-core` on fresh runs.
- **`B > 0`:** warmup over `W = max(1024, ceil(0.01·B))` tokens, linearly from
  0 to `eta`, then stable at `eta`.
- **Only when `B >= 8,000,000`:** over the final `D = ceil(0.20·B)` tokens,
  decay linearly from `eta` to `0.1·eta`, then hold:

  ```text
  eta(t) = eta · (1 - 0.9 · min((t - (B - D)) / D, 1))   for t > B - D
  ```

A pure function of absolute `(t, B)`, so it continues at the same absolute
positions across resumes (budget precedence: see resume).

## Tests

The suite is a set of law pins; the live count is whatever `cargo test` prints
(this tree is under concurrent development, so numbers are not written into a
sentence). The six pinned files, one-line roles:

| File | Role |
|---|---|
| `tests/laws.rs` | Savefile/param-law/RNG laws: section-28 wire laws, sidecar sizes, ladder/gate-bias init, conv identity, patch param + draw laws, crafted-header refusals. |
| `tests/deep_host.rs` | Host deep-mirror math: per-head ssd step vs independent rederivation, backward fixture vs hand computation, SWA backward hand-derivation pin. |
| `tests/gpu_deep.rs` | Hardware engine tests: adapter-conditional (skips cleanly with one `gpu: no adapter; skipping` line when enumeration finds none) — resume identity, chunk-commit host mirror, patch GPU↔host mirror, warm-vs-cold gen divergence. |
| `tests/cli_swa.rs` | CLI behavior of the SWA/patch flags, incl. the run-CLI binary harness (`CARGO_BIN_EXE_teen6` over `std::process::Command`): refusal tables, stored s28 pair, a real train roundtrip. |
| `tests/gen_cli.rs` | gen CLI: binary-harness refusals/help (f32-overflow, out-of-range, glued-value checks; `--help` lists the flags). |
| `tests/gen_sampling.rs` | gen sampling math: default-off identity, penalty/top-p/min-p math, RNG chain and determinism pins. |

```sh
cargo test --release                        # everything above in one go
cargo test --test gen_sampling --release    # sampling laws: default-off identity, penalty math, RNG chain
cargo test --test gen_cli --release         # binary black-box: gen flag validation, usage text, exit codes
```

`gen_sampling.rs` pins the memo-item-5 sampling laws against a tiny freshly
seeded deep model: `Sampling::default()` and penalty-1.0 identity, the
unique-byte CTRL penalty math (incl. ±inf/NaN and duplicate history bytes),
greedy consuming no RNG draws, `top_p 1.0`/`min_p 0.0` byte-identity, run
determinism under a fixed seed, and the 64-byte default history window.
`gen_cli.rs` writes a tiny deep savefile via the public `savefile::save` API
(default `Exec`, so gen runs the cold path) into `target/test_gen_cli/` and
exercises the built binary: hex output shape on the plain and full-flag
invocations, exit-1 refusals with the flag named in stderr (`--top-p 1.5`,
`--min-p 1.0`, `--repetition-penalty 0.9`, `--rep-window 0`, a value
glued onto the boolean `--cold-start`, and the too-large-for-f32
`--repetition-penalty`), an end-to-end no-op pin (identity-valued controls
reproduce the plain run byte-for-byte), and the `--help` listing of all new
flags. The GPU-touching files are `tests/gpu_deep.rs` and the run-CLI
success arms of `tests/cli_swa.rs`; both skip cleanly — one
`gpu: no adapter; skipping` line / one exit-2 `no usable adapter` line —
when the machine has no adapter, so the suite stays portable to CPU-only
machines. `Gpu::try_new()` is async and driven with `pollster::block_on`
(a `pollster` dev-dependency). The result artifacts of the historical perf
probes still sit at the repo root (`perf_probe_results.txt`,
`perf_ssd_sweep_results.txt`, the latter behind the Throughput numbers); the
probe binaries that generated them are not part of this checkout.

## Implementation contract (advanced)

The source documents its behavior as law-comments; `tests/` pins them.

1. **RNG stream.** The per-chunk draw window has capacity `P(n,L) + L·n`
   words (scan: `P_scan(n,L) + L·n`; ssd: `P_ssd(n,L,p) + L·p·n`); the cursor
   advances by the actual
   per-chunk draw total. When the next window would cross 2^32 the stream
   reseats to a fresh deterministic key (`restart_fresh` chain, cursor 0), so
   a cursor restart does not replay the same draw prefix; resume applies the
   same transition from the key stored in the sidecar, keeping uninterrupted
   and resumed runs bit-identical. Every window is fail-fast (`ensure_stream_window`). Window
   generation is bit-equal to sequential ChaCha8 draws.
2. **SR writeback.** R0/R1 quantize with unbiased stochastic rounding
   (`w_q = floor(w/δ)·δ + δ·Bernoulli({w/δ})`, so `E[ΔW_q] = ΔW` per step);
   R2 uses deterministic ternary quantization (D-twn) and consumes zero
   draws. The f16 codec is RTNE bit manipulation — never WGSL `round`.
3. **Precision and optimizer state.** fp32 math, logits, CE; Adam moments
   fp32 (v3 sections `{1,2,3,4}`) or block-scaled q8 (v3 sections
   `{1,4,5,6}`); legacy v1/v2 sidecars still load. TEENV600 carries no
   optimizer state; the sidecar does, so `--resume` restores Adam m/v, the
   update counter and the stream cursor. The sidecar loader is total over
   bytes.
4. **WGSL numerics.** Parity-tanh (series < 0.35, exp-form ≥ 0.35), stable
   sigmoid, RTNE codecs — shared with the host (`src/u.rs`).
5. **Softcap.** `tanh(logits/30)·30` is training-only; generation runs with
   it off (`gen_softcap` is a test seam — both CLI gen paths pass `false`,
   and deliberately no CLI flag exposes it); the WGSL kernels fold its
   gradient — do not simplify.
6. **Generation.** Prompt bootstrap with learning off, the UTF-8 continuation
   mask (`0xC2–DF`→1, `0xE0–EF`→2, `0xF0–F4`→3 pending; non-continuation
   logits −∞), greedy default, temperature sampling on the `gen_seed XOR`
   chain. Sampling pipeline order: UTF-8 mask → CTRL-style repetition penalty
   (per *unique* history byte: positive logit `/p`, negative `·p`, zero and
   ±inf/NaN unchanged; `p ≥ 1.0` is a no-op) over the rolling history window
   (`--rep-window`, default 64 bytes, seeded from the prompt's last bytes) →
   temperature softmax (max-subtract) → min-p (zero `probs < max_prob · min_p`,
   renormalize) → top-p nucleus (descending probs, ties by ascending byte
   index, crossing byte included, renormalized only if anything was excluded —
   `1.0` is byte-identical to off) → exactly ONE `gen_rng.next_f01()` draw and
   the CDF walk (fallback 255). Greedy (temp None) consumes NO draws; with
   temp Some it is one draw per generated byte. All controls default off, so
   default-off output is byte-identical to the prior behavior. `--cold-start`
   bootstraps the walk from zero states (the cold path) even when the
   savefile's per-layer states would have matched.
   **Deliberate delta vs memo.md:** `--cold-start` ships zeros-only — the
   memo's 64-byte dummy-warmup alternative was not taken (zeros already
   remove the training-tail contamination the memo targeted).
7. **Savefile integrity.** TEENV600 per-section framing
   `[u32 id][u64 len][u32 0][u32 fnv1a32]` + payload; core set
   `{1, 5, 6, 7, 8, 9, 26, 27, 28}`; exactly one spine section among
   {26, 27, 28} (every other combination refused, in any order); s5 is a
   bitwise-consistency-checked mirror of the last layer's state; legacy
   one-layer files are refused.
8. **No adapter.** Exit 2, one clear line, before partial state exists.
9. **Adam constants.** `ADAM_B1`/`ADAM_B2` and `GAMMA_CAND = 2/3` live in the
   kernel uni table and mirror `src/config.rs` — never changed in one place
   alone.
10. **Uni table budget.** The uniform block is 65 words: named fields 0..56
    plus the in-struct pads 57..60 and the host's trailing words 61..64
    reserved. Twelve of the 43..56 words (the ssd scalars and offsets:
    43, 46..56) live only on the `--ssd` spine, where `ssd_p != 0` selects
    the ssd reads in the shared kernels; the other two — u[44] (per-layer
    state words, read by `k_zero`) and u[45] (the layer-tensor stride, read
    by `layer_tid`) — are written and read on every spine.
    Wave B (item-2 conv) grew the ssd branch to 68 words (UNI_WORDS):
    0..45 named + u[46..66] the ssd workspace chain (+u[66] = the x̃
    staging c·l·n) + u[67] = the item-2 global-token chunk-base mirror for
    the conv ring/roll reads; the same bump moves `UNI_WORDS` and the
    uniform `min_binding_size` together (they did).
    Growing past the pad budget means bumping `UNI_WORDS` and the uniform
    `min_binding_size` together; the dead `state_words`/`adam_fmt`/
    `adam_qblock`/`scan` fields and the 4·n scratch slots were removed in the
    post-review cleanup.
11. **s28 conv law.** Every ssd block applies a causal depthwise k=4 conv on
    the normed input x before B/C/X/a: x̃_t[j] = Σ_{r=0..3} w_conv[j][r]·
    x_{t-r}[j]; taps w_conv (n×4, always R0 fp16) train via Adam, init =
    identity codes [1,0,0,0] with zero seed-stream draws (model bit-equal to
    pre-conv at init). The last three normed inputs ride the per-layer state
    row (ssd state words = dstate·nh + 3·nh, ring rolls per token/chunk with
    identical global-token semantics). P_ssd = L·(n² + 3·n·p + 7·n + p) +
    513·n + 256; old s28 savefiles refuse by the clen + state-payload laws
    (retrain required; s26/s27 unaffected). GPU wave-B: the four
    x-consumers stage k_ssd_conv's x̃ at uni[66] (dxc) and never the raw
    normed cache; the backward maps dX̃ → dx_normed purely within-chunk
    (truncated BPTT — d_hstate is zeroed per step), weight grads pair
    in-chunk (t, t−r) only; the conv and its ring/roll use ZERO seed-stream
    draws — state-ring quantization rides the per-user-word draw law
    (rng_state_base words that already existed, now +3·n longer).

### Deep-stack contract

- **Architecture.** Embedding → L pre-RMSNorm residual blocks → final
  RMSNorm → head; norm scales are trained fp16 parameters; each block's
  state is the minGRU state (one n-vector per layer on sections 26/27) or
  the p×n SSD state matrix (one per layer on section 28; both carry the
  quantized payload for fp16/int8 rungs).
- **Chunked BPTT.** `--chunk C` forwards C bytes keeping per-(byte, layer)
  activations, backpropagates in reverse while carrying the recurrent-state
  gradient, then performs **one** Adam update and **one** SR writeback.
  Gradients are averaged over the chunk (`g/C`); Adam bias correction counts
  updates (not bytes).
- **Mixed rungs.** `--mixed-rungs` stores embedding/head/norms in R0/fp16 and
  the middle matrices in R1/int8; without it every matrix uses
  `--matter-rung` (the head stays R0).
- **Scan law.** `--scan` selects input-only candidate/gate parameters (no
  recurrent matrices; `P_scan`), evaluates each chunk by an exact parallel
  prefix scan over affine coefficient pairs (doubling steps), writes section
  27. The same coefficient machinery carries the `--ssd` spine's per-head
  decay factors (section 28).
- **ssd law.** `--ssd` selects the SSD/Mamba-2 block (`p = --dstate`, default
  16): per-token `B_t = W_b·x̃_t, C_t = W_c·x̃_t, X_t = W_x·x̃_t + b` and a
  per-head decay gate `a_{t,i} = sigmoid(dot(w_ssd_a_row_i, x̃_t) +
  b_ssd_a[i])` (one row `i` per dstate head; the gate reads the conv output
  `x̃`, see the s28 conv law below, not the raw normed `x`). The bias
  inits S4D-log: `b_ssd_a[i] = logit(exp(−dt_i))` with `dt_i` drawn from a
  fixed log-space ladder across heads within `[5e-4, 0.7]`
  (`SSD_DT_MIN`/`SSD_DT_MAX`), so at the exact-zero `w_ssd_a` init the gate
  fires `a_i = exp(−dt_i)` — fast heads (≈0.5) forget bytes, slow heads
  (≈0.9995) remember context. `w_ssd_a` is exact-zero R0 at init and
  consumes zero RNG draws; the ladder is a pure host computation. State law
  `S_{t+1} = diag(a_{t,i})·S_t + B_t ⊗ X_t` decays per head (row-major p×n);
  output `y_t = S_{t+1}ᵀ·C_t + D ⊙ X_t`; the chunk-parallel
  form is exact for the output (prefix products `A_t`, decay matrix `M`,
  Gram `G`), while the carried state is the per-layer trajectory's final
  sequential slot (association-exact with the host mirror; S-14); writes
  section 28 recording `p`, which `eval`/`gen`/`--resume` validate.
  **Deliberate delta vs memo.md:** the memo's softplus/learnable-`dt`
  discretization was not taken — shipped is the fixed S4D-log ladder plus
  sigmoid gate, a pure init-only timescale assignment; a trained head may
  drift away from its ladder value (nothing clamps it) and stays
  overflow-safe by construction (sigmoid). Design constant:
  `SSD_DT_MAX = 0.7` puts the fastest init gate at `exp(−0.7) ≈ 0.497`.
- **q8 law.** Adam moments in 64-parameter blocks (one f32 scale per moment
  per block, int8 `m`, u8 `v`, stochastic rounding); the update uses the
  dequantized just-written moments, so resume continues exactly from the
  stored state; rounding reuses the per-parameter RNG words via
  domain-separated bijective mixes (the RNG window never grows); sidecar v3
  sections `{1,4,5,6}` are exactly `236 + 136·ceil(P/64)` bytes (legacy v2:
  `220 + 136·ceil(P/64)`).
- **RNG window law.** Capacity `P(n,L) + L·n` words (ssd: `P_ssd + L·p·n`);
  q8 leaves it unchanged.
- **Savefile law.** Sections 26 (recurrent), 27 (scan) or 28 (ssd): self-
  describing tensors, per-layer states, quantized state payloads; section 28
  records `--dstate`; exactly one of the three, in any order (26 + 27, 26 +
  28, 27 + 28 and 26 + 27 + 28 all rejected).
- **Resume law.** Repeat `--layers`, `--chunk`, `--mixed-rungs`, `--scan`,
  `--ssd`, `--adam-state` (and `--dstate` on section-28 files). v3 sidecars
  record the chunk geometry and the Adam update
  counter, so a changed `--chunk` is refused and bias correction resumes
  exactly; legacy v1/v2 sidecars fall back to `ceil(n_tokens/chunk)`.
  `--scan` must match section 26 vs 27 vs 28, `--ssd` the recorded `p`, and
  `--adam-state` sidecar v1/v2 vs v3.
- **Wire map (section 28).** The payload opens with an **8-word u64
  header** `[layers][mixed_rungs][nh][slab][dstate][swa_every][swa_window]
  [patch_every]`; words 5/6 are the `(swa_every, swa_window)` pair with the
  XOR pairing law — `swa_every ∈ {0} ∪ 1..=16`, `swa_window ∈ {0} ∪
  16..=1024`, exactly one of them zero (a plain `--ssd` train stores
  `(0, 0)`; word 7 is the patch rate, refused nonzero while `swa_every` is
  nonzero). The tensor stream then walks the layers on the **stride-13 slot
  map** (the GPU pack slot map `src/gpu/deep_pack.rs` mirrors): non-swa
  layers `[0]=w_ssd_b [1]=w_ssd_c [2]=w_ssd_x [3]=w_ssd_a [4]=b_ssd_a [5]=b
  [6]=norm_g [7]=d_skip [8]=w_conv`, then the `9..12` slot family (patch/swa
  are exclusive, so exactly one arm fills it): a plain-ssd (patch-off,
  swa-off) layer's slots `9..12` are `0×0` placeholders — lane-neutral, zero
  wire words — a patched layer's slots `9..12` stream right after its ssd
  block as the real patch block `[9]=w_patch [10]=D [11]=W_d [12]=d_0`, and
  on an SWA layer the ssd slots are `0×0` placeholders except the
  `b`/`norm_g` lanes, with `9..12` carrying the seeded `w_swa_q/k/v/o`
  tensors.
  **Deliberate delta vs memo.md:** patching is fixed-length pooling — every
  group of `P` consecutive bytes pools into one patch token (a chunk's
  trailing partial group pools over the bytes it actually holds); the
  memo's dynamic splitting on whitespace/UTF-8 boundaries was considered
  and not shipped.
- **Library entry point.** `train_stream_gpu(cfg)` delegates to
  `train_stream_gpu_ex(cfg, DeepOptions::default())` (layers 1, chunk 1, fp32
  Adam, no scan); deep runs pass `DeepOptions { layers, chunk, mixed_rungs,
  adam_state, scan, ssd, dstate, dstate_set, swa_every, swa_window,
  patch_every, patch_every_set }`; the driver is
  `crate::gpu::deep_driver::train_stream_gpu_deep`.

## Changelog note

The repo was cut to the **deep-only** layout:

- Removed the legacy one-layer engine: `GpuEngine` (`src/gpu/engine.rs`), the
  `engine.wgsl` module, and the one-layer pack layout in `src/gpu/pack.rs`;
  `train_stream_gpu_ex` now always delegates to the deep driver.
- Removed savefile sections 20–25 (write and read paths), `peek_layers`, and
  the legacy parameter layout; `Params { nh, slab, layers, mixed_rungs,
  deep: DeepParams }` — `deep` is no longer an `Option`; `param_count(nh)` is
  gone (`Params::param_count` = `DeepParams::param_count`). Legacy savefiles
  exit 3.
- Removed `Params::new`/`seed_fresh`/`row_dequant`, the `WritebackRule` enum,
  `state_writeback`, the legacy `eval::forward_ce`/`next_state`/
  `heldout_protocol`, and `gen::generate`/`generate_warm`.
- Slimmed `Exec` to `{ state, h_layers, h_q_layers, n_tokens, sr_seed,
  eval_shift, e_state_ema, wb_writes, wb_changes }` (legacy diagnostics
  fields removed); savefile s6 is now 24 bytes `{wb_writes, wb_changes,
  e_state_ema}`; s5 mirrors the last layer's state and is checked bitwise.
- Relaxed the CLI: `--layers` accepts 1..=64 and deep options (`--chunk > 1`,
  `--mixed-rungs`, `--scan`, `--adam-state int8`) no longer require
  `--layers ≥ 2`; `TrainCfg` lost its unused prompt/gen fields (the `gen`
  verb parses its full flag set directly from argv: `--load`, `--prompt-b`,
  `--prompt-text`, `--len`, `--gen-temp`, `--gen-seed`/`--seed`,
  `--repetition-penalty`, `--rep-window`, `--top-p`, `--min-p`, `--raw`,
  `--cold-start`; later waves added the memo-item-5 sampling controls and
  `--cold-start` to that parse surface).
- Byte-compatible where it matters: the `TEENV600` magic, per-section
  framing, sections 1/5/6/7/8/9 semantics of deep files, the 26/27 payloads
  and sidecar v1/v2 formats are unchanged (v3 adds the update counter and
  chunk geometry). The GPU adapter gate asked for 28 storage buffers at the
  cut (33 before); the ssd spine added one workspace buffer and the per-head
  wave a static bias buffer (30) — the slot-4 fix retired the bias buffer
  again, for today's 29.
- New integration tests: `tests/laws.rs`, `tests/deep_host.rs`,
  `tests/cli_swa.rs`, `tests/gen_cli.rs`, `tests/gen_sampling.rs`,
  `tests/gpu_deep.rs` (the GPU-touching tests skip cleanly without an
  adapter);
  the older `tests/cli_blackbox.rs`/`tests/gpu_smoke.rs` suites of that era
  are not part of this checkout.
