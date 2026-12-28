# teen6 — a tiny GPU-trained byte-level online language model

teen6 trains a language model **online, one byte at a time, on a GPU**. It has a
256-byte vocabulary (every possible byte, **no tokenizer**), one minGRU-style
recurrent layer, fp32 math and Adam (fp32 by default; deep stacks can use 8-bit
Adam), and R0/R1/R2 weight storage (fp16, int8, or ternary). Weights are stored
in their quantized "matter" form: R0/R1 weight writeback uses unbiased
stochastic rounding, R2 uses deterministic ternary quantization, and there is
no fp32 master copy.

Only **`train` needs a GPU adapter**. **`eval` and `gen` are host-only** walks over
a saved model, so you can inspect and sample a checkpoint on a machine without a
GPU.

| Verb | GPU needed? | What it does |
|---|---|---|
| `train` | yes | Trains online from a raw byte file; optionally writes checkpoints. |
| `eval` | no | Scores the held-out tail recorded in a savefile. |
| `gen` | no | Generates continuation bytes from a savefile. |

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

`--save run.bin` writes **two files**:

- `run.bin` — the TEENV600 savefile (weights, recurrent state, and metadata).
- `run.bin.opt` — the TEENVOPT sidecar (Adam moments, RNG stream cursor, and
  schedule state). Keep the pair together; `--resume` needs both.

`gen` prints **only the generated continuation bytes**, as lowercase hex (the
prompt is not echoed). Decode the hex back to raw bytes with `xxd`, or pass
`--raw` to have `gen` write the raw bytes to stdout directly (no `xxd` needed;
the default stays hex):

```sh
target/release/teen6 gen --load run.bin --prompt-text "ROMEO:" --len 64 --raw
target/release/teen6 gen --load run.bin --prompt-text "ROMEO:" --len 64 | xxd -r -p
```

The decoded bytes are raw output; they will look like text only when they are
valid UTF-8.

## Requirements and build

- A Rust toolchain (the repo pins stable via `rust-toolchain.toml`) and Cargo.
- For `train`: a GPU adapter/device supported by wgpu. For `eval` and `gen`:
  no GPU is required.
- Dependencies are ordinary, non-feature-gated crates (`wgpu` 30 and `pollster`).

```sh
cargo build --release
# binary: target/release/teen6
```

`-h` / `--help` (before or after the verb) prints the full usage line and exits 0.

## Concepts glossary

| Term | Meaning |
|---|---|
| **hidden** (`n`, `nh`, width) | Size of the recurrent state vector, set by `--hidden` / `-d` (default 512). This is the model width, **not** a layer count. |
| **layers** | Number of stacked minGRU blocks, set by `--layers` (default 1). `1` is the legacy model; `≥ 2` is the deep pre-RMSNorm residual stack. |
| **chunk** | Bytes per BPTT chunk / optimizer update for the deep stack, set by `--chunk` (default 1 = online). |
| **slab** | Quantization group size for weight storage: a run of columns sharing one scale (default 64). It is **not** a layer or a context window. |
| **matter rung** | How weights are stored: `R0` = fp16, `R1` = int8 with per-slab scales, `R2` = ternary with per-slab scales. Math is still fp32. |
| **state rung** | How the recurrent hidden state is stored in the savefile: `fp32` uses no quantized `h_q` payload, while `fp16`/`int8` add one with stochastic rounding. The savefile also carries the fp32 state vector, so quantized state rungs add `h_q` bytes rather than replacing that fp32 copy; math is still fp32. |
| **CE** | Cross-entropy in nats per predicted byte (natural log). Lower is better. |
| **savefile vs sidecar** | The TEENV600 savefile (`run.bin`) holds weights/state/metadata. The TEENVOPT sidecar (`run.bin.opt`) holds Adam moments, the RNG cursor, and schedule state. Resume needs both; eval/gen need only the savefile. |
| **online training** | One pass over adjacent byte pairs in file order, updating after each token. No shuffling, no epochs, no tokenizer. |

## Data preparation

Any **non-empty raw byte file** is a valid corpus. teen6 reads the bytes exactly as
they are and trains on adjacent pairs `(byte[t], byte[t+1])` in file order.

- `--max-tokens` is the number of **training steps (byte pairs)**, not a context
  length. There is no context-window preset; the recurrent state carries
  information forward.
- `--heldout-frac` (default `0.1`) records a **held-out tail** at the end of the
  corpus. The carve start is stored in the savefile, and `eval` walks that tail.
- Training does **not** automatically stop at the carve. `train` prints an
  in-sample note when its target reaches the effective carve
  (`target >= heldout_start`; on resume this is the stored carve). `eval` prints
  one only when the stored carve starts before the recorded trained end
  (`heldout_start < trained_end`). At `target == heldout_start`, `train` can warn
  while `eval` does not.

**Concrete example:** for a 100,000-byte corpus, the default 10% carve starts at
byte **90,000**. The default `--max-tokens 262144` would train straight through
the tail. For a genuinely held-out eval, keep the step count below 90,000:

```sh
target/release/teen6 train --source corpus.bin --max-tokens 80000 --save run.bin
target/release/teen6 eval --load run.bin --source corpus.bin
```

Eval normally uses the **same source file** that was used for training. The
savefile's stored carve wins; `--heldout-frac` on `eval` only controls a
mismatch note.

## Model and training configuration examples

These are **starting points, not quality guarantees or hardware-independent
recommendations**. Throughput and memory use depend heavily on your GPU, driver,
and corpus. The default `--hidden 512` is also a reasonable baseline.

### SMALL — quick experiments

```sh
target/release/teen6 train \
  --source shakespeare.txt \
  --hidden 256 --slab 64 \
  --matter-rung R0 --state-rung fp32 \
  --max-tokens 32768 \
  --save small.bin
```

SMALL is a quick pipeline and experiment check.

### BIG — wider model

```sh
target/release/teen6 train \
  --source shakespeare.txt \
  --hidden 1024 --slab 64 \
  --matter-rung R0 --state-rung fp32 \
  --max-tokens 65536 \
  --save big.bin
```

BIG trades throughput for additional model capacity.

### LARGE — capacity/frontier example

```sh
target/release/teen6 train \
  --source shakespeare.txt \
  --hidden 8192 --slab 64 \
  --matter-rung R0 --state-rung fp32 \
  --max-tokens 4096 \
  --save large.bin \
  --save-every 960 --keep-snapshots 1
```

LARGE is a memory/frontier demonstration. At hidden=8192 the internal flush is
30 tokens, so `--save-every 960` aligns with flush boundaries.

**Warning:** the LARGE example is a capacity/frontier demonstration. It can be
extremely slow and may exceed GPU memory or driver limits. Reduce `--hidden`
(for example to 2048 or 4096) if it is refused or does not run on your device.
At this width, one savefile+sidecar pair is about **1.31 GiB**; with
`--keep-snapshots 1`, one retained snapshot plus the final pair is about
**2.62 GiB**.

The token counts above are example run lengths, not a quality ladder; LARGE
intentionally uses fewer tokens.

### DEEP — stacked pre-RMSNorm residual minGRU

```sh
target/release/teen6 train \
  --source shakespeare.txt \
  --hidden 256 --slab 64 --layers 4 --chunk 16 --mixed-rungs \
  --matter-rung R0 --state-rung fp32 \
  --max-tokens 32768 \
  --save deep.bin
```

`--layers N` (N ≥ 2) selects the deep stack from `more_depth.md`:

- byte embedding → N pre-RMSNorm residual minGRU blocks → final RMSNorm → output head;
- each block is `x = x + minGRU(RMSNorm(x))`, and the block's recurrent state is the minGRU state;
- `--chunk C` runs BPTT over C bytes and performs **one Adam/SR update per chunk** (`C = 1` is the online limit). Activations for every (byte, layer) are kept for the backward pass, which is the VRAM cost the depth notes warn about;
- `--mixed-rungs` keeps the embedding, output head and norm parameters in R0/fp16 while the large middle matrices run R1/int8;
- `--scan` opts into the scan-compatible architecture: candidate and gate are input-only (the recurrent matrices are omitted), so each chunk is evaluated by an exact parallel prefix scan. It requires `--layers ≥ 2`; the default (`scan=false`) keeps the historical recurrent minGRU. Scan savefiles use section 27; non-scan deep savefiles remain section 26;
- `--adam-state fp32|int8` selects the deep optimizer-state format (default `fp32`). `int8` is deep-only block-scaled 8-bit Adam: 64-parameter blocks, one f32 scale per moment per block, signed int8 `m` / unsigned u8 `v`, with stochastic rounding. For parameter count `P`, the q8 sidecar is v2 with sections `{1,4,5,6}` and exact size `220 + 136*ceil(P/64)` bytes; the fp32 sidecar remains v1 at `196 + 8P` bytes. Resume requires matching `--adam-state` and `--scan`;
- deep savefiles carry section 26 (`TEENV600`), or section 27 for scan mode; legacy one-layer savefiles are unchanged and still load.

For hidden width `n` and `L` blocks the exact deep parameter counts are:

```
P(n,L)      = 4L n^2 + (2L + 513) n + 256
P_scan(n,L) = 2L n^2 + (2L + 513) n + 256
```

`P_scan` omits the two recurrent `n×n` matrices per block, so the
scan-compatible stack has `2L n^2` fewer parameters.

Deep `eval` and `gen` are host-only walks over the same stack, exactly like the legacy model.

### Size reference

For hidden width `n`, the exact parameter count is:

```
P(n) = 2n^2 + 769n + 256
```

For the R0/fp32, slab-64 configuration used above:

```
savefile bytes = 129n^2/32 + 1583n + 3212
sidecar bytes  = 196 + 8*P(n)
```

The savefile formula is exact for the listed widths, where `n` is a multiple of
64; for arbitrary `n`, slab padding/alpha bytes can change the size.

| Example | hidden `n` | Parameters `P(n)` | TEENV600 savefile | `.opt` sidecar |
|---|---:|---:|---:|---:|
| SMALL | 256 | 328,192 | 672,652 B (~0.64 MiB) | 2,625,732 B (~2.50 MiB) |
| default | 512 | 918,272 | 1,870,476 B (~1.78 MiB) | 7,346,372 B (~7.01 MiB) |
| BIG | 1024 | 2,884,864 | 5,851,276 B (~5.58 MiB) | 23,079,108 B (~22.0 MiB) |
| LARGE | 8192 | 140,517,632 | 283,503,756 B (~270 MiB) | 1,124,141,252 B (~1.05 GiB) |

Byte counts are exact for the listed configuration; human-readable units are
rounded. Other matter/state rungs change the savefile size. For the fp32
sidecar, size depends only on `P(n)`; deep q8 sidecars use the v2 formula above.

There are **no head or context-window presets**: `--slab` only controls
quantization grouping. The legacy model has one recurrent layer; `--layers N`
(N ≥ 2) is the deep stack described above. The hard width ceiling is
`--hidden 46148` (the u32 RNG draw-stream ceiling), but that is an arithmetic
bound, **not a practical target**. The train pre-gate also refuses widths whose
Adam or RNG-window buffers exceed the device's `max_buffer_size`, often at a much
smaller width.

## Train flag reference

### Data and run length

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--source PATH` | required | Non-empty raw byte file to train on. |
| `--max-tokens N` | `262144` | Integer ≥ 1. Training steps (adjacent byte pairs). On `--resume`, means **additional** tokens. |
| `--heldout-frac F` | `0.1` | Finite float in `[0,1)`. Fraction of the tail recorded as the held-out carve. |
| `--seed S` | `388822` | Decimal `u64` (the default is `0x5EED6`). |

### Model shape and storage

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--hidden N`, `-d N` | `512` | Integer ≥ 1. Train pre-gate: ≤ 46148 and within the device's `max_buffer_size`. |
| `--slab N` | `64` | `u32` in `1..=256`. Quantization group size, not a layer count. |
| `--layers N` | `1` | Integer in `1..=64`. Number of stacked pre-RMSNorm residual minGRU blocks. `1` is the legacy single-layer model; `≥ 2` selects the deep stack (more_depth.md). |
| `--chunk N` | `1` | Integer in `1..=4096`. Bytes per BPTT chunk / optimizer update for the deep stack. `1` is online per-byte learning; `> 1` requires `--layers ≥ 2`. |
| `--mixed-rungs` | off | Boolean flag (no value). Deep stack only: embedding, output head and norm parameters stay R0/fp16 while the large middle matrices run R1/int8. Requires `--layers ≥ 2`. |
| `--scan` | off | Boolean flag (no value). Deep only: input-only candidate/gate (recurrent matrices omitted) with an exact parallel prefix scan over each chunk. Requires `--layers ≥ 2`; off keeps the historical recurrent minGRU. Uses savefile section 27; resume must match. |
| `--matter-rung R` | `R0` | Case-insensitive `R0`, `R1`, or `R2`. |
| `--state-rung S` | `fp32` | Case-sensitive `fp32`, `fp16`, or `int8`. |

### Optimization

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--eta-core F` | `1e-4` | Finite float > 0. Base/core learning rate. |
| `--eta-out-factor F` | `100` | Finite float > 0 and ≤ 100. Output LR = `eta-core * factor` (default `1e-2`). |
| `--budget N` | `0` | `u64` total token budget `B` for the F-A1 schedule. `0` disables the schedule on fresh runs; resume precedence is described below. |
| `--adam-state F` | `fp32` | `fp32` or `int8`. `int8` requires `--layers ≥ 2` (deep only): block-scaled 8-bit Adam with 64-parameter blocks, one f32 scale per moment per block, signed int8 `m` / unsigned u8 `v`, stochastic rounding. Writes sidecar v2; resume requires the same format. |

### Checkpoints

| Flag | Default | Constraints and meaning |
|---|---|---|
| `--save PATH` | none | Writes `PATH` and `PATH.opt`. Without it, no artifact is written. |
| `--save-every N` | none | Integer ≥ 1; requires `--save`. Snapshot cadence at internal flush boundaries. |
| `--keep-snapshots K` | `2` | Integer ≥ 1. Keeps the newest K snapshot pairs; the final `--save` pair is never pruned. |
| `--resume PATH` | none | Resumes from `PATH` plus `PATH.opt`; shape flags must match the saved model. |

### What train prints

Progress is a `\r`-updated stderr line, emitted at internal flush boundaries once
at least 128 tokens have passed since the previous tick:

```text
[train] t/target tok  pct% ce X ema Y rate tok/s eta H:MM:SS
```

The final stdout report is one line:

```text
tokens=... ce_window=... wall_secs=... tok_per_sec=... h1=... h2=...
```

`ce_window` is the mean online training CE; on a resumed run it is the mean over
the current session's rows only, just as `tok_per_sec` is session-scoped. On a
fresh run, `h1`/`h2` are the unigram/bigram entropies of the held-out carve
(nats). On resume, the artifact keeps saved provenance, but the report's `h1`/`h2`
come from the current invocation's carve calculation and can differ if
`--heldout-frac` changed. `tokens` is the absolute token position (including
earlier sessions on a resume). On a resumed run, `tok_per_sec` covers this
session's tokens and wall time.

## Checkpoints, snapshots, and resume

**Artifact pair.** Every `--save` writes `PATH` (TEENV600) and `PATH.opt`
(TEENVOPT). Writes are atomic: write `PATH.tmp`, `fsync`, rename over the
destination, then best-effort sync the parent directory. A failed final save or
sidecar write is fatal; a failed snapshot write is reported and the run
continues.

**Snapshots.** With `--save-every N`, a snapshot is written at each internal
flush boundary whose absolute token count is an exact multiple of `N`, named:

```text
PATH.snapN      PATH.snapN.opt
```

Because snapshots ride flush boundaries, this is **not an exact every-N-tokens
guarantee**. At very large widths the internal flush can shrink below 32 tokens,
so the cadence depends on both `N` and the flush boundaries. After each successful
snapshot, `--keep-snapshots K` prunes the oldest snapshot pairs; `.opt` siblings
are swept with their snapshot and are not counted as separate snapshots. The
final `PATH` / `PATH.opt` pair is never pruned. Pruning is skipped for
extension-less `--save` paths (for example `--save out`), so old snapshots are
not removed there; the `.bin` examples are unaffected.

**Resume.** `--resume PATH` loads `PATH` and `PATH.opt` automatically. The saved
shape replaces the construction flags, and any `--hidden`, `--slab`,
`--matter-rung`, or `--state-rung` you pass must match the file (exit 3 on
mismatch). For a non-default model, repeat the original shape flags. For a deep
savefile also repeat `--layers`, `--chunk`, `--mixed-rungs`, `--scan`, and
`--adam-state`; `--scan` and `--adam-state` must match the savefile/sidecar
(exit 3 on mismatch). q8 sidecars are deep-only. Resume also checks
sidecar/savefile coherence and assumes the **same source stream**; the corpus
must extend past the checkpoint's token position. The stored carve and
provenance are carried forward in the artifact, so a new `--heldout-frac` does
not re-carve the resumed run's saved metadata.

On resume, `--max-tokens` means **additional** tokens beyond the checkpoint.
`--save` may name a new artifact path:

```sh
target/release/teen6 train \
  --source shakespeare.txt \
  --resume big.bin \
  --hidden 1024 --slab 64 \
  --matter-rung R0 --state-rung fp32 \
  --max-tokens 16384 \
  --save big-continued.bin
```

`tests/opt_resume.rs` pins the resume law at hidden=32: with the same shape,
seed, and budget, a 128-token uninterrupted run and a 64-token run resumed for 64
more tokens produce byte-identical savefiles and sidecars.

**Budget precedence on resume:** an explicit `--budget N` with `N > 0` wins.
An absent `--budget`, or an explicit `--budget 0`, falls back to the budget `B`
stored in the sidecar. Consequently, a resumed schedule currently **cannot be
disabled** with `--budget 0`.

## Evaluation

```sh
target/release/teen6 eval --load run.bin --source shakespeare.txt
```

Both `--load` and `--source` are required. Eval is host-only.

- The savefile's **stored carve wins**: eval walks the tail of `--source` from
  the recorded `heldout_start`. `--heldout-frac` only controls a note when it
  disagrees with the fraction implied by the stored carve and this source.
- If the stored carve starts before the recorded trained end
  (`heldout_start < trained_end`, where `trained_end` is the recorded token count
  capped at the source length), eval prints a note that the walk CE is (partly)
  **in-sample**. This differs from train's `target >= heldout_start` warning: at
  equality, train can warn while eval does not.
- If the stored carve leaves no bytes in this source (for example,
  `heldout_start == source length`), eval fails with exit 2.

Burn-in uses an absolute offset into the held-out slice: the first 4096 bytes
are walked but not scored, and this offset is not reset for each window. A
held-out slice of 4096 bytes or fewer therefore yields `CE NaN`.

Output lines look like:

```text
tick N CE X (H1 Y)
```

`N` is the evaluation window index, `CE` is mean cross-entropy in nats over the
scored portion of that window, and the parenthesized `H1` is **CE minus the
held-slice unigram entropy** — a delta, not raw entropy. Negative values mean
the model beats the unigram baseline on that slice.

## Generation

```sh
target/release/teen6 gen --load run.bin --prompt-text "ROMEO:" --len 128
target/release/teen6 gen --load run.bin --prompt-b 6162 --len 64 --gen-temp 0.8 --gen-seed 7
```

- `--load` is required. Generation is host-only and starts from the hidden state
  stored in the savefile (zeros if no matching state is present), then processes
  the prompt with learning off.
- `--prompt-text STR` uses the string's bytes. `--prompt-b HEXBYTES` supplies raw
  bytes as an even-length hex string (for example `6162` = `ab`) and **takes
  precedence** over `--prompt-text`. With neither, the prompt is the single byte
  `0x61` (`'a'`).
- `--len N` defaults to `64`; allowed range is `1..=2^28`. It counts generated
  bytes only, excluding the prompt.
- Decoding is **greedy by default**. `--gen-temp F` (finite, > 0) enables
  temperature sampling.
- `--gen-seed U64` falls back to `--seed`, then to `388822`; the effective
  sampling seed is the savefile's `gen_seed` XOR that value.
- `--raw` writes the generated bytes to stdout as raw binary instead of hex
  text (no `xxd -r -p` needed); the default remains lowercase hex. A closed
  pipe (`head`) ends with exit 0.
- Output is continuation-only lowercase hex. A UTF-8 continuation mask is
  applied while sampling: lead bytes `C2–DF`, `E0–EF`, and `F0–F4` require 1, 2,
  or 3 continuation bytes, and non-continuation logits are masked to `-inf`
  meanwhile.

## Exit codes and troubleshooting

| Code | Meaning |
|---:|---|
| `0` | Success. |
| `1` | Usage error, unknown/malformed flag, or a configuration the device refuses (including the width pre-gate). |
| `2` | No GPU adapter, or runtime I/O error. |
| `3` | Savefile/sidecar integrity failure. |

Common issues:

- **"no usable adapter/device" (exit 2):** `train` needs a working wgpu adapter.
  Check your GPU drivers/backend. `eval` and `gen` do not need one.
- **Missing source:** `train` and `eval` require `--source`; a read failure is
  exit 2.
- **Missing sidecar:** `--resume` reads `PATH.opt` automatically. Keep the
  savefile and sidecar together; a missing sidecar is an I/O error (exit 2).
- **Resume mismatch (exit 3):** repeat the saved `--hidden`, `--slab`,
  `--matter-rung`, and `--state-rung`. Sidecar/savefile shape or counter
  mismatches are also integrity failures. For a deep savefile also repeat
  `--layers`, `--chunk`, `--mixed-rungs`, `--scan`, and `--adam-state` (the
  chunk geometry is not stored in the savefile; the Adam update counter is
  restored as `ceil(n_tokens / chunk)`). `--scan` must match section 26 vs 27,
  and `--adam-state` must match sidecar v1 fp32 vs v2 q8. q8 sidecars are
  deep-only; the legacy one-layer path refuses them.
- **Corrupt savefile (exit 3):** bad magic, checksum mismatch, truncation,
  unknown sections, and legacy `THZ0` / `WLAD` / `YNGM` / `VB01` tails are
  refused, not ignored.
- **Impossible width (exit 1):** `--hidden` above 46148, or a width whose Adam
  state (fp32 m/v or q8 blocks) or RNG-window buffers exceed `max_buffer_size`,
  is refused before allocation. Lower `--hidden`.
- **In-sample note:** this is a warning, not an error. Reduce `--max-tokens`
  below the carve start if you need a genuinely held-out eval.
- **Device loss:** some driver failures are fail-fast panics (often exit 101)
  rather than clean exit codes. On the development radv/amdgpu stack, the R2
  scale test `gpu_scale_rung_r2_n1024` is a known environmental context-loss
  failure; R2 is not as well validated as R0/R1.

## Learning-rate schedule (F-A1)

`--budget B` enables a host-only schedule that multiplies the learning rate.
Let `eta` be `--eta-core` and let `t` be the absolute 1-indexed token position.
The output learning rate is always `eta_out_factor * eta(t)`.

- **`B = 0`:** schedule off; `eta(t) = eta` (constant) on fresh runs.
- **`B > 0`:** warmup over `W = max(1024, ceil(0.01*B))` tokens, linearly from 0
  to `eta`, then stable at `eta`.
- **Only when `B >= 8,000,000`:** over the final `D = ceil(0.20*B)` tokens, decay
  linearly from `eta` to `0.1*eta`, then hold `0.1*eta`:

  ```text
  eta(t) = eta * (1 - 0.9 * min((t - (B - D)) / D, 1))   for t > B - D
  ```

The schedule is a pure function of absolute `(t, B)`, so it continues at the
same absolute positions across resumes. See the resume section for budget
precedence.

## Tests

```sh
cargo test --test laws --release      # host + GPU law benches
cargo test --test scale --release
cargo test --test big_scale --release
cargo test --test deep_smoke --release  # deep stack: host + GPU smoke/parity/learning
cargo test --test deep_race_probe --release  # deep regression: large-width dispatch, writeback races, 4-layer/512
cargo test --test adam_q8_host --release  # q8 sidecar v2 layout, exact size, roundtrip
cargo test --test adam_q8_gpu --release   # q8 GPU state, resume identity, learning, large dispatch
cargo test --test scan_host --release     # scan param count, section 27, host parity
cargo test --test scan_gpu --release      # scan/BPTT parity, learning, resume, large chunk
```

GPU benches skip cleanly when no adapter is available; host benches always run.
Tests use `shakespeare.txt` when present, otherwise a deterministic synthetic corpus.

The laws bench also pins save/load/save byte identity across all three matter
rungs and all three state arms (the six tested rung/state combinations), and the
measured RNG accounting: the full window capacity is `param_count + hidden`
words (26,944 at hidden=32). For R0 cold init at hidden=32,
`param_count(32) = 26,912` and first-step consumption is 24,832 draws.

As noted above, `gpu_scale_rung_r2_n1024` is a known environmental radv/amdgpu
context-loss failure on the development machine, not a portable quality signal
for R2.

## Implementation contract (advanced)

The source documents its behavior as law-comments; `tests/laws.rs` is the bench
that verifies them. These nine laws are the implementation contract.

1. **RNG stream.** The per-step RNG window has capacity `param_count(nh) + nh`
   words. Draw accounting is rung-specific: R0/fp16 uses per-scalar exit classes
   (±0, NaN, ±Inf, and |w| ≥ 2^16 consume no draw); R1 draws for every scalar of
   a nonzero-alpha slab; R2-coded matrices consume zero draws, but `w_out` and
   the biases remain R0/fp16 and still follow the R0 draw rule. The device cursor
   advances by the per-row actual totals. At R0 cold init with hidden=32,
   `param_count(32) = 26,912`, first-step consumption is 24,832 draws, and full
   window capacity is 26,944 words. Window generation is bit-equal to sequential
   ChaCha8 draws, and `ensure_stream_window` fails fast at the u32-draw ceiling
   with the remedies in the panic message.
2. **SR writeback.** For R0/R1 (and quantized state arms where applicable),
   `w_q = floor(w/δ)·δ + δ·Bernoulli({w/δ})` and `E[ΔW_q] = ΔW` per step. R1
   int8 slabs recompute their e4m3 scales fresh per writeback. R2-coded matrices
   instead use deterministic ternary quantization (D-twn) and consume zero draws;
   `w_out` and the biases remain R0/fp16 and still follow the R0 draw rule.
   RTNE f16 is done by bit manipulation, never WGSL `round`.
3. **Precision and optimizer state.** fp32 math, logits, CE, and default fp32
   Adam moments; no fp32 master weight copy — matter is the storage. **TEENV600
   itself stores no optimizer state; the TEENVOPT `.opt` sidecar does**, so
   `--resume` restores Adam m/v and the stream cursor. The fp32 sidecar is v1
   (`196 + 8P` bytes); deep `--adam-state int8` uses the v2 q8 sidecar
   (`220 + 136*ceil(P/64)` bytes). At the library level, a load without a sidecar
   starts `m = v = 0` (the documented first-window boost); CLI `--resume` always
   requires `PATH.opt`.
4. **WGSL numerics.** Parity-tanh (series < 0.35, exp-form ≥ 0.35), stable
   sigmoid, RTNE codecs.
5. **Softcap.** `tanh(logits/30)·30` is training-only; generation always runs
   with it off. Its gradient is folded inside the kernels — do not simplify.
6. **Generation.** Prompt bootstrap with learning off, UTF-8 continuation mask
   (`0xC2–DF`→1, `0xE0–EF`→2, `0xF0–F4`→3 pending; non-continuation logits
   −∞), greedy default, temperature sampling on the separate `--gen-seed`
   chain.
7. **Savefile integrity.** `TEENV600` uses per-section framing
   `[u32 id][u64 len][u32 0][u32 fnv1a32]` plus payload. `THZ0` / `WLAD` /
   `YNGM` / `VB01` tails are refused with exit 3, not ignored. Resume = load +
   continue: weights, state, and counters come from TEENV600; Adam moments
   (fp32 v1 or q8 v2) plus the RNG key/cursor come from TEENVOPT (law 3's
   `m = v = 0` is the library-level no-sidecar fallback). The sidecar loader is
   **total over bytes**: a malformed sidecar never panics — exit 3 with one line.
8. **No adapter.** Exit 2, one clear line, before any partial state exists.
9. **Adam constants.** The Adam bias-correction constants (`ADAM_B1` /
   `ADAM_B2`, `GAMMA_CAND = 2/3`) live in the kernel uni table and mirror
   `src/config.rs` — never changed in one place alone.

### Deep-stack contract (more_depth.md)

`--layers N` (N ≥ 2) selects a separate, descriptor-driven engine; the legacy
one-layer path above is unchanged.

- **Architecture.** Byte embedding → N pre-RMSNorm residual minGRU blocks →
  final RMSNorm → output head. Each block is `x = x + minGRU(RMSNorm(x))`; the
  block's recurrent state is the minGRU state. Norm scales are trained fp16
  parameters.
- **Chunked BPTT.** `--chunk C` forwards C bytes with per-(byte, layer)
  activations, backpropagates in reverse while carrying the recurrent-state
  gradient, then performs **one** Adam update and **one** SR writeback. Gradients
  are averaged over the chunk, and Adam bias correction counts updates (not
  bytes), so the learning-rate meaning is chunk-size independent. `C = 1` is the
  online limit.
- **Mixed rungs.** `--mixed-rungs` stores the embedding, output head and norm
  parameters in R0/fp16 and the large middle matrices in R1/int8. Without the
  flag every matrix uses `--matter-rung` (the output head stays R0).
- **Scan mode.** `--scan` selects the opt-in scan-compatible architecture:
  candidate and gate are input-only (recurrent matrices omitted), so each chunk
  is evaluated by an exact parallel prefix scan over affine pairs, not an
  approximation. It requires `--layers ≥ 2`; the default (`scan=false`) keeps
  the historical recurrent minGRU. The exact scan parameter count is
  `P_scan(n,L) = 2L n^2 + (2L+513)n + 256`. Scan models use savefile section
  27; resume requires the same `--scan` setting.
- **8-bit Adam.** `--adam-state int8` (deep only) stores Adam moments as
  block-scaled 8-bit values: 64-parameter blocks, one f32 scale per moment per
  block, signed int8 `m` and unsigned u8 `v`, stochastically rounded. The q8
  update uses the dequantized just-written quantized moments for the parameter
  step, so resume continues from exactly the state the sidecar stores (no
  fp32-only drift). q8 does not enlarge the RNG window: rounding reuses the
  existing per-parameter `rngd` words through domain-separated bijective mixes.
  The per-moment GPU buffer is `68*ceil(P/64)` bytes; sidecar v2 sections
  `{1,4,5,6}` are exactly `220 + 136*ceil(P/64)` bytes. `--adam-state fp32`
  remains the default and keeps the v1 sidecar (`196 + 8P` bytes).
- **RNG window.** Capacity is `deep_param_count(n,L) + L·n` words (scan mode
  uses `deep_param_count_scan(n,L) + L·n`); the cursor advances by the actual
  per-chunk draw total, with the same u32 reseat law as the legacy driver.
  `--adam-state int8` leaves this capacity unchanged.
- **Savefile.** Deep models are TEENV600 section 26 (self-describing tensors,
  per-layer states and quantized state payloads); scan-mode models use section
  27, which omits the recurrent matrices. A file carrying both 26 and 27 is
  rejected. Legacy sections 20–25 are omitted; legacy savefiles without section
  26/27 load exactly as before. The `.opt` sidecar is v1 for fp32 Adam and v2
  (sections `{1,4,5,6}`) for q8.
- **Resume.** Deep resume requires repeating `--layers`, `--chunk`,
  `--mixed-rungs`, `--scan`, and `--adam-state`; chunk geometry is not stored in
  the savefile, and the Adam update counter is restored as
  `ceil(n_tokens / chunk)`. `--scan` must match section 26 vs 27 and
  `--adam-state` must match sidecar v1 vs v2. q8 sidecars are deep-only; the
  legacy one-layer path refuses them.
- **Library entry point.** `train_stream_gpu(cfg)` keeps its legacy signature
  and behavior. Deep runs use `train_stream_gpu_ex(cfg, DeepOptions { layers,
  chunk, mixed_rungs, adam_state, scan })`; `DeepOptions::default()` is the legacy
  one-layer online configuration.
