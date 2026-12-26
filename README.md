# teen6-min

GPU-only, per-token byte-stream language model trained online by quantization-while-learning:
256 raw bytes (no tokenizer), minGRU-style gated spine, FP16/int8/ternary weight matter ("rungs")
written back every step through unbiased stochastic rounding, fp32 math/logits/Adam throughout,
TEENV600 savefile. A GPU adapter is required for `train`; `eval`/`gen` are host walks over the
savefile. The code carries no comments and no in-tree unit tests; the laws below are the
contract, and `tests/laws.rs` is the laws bench that verifies them (see "Laws bench").

## Build

```sh
cargo build --release   # wgpu 30 + pollster, normal dependencies, nothing feature-gated
```

## Verbs

| Verb | Required | Flags (default) |
|---|---|---|
| `train` | `--source` | `--max-tokens` (262144), `--hidden`/`-d` (512), `--slab` (64), `--eta-core` (1e-4), `--eta-out-factor` (100.0), `--heldout-frac` (0.1), `--seed` (0x5EED6), `--matter-rung R0\|R1\|R2` (R0), `--state-rung fp32\|fp16\|int8` (fp32), `--save` PATH, `--save-every` N (needs `--save`) |
| `eval` | `--load` | `--source` (held-out stream override) |
| `gen` | `--load` | `--prompt-b` HEX \| `--prompt-text` STR, `--len` (64), `--gen-temp` (absent = greedy), `--gen-seed` (falls back to `--seed`) |

`--matter-rung R1` trains with int8 matter (R2 = ternary); the rung is chosen at construction and
fixed. Savefiles round-trip all three matter rungs and all three state arms.
eval walks only the held-out carve recorded in the savefile (heldout_start): the tail of the --source bytes from that offset onward.

## Exit codes

`0` ok · `1` usage / unknown flag / malformed value (one stderr line names the offender) ·
`2` no GPU adapter or runtime I/O · `3` savefile integrity.

## Laws

1. ChaCha8 consumes exactly `param_count(nh)` draws per step; window generation is bit-equal to
   sequential draws; `ensure_stream_window` fails fast at the u32-draw ceiling with the remedies in
   the panic message.
2. SR writeback: `w_q = ⌊w/δ⌋·δ + δ·Bernoulli({w/δ})`, E[ΔW_q] = ΔW — per step, every rung. R1
   int8 slabs recompute their e4m3 scales fresh per writeback; R2 is ternary + unbiased SR. RTNE
   f16 by bit manipulation, never WGSL `round`.
3. fp32 math, logits, CE, Adam moments; no fp32 master weight copy — matter is the storage; moments
   never persisted, m = v = 0 after load (first-window boost is the documented behavior).
4. WGSL numerics: parity-tanh (series < 0.35, exp-form ≥ 0.35), stable sigmoid, RTNE codecs.
5. Softcap tanh(logits/30)·30 is training-only; generation always runs off (its gradient is folded
   inside the kernels — do not simplify).
6. Generation: prompt bootstrap with learning off, UTF-8 continuation mask (0xC2–DF→1, 0xE0–EF→2,
   0xF0–F4→3 pending; non-continuation logits −∞), greedy default, temperature sampling on the
   separate `--gen-seed` chain.
7. Savefile `TEENV600`, per-section framing `[u32 id][u64 len][payload]` + checksums. THZ0 / WLAD /
   YNGM / VB01 tails are refused with exit 3, not ignored. Resume = load + continue (seed, tick,
   SR counters from the file).
8. No adapter: exit 2, one clear line, before any partial state exists.
9. Adam bias-correction constants (`ADAM_B1`/`ADAM_B2`, `GAMMA_CAND = 2/3`) live in the kernel
   uni table and mirror `src/config.rs` — never changed in one place alone.

## Laws bench

`cargo test --test laws --release` runs 14 benches against the laws above (GPU benches skip on
machines without an adapter; host benches always run). Fixture: `shakespeare.txt` when present,
else a deterministic synthetic corpus. The bench pins the *measured* semantics of law 1: the
rng window is ≥ `param_count + hidden` words and consumption is value-class aware (exactly-zero
scalars draw nothing — at cold init the first step consumes 24832 of 26912 scalars at hidden=32),
with the device cursor (`rb[271]`) advancing in exact lockstep by the per-row totals.
