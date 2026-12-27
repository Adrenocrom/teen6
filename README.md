# teen6-min

GPU-only, per-token byte-stream language model trained online by quantization-while-learning:
256 raw bytes (no tokenizer), minGRU-style gated spine, FP16/int8/ternary weight matter ("rungs")
written back every step through unbiased stochastic rounding, fp32 math/logits/Adam throughout,
TEENV600 savefile. A GPU adapter is required for `train`; `eval`/`gen` are host walks over the
savefile. The code documents its behavior as law-comments (doc comments stating the
measured contract); the laws below are the contract, and `tests/laws.rs` is the laws
bench that verifies them (see "Laws bench").

## Build

```sh
cargo build --release   # wgpu 30 + pollster, normal dependencies, nothing feature-gated
```

## Verbs

| Verb | Required | Flags (default) |
|---|---|---|
| `train` | `--source` | `--max-tokens` (262144), `--hidden`/`-d` (512), `--slab` (64), `--eta-core` (1e-4), `--eta-out-factor` (100.0), `--heldout-frac` (0.1), `--seed` (0x5EED6), `--matter-rung R0\|R1\|R2` (R0), `--state-rung fp32\|fp16\|int8` (fp32), `--save` PATH, `--save-every` N (needs `--save`), `--resume` PATH, `--budget` N (0 = LR schedule off on fresh runs [default]) |
| `eval` | `--load` | `--source` (held-out stream override) |
| `gen` | `--load` | `--prompt-b` HEX \| `--prompt-text` STR, `--len` (64), `--gen-temp` (absent = greedy), `--gen-seed` (falls back to `--seed`) |

Machine-wide range limits (independent of the device): `--hidden ≤ 46148`
(`MAX_LAWFUL_NH`, the u32 draw-stream ceiling) and `--slab ≤ 256` (the R1/R2
writeback trit scratch is a fixed `array<u32,256>`); both are refused at parse
with exit 1. `--len ≤ 2^28` and `--heldout-frac ∈ [0,1)` are likewise parse-time
refusals.

`--matter-rung R1` trains with int8 matter (R2 = ternary); the rung is chosen at construction and
fixed. Savefiles round-trip all three matter rungs and all three state arms.
eval walks only the held-out carve recorded in the savefile (heldout_start): the tail of the --source bytes from that offset onward.
The carve is genuinely held out only when the trained span stayed below it
(`target < heldout_start`); when the trained span reaches the carve, `train` and
`eval` each print one stderr note that the walk CE is (partly) in-sample.
`-h`/`--help` (before or after the verb) prints the usage on stdout and exits 0.
`--save-every N` takes a snapshot at every flush boundary that is an exact multiple of N
(per flush, not per 128-token progress tick; not lcm(N,128)); snapshot and final artifacts
are written atomically (tmp → fsync → rename).
`--keep-snapshots K` (default 2) keeps only the newest K `*.snap*` artifacts after each
snapshot write (oldest numeric suffix pruned; the final `--save` artifact is never pruned;
`*.opt` sidecar siblings are swept alongside their rank and are never counted as snapshots).

`--resume PATH` continues a run from a savefile + its sidecar (`PATH + ".opt"`, loaded
automatically). The on-file (nh, slab, rung, state, exec, Adam moments) REPLACE the
construction flags — a `--hidden`/`--slab`/`--matter-rung`/`--state-rung` that disagrees with
the file is refused with exit 3 (`--resume` may coexist with `--save` for a new artifact
path). On resume `--max-tokens` means ADDITIONAL tokens beyond what is already trained;
the sidecar budget below is absolute either way. `--budget N` (0 = off, default) is
the total token budget B of the LR schedule; with it absent on a resume, the sidecar's
stored B applies. On a resume an explicit `--budget 0` is indistinguishable from an
absent flag and therefore also falls back to the stored B (there is currently no way
to turn a resumed schedule off — see ideas.md).

## Adam sidecar (.opt)

The Adam moments m/v + the step-stream cursor + the (t, B) schedule pair restore from an
opt-in sidecar (`PATH + ".opt"`, TEENVOPT framing mirroring the savefile's 20-byte sections
with a different magic); it is written beside every `--save`/snapshot artifact atomically
(tmp → fsync → rename). TEENV600 itself still stores no optimizer state — law 3 is
unchanged, the sidecar is what makes resume byte-exact. Sidecar shape/integrity failures
exit 3 (the loader is total over bytes, W3 discipline). The F-A1 schedule (host-only, a
pure per-step multiplier on η): linear warmup 0→η over max(1024, ⌈1%·B⌉) tokens → stable
at η → (only when B ≥ 8 M) linear decay η→0.1·η over the final ⌈0.20·B⌉ tokens, then hold.

## Exit codes

`0` ok · `1` usage / unknown flag / malformed value / impossible configuration for this
device (the pre-gate refuses a `--hidden` width whose Adam m/v buffers exceed the device's
`max_buffer_size` before any allocation) ·
`2` no GPU adapter or runtime I/O · `3` savefile/sidecar integrity.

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
   SR counters from the file); the TEENVOPT sidecar restores Adam m/v + the stream cursor
   (law 3's "m = v = 0" is the no-sidecar fallback, still the documented behavior when the
   sidecar is absent). The sidecar loader is TOTAL over bytes: a malformed sidecar never
   panics — exit 3 with one line.
8. No adapter: exit 2, one clear line, before any partial state exists.
9. Adam bias-correction constants (`ADAM_B1`/`ADAM_B2`, `GAMMA_CAND = 2/3`) live in the kernel
   uni table and mirror `src/config.rs` — never changed in one place alone.

## Laws bench

`cargo test --test laws --release` runs 23 benches against the laws above (GPU benches skip on
machines without an adapter; host benches always run: 15 host / 8 GPU after wave D
added the F-A1 schedule, `--help`, RNG-cursor, tombstone-guard and vbytes exact-lattice
host pins, and the review-2 wave added the resume-envelope, carve-overlap and
Adam-bias-saturation host pins).
The full suite is 56 benches across 7 live targets plus 4 comment-only tombstone targets.
Fixture: `shakespeare.txt` when present,
else a deterministic synthetic corpus. The bench pins the *measured* semantics of law 1: the
rng window is ≥ `param_count + hidden` words and consumption is value-class aware (exactly-zero
scalars draw nothing — at cold init the first step consumes 24832 of 26912 scalars at hidden=32),
with the device cursor (`rb[271]`) advancing in exact lockstep by the per-row totals.
