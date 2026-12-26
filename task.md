# task.md — teen6 spec v6.0 completion backlog

 Last updated: **2026-12-23 (wave K COMPLETE — the measured-VRAM-peak instrument LANDED,
 D-K-1..D-K-5, src/vram_probe.rs). Supervisor-measured state: 300/300 tests green** (291 + 9:
 lib 109, annexc_tracks 27, behavior 9, calib_cli 12, ci_gpu_gate 3, cli_exit 13, cli_knobs 15,
 cli_ladder 5, cli_young 7, damage 2, docs_consistency 3, eval_restore 2, gen_utf8 2,
 gpu_batched_stream 8, gpu_calib 4, gpu_closeout 8, gpu_codegen 12, gpu_drift_trace 2,
 gpu_engine_parity 7, gpu_ladder_climb 2, gpu_rung_parity 5, p5_compare 5, parser_honesty 10,
 reference 3, savefile 7, smoke 1, vb 10, vram_probe 4 (new), zz_wavek_step0_probe 3 (new),
 wave_j 0), 9 lib lints, zero golden shifts, GPU pins hardware-executed on the RX 9070 XT.
Registry: 114 suite-enforced ids (…, D-J-1..5 wave-J GPU-annex, D-K-1..5 wave-K measured-VRAM).
All spec v6.0 functional gaps are CLOSED (11-gap audit → waves A-G2 + H + I + J + K); the
remaining residuals are non-functional: the GPU throughput wall (0.36× CPU) and the commit
backlog (waves 0–K sit UNCOMMITTED — see the ledger below; host snapshots stopped at `99145dd`).

## Commit ledger (per-wave staged messages; .git/COMMIT_EDITMSG holds only the LAST)
The environment's checkpoint commits stopped at `99145dd` ("update"); waves A–D were executed by
sub-agents without a shell, so each staged its message into .git/COMMIT_EDITMSG (later waves
overwrote earlier ones; only wave D's survives there). Suggested per-wave commit split — file
sets are cleanly separable — or a single folded commit if the host prefers. Tree is post-wave-D,
193/193 green, lints 9.
- **A** msg: `A: §5.2 half-capacity init (N_init = N_max/2) — restore growth headroom`
  files: src/model.rs (Exec::new D-mask-init), src/engine.rs (D-struct-burn fall-through),
  src/train.rs (2 wave-A pins), tests/probe_scratch.rs (stub), README §1/§9/§11.4, task.md (A box)
- **B** msg: `B: re-strengthen gt6 tanh ≤2ulp and int8_state e_state ≤1e-4 GPU pins`
  files: tests/gpu_codegen.rs, tests/gpu_closeout.rs, README §11.9, .cargo/config.toml (stub),
  task.md (B box)
- **C** msg: `C: §6.3 damage-on-trained-model + ReplayStore F(d) wiring + P4 (i)/(ii)`
  files: src/damage.rs, src/gates.rs (ReplayStore wiring + p4_i/p4_ii + §6.3 constants),
  src/cli.rs (p4 rows + cmd_damage), tests/damage_replay.rs, task.md (C box)
- **D** msg: `D: §5.5 structural-constant calibration (C_cal p99.9/p1.0, degeneracy fallback, θ echo) + --struct-theta spec law`
  files: src/calib.rs; additive parts of src/cli.rs (calibrate verb + --struct-theta),
  src/train.rs (collector seam + θ rows), src/savefile.rs (echo), src/model.rs (echo slot),
  src/gates.rs (p3 θ-source row), src/gpu/train.rs, src/vb.rs, src/lib.rs,
  tests/calib_cli.rs, tests/savefile_roundtrip.rs (echo pins), task.md (D box)
NOTE: waves C and D both touched src/cli.rs and src/gates.rs additively — a hunk-precise split
may be impractical; minimum viable split {A},{B},{C+D} or fold-all are acceptable.

## Verdict: is spec v6.0 fully implemented? **NO.**

Implemented AND pinned: V-A core laws (§3.1–§3.3 forward/Adam 3-group/fp32-moments-not-persisted,
§4.2–§4.3 quantization + SR writeback, §4.4 R_gate 16-tick window + mandatory revert, §5.1/§5.2
mitosis law, §6.1/§6.2 gen/eval/snapshot-restore/H1·H2, P0/P2 gates), V-B (§3.4 delta-rule) and
Annex C tracks (eprop/FORCE/DECOLLE). But the audit below (three adversarial sub-agent audits +
direct source spot-checks, 2026-12-21) found the following confirmed gaps, severity-ordered.

---

## Confirmed gaps (verified against src, not README — README over-states)

1. **§5.2 violated as shipped — growth headroom = 0.** `src/model.rs:212` inits
   `mask_h: vec![true; nh]` ⇒ N_init = N_max ⇒ every real-run mitosis is a logged no-op; births
   only fire when tests hand-craft free slots (`train.rs:498`). "256 births headroom at config #1"
   unrealizable as shipped.

2. **Weight-matter ladder dead above R0.** Weight rung hardcoded R0 (`src/r_gate.rs`,
   D-rgate-weights note). R1 int8 / R2 TWN laws + GPU rung kernels exist and are unit-test-pinned
   but unreachable by driver/CLI; §4.7 weight-rung gated upgrades never happen in a real run.
   **[CLOSED by wave H1, 2026-12-22 — see the Wave H ledger block; src/ladder.rs + WLAD tail.]**

3. **`--force-rung` is a stub.** `src/cli.rs:211-213` prints the §4.7 interrupt log line, parses no
   value, resets no TrainCfg/r_gate state. §A.1 override law unimplemented.

4. **§5.5 calibration protocol absent** (worse than README's "not exercised" — it is unimplemented):
   no C_cal 2^20 stream, no p99.9/p1.0 extraction, no degeneracy fallback, no persisted
   calibrated-θ echo. `--struct-theta` hard-codes θ_prune = θ_split/5 (`cli.rs:126-128`) — the
   unsanctioned ad-hoc mode the spec forbids.

5. **§5.4 `--young-matter`: absent entirely.** grep "young" → comment-only; per-unit rung lookup
   does not exist in any dequant path.
   **[CLOSED by wave H2, 2026-12-22 — see the Wave H ledger block; src/young.rs + YNGM tail;
   CPU V-A route (GPU/V-B scope-refused); P5-flagged-run harness remains open posture.]**

6. **§6.3 replay F(d): skeleton only.** `ReplayStore`/`forgetting_curve` (`src/gates.rs:182-205`)
   have ZERO callers. Damage benchmark builds FRESH UNTRAINED models per event
   (`src/damage.rs:87-92`, `let _ = train_stream_bytes;`) — spike/τ_rec characterize a random-init
   model, not a mid-stream one. Damage quirks: (b) R0 low-byte-odd; (d) zeroes only W_hv.
   P4 (i)/(ii) absent (only P4-H).

7. **§6.5 cost rows + P3 unmeasurable.** Only computed-VRAM emitted (`vram` verb): no bytes/
   param-data sense, no MFLOPs/byte, no wall-time/byte, no measured VRAM peak ⇒
   `p3_backbone` in `gates.rs` is DEAD code (no caller). README's "P1/P3 in-crate instruments" is
   true for P1, false for P3.
   **[CLOSED across waves — cost rows + p3 revival by wave G2; the measured-VRAM-peak instrument
   by wave K (D-K-1..5, src/vram_probe.rs, opt-in fdinfo sampler, delta law vs the ±2 % band;
   the 9,286,676 B computed row now has a real measured counterpart on host-provided surfaces).]**

8. **CLI vs §7 knob table.** Absent: `--config first|mid|max`, `--matter-run`, `--warmup`,
   `--cooldown-tokens`, `--age-min`, `--k-split`, `--k-prune`, `--save-every`,
   `--reset-rates`/`--reset-trackers`, `--gen-seed` (dead TrainCfg field; gen seed ≡
   savefile-seed ⊕ `--seed`), `-d` alias, train `--load` (warm-resume absent — gen/eval only),
   `--freq-lr` (Zipf never written; tracker `m` dead-ends). Growth constants hard-coded at spec
   defaults (`engine.rs:27-32`). **No unknown-flag rejection** — misspelled flags silently swallowed.

9. **GPU Annex A.3: satisfied-with-documented-carve-outs, not fully.** Real: codec/RNG/
   SR-at-cold-state bit-exact pins, RTNE f16 hand tables, three-way route equality, no-adapter +
   hard gate, stream-ceiling fail-fast. Issues: (i) two pins LEFT WEAKENED by unreverted temp
   instruments — `gt6_parity_tanh_grid_2ulp` asserts max_ulp ≤ **255** not ≤2
   (`tests/gpu_codegen.rs:1000`, "TEMP-INSTRUMENT-RT5 (reverted before delivery)"; the revert
   never happened) and `int8_state_pin` e_state rel ≤ **1.0** vs its own message 1e-4
   (`tests/gpu_closeout.rs:555`); (ii) identity-multiply calibration never implemented;
   (iii) R1 residual 2e-2 CE, outside the 2e-3 carve (README §11.9); (iv) no dynamic-offset
   const-assert; (v) FMA audit implicit only; (vi) CE bit-identity conditional on identical fresh
   fp32 inputs (ulp walk flips SR ties).

10. **`BUILD_NOTES.md` absent** though ~20 files cite it; contract §6 makes it mandatory
    (`tests/cli_exit_codes.rs:33` asserts its existence).

11. **Misc:** `GPU_PORT_CONTRACT.md` §8 stale ("G-T7 NOT BUILT" vs shipped gpu_drift_trace.rs);
    warm-gen session not wired (`bootstrap(warm_h)` exists, `cmd_gen` passes None); P1 L1 measures
    end-of-run, not at-escape-tick; pruning/synaptogenesis/sustained-escape implemented but UNTESTED.

---

## Repair-wave order (with acceptance criteria)

- [x] **0. Commit the pending wave.** DONE — commit `61144a3` ("U") on `improve` holds the
      V-B + Annex C wave; working tree clean. Every later wave is a reviewable diff.

- [x] **A. mask_h half-capacity init (§5.2).** DONE (2026-12-22): `src/model.rs` Exec::new inits
      `mask_h` to the FIRST `nh/2` units active (N_init = N_max/2, §7 convention; odd N_h floors —
      D-mask-init) ⇒ config #1 = 256 active/256 free headroom; fresh-model CE/gen goldens byte-stable
      (forward pass is mask-blind; zero golden recaptures). Pins: `train.rs::init_law_half_capacity_
      n_init_is_n_max_over_2` (256/512 + odd-N floor + non-power instances) and
      `train.rs::real_run_mitosis_no_hand_edited_mask_half_capacity_birth` (a plain real run with
      ZERO hand edits births into the free pool; the disclosed compression is the per-event cadence
      past t_warm). En-route find (D-struct-burn): engine::structural_tick's empty-trigger early
      return skipped the §5.1 per-tick age/cooldown burn, freezing age at 511 and making conjunct (3)
      — hence every real-run birth — unreachable regardless of init; fixed (fall-through). **163/163
      green** (was 161; +2 lib pins), zero lint delta, zero golden recaptures.

- [x] **B. Re-strengthen the two weakened GPU pins.** DONE (2026-12-22, hardware re-measured):
      `tests/gpu_codegen.rs` `gt6_parity_tanh_grid_2ulp` → max_ulp ≤ 2 (measured max **2 ulp** at
      x = −0.3652, the |x|-crossover grid edge; 0 of 8194 points above 2; no kernel change needed)
      and `tests/gpu_closeout.rs` `int8_state_pin` Fp16Sr arm → e_state rel ≤ 1e-4 (measured
      **9.06e-5**; the int8 arm is **0.0**, bit-equal host EMAs; no mirror/kernel change). D- notes
      in both files record the restrengthening; README §11.9 now carries the post-wave-B measured
      numbers; the stale TEMP-INSTRUMENT comments are gone. Sweep result (tests/ + src/): only
      these two unreverted leaks existed — no further temp-instrument assert leftovers. Out of
      scope, left for later waves (Annex-A.3 gap-9 items (ii)–(vi) of this audit): identity-multiply
      calibration, R1 2e-2 CE outside the 2e-3 carve, no dynamic-offset const-assert, implicit FMA
      audit, conditional CE bit-identity.

- [x] **C. Damage/replay wiring (§6.3, P4).** DONE (2026-12-22): `damage_benchmark` now
      trains ONCE per invocation with the real trainer (`train_stream`, V-A spine; the
      `let _ = train_stream_bytes;` defect is gone — the pre-wave-C `fresh Params/Exec/Adam`
      per event characterized a random-init model), snapshots the trained point and REUSES a
      clone per (class, p, learning_on) event (32 events from the identical trained point);
      pre-damage CE = an in-arm 256-token pre-window (D-C3). `ReplayStore` is wired (fill
      64 × 1,024 B at the 16-scheduled-eval-tick cadence from the past, seeded SplitMix64;
      `orig_ce` = the measured d=0 replay row at the trained point; `forgetting_curve` drives
      F(d) = CE_replay − CE_orig over d ∈ {2^15..2^21} + the d=0 reference — both §6.3 arms,
      learning on/off). P4 (i) "all 4 classes recover within 2^17, learning on, p=25%" and
      (ii) "quantized-matter+SR τ_rec ≤ 1.10× fp32-matter control, ≥3/4 classes" implemented
      verbatim next to P4-H; `gates --gate p4` emits (i)/(ii)/P4-H + the comparator row, and
      `damage` prints the F(d) table with per-row population disclosure. Pins (+9, lib 62 +
      new tests/damage_replay.rs 2): trained-point CE beats a fresh random-init model
      (0.239280 vs 3.742436 nats on the nh=12/4k-token fixture), bench + replay bit-identical
      reruns, the 64 × 1,024 store law (seeded, cadence-geometry-checked), orig CE finite +
      F(0) == +0.0 bit + the real 2^15 reach, P4 (i)/(ii) predicate literals + P4-H cap law,
      CLI e2e (32 event rows + F(0)-law + 4 P4 rows). **172/172 green under
      TEEN6_REQUIRE_GPU=1** (was 163; +9, zero recaptures, every golden byte-stable), lint
      parity: 9 lib warnings vs the 10 pre-existing — the −1 is the rewired p4_h's own
      `let mut c2` (now `let c2`); all other 9 untouched. Measured: P4-H SR=R N cap-law
      τ_rec = 131,072.000 both arms (4-unit fixture); F(d) learn-on rises 0 → +2e-6 nats from
      2^16 (real forgetting signature on a 3-cycle fixture), learn-off ≈ 0. D-C1..C10
      interpretation notes live at the top of src/damage.rs (annexc registry style).

- [x] **D. §5.5 calibration protocol** DONE (2026-12-22, wave D): `src/calib.rs` (the D-D1..D-D10
      registry + the measured protocol) + wiring (train.rs collector seam / §5.2 gate consumes
      cfg.theta_* unchanged; savefile.rs [1]-trailing calibrated-θ echo; model.rs Exec.echo slot;
      cli.rs `calibrate` verb + `--struct-theta` retirement). C_cal = the caller's stream's first
      min(2^20, len−1) tokens walked by the REAL trainer (learning on, D-D1: the spec is silent
      on the stream; `--calibrate-source` offers a dedicated corpus), D_{act,max} recorded per
      structural tick for t > 2^16 (D-D2), θ_split := p99.9 / θ_prune := p1.0 by the crate's
      nearest-rank percentile (D-D3, exact + bit-reproducible), degeneracy = p99.9 < 10 × 64
      f32::EPSILON (D-D4) → interim 0.05/0.01 + degenerate=true (D-D5); echo = the optional
      28-byte "THZ0" trailing block of savefile section [1] (§A.2 line 1363; the echo-priority
      + reproduce-mode wire; bit-identical roundtrip; truncated echo = exit 3), --struct-theta
      is now the TWO-VALUE reproduce-only knob (cold/uncalibrated/mismatch ⇒ exit 1 with the
      §5.5 message; the θ_prune = θ_split/5 ad-hoc is retired), P3+ enforcement point =
      p3_backbone's θ-source row + the per-run `theta-source: interim|calibrated` stdout row
      (D-D8/D-D10). Pins +21 (11 lib + 8 calib_cli + 1 savefile echo roundtrip): percentile hand
      reference, degeneracy fallback + row, bit-identical Calibration, §A.2 echo roundtrip +
      absence byte law, reproduce/mismatch/cold/uncalibrated/single-value CLI laws, [1]=32 B
      no-echo default-save byte law, driver θ-row wiring (interim + calibrated + degenerate),
      θ-pair-drives-structural-decisions proof, real-walk 2^16-exclusion + determinism (31
      recorded ticks on the 68 KiB fixture; calibrate output bit-identical across runs).
      **193/193 green under TEEN6_REQUIRE_GPU=1** (was 172), lint parity 9 (zero new), and
      ZERO golden recaptures — every gold byte stayed byte-stable (D6: uncalibrated saves are
      bit-identical; the echo home is the spec-literal [1] tail and only appears for runs that
      carried a calibration). MEASURED on the 68 KiB / nh 8 'abcdefg' periodic fixture:
      p99.9 = 6.101240, p1.0 = 6.001748 ⇒ θ_split = 6.101240, θ_prune = 6.001748
      (degenerate=false; the interim 0.05 is ~2 decades below the measured distribution —
      wave-A's d_act ≈ 5–25 regime, i.e. the interim anchor was over-firing, as §5.2's lesson-1
      predicted); a ≤ 2^16-token corpus records 0 ticks ⇒ the honest degenerate fallback row
      (calib: corpus_len=5119 tokens_recorded=0 ... degenerate=true → used 0.05/0.01).
      Noticed-not-touched (other waves): θ to the GPU route (gpu/train.rs reads cfg.theta_* —
      already wired); --config/--matter-run/--warmup/etc. (gap 8), unknown-flag rejection,
      p3_backbone's CLI caller (gap 7), §6.5 cost rows, corpus_len not carried field-by-field
      in the echo (the echo is 28 B = θ pair + recorded n + degenerate + (p999, p1); corpus_len
      is derivable from source + seed, D-D8).

- [x] **E. Implement-or-remove + parser honesty.** DONE (2026-12-22, wave E): (a) the
      unknown-flag audit — EVERY verb path (train/gen/eval/gates/damage/vram/calibrate,
      `audit_argv` at run() BEFORE dispatch) now rejects an unrecognized `--flag` (and any
      lone `-x`-shaped token) with exit 1 + `unknown flag: --xyz (teen6 {verb}; see --help)`,
      and a known flag with a value-flag-shaped/no successor value is the missing-value class
      (exit 1, `missing value: --xyz`; negative NUMBERS stay legal values — `--gen-temp -1.0`
      parses; the `-d` alias question stays wave-G: `-d` is simply not in any vocabulary
      ⇒ loud unknown-flag, no silent swallow); (b) `--force-rung R0|R1|R2` is the REAL §A.1
      law now: r0/r1/r2 case-insensitive (anything else = exit 1 usage), sets the START
      weight rung (cfg.rung — the field Params::new consumes) + the additive cfg.force_rung
      marker, ONE §4.7 interrupt log line from build_cfg ("--force-rung: matter-ladder manual
      override to START rung R1 (logged §4.7 G-weight interrupt; gate timers reset at run
      start: r_gate_tick = 0)" — the §A.1 interrupt-set membership is the flag itself per
      line 611; the rung named in the log is the wave-E value-bearing extension, format
      disclosed), r_gate window reset = Exec::new's r_gate_tick=0 (verified, not duplicated),
      REFUSED exit 1 on `--variant vb` and `--backend gpu` train routes (both ship R0-only
      matter; the §4.7 gate driver is wave G); bare `--force-rung` = missing-value exit 1;
      (c) `ReplayStore::sample` REMOVED (zero-caller grep: `.sample\(` matches only
      fill_from_past/fill-from-past doc refs; the live API = fill_from_past +
      sample_cadence_tokens + forgetting_curve, now pinned by
      tests/parser_honesty.rs::replay_store_live_api_is_fill_from_past_only);
      p3_backbone STAYS with the `DEAD until wave G (§6.5 cost rows)` doc marker (wave-G
      scope; measured VRAM/wall-time inputs do not exist — NOT fake-wired);
      (d) USAGE + README §1 (rung row), §2 force-rung flag block and §4 exit-code table
      aligned to the implemented law. Pins +10 (tests/parser_honesty.rs: unknown flag on all
      7 verbs named+verb'd, --force-rung r1/r0 cold-CPU-train accept + interrupt line +
      report rows + R1-start VRAM-table proof + R0 ≡ default-run byte law, bogus/missing
      value, vb/gpu route refusals, flag-shaped-value missing-value class, negative-value
      tolerance, ReplayStore live-API law). **203/203 green under TEEN6_REQUIRE_GPU=1**
      (was 193; +10, ZERO golden recaptures — the track-off bits-golden, all GPU parity
      byte laws, smoke/eval/damage/calib rows byte-stable), lint parity 9 lib warnings
      (exactly the pre-existing list unchanged; the two full-literal TrainCfg test
      initializers gained the additive `force_rung: false` field, wave-D precedent).
      D-E notes: the §A.1 vs D-rgate-weights reconciliation lives in the src/cli.rs
      --force-rung block (the CLI override ≠ the mid-run §4.7 gate ladder; the gates are
      the wave-G driver item) and in the gates p0/p2 test doc (p0's internal fixture is
      the one R0-hardcoded arm — disclosed, cfg-consumers keep the force).

- [x] **F. Docs.** DONE (2026-12-22, wave F): `BUILD_NOTES.md` RESTORED (not repointed —
      every citation now resolves; the file carries the r_gate-cited 'Deviations & decisions'
      master index, the gate/perf/evidence law, the §6 GPU-port duty notes, the C2/repair-wave/
      R-T/G-T13 log, the wave A–E status + measured numbers all quoted from ./target evidence
      files, and the file-tree notes; §6 is the map, the in-code D- registries stay
      authoritative). Post-F suite **206/206 green** (`cargo test` on the RADV RX 9070 XT;
      73 lib + 27 annexc + 9 calib_cli + 13 cli + 10 parser_honesty + 10 vb + 12 gpu_codegen +
      8 gpu_closeout + 8 gpu_batched + 4 gpu_rung + 5 gpu_engine_parity + 2 damage_replay +
      3 docs_consistency + 2 gpu_drift_trace + 2 gpu_ladder + 2 eval_restore + 2 gen_utf8 +
      3 ci_gpu_gate + 3 reference_loop + 7 savefile + 1 smoke = 206) — was 203; +3
      tests/docs_consistency.rs pins (the BUILD_NOTES-cites-every-D-id anti-drift pin over a
      46-id const list; the GPU_PORT_CONTRACT §8 no-'G-T7 NOT BUILT' staleness pin; the
      BUILD_NOTES ≥ 4 KiB train-corpus law), plus the eta pin STRENGTHENED in place
      (exit_train_bad_eta_is_1 now also asserts the config-class stderr line — the pin that
      passed VACUOUSLY while BUILD_NOTES.md was absent, exit code unchanged, proven at the
      intended η path). `GPU_PORT_CONTRACT.md` §8 refreshed: G-T7 = BUILT + SHIPPED (both
      tests/gpu_drift_trace.rs arms hardware-green; the F7/G-T9 row notes the adapterless-only
      exit-2 arm; deviation (2) RESOLVED via R-T3 — the climb + the mandatory e_state-spike
      revert through the live scheduler at n=512 on device; a CE-spike-triggered GPU revert
      stays the README §11.10 residual). README §9 reconciled (lib 55→73, savefile 6→7,
      +parser_honesty 10 / damage_replay 2 / calib_cli 9 / docs_consistency 3, totals 206,
      lint row 10→9), §1 Growth row + §3 USAGE block + §4 exit-1 rows aligned to the
      implemented law (the `calibrate` verb, the RETIRED single-value --struct-theta form,
      --calibrate-source), §2 test count. Lint parity 9 (zero new). No src/ changes. ZERO
      golden recaptures — and the GOLDEN DISCIPLINE audit confirmed no golden depends on
      BUILD_NOTES.md bytes: tests/cli_exit_codes.rs:33 consumes it only as a train --source
      whose failure path (η validation) is content-blind; the goldens it guards assert exit
      codes/messages, not file bytes.

- [x] **G. CLI completion (§7).** `--config first|mid|max`, `--matter-run`, `--young-matter`,
      `--warmup`, `--cooldown-tokens`, `--age-min`, `--k-split`, `--k-prune`, `--save-every`,
      `--reset-rates`/`--reset-trackers`, `--gen-seed`, `-d`, train `--load` warm resume,
      `--freq-lr` (write Zipf freq; wire tracker `m`). Also: warm-gen session
      (`cmd_gen` → `bootstrap(warm_h)`), P1 L1 measurement at escape-tick, tests for
      pruning/synaptogenesis/sustained-escape, §6.5 cost rows to make P3 live.

      - [x] **G1 (2026-12-22): the §7 knob-table flag set + train --load warm resume +
      warm-gen session + --freq-lr (the D-G1..D-G11 registry).** All 13 absent flags
      implemented per the §7 table + the governing sections (the registry at the top of
      src/cli.rs; engine side: `GrowthBounds` + `structural_tick_bounded`, `eta_zipf`;
      train side: `train_stream_g(..., resume)` — the §A.1 warm-resume splice with the
      nh shape law, the snapshot-callback seam for --save-every, the load-point reset
      arms; gen side: `generate_warm` consuming the loaded exec.h via
      bootstrap(warm_h)). --matter-run R1/R2 REFUSED exit 1 per the §7 row ("R1/R2 only
      via §4.7 gates") — the gate drivers are the wave-G ladder item; --young-matter
      REFUSED in both arms per §5.4's own wording (R0 = "vacuous — there is no finer
      rung"; the per-unit rung read/write paths are the ladder item — a
      silently-vacuous knob would be a fake-noop; D-G4). DEFAULT-PATH PROOF (STEP-0):
      the flagless train run's 15-row report + the stderr summary + the lib
      report/instrument bits (incl. the CE-window EMA bits 0x3f94a9ac) + the warm-gen
      hex row are HARD-CODED pre-wave references in tests/cli_knobs.rs (captured from
      the pre-edit binary by the temporary g1_baseline_capture probe, deleted after the
      pins landed) — byte-identical post-change (and the full pre-existing 206 held:
      annexc golden, GPU parity byte laws, smoke, calib 68k record, damage/replay,
      savefile bytes). Pins +14 (tests/cli_knobs.rs) + the docs_consistency id list
      46→57, BUILD_NOTES §6 wave-G registry block + the §12 preamble row. Suite
      **220/220 green under TEEN6_REQUIRE_GPU=1** (was 206; +14; lints 9 — zero new).
      REMAINING (G2): P1 L1 at-escape-tick,
      pruning/synaptogenesis/sustained-escape TESTS, §6.5 cost rows + p3_backbone
      revival, the §4.7 ladder driver itself.

      - [x] **G2 (2026-12-22): §6.5 cost rows + P3 revival + P1 escape-tick L1 +
      behavior-test programs (the G-checkbox's part 2).** (a) **§6.5 COST ROWS (gap
      #7)**: new `src/cost.rs` (the D-G2a..D-G2f registry) — `cost_rows` emits the
      §6.5 row set by NAME (bytes/param (storage, Q-matter) = 2 B at R0 at the rung
      reached; bytes/param (data) = stream-bytes ÷ active-params with MEASURED
      denominators; MFLOPs/byte = the §3.6 table CARRIED (D-G2d: the spec-pinned
      anchors **2.0972 forward / 12.06 total** bit-pinned at d = 512, the d = 4096
      column 75.5/412.2 + the ×36/×8/×40 footnote factors cross-pinned, other d
      recompute from the §3.6 shape convention — never ad-hoc constants);
      wall-time/byte + tokens/s = MEASURED via the additive §3.5 wall seam
      (D-G2b: two Instant reads around `train_stream_g`'s existing step loop,
      consumed by nothing — the wave-G1 flagless report-row/generation/lib-bits §0
      pins stayed green UNTOUCHED, plausibility-pinned only per law 7); VRAM =
      the computed 9,286,676 B + the published ±2 % band + the measured-peak row
      honestly UNAVAILABLE (D-G2f: the §A.3 buffer-usage query is "not exposed
      today — it is not a P3 VRAM peak"; never substituted). Rows ride the
      additive TrainReport fields (`cost_rows`/`cost_measured`, D-G2e — the CLI
      stdout stays byte-identical; the G1 pins prove it) + the `vram` verb tail
      (additive `cost …` rows). (b) **P3 REVIVAL**: `p3_backbone` (src/gates.rs)
      now takes its REAL inputs — `vram_measured: Option<u64>` (Some =
      the band predicate; None = (iii) NOT-DECIDABLE with the unavailability
      reason, never a computed-row substitution) + the measured wall report +
      `wall_reported`; called from the gates CLI path (`gates --gate p3` runs a
      real driver walk on the caller's stream and prints the §A.1 gate row + the
      published P3 cost VRAM/MFLOPs rows; exit 0, a failed gate is a report); rows
      per rung reached = the report's rung column (R0-shipped ladder; D-rgate-weights
      stands). (c) **P1 L1 AT-ESCAPE-TICK (D-G2a)**: the report carries the
      at-escape-tick ‖W_out‖₁ (`w_out_l1_at_escape`, read exactly at the
      sustained-escape completing boundary) + the END-of-run read (the audit's
      finding) UNCHANGED; `p1_within_budget` consumes the at-tick read (end-of-run
      only as the pre-G2 fallback); the rows are provenance-named
      (`w_out_l1_rows`), never conflated; the printed P1 row keeps its golden
      bytes. (d) **BEHAVIOR-TEST PROGRAMS +8** (tests/behavior_programs.rs):
      §5.3 pruning (all-4-conjuncts deactivate + one-conjunct survival per arm +
      K_prune cap + row/col/bias/tracker-clear invariants + the v2.0 revolving
      door — prunes-before-mitosis freed slots re-birthed in the SAME tick),
      §5.3 synaptogenesis (+0.01 top-K_syn = 4 links with the θ_syn = 0.02 filter,
      the wave-A birth pin's complement), §6.2 sustained escape (the completing-3-run
      minimality + from-the-escape-point window on the GOLDEN 32-byte-cycle
      fixture + the at-escape-tick L1 > 1e−2 + the non-escaping control), the P3
      well-formed/honest pin (band edges enforced 9,100,942/9,472,410), the §6.5
      cost-row pins (anchors bit-pinned, measured rows plausibility-pinned, the
      measured denominators asserted = mask-active × per-unit + 256), the vram/gates-p3
      CLI surfaces. Suite **234/234 green under TEEN6_REQUIRE_GPU=1** (was 220;
      +14 = 5 src/cost.rs lib units + 9 behavior_programs pins; zero golden
      recaptures — the wave-G1 §0 pins, the smoke/eval/damage/calib
      rows byte-stable), lint parity 9 (zero new). D-G2a..D-G2g live at
      src/cost.rs + BUILD_NOTES §6; docs_consistency id list 57→64.
      NOT DONE here (out of scope by the wave law): the §4.7 ladder driver
      (--matter-run R1/R2 + --young-matter refusals STAY as G1 set them),
      GPU-Annex residuals, the measured-VRAM-peak instrument (harness-law 7).

## Wave H (2026-12-22): §4.7 ladder driver + §5.4 young matter — COMPLETE, supervisor-verified
- **H1** msg: `H1: §4.7 weight-matter ladder driver (R0→R1→R2 gated mid-run) + §4.4 state-gate weight-stability coupling`
  files: src/ladder.rs (NEW; D-VH-1..14 registry + 11 module pins), src/model.rs (5 additive Exec
  fields: weight_rung, w_gate_tick, w_ref_realized, w_gce_ref, w_r0_ref), src/r_gate.rs (new
  weight_stable precondition param; promotion blocked when unsatisfied, window NOT reset),
  src/train.rs (driver wiring at every shared interrupt-reset site; per-window stuck measurement;
  7 new pins), src/savefile.rs (optional 32-B WLAD tail: [b"WLAD"][u64 w_gate_tick][u32 flags:
  bit0 realized, bit1 gce_ref, bit2 r0_ref][u64 ref][u64 r0_ref] — written ONLY when a promotion
  was realized; pre-wave files load; default-path saves byte-identical, STEP-0 hash 60,908 B /
  FNV-1a 0x39818b7f pinned), src/cli.rs (route refusals + CLI-priority × loaded-rung law), src/vb.rs
  + src/gpu/* (route invariants; GPU weight_stable = true per GPU_PORT_CONTRACT §5), tests/cli_ladder.rs
  (NEW, 5 pins), tests/cli_knobs.rs (+1 hash pin), tests/docs_consistency.rs (64→78 ids),
  BUILD_NOTES/README status rows. D-VH-3: weight_stable = (w_gate_tick ≥ 16) || rung==R2; forced-R1
  counts its own 16 in-run ticks; a ladder G-CE restart resets the window. Verdict gap #2 CLOSED.
  +24 pins (234→258; post-H1 tally later corrected to 256 by the H2 agent's inventory recount
  — see NOTE below).
- **H2** msg: `H2: §5.4 age-differentiated matter maturity (young matter) — per-unit rung dispatch + YNGM persistence`
  files: src/young.rs (NEW ~1160 lines; D-VY-1..13 registry + 8 lib pins), src/engine.rs (step-2
  dequant + step-5 writeback dispatch through the young state; unarmed path = pre-wave body
  bit-for-bit; structural-tick maturation + mitosis born-young, draw-free post-pass),
  src/model.rs (Params.young: Option<YoungState> + row_dequant/row_dequant_family dispatch),
  src/eval.rs (forward_ce/next_state read dispatch), src/train.rs (arming, run-log,
  ladder-transition hooks, +3 additive report fields), src/savefile.rs (optional YNGM tail:
  [b"YNGM"][u32 flags bit0 armed][u64 mat_len][mat_len × u8 young-bitset][u32 fam_count=4]
  [4 × [u64 len][codes][u64 len][alpha]] — armed-only, after WLAD; flagless load of an armed
  file REFUSED exit 1 per the --struct-theta echo-priority pattern), src/ladder.rs
  (promote_weights moves BOTH populations; young lands at R_new − 1; revert-to-R0 merges
  bit-exactly + disarms), src/cli.rs (validate_young_matter rewritten: R0 → vacuous-law refusal;
  V-B/GPU/gates/damage/calibrate → loud refusals; R1+ CPU → armed log; --matter-run message
  refresh), tests/cli_young.rs (NEW, 7 pins), docs_consistency 78→95 ids.
  Verdict gap "—young-matter machinery missing" CLOSED (CPU V-A; P5-flagged-run harness NOT built
  = remaining posture per D-VY-12).
  KEY LAWS REGISTERED: storage rows ARE output channels per §4.2 + §5.2 rule 1's copy convention
  (unit c's incoming edges = row c in all four families; the per-token `W_hv[c, x_t]` column read
  lives inside unit c's own row loop — no cross-unit column mixing exists in the shipped step);
  A_YOUNG = 25,600 STANDS ALONE (does NOT track --age-min; §8.4 prices it as its own constant).
  +15 pins. SUPERVISOR MEASURED FULL SUITE: **273/273 green** (NOT the reported "271"; the H2
  agent's "256 measured pre-H2" baseline was also wrong — true pre-H2 = 258 per the H1-verified
  tally; report arithmetic error only, artifact fully green).
- Wave H verdict: the last two functional spec gaps (ladder driver, young matter) are CLOSED on
  the CPU V-A route. Remaining knowns: GPU/V-B ladder+young dispatches (scope-refused by law),
  §6.4 P5 mitosis-vs-fixed-size harness, measured-VRAM-peak instrument, GPU Annex residuals,
  GPU throughput wall, commit-backlog for waves 0–H2.

## Wave I (2026-12-23): §5.5 config fidelity (D-D11) + the §6.4 P5 research harness (D-P5-1..3) — COMPLETE
- **I1** msg: `I1: §5.5 calibration config fidelity (D-D11) — the walk runs at §7 config #1 exactly, non-#1 refused loudly with the fix command`
  files: src/calib.rs (D-D11 registry + cfg_is_config1 comparator + the echo const + the comparator
  lib pin), src/cli.rs (cmd_calibrate's D-D11 gate + the additive echo print + the USAGE calibrate
  line), tests/calib_cli.rs (the wave-I re-dress: the D-D11 gold at the lawful-minimum 4-KiB walk —
  both the default and the --config first invocations FNV-EQUAL pre- and post-I; the six-variant
  refusal arm with the exact fix command; the gate-order law; the degenerate/measured/determinism
  pins re-dressed at #1; the pre-I nh-8 posture is the refusal arm now), tests/parser_honesty.rs
  (the calibrate --force-rung arm re-dressed: the interrupt line still proves the flag KNOWN — the
  walk refusals as non-#1) + the wave-I I2 block (also below): tests/docs_consistency.rs
  (95→99 ids: +D-D11 at I1, +D-P5-1..3 at I2), tests/
  g1_baseline_capture.rs (the wave-I STEP-0 capture probe, kept as the provenance artifact per the
  wave-G1 precedent: target/step0_calibrate_golden.txt FNV 4044715167 both invocations pre-I, BYTE-
  EQUAL), BUILD_NOTES.md (D-D11 entry + the §12 id-count row), README.md (the §3 usage + the status).
  DEFAULT == §7 config #1 field-for-field (the D-G1 preset law; verified from the source + the twin
  golds): the default-path calibrate is UNCHANGED apart from the additive echo. Verdict §5.5
  config-fidelity gap CLOSED.
- **I2** msg: `I2: §6.4 P5 research harness (p5-compare) — the mitosis-growth vs fixed-size comparison, flagged and un-gated`
  files: src/p5.rs (NEW; the D-P5-1..3 registry + 2 lib pins + the arm structs/render), src/train.rs
  (TrainCfg.structural_enabled + fixed_n_init — the D-P5-1 arm-F driver seams, DEFAULTED to the
  pre-wave-I behaviour; the loop guard), src/cli.rs (the `p5-compare` verb + the vocabulary + the
  D-P5-3 refusal set + the USAGE line), tests/p5_compare.rs (NEW, 6 pins), tests/gpu_batched_stream.rs
  + tests/gpu_ladder_climb.rs (their full-literal TrainCfg inits carry the two additive defaulted
  fields, the wave-D/E precedent), docs_consistency (+D-P5-1..3), BUILD_NOTES.md (the wave-I
  registry block + the D-VY-12 refresh), README.md (§11 items 12–14 + the §9 row). Verdict the §6.4
  P5 residual CLOSED (the flagged, un-gated, ephemeral, CPU-V-A-only M-vs-F run exists; the young-
  matter refusal wording registered verbatim).
  KEY LAWS REGISTERED: arm F = N_init = N_max with the structural machinery FULLY disabled (no
  ticks scheduled at all — TrainCfg.structural_enabled = false skips the §3.5-step-8 block
  entirely; the honest fixed-size baseline, D-P5-1); the defaults --tokens 65536/--seed 7/--config
  first are PINNED in the always-printed header row (D-P5-2); the `measured wall:` row is the ONLY
  machine-dependent line and is EXCLUDED from the determinism pin's digest; the comparison rides
  BOTH stdout and each arm's run log (in-memory — the harness leaves no savefile artifacts, a
  REFUSED posture: D-P5-3).
- Wave I verdict: the fresh spec sweep's two non-GPU residuals are BOTH closed. Full suite
  post-wave-I (**284/284 green**, measured; was 273 pre-wave-I (supervisor-tallied post-H2;
  this wave's initial "281/283" tallies were arithmetic slips — the true pre-I count is 273,
  re-verified from the pre-temp-probe run's per-target groups); +11: calib_cli 9→12 (+3 net:
  the D-D11 gold + the refusal arm + the gate-order arm; the degenerate/measured/determinism
  pins re-dressed in place), tests/p5_compare.rs 5 (new), lib 104→107 (+3: the calib D-D11
  comparator + src/p5.rs's 2 harness pins), the two GPU full-literal TrainCfg inits gained the
  additive defaulted fields (compile-surface, no count change); the other 21 groups UNCHANGED.
  Per-target (measured): 107 lib + 27 annexc + 9 behavior + 12 calib_cli + 3 ci_gpu_gate +
  13 cli_exit + 15 cli_knobs + 5 cli_ladder + 7 cli_young + 2 damage + 3 docs_consistency +
  2 eval_restore + 2 gen_utf8 + 8 gpu_batched + 8 gpu_closeout + 12 gpu_codegen + 2 gpu_drift
  + 5 gpu_engine_parity + 2 gpu_ladder_climb + 4 gpu_rung_parity + 5 p5_compare +
  10 parser_honesty + 3 reference + 7 savefile + 1 smoke + 10 vb (the 4 G-era placeholder
  targets 0). Lints 9 (zero new). STEP-0 goldans:
  the pre-I calibrate capture (both invocations FNV 4044715167, target/step0_calibrate_golden.txt)
  and its post-I lawful-minimum re-confirmation (3666332434, target/step0_calibrate_golden_4k.txt);
  the wave-H no-default-change proofs all held (the train savefile hash 0x39818b7f, the G1
  reference rows, the lib bits).
  Honest costs/limitations: the true-#1 68-KiB calibrate re-measure is the env-gated opt-in arm
  (TEEN6_CALIB_REMEASURE=1; the in-CI protocol record is the lawful-minimum 4-KiB walk, ~11
  min/arm at the nh-512 debug cost — 4 full walks per suite run across the calib_cli pins); the
  p5-compare smoke pins run at the nh-32 budget override (the D-G1 explicit-beats-preset law; the
  DEFAULT-VALUE pins live in the header row); the D-D11 comparator's "equals #1" surface is
  deliberately narrower than the TrainCfg struct (the fields the walk CONSUMES); the P5 harness
  prints a comparison and performs no statistical analysis (the researcher's interpretation is
  not automated).

## Wave J (2026-12-23, ledger backfill from the session record): GPU Annex A.3/A.4 residuals — CLOSED (5/5)
- **D-J-1 calibration probe (FIX)**: tests/gpu_calib.rs (+4 suite, 4 pins) — §A.3 identity-multiply recipe: drive to exactly 1.0, read back in-register bits. MEASURED (RX 9070 XT): tanh(±1.0) 0 ULP; tanh bins [30,3,1,0] worst **2 ULP at x=−0.375**; σ gate-window ≤1 ULP, deep-tail rel 1.231e-6 (relative-error class); identity channel bit-exact on all 34 lanes. README §11.9.
- **D-J-2 dynamic-offset law (FIX)**: src/gpu/mod.rs — UNI_ROW_ALIGN_BYTES + two compile-time asserts + runtime-at-build adapter check. MEASURED correction: RADV min alignment = **32 B**, not 256; 192/384-class refused loudly at build. Hardware pin gpu_dyn_offset_align_law_row_sliced_dispatch.
- **D-J-3 (+A..E) FMA audit (documented, zero code)**: engine.wgsl header table — pinned paths contraction-FREE by shape or ride the value-parity/bit-identity pins; §A.4's two prescribed arms NOT REALIZABLE (no WGSL fma builtin; temporized lets don't bind ACO). A respelling would change the bit streams the goldens ARE — forbidden.
- **D-J-5 R1 CE residual (REGISTERED)**: home = tests/gpu_rung_parity.rs + BUILD_NOTES bands. Causal isolation: state re-seating does NOT collapse short-window residual ⇒ forward-value channel (1.13e-7); fresh-value/tie-flip chaotic amplification sets the long-window band; **2e-2 is the walk-band CEILING, not a head value** (roundtrip measured 1.53e-7). Not closable to 2e-3 without pin-structure-violating host-f64 mirrors.
- **D-J-4 CE conditionality (REGISTERED, both-arms pins)**: identical-fresh-fp32 → CE bit-identical (0 ULP); perturbation flip non-vacuous (divergence at steps {3,4}, band-held). GPU_PORT_CONTRACT §10.
Registry 99→109; suite 284→291. (Full details in BUILD_NOTES §10 + the state skill; commit msg: `J: GPU Annex A.3/A.4 — calibration probe, dyn-offset law, FMA audit, CE conditionality (D-J-1..5)`.)

## Wave K (2026-12-23): the measured-VRAM-peak instrument — COMPLETE, supervisor-verified 300/300
- **Deliverable**: src/vram_probe.rs (~570 L; the opt-in, out-of-band, bit-stream-neutral amdgpu fdinfo sampler + measured_engine_session + band verdict), tests/vram_probe.rs (4 pins), tests/zz_wavek_step0_probe.rs (3 probes: the D-K-5 STEP-0 latch + the D-K-1/D-K-3 measurement transcripts), additive CLI `--vram-sample` (vram/gates/train vocabularies), the train-route cadence + report field, registry 109→**114**.
- **Commit msg**: `K: measured-VRAM-peak instrument (D-K-1..5) — fdinfo sampler, P3 (iii) opt-in measured arm, default byte-identical`
- **Files**: src/vram_probe.rs, src/lib.rs, src/cli.rs (additive), src/train.rs, src/gpu/train.rs, src/vb.rs, tests/{vram_probe,zz_wavek_step0_probe,docs_consistency,gpu_batched_stream,gpu_ladder_climb}.rs, BUILD_NOTES.md §10, README §9/§11. (GPU_PORT_CONTRACT untouched — grep-verified.)
- **Laws landed**: D-K-1 (host capability MEASURED: amdgpu drm-fdinfo live, no module param, kernel 7.3.9-arch; drm-active/pending-vram absent; debugfs root-only, ladder terminates at fdinfo; dedupe = max per drm-client-id, sum across clients), D-K-2 (the delta law — the ±2 % band applies to the measured DELTA PEAK vs the t₀ baseline; the driver+allocator overhead residual named), D-K-3 (wgpu-30 non-exposure MEASURED — the D-G2f reason upgraded; D-G2f keeps its name), D-K-4 (cadence + zero-touch, proven bitwise), D-K-5 (default byte-identity via the pre-edit-binary STEP-0 latch).
- **Measured**: engine-session delta peak at config #1 = **223,715,328 B → verdict OUT OF BAND (ABOVE)** — the honest verdict (overhead by construction); the P3 (iii) row consumes Some(peak) only when opted in.
- **Supervisor verification**: own full-suite run **300/300** (= 291 + 9 exactly), 9 lib lints, zero golden shifts; the delegate's one disclosed argv-order mid-run failure fixed in the verification run.

## Wave L (2026-12-26): the measured dispatch decomposition + two micro-opts — delegate-executed, targeted-verification-only
- **Deliverable**: the [temp] dispatch-decomposition measurement (one honest pass, fully reverted) + OPT-1 (the dispatch-record table, src/gpu/mod.rs) + OPT-2 (the deferred bind-group cache, src/gpu/engine.rs) + the wave-L STEP-0 latch (tests/zz_wavel_step0_probe.rs) + the D-L-1..5 registry (src/gpu/mod.rs) + BUILD_NOTES §10b + README §7/§9/§11 corrections + docs_consistency 114→**119**.
- **Commit msg**: `L: measured dispatch decomposition (D-L-4) + dispatch-record table + deferred bind cache (D-L-2/3) + wave-L2 fusion plan REGISTERED (D-L-5)`
- **STEP-0 (D-L-1, ran BEFORE any src edit)**: tests/zz_wavel_step0_probe.rs created + RUN on the PRE-edit binary — `target/waveL_step0_before.txt` parked (NEVER rewritten), 3 lanes: (A) the flagless default CPU train transcript (the wave-K cmd-B shape), (B) the p5-compare two-arm digest (`--tokens 512 --seed 42`; the `measured wall:` machine row excluded per D-P5-2), (C) the GPU two-route driver digest (`train_stream_gpu_on` gpu_batch 1 DEFERRED + 16 BATCHED, n=32/slab=8, 2048 tokens — deferred ≡ batched fnv digests asserted in-process). LATCH-CREATION RUN: 448.94 s, ok (deleg. ran + saw it).
- **Measured (D-L-4, target/waveL_dispatch_probe.txt, dev profile labeled, n=512/slab=64 R0/fp32 200 steps — the numbers the delegate SAW in the parked transcript)**: batched (gpu_batch=16) wall 12.267 s | 16.30 tok/s: (i) dispatch encoding 3.3 ms over 6600 calls (496 ns/call; the modules.get slice 207 ns/call) = ~0.03 % of the wall; (ii) THE WALL: boundary readback+poll 11,929.3 ms over 13 calls (917.6 ms/call) = ~97 % — the DEVICE-SIDE execution of the 16-row × 33-kernel serial chains drained at the boundary; (iii) host replay 0.2 ms (13 calls); (iv) host prep 4.7 ms over 12 calls (bind group alone 2.4 ms ≈ 197 µs/call). Deferred (gpu_batch=1) wall 11.099 s | 18.02 tok/s: dispatch encoding 3.3 ms (493 ns/call); per-step bind_with_g13 19.6 ms over 200 steps (98.1 µs/step) = ~0.18 %; flush/32 boundary readbacks 10,706.1 ms over 7 calls (1.53 s/call). INSTRUMENT STATIC COUNT: **33.00 dispatches/row** — the "43" standing cite is the MIXED-RUNG head count (its own enumeration lists 33 at fp32, k9 skipped); the instrument, not the narrative, is the artifact.
- **Consequence (the honest correction)**: the wave-K-era "the per-token HOST dispatch loop is the wall" premise is FALSIFIED by the decomposition — submit-boundary folding was exhausted AND host-side lookup/creation work is noise; the wall is the per-row kernel SERIAL CHAIN behind the blocking boundary drain. README §7/§11 item 6 + BUILD_NOTES' G-T13 row carry the corrected reading (the contract §9 wording — untouched — still says "the per-token HOST dispatch loop", and the D-L-5 plan is what eventually resolves IT via the amendment path).
- **Implemented (measured-justified only)**: OPT-1 = `EnginePipelinesDyn.dispatch_table` (40-slot fixed records: pipeline handle + workgroup_x, resolved at construction; `lookup_slot` match-based O(1); unknown names keep the existing HashMap path + panic — zero order/WGSL/binding/lane changes; the caller's `wg` stays the divisor, debug-asserted) + OPT-2 = `GpuEngine.bind_g13_cache` (OnceCell; the deferred route consumes `bind_with_g13_cached()`; the grep sweep verified BEFORE implementing that every non-construction engine buffer touch is queue.write_buffer CONTENT — no re-creation path exists; the one borrow-driven reorder: the step-tail `state_valid` write hoisted above the cached bind — value-identical for the next row, disclosed).
- **Reverted**: the ENTIRE [temp] instrument (the waveL_temp statics + all 7 Instant sites in mod.rs/engine.rs/train.rs + the engine.rs `use` line + tests/zz_wavel_dispatch_probe.rs retired to its comment stub per the g1_baseline_capture precedent); `grep TEMP-INSTRUMENT` at hand-off = only the wave-B historical records + the stub's provenance note.
- **SUPPLEMENTARY REPAIR (2026-12-26, post-delivery, supervisor-diagnosed):** the FIRST
  certification full-suite run failed 3 calib_cli tests with `write fixture: ENOENT`
  at tests/calib_cli.rs:53 — a LATENT SHARED-TMPDIR RACE (12 calib_cli tests share
  /tmp/teen6_calib_wave_d; only 2 fns mkdir'd it; cargo's parallel test threads can
  let a writer beat the mkdir tests on a FRESH /tmp — masked through the wave-K era
  because the dir persisted across runs). NOT wave-L's changes (calib_cli untouched
  by the wave; the same latent class also existed in tests/cli_young.rs's gen-walk
  test). FIXED helper-level: `make_fixture` now ensures the parent (idempotent
  create_dir_all) immediately before its write, + the one cli_young bare-write site
  guarded identically; a tests/ tree sweep confirmed every other writing test
  mkdirs first or writes to an always-present root (sweep table in the session
  record; `remove_dir_all` = zero occurrences tree-wide). Re-verified: the 3
  previously-failing tests + the d_d11 gold + every abort-orphaned suite re-ran
  GREEN; then the one-time full-suite certification run: **304/304 PASSED, 0 failed,
  0 ignored** (lib 111, calib_cli 12, ..., zz_wavel_step0_probe 1; 9 lib warnings,
  the wave-K latch + the wave-L latch byte-equal). The pending run is DONE.
- **Pins +4** (304/304 — SUPERVISOR-CERTIFIED 2026-12-26 full suite, see the
  supplementary repair block above; every filter below RAN GREEN this session with
  the per-test lines in the transcript): lib `dl2_dyn_dispatch_record_slot_pairing_and_dims_domain`, lib `dl3_deferred_bind_cache_identity_source_law`, gpu_codegen `dl2_dispatch_records_lockstep_with_wgsl_workgroup_sizes` (adapterless WGSL-text law), the wave-L step0 probe `wavel_step0_latch_and_byte_identity` (GREEN post-edit — 238.15 s — the OPT caches byte-invisible; lanes A/B/C all byte-equal to the pre-edit latch).
- **Targeted regressions RAN GREEN (measured lines)**: gt13_three_way_stream_equivalence_bit_exact (34.25 s), gt13_boundary_clamping_zero_event_ticks_bit_exact (7.89 s), gt13_eval_pause_across_batch_tick_positions_and_ce_bits (10.84 s), gt13_cursor_reseat_checkpoint_continuation_bit_identical (1.47 s), gt13_k0_fresh_promotion_batch_row_law (113.57 s), gt13_stream_ceiling_hard_law_panics_and_lawful_high_position_roundtrips (2.25 s), gt2_one_step_parity_r0_sr_softcap (0.56 s), gt8_gpu_determinism_8_steps_bit_identical (1.15 s), gt11_state_fp16sr_draws_e_state_and_load_path (0.57 s), draws_lockstep_gpu_vs_cpu_fp32 (0.55 s), load_restore_roundtrip_matter_bit_equal_next_step_close (0.57 s), dj4_ce_bit_identity_under_identical_fresh_inputs + dj4_ce_bit_identity_perturbation_flips_the_trace_bounded_walk (0.81 s), rt2_r1_one_step_run_parity_bytes_bit_exact (0.70 s), rt2_r2_twn_run_parity_step1_bit_exact_and_zero_draws (0.73 s), gt7_drift_trace_n512_r0_fp32state_64_steps (18.14 s), gt7_drift_trace_r1_int8weights_int8state_n512_32_steps (20.54 s), gpu_dyn_offset_align_law_row_sliced_dispatch (0.53 s), h1_step0_flagless_run_is_byte_identical_to_pre_wave_binary (66.55 s), step0_default_path_latch_and_byte_identity (36.31 s — the WAVE-K latch holds against the wave-L edits), vram_measured_session_available_arm_hardware_executed (0.88 s), train_route_vram_cadence_optin_report_field_and_default_none (0.71 s), vram_measured_absent_without_optin_default_path (0.00 s), docs_consistency 3/3 (build_notes anti-drift pin at 119 ids, contract §8 staleness, the ≥ 4 KiB corpus law).
- **Lints**: 9 lib warnings (zero new — verified at every compile). **GPU_PORT_CONTRACT.md**: UNTOUCHED (grep-verified; D-L-5 needs its amendment BEFORE any fusion work).
- **Registered (NOT applied)**: the wave-L2 kernel-graph fusion plan (D-L-5) — adjacent-entry fusion with identical math order (the G-T13 byte law preservable in principle), §A.3 value-parity carve-out sentence carried verbatim ("Where an activation feeds only a *value-parity* path (relaxed 2e-3), the calibration carve-out applies instead"), precondition: a GPU_PORT_CONTRACT §11 amendment FIRST.
- **Delegate disclosures (honest)**: (1) the probe's FIRST deferred-arm drive was a probe-side BUG (it drove the batched path at want=32 instead of engine_step_deferred) — caught from the transcript's 91 ms/33-call row shape, fixed in the probe, and MEASURED AGAIN before the revert; the delivered numbers are the corrected run's. (2) The instrument's Instant reads add ns-scale per-call overhead (the profile label + caveat in the transcript; conclusions order-of-magnitude). (3) The wave-L probe's full-suite count rests on the targeted per-test lines above (the full `cargo test` is the supervisor's; ~35 min standing budget).

## Standing residual
GPU throughput (0.36× CPU wall; the per-row 33-kernel serial device chain measured by wave-L —
D-L-4; stream ceiling ≈ 4.7k tokens at config #1) is the big perf lever, orthogonal to the
correctness waves above. The wave-L2 fusion plan is REGISTERED (D-L-5) pending its contract
amendment.

## Process laws (keep applying)
- **Verify the ARTIFACT, not the report** — spot-check every sub-agent claim against source/tests.
- Capture goldens from the PRE-refactor binary BEFORE refactoring hot paths; keep wrapper
  signatures identical; default path must remain bit-identical (golden-pinned).
- Grep `TEMP-INSTRUMENT` before accepting pin strength — weakened "reverted before delivery"
  asserts are a classic unfixed-temp trap.
- README over-states; audit gaps against src. Annex C interpretations live in the D-A1…D-A16
  deviations registry (`src/annexc.rs`); put all new interpretations in a registry file too.
- 161/161 green is the standing bar; every wave adds pins, never removes bars.
