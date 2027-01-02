# teen6 code review — round 8 (2027-01-02, round-7 findings fix wave)

## Scope & method

Fix round against the round-7 report: every actionable finding delegated to independent
sub-agents on disjoint file sets, then supervisor verification of the merged tree (full diff
audit line by line + two full `cargo test` runs). Packages: (A) R7-1 + R7-4 → cli.rs,
deep_driver.rs, savefile.rs, laws.rs, gen_cli.rs; (B) R7-7(a) → gpu_deep.rs; (C) R7-2/3/5/6/9
docs → README.md, memo.md, src/gen.rs + src/model.rs comments; (D) rounds-4-6 leftover CLI
pins → cli_swa.rs. Supervisor directly: zeroed `tests/zz_ve_census.rs`,
`target/zz_probe_out.txt`, and (after audit) `tests/cli_swa_wave8.rs`; README first-wins
flag-law sentence.

## Findings → closed

- **R7-1 [repaired, 3 boundaries]** the GQA head-group law (`h_q % h_kv == 0` when SWA is
  active) now enforced at: `deep_pregate` (deep_driver.rs:123-142, message mirrors the CLI
  arms verbatim; covers the resume/library path via both call sites at :680/:738),
  `read_ssd_payload` (savefile.rs:792-806 — `dd != 0 && h_kv != 1 && h_q % h_kv != 0` →
  `SaveError::RangeViolation` BEFORE any tensor parse; predicate provably equivalent to the
  pregate's `nh % 64 == 0 && nh/64 >= 4` guard: every broken width has dd ≥ 64 and h_kv = 2,
  the only lawful small-shape geometry h_kv = 1 admits no violation), and the two CLI arms.
  The false cli.rs:389-394 comment reworded to the three-boundary truth. Pin:
  `s28_crafted_gqa_head_group_geometry_is_refused` (laws.rs) — hidden-320 (`swa_geom = (64,
  2, 5)`) save() succeeds (constructor hole demonstrated) then load() refuses cleanly;
  control lawful hidden-256 twin roundtrips byte-identically.
- **R7-4 [repaired]** f64→f32 post-cast finiteness checks on `--repetition-penalty`,
  `--top-p`, `--min-p` (mirroring the `--gen-temp` precedent; message
  `... value '{v}' is not representable as a finite f32`). Reachability re-derived from the
  gates: only the f32-rep check is NEW for `--repetition-penalty` (its f64 gate admits 1e40) —
  pinned once, properly, by `gen_refuses_f32_overflowing_repetition_penalty` asserting BOTH the
  flag name AND the condition (the shared refusal tables only assert the flag name, which the
  old gate would also satisfy); for `--top-p`/`--min-p` the f64 range gates already reject
  1e40 upstream, so no extra rows (their checks are defensive).
- **R7-7(a) [closed]** `gpu_gen_warm_states_diverge_from_cold_start_on_same_weights`
  (gpu_deep.rs): a REAL 512-token GPU train produces a genuinely warm savefile (non-zero
  state words asserted); the CLI's two gen seams on the same weights
  (`deep_generate_warm(base = exec.n_tokens)` vs `deep_generate` → `deep_zero_states`) produce
  DIVERGING streams (probe-measured bootstrap logit maxΔ 5.91 at 512 tokens; bare-greedy arms
  differ from byte index 0 — warm 0x65 vs the cold byte-172 attractor), each arm pinned
  deterministic (repeat call → byte-identical). The 32-token fixture was measured NOT
  divergent enough (maxΔ 0.118, identical greedy) — recorded, not hidden. Probe removed
  after measuring (protocol). No src change needed.
- **R7-2/3/5/6/9 [doc wave landed]** README: rot-resistant census (six real test files +
  roles, live count delegated to `cargo test`), phantom `tests/perf_ssd_sweep.rs` +
  "not part of this checkout" prose removed (laws.rs/deep_host.rs exist; gpu_smoke/cli_blackbox
  correctly described as other-checkout suites), changelog gen-flag set synced verbatim to
  `GEN_FLAGS` (cli.rs:57-69), ssd-law paragraph rewritten to the per-head S4D-log gate on x̃,
  new rows/laws: **P_patch(n,L,p) = P_ssd + (L−2)·((13n²)/4 + n)**, `--swa-every`/`--swa-window`
  /`--patch-every` flag rules (ranges verified at cli.rs), the 8-word s28 header + XOR pairing
  + stride-13 slot map (placeholder/patched/SWA arms), the GQA law sentence, greedy
  lowest-byte-index tie-break, `--prompt-b ""` uniform-logits bootstrap law, softcap
  documented as CLI-unreachable test seam (gen.rs comments), and three memo.md deliberate-delta
  notes (dt form / fixed pooling / zeros-only cold start). memo.md got its historical header
  (R7-5, third attempt landed and grep-verified).
- **Rounds-4-6 leftovers [closed]** `cli_duplicate_seed_flag_first_occurrence_wins` (first-wins
  confirmed in source at Argv::value BEFORE writing the pin; `--gen-temp 1` added so the seed
  is actually observable — greedy consumes zero draws; dup ≡ lone-5 ≠ control-9, all re-run
  byte-identical) and `cli_eval_heldout_carve_exhaustion_refusal` (exit 2 +
  "leaves nothing held out", empty `--source` vs heldout_start=1; the refusal direction
  documented: it fires when the PROVIDED source ≤ the stored carve, not "same source") plus
  a control test pinning both real eval fringe notes verbatim on the success arm. README now
  states the first-wins law.
- **R7-8 [done]** `tests/zz_ve_census.rs`, `target/zz_probe_out.txt` zeroed (byte-empty;
  the files themselves await `rm`, pending a shell); see honest note below.
- **Bonus catch [repaired by the doc wave]** the README's `P_ssd` formula row contradicted
  both source (`deep_param_count_ssd_sw`: per-layer `n² + 3np + 7n + p`) and the pinned
  13,828 (old row gave 15,764 at (16,5,4)) — corrected together with the P_patch row.

## Refuted / corrected during this round (delegate claims vs source)

- R7-1's brief attributed a `h_q % h_kv` debug_assert to src/model.rs — it lives in
  src/cli.rs:414 (consistent with round 5's own record); law arms placed per assignment.
- The round-5 stale-comment fix target ("zero-seeded … zero draws" near
  `deep_param_count_ssd_sw`) does not exist — the surviving stale residue was the `new_swa`
  doc's reference to the long-replaced `swa_neutral_init_draw_law`; repointed to
  `patch_seeded_init_draw_law...` with SEEDED wording.
- deep_pregate direct-call pin NOT added: `pub(crate)` with no wrapper (per brief's
  no-hack rule) — indirect coverage via every driver test (all green through the new arm).
- Sub-agent mishap, self-caught + supervisor-cleaned: one CLI pin wave briefly wrote a stray
  `tests/cli_swa_wave8.rs` — vacated to empty in the same session, zeroed by supervisor.

## Verification state (end of round)

- Full suite twice: **62 passed / 0 failed / 0 ignored** (was 56) — laws 22, cli_swa 9,
  deep_host 9, gpu_deep 9 ALL ON REAL RADV (no skips), gen_cli 6, gen_sampling 7; build clean.
  Net +6 pins: GQA-loader refusal, warm-vs-cold divergence, dup-seed law, carve-exhaustion
  refusal (+ its control), f32-overflow refusal.
- Diff audit: every hunk attributed and reviewed; refusal strings byte-mirror the CLI arms;
  no unauthorized file touched; no behavior change outside R7-1/R7-4 scope.

## Remaining open (for later rounds)

- `rm tests/zz_ve_census.rs tests/cli_swa_wave8.rs target/zz_probe_out.txt` — all three are
  zero-byte/empty and compile as 0-test empty crates (harmless), but should be deleted once a
  shell is available.
- R7-7(b) unchanged: gradient-level GPU↔host parity still registered (engine has no
  `read_gradients` accessor); the backward story rests on forward/state parity + host
  hand-derivation pins.
- gpu_deep.rs carries two tombstone comments (probe-removed records) — idiomatic here, no action.
- The perf-probe binaries remain non-checkout artifacts (README now says exactly that).

---

# teen6 code review — round 7 (2027-01-02, memo-program completeness audit: items 1–5 vs source)

## Scope & method

The brief: re-read memo.md (the historical design chat proposing five algorithmic upgrades),
review the code carefully, and establish **exactly what is missing** from the memo program.
Method: three independent read-only delegate audits — (A) memo items 1+2 vs the SSD gate/conv
code (model.rs, eval.rs, deep.wgsl, deep_pack.rs, savefile.rs), (B) memo item 5 vs src/gen.rs +
cli.rs + eval.rs sampling, (C) items 3+4 presence verification + round-6 open-item closure +
repo-wide trace sweep — followed by supervisor verification. Every decisive delegate claim was
re-checked in source or executed: the full suite was run (56/56 green on real radv, plus clean
dev build), the stale README claims were re-read (README.md:478-480, 499-524, 632-638, 701),
the savefile SWA geometry gap was re-read (savefile.rs:788-791), the gen f32-cast inconsistency
was re-read (cli.rs:830-848), the memo.md header absence was grep-verified, and the 56-test
census matched the run output exactly (laws 21, deep_host 9, gpu_deep 8, cli_swa 6, gen_cli 5,
gen_sampling 7; gpu_deep adapter-conditional, skips cleanly without a device). One prior review
round's claimed fix was found **reverted/absent** (the memo.md historical header — round 2 F-11 /
round 3 S-12 claimed to have landed a header; memo.md is again the raw transcript).

## Verdict

**The memo program is fully implemented — items 1–5 all exist in source, are wired CLI→GPU→
savefile, and are pinned by dedicated tests; several are supersets of the memo text. No blocker,
no new MAJOR correctness red.** The actual gaps are: the un-implemented *half* of memo item 1
(learnable dt / sofplus discretization — the S4D-log ladder half IS landed), one real
hardening/correctness hole at the device boundary (GQA head-group law exists ONLY in cli.rs —
the deep pregate and the savefile loader both lack the arm, contradicting cli.rs:389-394's
comment), a cluster of README documentation rots (including a false test census and references
to test files that do not exist in this checkout), and the still-registered-not-landed
gradient-level GPU↔host parity pin. Build clean; 56/56 green.

## Memo-item scorecard (verified against source, file:line)

| # | Memo item | Verdict | Decisive evidence |
|---|---|---|---|
| 1 | Multi-scale decay init + dt discretization | **PARTIAL — S4D-log ladder landed & pinned; dt/softplus half ABSENT** | `ssd_dt_ladder` (SSD_DT_MIN 5e-4 … SSD_DT_MAX 0.7, log-uniform over p heads), `ssd_gate_bias(dt)` = logit of exp(−dt), `b_ssd_a: Vec<u16>` (1×p, always R0), `w_ssd_a` deliberately EXACT-ZERO with no SplitMix64 draws (model.rs:130-164, 557-577; comment "S4D-log" at 133). GPU gate `k_ssd_proj_a` = `a_{t,l,i} = sigmoid(dot(w_ssd_a_row_i, x̃_t) + b_ssd_a[i])` (deep.wgsl:1975-2000); host mirror eval.rs:63-67. Pins: `ssd_ladder_init_matches_exp_dt`, `ssd_gate_bias_is_logit_of_exp_neg_dt`, `ssd_section28_zero_rows_and_bias_codes_survive_the_wire` (laws.rs:622/676/151). **No softplus anywhere in src/ (zero hits); no learnable dt.** |
| 2 | Causal depthwise Conv1D k=4 before B/C/X/a | **IMPLEMENTED (superset: trained taps + chunk-crossing ring + backward)** | `k_ssd_conv` (deep.wgsl:2666-2702) writes x̃; ALL projections + the gate read only x̃, never raw x (law deep.wgsl:370-372; proj_bc 1947-1953, proj_x 1969-1972, gate 1998); ring rides the recurrent state row `[S (p·n) | ring (3·n)]` (eval.rs:26, 85-90; model.rs:93-101; deep.wgsl:407-413) and is committed via `k_ssd_ring_commit` (2704-2730); backward `k_ssd_bwd_conv` (2732-2757) + `k_ssd_grad_wconv` (2760-2790); `w_conv` n×4 ALWAYS R0 with identity init `[1,0,0,0]` → at ctor the model is bit-equal to the pre-conv spine (model.rs:579-591). Pins: `ssd_conv_identity_init_no_draws_law`, `ssd_conv_equivalence_at_init_law` (laws.rs:738, 841). Documented as README law 11 "s28 conv law" (README.md:598-610). |
| 3 | Hybrid GQA SWA layers | **IMPLEMENTED (generalization: parameterized `l % N == N−1`, default N=4 reproduces the memo exactly)** | 20 `k_swa_*` kernels all registered (deep.wgsl:2878-3484; deep_engine.rs:121-140); RoPE θ ladder (model.rs:81-89); seeded q/k/v/o tensors (model.rs:639-676); ring state `2·W·h_kv·d` words (deep.wgsl:410-413); s28 header words 5/6 = (swa_every, swa_window) with XOR pairing law (savefile.rs:668-670, 736-766); CLI `--swa-every`/`--swa-window` with range gates + two-order GQA refusal arms (cli.rs:469-500, 392-401, 559-568). Pins: `cli_swa_*` (6), `swa_backward_grads_match_hand_derivation` (deep_host.rs:406), `gpu_swa_frozen_vs_trained_twin_codes_move_and_ce_gap` (gpu_deep.rs:622). |
| 4 | Byte-patching / pooling tiers | **IMPLEMENTED (deviation: fixed-length pooling P, NOT dynamic whitespace/UTF-8 boundary splitting)** | 9 `k_patch_*` kernels registered (deep.wgsl:3523-3907; deep_engine.rs:148-156); `--patch-every` 1..=64, refused with `--ssd`/`--scan`, chunk ≥ P, layers ≥ 3, even n ≥ 4 (cli.rs:505-601; mirrored in deep_pregate, deep_driver.rs:133-173); P_patch law per-layer `(13n²)/4 + n` (model.rs:376-408, delegate law 364-373); patched layers stream ssd tensors + slot-9..12 patch block ("stride 13", deep_pack.rs:126-137; savefile.rs:793-800, 738-786). Pins: `ssd_pack_layout_roundtrip_stride13`, `ssd_patch_param_law_delegate_and_patch_on_counts` (P_patch(16,5,4,P=2)=13828), `gpu_patch_engine_matches_host_mirror_frozen_eta` (≤1e-6 state parity), `cli_patch_refusal_table`. **"Dynamic splitting on whitespace/UTF-8 boundaries" (memo.md:32) is absent — a deliberate simplification, still undocumented.** |
| 5 | gen: cold-start + repetition penalty/top-p/min-p | **IMPLEMENTED (superset: CTRL penalty + UTF-8 mask + temp softmax + min-p + top-p + auto-cold fallback)** | `--cold-start` forces zeros (cli.rs:791, 898-914: warm iff `!cold_start && h_layers.len() == layers`, else `deep_zero_states` via gen.rs:82 → eval.rs:251-255); sampling order mask→penalty(logit-domain CTRL, unique-byte, 1.0=off)→temperature→min-p(`max_prob·min_p`, `p<floor` dropped)→top-p(inclusive nucleus, no renorm when nothing cut)→one ChaCha8 `next_f01` draw, greedy consumes none (gen.rs:103-180, 29-45); rolling `VecDeque<u8>` history default 64 seeded from prompt tail (gen.rs:22, 206-210, 232-235). Pins: 7 gen_sampling (incl. `penalty_math_unit`, `top_p_1_is_identity`, `min_p_0_is_identity`) + 5 gen_cli (refusal table + `--help` law). **The memo's 64-byte warmup alternative is not implemented; zeros-only.** |

## Findings (this round)

### R7-1 [MINOR→hardening] The GQA head-group law exists ONLY in cli.rs; the deep pregate and the savefile loader both lack it — the cli.rs:389-394 comment is false-as-written — src/cli.rs:389-401, 559-568 vs src/gpu/deep_driver.rs:57-186 and src/savefile.rs:788-791

`deep_pregate` gates swa pairing/range/ssd/even-n≥8/window/patch — there is **no `h_q % h_kv`
arm** (tree grep: the only `h_q % h_kv` sites are the two CLI arms + the debug_assert). The
savefile loader checks only `swa_every != 0 && (nh % 2 != 0 || nh < 8)` (savefile.rs:788-791),
so a crafted hidden-320 (`h_q=5, h_kv=2`) savefile loads cleanly, and resume's pregate call
(deep_driver.rs:661-676) inherits the missing arm — resume/eval/gen then run head 4 past the
key-head set. Training is protected (both CLI orders refuse, pinned), but the device boundary is
not, and the comment at cli.rs:389-394 promising pregate coverage (carried as "doc-nit, open"
since round 6) is misleading. Fix: add the arm to `deep_pregate` (mirror the CLI message) AND to
the section-28 header read, or reword the comment and record the crafted-savefile exposure.

### R7-2 [DOC, cluster] README test-census and test-file references are stale against this checkout — README.md:478-480, 499-524, 633, 701

README.md:478-480 claims "**12 tests green** — the whole `tests/` of this checkout, all
host-only": the actual census is **56 tests** (laws 21, deep_host 9, gpu_deep 8, cli_swa 6,
gen_cli 5, gen_sampling 7), and `gpu_deep.rs` explicitly requests an adapter, so "all host-only"
is false too. README.md:499-508/518-524/524/701 still describe `tests/laws.rs` and
`tests/deep_host.rs` as "not part of this checkout" (both exist here) and reference
`tests/gpu_smoke.rs`, `tests/cli_blackbox.rs`, `tests/perf_probe.rs`, `tests/perf_ssd_sweep.rs` —
none of which exist in tests/ (the tree has only the six real files + the tombstone).
README.md:633 also still points readers at memo.md as the "memo.md SSD-seam idea" reference;
see R7-5. Same cluster, stale changelog parse-set: the final changelog bullet lists the old gen
flag set, missing the five new item-5 flags (the Generation § itself is accurate).

### R7-3 [DOC] The README ssd-law paragraph still describes the pre-item-1 SCALAR gate — README.md:632-638

"`a_t = sigmoid(w_a·x)` … scalar decay products" and "the `--ssd` spine's scalar decay"
contradict the implemented per-head gate (`a_{t,l,i}`, `b_ssd_a` ladder) documented everywhere
else in the same README (line 34 "per-head (multi-scale) decay gate", lines 198-204 `b_ssd_a
(p logits, one per head; ladder init S4D-log)`) and in the code (model.rs:130-164,
deep.wgsl:1975-2000). Internal doc inconsistency only; code is correct.

### R7-4 [NIT→hardening] Inconsistent f32-narrowing hardening across the gen value flags — src/cli.rs:830-833 vs 846, 866, 878

`--gen-temp` re-checks its f64→f32 narrowing; `--repetition-penalty`, `--top-p` and `--min-p`
cast unchecked after the f64-range gate: a huge-but-finite f64 (1e40) passes `--repetition-
penalty`'s `is_finite && ≥ 1.0` and becomes +inf f32, which flattens every positive logit to 0
(gen.rs:36-37: inf/penalty = inf? no — `l/inf` = 0 for finite l; every positive logit collapses,
negative ones stay). Abuse-corner only; one `as f32` post-check per flag fixes it, mirroring the
`--gen-temp` precedent.

### R7-5 [DOC] memo.md lost (or never kept) its historical header; the raw transcript is back — memo.md (whole), README.md:633

Rounds 2/3 recorded "prepend a header to memo.md marking it historical" as landed (F-11/S-12);
grep for `historical|predates` over memo.md hits nothing — the file opens directly with
"Because teen6 is a pure byte-level …". A reader following README.md:633 into memo.md gets the
prescriptive, already-implemented proposals again without the "these landed, see README laws"
marker. Re-add a short header.

### R7-6 [NIT] gen corner semantics undocumented — src/gen.rs:183-190, 79-93, 6, 215-218

(a) Greedy tie-break = lowest byte index wins (strict `>`); not stated in README §6. (b)
`--prompt-b ""` parses lawfully and returns uniform logits `vec![0.0;256]` from an empty
bootstrap (gen.rs:83) — lenient, lawful, undocumented. (c) `SOFTCAP` exists in gen.rs:6 and is
applied when `gen_softcap` (gen.rs:215-218) — but both CLI paths pass `false` (cli.rs:906, 913):
a CLI-unreachable feature (host-only/test seam; fine, but worth one comment so nobody hunts for
a flag).

### R7-7 [COVERAGE] Two registered-but-absent pins still open — tests/

(a) **No pin that `--cold-start` actually changes output on a genuinely warm savefile**: both
CLI-path tests run zero-state Execs (cold by construction, gen_cli.rs:36) and gen_sampling
drives `deep_generate` directly; only gpu_deep.rs:272-278 touches `deep_generate_warm`. The
warm-vs-cold divergence — the memo's actual contamination scenario — is unpinned. (b) **No
gradient-level GPU↔host parity pin** (rounds 4-6): engine exposes only `read_adam_q8`/
`read_adam`/`sync_to_host` (deep_engine.rs:2030, 2058, 2075); no `read_gradients` accessor; the
backward GPU story rests on forward/state parity + host hand-derivation pins.

### R7-8 [HYGIENE] Tombstone + probe artifact still present; lost wave-1 tests still lost — tests/zz_ve_census.rs, target/zz_probe_out.txt

Confirmed: tests/zz_ve_census.rs is 6 comment lines, 0 tests ("TOMBSTONE (2027-01-02): … DEFECT-1
verification evidence …"); target/zz_probe_out.txt exists. Both need plain `rm` (no delete tool
was available in the repairing round). The untracked lost-session patch test files remain
unrecoverable; the rebuilt equivalents stand (round 6).

### R7-9 [DESIGN DELTA, decision needed] Remaining memo-text deltas to close or record as deliberate

1. Item 1's dt half: learnable `dt_t` / `a_t = exp(−dt·softplus(w_a))` — ABSENT (zero
   `softplus` hits). Related nuance: the ladder is **init-only** — nothing clamps or anchors the
   trained gate, so a head can drift away from its assigned timescale during training (no
   inf/nan hazard: sigmoid is overflow-safe, fp16 bias codes topped at 7.6, pinned
   laws.rs:686-708). The memo offered softplus-dt precisely as the durable form; either
   implement or record the sigmoid+ladder as the chosen design.
2. Item 4: dynamic whitespace/UTF-8 patch boundaries (memo.md:32) — fixed-P pooling only
   (deep_driver.rs:138 has the P∤chunk zero-arm tail). Either implement or add a README line
   stating fixed pooling is the shipped contract.
3. Item 5: the 64-byte dummy-warmup variant — zeros-only shipped; fine (zeros suffice for the
   memo's anti-contamination purpose), record as deliberate.
4. Band overshoot nit: the fastest ladder gate is exp(−0.7) ≈ 0.497, slightly below the memo's
   "a ≈ 0.5–0.8" fast band (memo's 0.5 lower edge unreachable at init since −dt<0 ⇒ e^−dt>… note
   exp(−0.7)<0.5 exactly; a −0.7 dt edge is a design constant, pinned at laws.rs:663-671). No
   action needed beyond awareness; SSD_DT_MAX is a named constant.

### Checked-and-clean (supervisor spot-checks behind the scorecard)

- **Suite**: full `cargo test` run — build clean (dev), **56 passed / 0 failed / 0 skipped**
  on real radv hardware (6 cli_swa + 9 deep_host + 5 gen_cli + 7 gen_sampling + 8 gpu_deep +
  21 laws), matching round 6's census exactly; gpu_deep ran on the adapter this time (no skips).
- **GPU↔host agreement for items 1/2**: per-head gate codes reach the GPU as the SAME packed
  fp16 (deep_pack.rs:652-656); `sigmoid_one` mirrors `u::sigmoid` (codec_lib.wgsl:248-253 vs
  u.rs:346-353); `ssd_step_matches_independent_per_head_rederivation` + state-commit mirror
  ≤1e-6 pins pass on hardware.
- **Item-2 law as written in README**: law 11 text (conv/ring/in-chunk-truncated BPTT,
  7·n workspace term at :605) matches the kernel comments and engine workspace math.
- **Item-5 README § Generation matches code item-by-item** (order warm/cold fallback, pipeline
  order, penalty semantics, identity values, seed chain) — the only false README claims are
  the census/file-list ones (R7-2).
- **Draw-order laws coherent**: w_ssd_a consumes zero draws ("zero rows: NO draws"), ladder
  pure host math; the 832 = 3.25n² draw-law twin and off−swa = 640·GOLDEN identity re-pin
  cleanly (all green in the run output).

## What is missing — the direct answer

**From the memo program itself, nothing is missing except deliberate halves**: item 1's
softplus/dt-discretization form (the ladder half landed), item 4's dynamic boundary splitting,
item 5's warmup variant (R7-9 — close or record each). **From the tree, missing are**:
the device-boundary GQA arm (R7-1), the README rows/laws for `P_patch`, `--patch-every`,
`--swa-every`, `--swa-window`, the stride-13 slot map, the 8-word s28 header words 5-7 and the
GQA refusal law (none exist anywhere in README — the only "patch" hits are substrings of
"dispatch"), the README census/docs repairs (R7-2/R7-3), the memo header (R7-5), both
registered pins (R7-7), and the two hygiene removals (R7-8). No open correctness red in any
implemented item; the SSD/Mamba-2 + SWA + patch + gen stack is source-verified end to end.

## Action plan (ordered, cheapest-first)

1. R7-2/R7-3/R7-5 doc repairs: README census + test-file list + changelog parse-set + ssd-law
   paragraph + memo.md header; add the missing flag/param rows while touching those sections.
2. R7-1: add the `h_q % h_kv` arm to `deep_pregate` and the section-28 read (or reword the
   comment AND record the crafted-savefile exposure as accepted), then a pin for the loader
   refusal.
3. R7-4: three f32-narrowing post-checks (mirror --gen-temp). Extend the gen_cli refusal table.
4. R7-7(a): one crafted warm-state savefile test asserting warm≠cold output (closes the memo's
   actual scenario). R7-7(b) stays registered (bigger lift; unchanged from rounds 4-6).
5. R7-9: make the three deliberate-delta decisions (dt form; dynamic boundaries; warmup) and
   either implement or write one README/design-note line each.
6. R7-8: `rm tests/zz_ve_census.rs target/zz_probe_out.txt`.

---

# teen6 code review — round 6 (2027-01-02, item-4 byte-patching completion wave)

## Scope & method

Completion of memo item 4 (byte-patching) after the session that stopped mid-step-4 and a
work-tree cleanup (git commit "remove", 2027-01-01) that deleted the git-tracked test suite.
Order of operations: (1) source-side verification of waves 1–4 — all 9 `k_patch_*` kernels
defined AND registered (deep.wgsl ↔ deep_engine.rs:148–156), forward dispatch order
seam-out (`k_patch_stage_out`→`k_patch_up`) → per-patched-tier core pair
(`k_patch_core`/`k_patch_core_h`) → ssd chain, seam-in (`k_patch_skip`→`k_patch_pool`)
after layer 0, backward twins at the mirrored sites; uniforms 87–90 filled;
`patch_ws_words` shared by engine allocation, driver pregate and the uni fill; host mirror
`deep_forward_patch_pos` reads w_patch/D/W_d/d_0; savefile/pack wire-up (stride 13) real;
staging refusal "pending wave 4" fully removed. (2) Recovery of the deleted tracked suite
from the last pushed mamba2 tip `0f9c95ef` via the GitHub blob API (5 files, 43 tests;
local loose-object SHA-1 presence verified for every blob; transport repairs + two
API-drift adaptations logged in the recovery report). (3) Rebuild of the UNRECOVERABLE
(untracked) wave tests: item-4 patch kit + round-5 SWA pins, all numbers re-derived from
source. (4) Repair of the two defects the new pins exposed.

## Findings → closed

- **D1 [MAJOR, repaired]** Round-5 GQA head-group refusal was unreachable: `--hidden` parses
  before `--swa-every` (cli.rs fixed block order) and `deep_pregate` never carries the arm —
  `--hidden 320 --swa-every 2 --ssd` trained to completion on h_q%h_kv = 5%2. Repair: 14-line
  post-parse consistency arm in cli.rs (after the swa-window collapse), reusing the block
  gate's message verbatim; fires exactly when swa on AND `swa_geom` yields h_q%h_kv ≠ 0.
  Both flag orders verified by real CLI runs (ZZ probe): exit 1, byte-identical stderr in
  both orders; trap-census of 14 lawful widths shows no newly-tripped geometry; real train
  at lawful hidden 256 still exits 0. Note: cli.rs:391's comment promises the deep_pregate
  covers this order — it does not; the comment remains aspirational (doc-nit, open).
- **D2 [MINOR, repaired]** deep_driver.rs:380 refusal message misstated the patch workspace
  term as `6·c·n + 2·G·n`; the shared helper law is `7·c·n + 2·G·n` (5cn fresh-dIn staging +
  2gn + 2cn, pinned by `patch_ws_words_floor_and_zero_laws` at 8 shapes). One-character
  message fix; arithmetic untouched.
- **D3 [DOC, repaired]** deep_pack.rs still described the SWA tensors as "zero-init R0"
  post-round-5 seeding repair (2 comment sites); now say SEEDED (seed_tensor_fresh).
- **Recovery-era drift**: the stale `ssd_pack_layout_roundtrip_stride9` pin was re-pinned to
  the stride-13 law (`ssd_pack_layout_roundtrip_stride13`) WITHOUT weakening anything — all
  unpack-roundtrip asserts adapted, new arms pin plain-ssd slots 9..12 as 0×0 lane-neutral
  placeholders and patched-layer slots 9..12 REAL with the patched-lane sum 2544 = 3·848.

## Verification state (end of wave)

- Suite: **56 passed / 0 failed / 0 ignored, twice consecutively** (laws 21, deep_host 9,
  gpu_deep 8 on radv [patch GPU-vs-host mirror ≤1e-6 committed-S parity at η=1e-30; patched
  train determinism bit-identical], cli_swa 6 incl. the un-ignored GQA defect pin,
  gen_cli 5, gen_sampling 7). Build clean in dev + test profiles.
- New pins of record: item-4 param law P_patch(16,5,4,P=2) = 13828 (+ delegate verbatim
  law), patch_ws_words floor/zero laws, patch seeded-init draw law (832 = 3.25n² per
  patched layer; patch-off stream bit-identity) + SWA twin (off−swa = 640·GOLDEN),
  s28 8-word header law + patched roundtrip + refusals, patch CLI refusal table
  (range/ssd/scan/swa/layers/even/chunk≥P all exit-1 with stable substrings), patched-train
  smoke roundtrip (param 12416 = 10720 + 2·848 on the wire), host SWA backward
  hand-derivation pin, SWA trained-vs-frozen GPU twin (frozen within ≤2 fp16 lattice steps,
  trained >2, CE gap >1e-3). Item-4 went from zero coverage to 10+ dedicated pins.
- Honest note on recovery provenance: the five tracked test files were materialized from
  the blob API + plaintext cross-checks — semantics/expected-values are verified, the
  written bytes are a faithful reconstruction (transport reflow), not a byte-exact restore.

## Open items (for later rounds)

- cli.rs doc-nit: the "--hidden block is re-checked by the deep_pregate" comment is not
  implemented (D1 chose the CLI-layer arm); either implement the pregate arm or reword.
- The untracked wave-1 test files of the lost session (cli_patch-era 64/64 suite, incl. the
  original `patch_seeded_init_draw_law` template) were never committed and remain lost;
  the rebuilt equivalents stand in their place.
- tests/zz_ve_census.rs is a comment-only tombstone (proof artifact of D1; deletion needs
  `rm` — no delete tool was available). target/zz_probe_out.txt likewise.
- Round-5 leftovers unchanged (gradient-level GPU↔host parity registered; README item-4
  rows — P_patch/`--patch-every` — still to be added if desired; not blocking).

---

# teen6 code review — round 5 (2027-01-02, wave C SWA supervisor re-audit)

## Scope & method

Supervisor source-audit of the uncommitted wave C (memo item 3: hybrid SWA
layers interleaved into the --ssd spine). The audit verified SIX defect
groups and delegated the repair; the repair landed and this round re-audited
the repaired tree — whose only red was `swa_neutral_init_draw_law`, its
zero-draws law invalidated BY the seeding fix. Round-5 ownership:
tests/laws.rs (re-pin), src/cli.rs (GQA gate), tests/cli_swa.rs
(normalization pin; the pre-wave cli_blackbox.rs harness was cut in the wave,
its run_cli pattern lives there), review.md.

## The six verified wave-C defects (one-line mechanisms)

1. WGSL Uni struct field order ≠ the engine's uni fill 68..86 → every SWA
   region pointer scrambled.
2. ssd_h_row_base divided by uni.swa_n == 0 on swa-off builds (WGSL UB) +
   a wrong N=1 doc fallback (fix: the layers+1 no-op stride).
3. k_swa_proj_q block-diag W_q addressing broken in the host oracle mirror +
   kernel (row stride n vs d; dots over full x) and k_swa_bwd_dx's Qᵀ term
   used a constant dQ̂ index.
4. Zero-init SWA tensors ⇒ every swa gradient identically zero (the dead
   block; repaired by seed_tensor_fresh at the seed_for_rung R0 sigma/
   anchor, tensors still Rung::R0, draws from the shared SplitMix64).
5. Wave-test vacuity: neutral init / η=1e-30 / single-chunk regime made
   findings 1–3 invisible (deviation exactly 0.00e+00 everywhere).
6. Delegate-found extras, each repaired: window-mask law off-by-context in
   5 kernels; K̂-ring reads +W·hkvd into the V half; GQA ring reads missing
   the kvh·d offset; ring_commit rolling the V half from beyond-chunk words;
   bwd_dv masked-pair p-weight loss.

## Repair outcome

The real-weights GPU↔host mirror holds ≈10 ULP relative on committed rows at
hidden 16 AND at the GQA geometry hidden 256 (d 64, h_kv 2, h_q 4); trained
(η 1e-2, 2 chunks) vs frozen (η 1e-30) twins give CE 12.19 vs 10.21 with
every SWA tensor's codes MOVING under training; a new backward formula pin
(deep_host::swa_backward_grads_match_hand_derivation) pins dWo/dA/dQ̂/dK̂/dV
plus the swa-6 chunk-truncated-BPTT law.

## The re-pin (verified arithmetic, tests/laws.rs)

`swa_neutral_init_draw_law` → `swa_seeded_init_draw_law`. Verified in source:
SplitMix64::next adds GOLDEN to the PUBLIC state once per draw (next_f01/
next_f32_unit each call it exactly once; quantize_row is pure; seed_tensor_
fresh draws rows·cols values), so d draws ⇒ s = seed + d·GOLDEN (mod 2⁶⁴
exact). Hand-derived draws at the (16, 2, 4, every 2, W 64, 0x3333) fixture:
embed 16·256 = 4096; one ssd block w_ssd_x 256 + w_ssd_b 64 + w_ssd_c 64 =
384; one SEEDED swa block q n·d 256 + k 256 + v 256 + o 256 = 1024 (swa_geom
(16) = (16, 1, 1)); b_out 512. Totals 6016 (swa) vs 5376 (off) ⇒
off − swa = 640 = (1408 − 768), pinned exactly as
rng_off.s == rng_swa.s.wrapping_sub(640·GOLDEN). Seeded asserts (flipped
from the dead zero-seed law): swa codes NON-zero, alpha stays zero (the R0
codec writes codes only), rung STILL Rung::R0. Part (a) kept, reworded as
the no-swa-stack draw identity (⌊2/4⌋ = 0 ⇒ embed/alpha/b_out bit-equal).

## The normalization-contract CLI pin (tests/cli_swa.rs)

`plain_ssd_train_default_swa_window_collapses`: a plain `--ssd` train (hidden
16, 2 layers, chunk 8, budget 128, one full 8-token chunk on real radv) with
NO --swa flags must exit 0 — the DeepOptions default window 256 collapses,
never refuses — and the STORED savefile's section-28 swa pair is (0, 0);
sibling arm: `--swa-every 2 --swa-window 8` (below 16..=1024) still exits 1
naming --swa-window and the range.

## Round-5 extra: the GQA head-group gap (gated in CLI, NOT repaired in-core)

swa_geom(n = 320 = 64·5) yields (64, 2, 5): heads_per_kv = 5/2 = 2 so kvh =
h/(h_q/h_kv) sends query head 4 past the key-head set — a host-mirror slice
panic / wrong GPU keys; no lawful h_kv exists for h_q 5 under h_kv ≤ 2
(swa_hkv_for). n = 320 passes every prior arm, so a REAL exit-1 refusal was
added beside the even-n arm in src/cli.rs (geometry named), plus a
head-integrity comment + debug_assert on h_q % h_kv — comment-only was NOT
enough (reachable violation). Reported to supervisor, unedited: the stale
model.rs `deep_param_count_ssd_sw` doc still says the SWA tensors are
"zero-seeded … zero draws" post-repair (doc-only stale, no behavior impact).

## Honest limitation & suite

GPU backward gradients rest on the formula pin + forward parity; no GPU-vs-
host gradient diff exists (the round-3 open item). gpu_scale_rung_r2_n1024
is not present in this tree's suite — zero known-reds; full matrix 62/62
green (3 cli-swa + 5 gen-cli + 7 gen-sampling + 14 deep-host + 8 gpu-deep on
real radv hardware + 25 laws).

---

# teen6 code review — round 3 (2026-12-29, post SSD-spine landing)

# teen6 code review — round 4 (2026-12-29, second ssd pass + S-14)

## Scope & method

Fresh review round against a tree that already carried the round-3 fixes (verified present:
uni offset fill, `scan || ssd` sizing, a_t+dY-stash workspace law, stash/cursor kernels,
u[43] spine-conditional). Suite at review time: build clean, 81 tests green (18 cli_blackbox
+ 18 deep_host + 11 gpu_smoke on real radv hardware + 33 laws). Two independent delegate
passes (GPU layer A1–A9; core layer B1–B5) re-verified every round-3 fix in source — all OK —
and hunted for new bugs. Supervisor verification then **refuted one delegate finding** before
any edit and **empirically resolved a disputed README figure**, and the round's centerpiece
is a new GPU↔host state-parity pin that found and fixed a real MAJOR defect (S-14) which
every prior pin class was blind to.

## Verdict

Round 3's fixes are complete and correctly landed. The two round-3 deferred items were both
acted on: (b1) the GPU-vs-host state parity pin was implementable in ~60 lines of test and
**immediately found a live state-carry bug** (S-14 below); (b2) the `k_ssd_g` serial-work nit
was fixed with a bit-exact lane split that re-pins nothing. The delegate batch found no new
correctness bug but produced 2 DOC slips, 1 robustness gap and 1 refuted dead-code claim;
the empirically-pinned README table (T-3) now guards the size-reference rows against exactly
the kind of disagreement the delegates exhibited. Post-fix suite: **84 tests green** (19 cli
+ 18 deep-host + 12 GPU + 36 laws; build clean).

## Findings (this round)

### S-14 [MAJOR] k_ssd_commit_layer read the SHARED A/M staging after the whole forward loop — every layer l < L−1 carried a wrong state — src/gpu/shaders/deep.wgsl (k_ssd_commit_layer), found by the new b1 pin

The commit dispatched after the layer's reverse walk recomputed the chunk form
`A_{c-1}·S₀ + Σ M[c-1,s]·B⊗X` from `ssd_off_aa`/`ssd_off_m` — *single per-chunk regions with
no layer index*, rewritten by every forward layer iteration (`k_ssd_scan_emit`/`k_ssd_m`).
After the forward loop the staging held the LAST forward layer's decay factors, so every
layer l < L−1 committed `h_state[l]` with another layer's A/M row. Measured by the new
GPU↔host state pin (probe sweep, fixed numbers):

| L | layer 0 | layer 1 | layer 2 |
|---|---|---|---|
| 1 | 2.2e-8 ✓ | — | — |
| 2 | **0.0167** ✗ | 1.7e-8 ✓ | — |
| 3 | **0.0081** ✗ | **0.0077** ✗ | 2.2e-8 ✓ |

(η = 1e-30 makes the loaded weights bit-identical to the chunk-initial commit weights; the
host walk is `eval::deep_forward` over the same 8 tokens with zero initial state.) Why the
existing suite missed it: the y-path never consumes the commit (`k_ssd_y` reads A/M *inside*
each layer's own forward iteration — correct), so CE was exact; `is_finite`/CE-band/
resume-identity pins are all state-insensitive to a *consistent* wrong A row, and
`gpu_ssd_train_produces_real_gradients_and_ce` even passed its ≥1-moved-value bar since the
gradients were sound. Layer L−1 was always right, which kept eval/CE appearances healthy.
Fix (landed): the commit is now a copy of the per-(t,l) S trajectory's FINAL slot
(`ssd_s_at(c, l)`), staged by `k_ssd_state_traj` from each layer's OWN a_t cache with the
exact per-step association — association-exact with the host mirror, O(pn) instead of
O(pn·c), no cross-layer staging, and safe for partial chunks (`uni.chunk = want` per
dispatch). The walk reads only slots k < c plus h_state at t == 0, so the final slot is
untouched until the post-walk copy.

### D-1 [DOC] README law 10 claimed all 14 words 43..56 live only on `--ssd`; u[44]/u[45] live on every spine — README.md:471-473, src/gpu/shaders/deep.wgsl:46

`u[44]` (per-layer state words) is read unconditionally by `k_zero`'s d_hstate zeroing and the
state writeback; `u[45]` (layer_tensors stride) by `layer_tid` on all spines. Only u[43] and
the offset words 46..56 are spine-conditional. Fixed both wordings (12 of 14 spine-conditional
now stated); no code change.

### D-2 [DOC] tests/laws.rs crossing comment said ssd is cheaper at p < 2n; the true crossing is p = (3n−2)/2 — tests/laws.rs:993-994

From the file's own pinned formulas: P_rec − P_ssd = L·n·(3n − 2p − 2), so at n=64 the ssd
spine is dearer already at p = 96..127 despite p < 2n. Comment corrected (assertion values at
p=16/p=200 were fine).

### D-3 [NIT] the two-carrier `select` in k_bwd_norm / k_ssd_bwd_dstate / k_ssd_bwd_dval evaluates BOTH operands — dead-but-executed stale dacts read on the ssd path — src/gpu/shaders/deep.wgsl:679, 1818, 1843

WGSL has no lazy select: the dacts load also executes on ssd (value discarded). Benign today
(the ssd kernels are only dispatched under `ssd_p != 0` and the taken side is the stash), but
any rewrite that flips carrier order would silently inject a stale cross-t value. Comments
added at all three sites stating the intentional discard and the edit hazard. No behavior
change.

### D-4 [MINOR] read_f32_slice accepted NaN/±Inf state words; the q8 sidecar refuses non-finite scales — src/savefile.rs:197-216

A crafted TEENV600 file could carry NaN per-layer state → `eval` prints `CE NaN` instead of a
clean exit 3, asymmetric with the crate's "refused, never ignored" posture (README) and with
`opt_ckpt.rs:300`'s own finiteness gate. Fixed: `read_f32_slice` now returns
`SaveError::RangeViolation` on the first non-finite word; pinned by
`nonfinite_state_words_are_refused` (NaN and +Inf, layer 0's payload, s5 mirror untouched).

### D-5 [DOC] workspace-law comments said "All ten regions"; the law enumerates eleven — src/gpu/deep_engine.rs:587, src/gpu/deep_driver.rs:158

M, G, A, a_t, B, C, X, dD, bwd scratch, S, dY stash. Comments corrected (allocation was
arithmetically right).

### R-4a [REFUTED] "~17 dead engine kernels retained after the deep-only cut" — FALSE

The GPU delegate enumerated `k_embed`/`k_cell_fwd`/`k_bwd_*`/`k_set_layer_bwd`/… as only ever
dispatched by a deleted legacy loop. Grep + read shows `step_chunk_recurrent`
(deep_engine.rs:805-843) dispatches exactly those kernels — that is the live default minGRU
recurrent spine (`gpu_deep_train_smoke` exercises it every run). Deleting them would have
removed the crate's default architecture. The delegate's "greps show their only dispatch
sites were in the deleted legacy loop" was wrong; no action.

### T-3 [RESOLVED empirically] the disputed README n=1024/L=4 savefile figure is EXACT — README.md:176

The two delegates' analytic recomputations disagreed with each other (Δ+48 B vs the review
brief's own Δ−2048 B). Round 4 settles it by law instead of arithmetic: the new
`readme_size_reference_rows_recompute` pins `save().len()` at n=256/L=2 = 1,328,056 B and
n=1024/L=4 = **34,914,232 B** — the README figure is exactly right and both hand deltas were
slips. The Size-reference table is now guarded by a test.

### T-1 [MINOR→pinned] section-28 loader totality was single-point — tests/laws.rs

`ssd_wrong_p_is_a_clean_save_error` truncated only at len()/2. New
`ssd_section28_every_truncation_is_clean` truncates the section-28 body at EVERY offset
(0..len, ~1,000 cuts at the smoke shape) and requires a clean `SaveError` (no panic, no Ok) at
each — pinning totality across the 5×u64 header, tensor headers, vector boundaries and exact
span tails in one loop.

### b2 [NIT→landed] k_ssd_g per-row serial dots — src/gpu/shaders/deep.wgsl:1631-1643, deep_engine.rs:1105

The kernel walked `for s in 0..=t { dot(C_t, B_s) }` on one lane per t: worst lane
(c+1)·p/2 serial FMAs, c lanes busy at c² work. Replaced with one lane per (t, s ≤ t) on the
chunk² lane map: per-lane critical path is now exactly p, upper-triangle lanes exit
immediately. Bit-exactness preserved by keeping the dot's ascending-i association and operand
order — G values are bit-identical, so the resume identity, the host chunk-form band
(1e-4/1e-5 in deep_host.rs) and the new state pin re-pin nothing. The 2-D dispatch split
(65535-cap) already covers chunk=4096 (262,144 workgroups → x/y split).

## Checked-and-clean (verified this round, spot-checked by supervisor)

- **Round-3 fix completeness (A1–A9, B1–B5)**: every fix re-verified in source by both
  delegates; details in the round-3 record, unchanged.
- **Exit codes / validation order**: S-8 refusal fires pre-adapter (cli.rs:374-382 → driver
  pregate), `dstate_set` has zero other readers; `--ssd --dstate 3` and
  `--dstate 3 --ssd` both accepted; duplicate value flags take first match (documented
  policy, untested — see Open items).
- **P_ssd formula** re-derived tensor-by-tensor (B5) and length-pinned; n=1024/L=4 save
  exactly 34,914,232 B (T-3 law).
- **S-14 fix boundaries**: y-path untouched (A/M read inside the layer's own iteration);
  backward consumes slots k < c and h_state only at t == 0; final slot never read before the
  post-walk copy; partial chunks set uni.chunk = want; readback order
  adam → writeback → state_wb unchanged.
- **Suite**: 84 green incl. the fixed-kernel GPU runs (resume identity still bit-exact — the
  fix is inside both compared runs; train CE parity band still met).

## Open items (for later rounds)

- **Gradient-level GPU↔host parity** (S-10's backward complement; would catch the S-4/S-5
  class that state parity cannot): needs an Adam-freeze + parameter-delta readback or a
  `read_gradients` accessor — feasible, bigger lift; registered, not sized this round.
- **Duplicate-value-flag policy** (`--dstate 3 --dstate 9` → first wins; applies to
  `--seed`, `--save`, `--resume`): real documented-by-behavior contract, zero pins — one
  cheap cli_blackbox test, not landed to keep this round focused on the S-14 class.
- **eval exit-2 heldout carve** (`--source` empty file): the
  `stored == corpus.len()` refusal branch (cli.rs:477-481) is untested for any spine; one
  line.
- **D-3**: if the shared dacts carrier is ever routed onto the ssd path, both spines must be
  re-pinned together (the comments now say so in-source).

---

# teen6 code review — round 3 (2026-12-29, post SSD-spine landing)

## Scope & method

Since round 2 the SSD/Mamba-2 spine landed: `--ssd`/`--dstate`, savefile section 28,
`P_ssd`, per-layer p×n fp32 state, a chunk-parallel forward (per-token projections, scalar
gate a_t, prefix products A_t, decay matrix M, Gram G) via the section-27 seam, a reverse
walk backward, ~24 `k_ssd_*` kernels, a host recurrent mirror (`eval::ssd_block_step`),
resume gates and a full law-pinned test set. Round-2 findings F-1..F-15 were verified
implemented (fresh-key reseat, uni hygiene, sidecar v3 chunk/updates, validate-before-
allocate, dead-API removal, doc fixes) and are not re-listed.

Method: two independent delegate passes (GPU layer, non-GPU layer), then supervisor
verification — every MAJOR re-read in source; the arithmetic re-derived from code
constants. Two delegate claims were corrected during verification and are recorded under
"Corrected during verification"; the round-2 refuted-candidates discipline was kept. Two
mid-implementation self-corrections are folded into the findings (the S-4 stash-guard
condition and one dD-width slip in the S-3 offset chain), both caught before landing by
re-deriving the region sizes; the GPU findings share a root cause with the round-2 uni-
table cleanup (the offset fill was compressed one slot too far), and the ssd buffer
sizing was inherited from the `scan`-only precondition that used to be true.

## Verdict

**The ssd spine's math (forward, chunk form, backward algebra, savefile laws, param laws,
resume gates) is sound** — verified at c=2/p=2 by hand against the host recurrence and the
chunk-form identity. **GPU training on the new spine does not produce valid gradients and
the reported CE is garbage** until the engine-level fixes below land: the ssd buffer map
under-allocates the shared scan/aux carry buffers five ways (one of which severs every
ssd gradient at the source), the uni acts2/out_buf offsets are left-rotated by one slot
(corrupting the *recurrent* head as well), the backward dY carrier has no per-t slot and
races, the backward layer cursor is never initialized, and the a_t cache is missing from
the workspace law (S trajectory writes OOB). All are small, surgical fixes; none require
redesign or savefile changes. After fixes, the missing piece is parity/staleness pins —
the GPU suite currently cannot catch this class (it asserts `is_finite` on a value that
was identically 0.0/garbage).

## Findings

### S-1 [MAJOR] uni acts2/out_buf offset fill is left-rotated by one slot — src/gpu/deep_engine.rs:384-391

```rust
u[28] = c * l;   u[29] = c * l + c * n;   u[30] = c * l + c * n + c;   u[31] = 0;
u[32] = 256;     u[33] = 512;             u[34] = 768;                u[35] = 0;
```

The struct field order is `off_a_inv(28), off_a_final_normed(29), off_a_final_inv(30),
off_a_resid(31), off_logits(32), off_resid(33), off_p(34), off_ce(35)` with lawful region
sizes `inv = c·l`, `final_normed = c·n`, `final_inv = c`, `resid = c·256` (acts2), and
`logits/resid/p = 256` each, `ce = c` (out_buf, which is `3·VOCAB + chunk = 768 + chunk`
words). The correct bases are `[0, c·l, c·l+c·n, c·l+c·n+c]` and `[0, 256, 512, 768]`;
what is written is each sequence **left-rotated by one**, i.e. the 0-base of each family
wrapped onto the last field of the family (that of the pre-cleanup table, which had four
extra dead slots). Consequences (all personally verified in the kernels):

- `uni.off_ce = 0` while the host reads CE from `out_buf[768..768+c]`
  (deep_engine.rs:1149) → ssd/scan runs report the p-region (`out_buf[768+k]`) as CE:
  garbage in (0,1], and for the recurrent path a CE that reads as 0.0 when the softmax's
  p-writes are bounds-clipped.
- `uni.off_p = 768` overflows the `768+c`-word out_buf for `c < 256`: most p values are
  dropped, `pk` reads 0, and the head gradient becomes `(0−y)·jac` — wrong gradients on
  **every spine** at chunk < 256.
- `uni.off_a_resid = 0` makes the CE-residual region `[0, 256c)` overlap `inv`
  (`[c·l, 2c·l)`) and `final_normed`/`final_inv` for every lawful `L ≤ 64`; softmax
  clobbers the norm stats that `k_bwd_norm`, `k_scan_bwd_final_norm` and
  `k_scan_grad_wout` read → garbage norm/head gradients on scan and ssd.

Fix (host-only, struct and kernels untouched): `u[28]=0; u[29]=c*l; u[30]=c*l+c*n;
u[31]=c*l+c*n+c; u[32]=0; u[33]=256; u[34]=512; u[35]=768;` — then the four acts2 regions
partition the buffer disjointly and the out_buf readback matches `off_ce = 768`. Add a
smoke pin that `ce_window` is a real CE (≈ ln 256 for a fresh model), not ≡ 0.

### S-2 [MAJOR] ssd path under-allocates the shared scan/aux buffers — src/gpu/deep_engine.rs:555-558

```rust
let (scan_words, aux_words) = if scan { (2*chunk*n, chunk*n + chunk*VOCAB) } else { (1, 1) };
```

The condition keys on `scan` alone, but `step_chunk_ssd` dispatches the shared scan
kernels: `k_scan_final_norm`/`k_scan_bwd_final_norm`/`k_ssd_y`/`k_ssd_seed_dy`
(`aux[t·n+i]`), `k_scan_logits`/`k_scan_softmax`/`k_ssd_bwd_out`
(`aux[c·n + t·256 + k]`), and `k_ssd_scan_init/step/emit` (`scan0/scan1[2·t]`). With
1-word buffers everything is bounds-clipped: `A_t = 0` for t ≥ 1 (severing the
cross-chunk state carry and the S₀ term of y), the head dY seed reads 0 → **every ssd
gradient is exactly zero** (Adam freezes the ssd tensors), and the forward logits read 0.
The recurrent spine dispatches none of these kernels, which is why `(1,1)` was correct
there. Fix: `if scan || ssd { (2*chunk*n, chunk*n + chunk*VOCAB) } else { (1,1) }` —
folded with the mirrored pregate arm (S-7).

### S-3 [MAJOR] the ssd workspace law omits the a_t cache — S trajectory writes out of bounds — src/gpu/deep_engine.rs:564-577, src/gpu/deep_driver.rs:135-179, uni u[49..55]

The uni offset chain (u[46..55]) contains NINE regions — M (c²), G (c²), A (c), **a_t
(c·L·p)**, B (c·L·p), C (c·L·p), X (c·L·n), dD (L·n), scratch (p·n+n+3p+2), S
(c·L·p·n) — but the allocation and the pregate sum only EIGHT (the a_t cache is missing;
B/C/X/dD/scratch/S then hang one `c·L·p` block too early). Recount at any shape: required
`2c² + c + 3cLp + cLn + Ln + (pn+n+3p+2) + cLpn` vs allocated `…+ 2cLp + …` — short by
`c·L·p` words. At the smoke shape (n=32, L=2, p=4, c=8): 2,102 required, 2,038 allocated —
the S trajectory's slot k=4 of layer 1 writes past the buffer end per chunk. All ssd
offsets shift by a constant, so the kernels are unaffected once the size matches. Fix:
add `chunk * layers * p` to `ssd_ws_words` and to the pregate's law sum (and the same
`c·L·n` dY term from S-5).

### S-4 [MAJOR] the ssd backward dY carrier has no per-t slot; seed write races — src/gpu/shaders/deep.wgsl:1715-1722, 1776, 1805

`k_ssd_seed_dy` is dispatched with `c·n` lanes and all `c` lanes of a column write the
same word `dacts[d_stream_at(L−1, j)]` — an unordered race surviving with an arbitrary
t's value; and `k_ssd_bwd_dstate/dval` read that one shared dY for **every** t of the
reverse walk. The per-step algebra (ds = dS_carry + C⊗dY; dB = dS·X; dC = S'·dY;
dD += dY·X) is correct (hand-verified at c=2, p=2), but with a single shared dY, dB, dC,
dX, dW_a, dD are evaluated against the wrong dY for all t except one, and `dacts` is
never zeroed on the ssd path (k_zero touches only g/d_hstate/dD), so the first-consumed
slots are cross-chunk stale. `dacts` is sized `(L+5)·n` — there is no per-(t,l) room;
this cannot be fixed in place. Fix (implemented): a per-(t,layer) dY stash in `ssd_ws`
(base u[56], `c·L·n` words): seed writes the stash, `k_ssd_bwd_dstate/dval` read the
stash, and a new 64-lane `k_ssd_stash_dy` — dispatched after the shared `k_bwd_norm` on
every walked layer `l ≥ 1` (the host loop index runs `li < L−1`; iteration `li = 0`
walks layer `L−1`, whose head dY is already in the stash) — stashes `k_bwd_norm`'s
freshly written `dacts[d_stream_at(l−1)]` into slot `(t, l−1)`. `k_bwd_norm` keeps its
shared contract by selecting its incoming dY from the stash under `uni.ssd_p != 0`.

### S-5 [MAJOR] the ssd backward layer cursor is never initialized — src/gpu/shaders/deep.wgsl:1724-1730 + src/gpu/deep_engine.rs:1134-1136

`k_ssd_bwd_layer_init` sets only `cur[10]`; every backward ssd kernel reads
`l = cur[1]`, which is set *after* each layer's walk by `k_set_layer_bwd`. So chunk 1
walks layer 0 first and every chunk then walks `[0, L−1, …, 1]` instead of
`[L−1, …, 0]` — layer 0's walk consumes the head dY plus a stale cross-chunk `dacts`
slot. (The delegate's proposed one-liner — set `cur[1]` in `layer_init` — is
insufficient: the end-of-loop `k_set_layer_bwd` would then double-decrement and walk the
wrong layer on iterations 2+.) Fix (implemented): `k_ssd_bwd_t_init` (the *first*
dispatch of every layer iteration) re-arms `cur[1] = cur[10]` every iteration, and a new
single-lane `k_ssd_layer_bwd_next` — dispatched by the driver after
`k_ssd_commit_layer` — is the only place `cur[10]` decrements. `k_set_layer_bwd` leaves
the ssd dispatch list.

### S-6 [MINOR] `u[43] = p` is written on all spines; the uni contract says 0 off-ssd — src/gpu/deep_engine.rs:399-402

`k_zero`'s `ssd_p != 0` branch then executes on every recurrent/scan chunk, writing
`L·n` words into the 1-word ssd workspace (harmless but OOB-dropped and contract-
violating). Fix: `u[43] = if self.ssd { p } else { 0 }` (u[44]/u[45] stay live on all
spines by design).

### S-7 [MINOR] the pregate's scan-workspace gate is `if scan` — src/gpu/deep_driver.rs:127-140

Once S-2 sizes aux/scan0/scan1 on the ssd path too, the u32-offset and max_buffer_size
gates must cover them there as well. Fix: `if scan || ssd`.

### S-8 [MINOR] `--dstate` without `--ssd` is silently ignored — src/cli.rs:359-370

The flag parses and range-checks unconditionally, but off the ssd spine the value is dead
(`Params::new_ssd_ex` records `dstate: if ssd { dstate } else { 0 }`). A user who typo'd
`--ssd` gets a silently different model, in a crate where no-op flag combos are refused
(prior round: `--save-every` without `--save`). Fix: refuse with exit 1 and update the
CLI blackbox pins.

### S-9 [MINOR] `DeepParams::new_ssd_ex` never validates the dstate range — src/model.rs:321-336

`ssd=true, dstate=0` constructs 0-row tensors, a loadable-looking P_ssd, and a savefile
that can never load (RangeViolation on read). The range is enforced at three entries
(CLI, pregate, loader) but not the bare constructor. Fix: `debug_assert!` next to the
exclusivity assert.

### S-10 [MINOR] GPU ssd tests cannot detect the S-1..S-5 class — tests/gpu_smoke.rs:324-560

Every CE assertion is `is_finite()` (passes identically for 0.0/garbage), and resume
identity compares two identically-broken runs. Fix (implemented as
`gpu_ssd_train_produces_real_gradients_and_ce`): a host-parity band on the session mean
CE vs the host fresh-model CE over the same (x, y) pairs (catches the wrong-region
readback and the zeroed-buffer class), a non-zero committed-state pin (catches a severed
A-carry), and a weights-moved pin vs a fresh seeded model (catches frozen gradients).

### S-11 [MINOR] ssd coverage gaps at the extremes — tests/laws.rs:1055-1146

What is pinned: formula-vs-tensor P_ssd (incl. p=1/p=256 arithmetic), seeding, roundtrip
over 5 combos incl. int8/fp16 state and R2+mixed, s5 p·n mirror tamper → StatePayload,
26/27+28 refusals, wrong/truncated p, sidecar v3 with non-block-multiple P_ssd values,
7-slot pack roundtrip, RNG window law. Not pinned: layers=64 × ssd, p=256 roundtrip,
slab 1/256 × ssd. Fix: extend the roundtrip table (host-only, cheap).

### S-12 [DOC] README's ssd surface is absent and post-spine laws are stale — README.md §§Parameter counts, flag reference, resume law, law 10, 7, changelog; memo.md header

`--ssd`/`--dstate`/`P_ssd`/section-28 appear nowhere in README: the param table lacks
`P_ssd(n,L,p) = L·n² + 2L·np + 4L·n + 513·n + 256` (pinned by laws.rs:955-991), the flag
table lacks both rows, the resume law lacks the section-28/`--dstate` gates, law 7
contradicts the implemented exactly-one-of-{26,27,28} law, law 10 says "22 reserved,
12 live" while the struct now carries 14 live ssd words (43..56 after S-4), the RNG
window law lacks the ssd capacity `P_ssd + L·p·n`, the changelog says "28 storage
buffers" (now 29), and memo.md's header still calls section id 28 "free". Fix: one-line
edits each.

### S-13 [DOC/NIT] "byte-for-byte" overstates the ssd host-mirror parity — src/eval.rs:24-31

`ssd_block_step` is op-for-op bit-matched to `k_ssd_state_traj` (the state path), but the
GPU's chunk-form output (`k_ssd_y`) differs by fp32 association by design; the suite pins
1e-4 equivalence. Scope the wording. (NIT, same round: `k_ssd_g` is O(c²·p) serial work
on c lanes — the hot loop if chunked ssd gets slow.)

## Corrected during verification

- The S-1 mechanism was first described as "rotated with off_a_inv at c·l" from a struct-
  order reading; re-derivation from the kernel write sizes (inv c·l, final_normed c·n,
  final_inv c, resid 256c) shows the first three bases `[c·l, c·l+c·n, c·l+c·n+c]` are
  exactly the values the *correct* fill assigns to indices 29/30/31 — the defect is
  purely the left-rotation (the 0-base wrapped onto index 31/35, and every later base
  shifted up one). The delegate's fix is right; the original wording was ambiguous.
- The delegate's S-5 fix (arm `cur[1]` in `layer_init`) would walk the wrong layer on
  iterations 2+ (the end-of-loop `k_set_layer_bwd` re-copies and double-decrements); the
  implemented protocol re-arms in `t_init` and decrements in a dedicated kernel.

## Refuted during verification

- "the backward scratch region overflows into the S trajectory": no — dx/db/dc/dap/da
  = p·n + n + 3p + 2 words exactly, matching the comment, the allocation and the uni
  chain (the *a_t* omission is the real overflow, S-3).
- "q8 packing mis-blocks on p-width tensors crossing 64-param borders": no — one global
  param space, exact-length sidecar bodies, resume rechecks the count; exercised with
  non-multiple P_ssd values.
- "26+28 exclusivity is order-dependent": no — order-independent `any()` count before
  any payload parse, all combinations pinned.
- "A/M built by division (NaN on underflow)": no — exact descending running products,
  underflow-to-0 pinned by test.

## Checked-and-clean (merged, spot-verified)

- **ssd forward math**: chunk form `y_t = A_t·(S₀ᵀC_t) + Σ_{s≤t} M·G·X + D⊙X` and commit
  `A_{C−1}·S₀ + Σ M[C−1,s]·B_s⊗X_s` hand-derived at c=2/p=2 against the host recurrence
  and the host chunk-form identity; `k_ssd_state_traj` is bit-associative with
  `ssd_block_step`; backward partials each checked against the hand chain rule.
- **Workspace law**: driver sum = engine allocation = uni chain, word for word (after
  S-3); every `ssd_at`/scr/S index in-bounds and u32-safe under the gates; gate-rejection
  extremes identified (e.g. chunk=4096, L=64, p=256 forces n ≤ 63 via the u32 gate).
- **Length laws**: `model_len == save().len()` over 5 ssd shapes incl. p=1/int8/fp16/
  R2+mixed; section-28 recomputed end-to-end at n=256/L=2/p=16 = 616,824 B and
  P_ssd(256,2,16) = 281,088 (README numbers to be added in S-12); byte-identical
  section-28 reconstruction; F-5 validate-before-allocate applies to ssd tensors and is
  exercised by the doctored-p tests.
- **Resume gates**: spine/dstate equality exit-3-pinned; chunk/updates validation shared
  with the scan path; dstate persisted in section 28 (not the sidecar) — correct.
- **RNG/window/reseat under P_ssd**: `rng_cap = P_ssd + L·p·n` matches consumption;
  `stream_reseat`/`restart_fresh` treat ssd runs like any other, including the
  once-at-resume transition.
- **Uniform budget**: no spill past index 55→60 (after S-4 the ssd words are 43..56,
  struct 62 fields ≤ 65-word binding); no readers of the deleted dead fields;
  `min_binding_size == UNI_WORDS·4` preserved; DEEP_STORAGE_BUFFERS = 29 consistent
  across BGL, bind groups and the adapter pre-gate.
- **Buffer sizing**: h_state/d_hstate/b_rngd at L·p·n; hq at the fp16/int8 wire lens
  matching the savefile law; `k_state_wb` strides off `uni.ssd_sw`.
- **Sequencers**: `k_ssd_bwd_t_init/t_next` reload step_info and keep `cur[11] ≥ 1`;
  the A-scan ping-pong binds correctly (c=1 reads `a_0` under bg0); M/G/A/S caches are
  rewritten per (t,l) before consumption — no cross-chunk stale reads outside `dacts`
  (fixed by S-4).
- **CLI contract**: `--ssd`/`--scan` mutual exclusion exit-1-pinned in both orders;
  dstate range enforced pre-adapter; usage string carries both flags.
- **eval/gen isolation**: section-28 files select the ssd block step host-only; warm
  states p·n; gen seed chain spine-agnostic.

## Action plan (implemented in this round)

1. S-1: uni fill `[0, cl, cl+cn, cl+cn+c | 0, 256, 512, 768]` + u[43] spine-conditional.
2. S-2/S-3/S-7: size scan/aux on `scan || ssd`; add the a_t and dY terms to the ssd
   workspace law (engine + pregate).
3. S-4/S-5: dY stash (uni field 56, seed/stash/read kernels, `k_ssd_stash_dy`),
   `t_init` re-arm + `k_ssd_layer_bwd_next` decrement, `k_set_layer_bwd` off the ssd list.
4. S-6: u[43] conditional (in 1); S-8: `--dstate` refusal; S-9: constructor debug_assert.
5. S-10/S-11: GPU parity pins (host-CE band, non-zero state, weights moved) + ssd
   extreme roundtrips (L=64, p=256, slab 1/256).
6. S-12/S-13: README rows (P_ssd, flags, resume, laws 7/10, RNG/ssd window, changelog),
   memo.md header line, eval.rs wording.

Post-fix suite state: build clean, 81 tests green (19 cli-blackbox + 18 deep-host +
11 GPU on real hardware + 33 laws; the added pins and extreme roundtrips included).
Two items remain open for follow-up rounds, both noted in the findings: a
GPU-vs-host state-trajectory parity pin at c>1 would close the last gap in S-10's
class coverage, and S-13's `k_ssd_g` O(c²·p) hot loop is a perf nit, not correctness.

---

# teen6 code review — round 2 (2026-12-28, post deep-only cut)


## Scope & method

Whole-crate review the day after the legacy one-byte engine was cut (memo.md directive:
"cut the legacy paths"). Two independent delegate passes — GPU layer (`src/gpu/**` +
`src/gpu/shaders/*.wgsl`) and core (`src/*` non-GPU, `tests/`, `Cargo.toml`, `README.md`,
`memo.md`) — followed by supervisor verification: every MAJOR/MINOR line-cited finding was
re-checked against the source (line reads + greps), and the arithmetic findings were
re-derived from code constants, not from the reviewers' sums. One delegate finding was
**refuted** by that re-derivation and is recorded in "Refuted during verification" instead
of the findings list. The suite state at review time: build clean, 38/38 green (33 host +
5 GPU on real hardware).

## Verdict

The deep-only tree is sound. No blocker. The length laws (savefile `model_len`, sidecar v1
`196+8P` / v2 `220+136·ceil(P/64)`, `P_scan = 2L·n² + (2L+513)·n + 256`) all recompute
exactly; the loader is total over truncated/hostile input except one allocation-ordering
gap (F-5); the scan coefficient algebra (forward `(a,b) = (1−gate, gate·cand)`, backward
seed `c = 1−gate(t+1)`, boundary carry through `k_scan_commit_state`) was hand-verified at
c=2 and c=3 against the host recurrence; no legacy remnant survives in `src/`. The real
deficits: **one law-vs-code contradiction in the RNG reseat** (F-1), **the uni table is
exactly full and needs a growth plan before Mamba-2 scalars land** (F-2), **resume silently
mis-trusts a changed `--chunk`** (F-3), a crafted-input robustness gap (F-5), missing pins
for the s5 mirror and the extremes (F-6/F-8), and documentation rot from the cut (F-9 to
F-11). Safe to build the planned section-28 Mamba-2/SSD seam on top of `scan/*` after
F-2/F-7 hygiene.

## Findings

### F-1 [MAJOR] RNG 2³² reseat reuses the key; README's "fresh key" law is not implemented — src/gpu/deep_driver.rs:445-447

```rust
if ge.rng_true_draws() + cap >= (1u64 << 32) {
    let key = ge.key;
    ge.set_rng_mirror(key, 0);
}
```

The cursor is reset to 0 while the stream keeps the same key. README.md:401 states the law
as "the stream reseats (fresh key, cursor 0)". Verified against `src/u.rs` ChaCha8
semantics and `driver.rs:187 resume_stream_start` (which maps a pre-boundary cursor to the
same 0), with these consequences:

- **Resume bit-reproducibility still holds** — a resumed run reseats at the same boundary
  the uninterrupted run did, so the draw stream stays aligned. The uninterrupted-vs-resumed
  identity law the GPU smoke test pins is intact.
- The actual defect is **law divergence + draw-prefix recycling**: with a constant key and
  cursor restart, the stream re-consumes the *same* draw words every ~2³²/cap chunks. For
  q8/SR weighting this reintroduces an unrecorded periodicity (rounding draws repeat across
  reseats) that the documented "fresh key" law was written to prevent, and the reseat event
  itself is not checkpointed anywhere, so a future key-derivation fix will need sidecar
  support to stay resume-identical.
- Long-running q8 sessions are the exposure class, not correctness of the training math.

Fix: derive the reseat key deterministically (run the old key through the host ChaCha8 /
SplitMix64, i.e. make `restart_fresh(key)` real), and persist either a reseat counter or
the derived key + pre-reseat cursor in the TEENVOPT rng section so resumes re-derive the
same chain; alternatively amend README:401 to the implemented law if fresh keys are deemed
unnecessary — but then also document the draw-prefix periodicity.

### F-2 [MINOR] Four uniform words bound-and-written but read by no kernel; UNI_WORDS fully consumed — src/gpu/shaders/deep.wgsl:41/48-51 ↔ src/gpu/deep_engine.rs:316-318

`uni.state_words` (superseded by `hq_stride`), `uni.adam_fmt`, `uni.adam_qblock` and
`uni.scan` (the dispatch split happens host-side by entry-point selection) are populated
every chunk and bound, but no kernel dereferences them — verified by tree-wide grep (zero
read sites in `src/`). Also the fp32 scratch slots `cand/gate/cell/hprev` (u[14]–u[17],
4·n words) are never touched; both engines use the per-(t,l) `acts` slots. The struct pads
`pad5..pad18` (14 words) to exactly `UNI_WORDS = 65`, which `min_binding_size` fixes.

This is the constraint that matters for the planned Mamba-2/SSD spine (section 28): only
~18 free/dead words, and any scalar set beyond that grows `UNI_WORDS` and the binding
gate. Fix: delete the four dead fields and the dead scratch slots now (with their host
fill sites u[40]/u[47]/u[48]/u[50]), keep `pad*` as the Mamba-2 scalar budget, and write
the uni-growth contract down before the spine work starts.

### F-3 [MINOR] Adam update counter not persisted; changed `--chunk` on resume silently corrupts bias corrections — src/gpu/deep_engine.rs:604/674

```rust
updates: exec.n_tokens.div_ceil(chunk as u64),
```

The sidecar carries `t`, `budget`, shape scalars, moments and the rng cursor — but not the
update counter; resume recomputes `updates = ceil(n_tokens/chunk)`, which is exact only if
the resumed `--chunk` equals the original. README:441 documents that the original chunk
must be repeated; nothing enforces it, and a changed chunk drifts `bc1/bc2` silently.
Fix: persist `updates` (TEENVOPT v3 header word or a v2 reserved word) and validate like
the other shape flags; cheap, and it also lets resume refuse rather than recompute.

### F-4 [MINOR] Library entry skips the CLI's `eta_out_factor ≤ 100` cap — src/gpu/deep_driver.rs:355-363 vs cli.rs

CLI validation refuses `eta_out_factor > 100`; the pub `train_stream_gpu(_ex)` path only
coerces non-finite/non-positive values to 100, so a library caller can pass `1e9` and get
an explosive output-layer lr (fed to `uni.eta_out`, `param_lr == 1` rows). Fix: mirror the
CLI cap in `deep_pregate` or the coercion.

### F-5 [MINOR] `read_tensor` allocates the target tensor before validating code/alpha lengths — src/savefile.rs:119-127

```rust
let mut t = crate::matter::WTensor::new(rows, cols, slab, rung);
if clen != t.codes.len() || alen != t.alpha.len() {
    return Err(SaveError::RangeViolation);
}
```

`WTensor::new` allocates `rows · row_len(rung, cols)` bytes *before* the `clen` check. A
crafted TEENV600 file (framing + fnv1a32 are unkeyed, so checksums are recomputable) with
`nh` near `MAX_LAWFUL_NH` = 46,148 passes the s1 gate and then allocates `vec![0u8;
46148²·2]` ≈ 4.3 GB per tensor before rejecting → clean-abort-by-OOM on modest machines.
Plain truncation cannot reach this path (framing walk rejects first), so this is a
crafted-only gap — but it contradicts README's "refused, never ignored" posture. Every
*other* reader path validates `end > b.len()` / exact spans before allocation (verified:
`read_u16_vec`, `read_f32_slice`, `read_bytes`, sidecar `read_vec`/`read_q8_body`).
Fix: compute expected `clen/alen` analytically (`exp_rows·row_len(rung, exp_cols)` and
`exp_rows·ceil(exp_cols/slab)`) and compare against the file's values before constructing
the tensor.

### F-6 [MINOR] The s5 bitwise-mirror law and three loader rejections have zero test coverage — src/savefile.rs:804-831 vs tests/

Verified code: the `StatePayload` classifier (hq-wire-length mismatch), the s5 byte-equality
mirror walk, duplicate-section-id (`RangeViolation`), and the second `LegacyTail` arm
(section 10 carried with a valid 26) are all real, correct — and all unpinned. The
checksum gate converts naive tampering into a `Checksum` error, so the mirror law can only
be exercised by hand-building a frame with recomputed trailer (the technique
`legacy_frames_are_refused` in tests/laws.rs already demonstrates). Given that s5's entire
purpose is tamper/mismatch detection and its classification is documented (README:423-424),
this is the most valuable cheap test the suite is missing. Fix: hand-built frames asserting
`StatePayload` (doctored last hq/h bytes, lengths recomputed), duplicate id, and 10+26.

### F-7 [MINOR] Dead pub API left by the cut — src/u.rs:253, src/state_matter.rs:12, src/eval.rs:80, src/gpu/driver.rs:182

Grep-verified zero callers anywhere in `src/` or `tests/`:
- `u.rs::sr_f16_code` (SR now lives in WGSL)
- `state_matter.rs::state_dequant` (host never decodes hq payloads)
- `eval.rs::deep_forward_ce` (legacy `forward_ce` was removed; its deep twin is residue)
- `gpu::driver::schedule_eta_for_pin` (pin-harness entry, pins rewritten)
- plus `gpu::deep_pack::deep_param_count_of` and the never-read `DeepGpuEngine.host/hq_host`
  bookkeeping dupes of `exec.h_layers`/`h_q_layers`.

In a crate that pins byte laws, dead twin implementations invite divergence (e.g. a
`state_dequant` that assumes different `STATE_SLAB` packing than the WGSL write path).
Fix: delete.

### F-8 [MINOR] Unpinned extremes and the chunk bookkeeping law — tests/laws.rs, tests/gpu_smoke.rs

Validation *rejections* are pinned (`--chunk 4097`, `--layers 65`, `--slab 257`), but the
accepted extremes are never exercised: no savefile round-trip at `--layers 64` (LAWS tops
out at layers=3), none at slab 1 or 256, none at `--chunk 4096`; `eval_shift` bounds
(savefile.rs:788-790) untested; and the headline chunk law ("gradients averaged over C /
Adam bias correction counts updates", README:435-437) has no chunk>1 vs chunk=1 pin beyond
the weak-fallback GPU resume identity at chunk=1. Fix: add layers=64 + slab∈{1,256}
`model_len`/roundtrip LAWS entries, an `eval_shift` bounds unit, and a host-level pin of
`bias_correction = ceil(n_tokens/chunk)` through the pure helper.

### F-9 [DOC] Cargo.toml `panic = "unwind"` comment justifies itself with deleted tests and a nonexistent `catch_unwind` use — Cargo.toml:16-19

The comment names `tests/big_scale.rs`, `tests/scale.rs`, `tests/loader_hardening.rs` — all
deleted with the bench wave — and claims they rely on `catch_unwind`; no `catch_unwind`
exists anywhere in the repo (tree-wide grep matches only this comment). The requirement is
fictional; a maintainer could be misled in either direction. Fix: drop the phantom rows and
state the actual reason (default `unwind` keeps device-loss panics as exit-101 diagnostics).

### F-10 [DOC] README `--layers`/`--mixed-rungs` rows carry legacy-gate phrasing — README.md:189-193

`--layers` row: "The deep engine accepts any count in 1..=64 **with** `--chunk > 1`,
`--mixed-rungs`, `--scan`, or `--adam-state int8`" — reads as a removed ≥2-gate remnant
(lied to about at cli.rs:296-306 / driver.rs:39-43, which accept 1..=64 unconditionally).
`--mixed-rungs` adds "(or the selected rung)" while the code hard-forces R1 for middle
matrices (`model.rs:218`, resume gate `deep_driver.rs:249 expected_mid = R1`). Fix: delete
both conditional fragments.

### F-11 [DOC] memo.md is an unedited pre-cut chat transcript; README points readers into another repo incarnation — memo.md (whole), README.md:57/448

README directs the Mamba-2/SSD seam reader to memo.md, which prescribes `--variant vc`,
`--chunk-size`, and branch advice ("main branch", "hector branch (teen6-min)") for flags and
a repo layout that do not exist in this tree (verified: no `--variant` in src/cli.rs; the
flag here is `--chunk`). The seam *idea* survives verbatim (per-chunk spine, prefix scan as
integration hook, `ensure_stream_window` capacity growth, section-28 payload mirroring
26/27). Fix: prepend a header to memo.md marking it historical and translating its terms
into this repo's, or distill the operative design into a short design note.

### F-12 [NIT] RNG kernel store filtering + lane-0 cursor writes — src/gpu/shaders/rng.wgsl:66-96, deep.wgsl

The ChaCha8 kernel computes the full block per lane and filters ~15/16 stores through a
fixed 16-wide loop (cosmetic); `k_scan_coeffs`/`k_scan_embed`/`k_scan_set_d`/
`k_scan_bwd_init`/`k_scan_grad_norm` advance the shared `cur` cursor via single lane-0
writes inside reduction-shaped kernels — currently safe (full barriers, one writer per
slot), but it is the fragile seam Mamba-2 will grow. Suggested: derive reseat-era store
span per lane, and migrate per-layer cursors into tiny `k_*_set_*` kernels or a reserved
atomic slot so reduction kernels never mutate `cur`.

### F-13 [NIT] `value_slot_ok` / `--help` preemption edge cases — src/cli.rs:46-52, 72-78

`--source -1` (a literal file named "-1") is accepted because any `-`-prefixed token that
parses as f64 passes; `-e`,`-h` fail as "missing value"; the global `-h` scan runs before
flag parsing so `gen --prompt-b -h` prints usage instead of an error. Defensible, but
negative-ish string/path values are second-class; also the `--hidden` u32-ceiling check
runs post-adapter (adapter-less machines get exit 2 instead of 1) while layers/chunk check
pre-adapter. Fix: document or special-case `-`-prefixed *values*, and hoist the nh
constant check to CLI level.

## Refuted during verification

### R-1 "README scan savefile size off by 2,000 B" — FALSE; the README figure is exactly right

A delegate recomputation claimed README:160-162's "scan savefile (n=256, L=4, fp32 state)
is 1,332,216 B" disagrees with `model_len` math (claiming 1,330,216, "a pre-cut
measurement"). Re-derivation from the actual code constants (savefile.rs:357-390
`scan_payload_len`, matter.rs `row_len`, savefile.rs:86 `tensor_blob_len` = 56 + codes +
alpha) at default matter rung **R0/f16** (row_len = 2·cols), n=256, L=4, fp32 state:

- `P_scan(256,4)` = 2·4·65536 + (8+513)·256 + 256 = 786,944 ✓ (matches README's param table)
- s1 32; s5 = 16 + hq 0 + 4·1024 = 1,040; s6 24; s7 40; s8 8; s9 8 (framing 7×20 + magic 8
  + trailer 4 = 252; overhead total 1,304)
- embed blob = 56 + 256·512 + 256·4 = 132,152
- per block: w_in_c 132,152 + w_in_g 132,152 + b 8+512 = 520 + norm 520 + h 8+4·256 =
  1,032 + hq 8 → 266,384; ×4 = 1,065,536
- out_norm 520 + w_out blob = 132,152 (VOCAB=256 rows × n cols, R0) + b_out 520

Payload = 32 + 132,152 + 1,065,536 + 520 + 132,152 + 520 = 1,330,912; + 1,304 =
**1,332,216 = the README figure.** The delegate's own quoted partials also fail to sum to
its claimed payload (1,065,536 + 132,152 + 520 + 132,152 + 520 = 1,330,880 ≠ its asserted
1,328,912) — a two-error arithmetic slip, not a code defect. No README change warranted;
the "needs verification" note on the stale-figure origin is withdrawn.

## Checked-and-clean (merged, spot-verified)

- **Length laws.** `model_len` == documented formula on all shapes; `save().len() == model_len`
  pinned over 5 shape variants (laws.rs:93); sidecar v1 `196+8P` and v2 `220+136·ceil(P/64)`
  recomputed exactly and length-pinned (laws.rs:494-560, `ckpt_len == bytes.len()`); the
  R-1 exercise re-verified the scan figure end-to-end.
- **Scan algebra.** Forward `(a,b)=(1−gate, gate·cand)` matches the univariate chain rule;
  Hillis-Steele doubling covers every c ≥ 1; backward seed `(c,d) = (1−gate(t+1), d_y[t])`
  with c=1 at reversed slot 0 and the t=c-1 slot mapping verified by hand-expansion at c=2,3
  against `eval::deep_forward`; boundary carry `d_hstate[0] = (1−gate_0)·r_0` equals the
  chunk-1 recurrence. Scan vs recurrent differ in final f32 bits by design (association),
  consistent with the law as scoped.
- **RNG windows.** Per-chunk capacity `P(n,L)+L·n` (scan variant likewise) matches the
  tensor composition; `ensure_stream_window`/`adam_bias_corrections` live in `gpu/util.rs`;
  draw-cursor consumption granularity matches `next_u32`; reseat pre-check mirrors the
  boundary; domain-separated q8 draw reuse matches the q8 law; ChaCha8 counter-splitting
  matches `u.rs`.
- **Resource gates.** `DEEP_STORAGE_BUFFERS = 28` matches the BGL and adapter pre-gate;
  `deep_pregate` covers pc+L·n < 2³², adam/q8 bytes, rng window, acts/acts2 vs
  `max_buffer_size`, scan workspaces, slab 1..=256, hidden ≤ MAX_LAWFUL_NH; all u32 index
  expressions stay < 2³² under the gates; `lid()` linearization has margin.
- **Readback.** Staging pass-packing holds `COPY_BUFFER_ALIGNMENT=4` on src/dst offsets,
  whole-buffer maps aligned on wgpu 30, chunking at 64 MiB with a cached staging buffer and
  ordered `map_async`/`poll(Wait)` handshake.
- **q8 Adam kernel.** Workgroup reduction barrier/divergence discipline correct; scale =
  max|·|/127|255 semantics match the host; zero-scale skip exact; bias-correction f32↔u32
  bitcasts lossless; `frac` clamps in range for both domains.
- **Loader totality (non-crafted).** All reads bounds-checked (`rd_u64c`, framing walk,
  `checked_mul`, `end > b.len()` before slices/`with_capacity`, exact-span equality,
  trailing-bytes rejection, duplicate-id and 26+27 exclusion); every `unwrap` preceded by a
  bounds check; `load_savefile` maps all `SaveError`s to exit 3, LegacyTail reachable in
  both arms and pinned by tests (laws.rs:223 + cli_blackbox exit-3).
- **Deep-only consistency.** Single dispatch (main → cli::run → deep driver, no dual
  path); eval/gen use only deep entry points; scan savefiles rebuild empty recurrent
  tensors and `deep_forward` skips them under `!p.scan`; s5 mirror fed from the same exec
  at save and compared bitwise at load (F-6 = missing test, not missing law).
- **CLI contract.** All ranges (hidden ≥1, slab 1..=256, layers 1..=64, chunk 1..=4096,
  heldout-frac [0,1), eta-core >0, eta-out ≤100, save-every ≥1 requiring --save,
  keep-snapshots ≥1, len 1..=2²⁸, gen-temp f32, even-length hex prompt) enforced before
  the engine; unknown-flag refusal; no leftover legacy flags in code, usage or README
  tables (beyond F-10's phrasing).
- **Mamba-2 seam readiness.** The scan coefficient machinery (two-slot (t,i) layout,
  doubling step, emit-time readback, `k_scan_commit_state` boundary hook, backward seed
  convention) transfers directly to a delta-rule `h_t = a_t·h_{t-1} + b_t·x_t` spine;
  section id 28 is free (`CORE_SECTION_IDS` rejects unknowns; sidecar ids live in a
  separate file). Prerequisites: F-2 (uni budget), F-7 (dead twins), and one extra live
  channel decision (a third gradient carrier needs another buffer or aux reuse).
- **GPU test hygiene.** `gpu_smoke.rs` serializes on a poison-tolerant static mutex with
  `gpu().is_none()` gating (documented radv parallel-instance SIGSEGV rationale);
  cli_blackbox uses pid+tag-unique tmpdirs with mkdir-before-write (the known race class
  handled).

## Action plan (ordered, cheapest-first)

1. F-9/F-10/F-11 doc fixes (comment rewrite, README rows, memo.md header) — minutes.
2. F-7 dead-API deletion (5 symbols + 2 fields).
3. F-2 uni-table cleanup (delete 4 dead fields + dead scratch slots, freeze 14 pad words
   as the Mamba-2 budget with a written uni-growth contract).
4. F-5 validate-before-allocate in `read_tensor`.
5. F-1 make the reseat key actually fresh (host-derived) + persist reseat state in
   TEENVOPT, or amend README:401 + document the periodicity; add a multi-reseat q8 pin.
6. F-3 persist `updates` (sidecar v3 word) + validate on resume.
7. F-6 hand-built-frame tests (StatePayload, duplicate id, 10+26) + F-8 extreme-shape
   LAWS entries + chunk-bookkeeping host pin.
8. F-4 mirror the eta_out cap into the library path; F-12/F-13 nits as touched.
