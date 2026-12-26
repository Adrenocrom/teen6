//! Annex A.1 CLI: verbs + flags + exit-code discipline per §A.1 and the teen5 conventions:
//! 0 = success; 1 = usage/config error; 2 = runtime I/O; 3 = savefile integrity; 4 = adapter/GPU
//! (N/A here); 5 = assertion-class internal invariant failure only. CLI-priority pattern:
//! an explicit CLI flag beats the savefile, which beats the built-in default; presets never
//! silently set LRs or rungs (§7 preset governance).
//!
//! ---------------------------------------------------------------------------
//! WAVE G1 D-REGISTRY (the §7 knob-table completion; the in-code registry style of
//! src/calib.rs D-D / src/damage.rs D-C; BUILD_NOTES §6 carries the master index and
//! tests/docs_consistency.rs pins the id list):
//!
//! - **D-G1 (--config presets):** §7's preset-governance paragraph limits the preset to
//!   "overrid[ing] only topology and eval fields (N_h, slab, cadence, variant, warmup,
//!   N_init)" — exactly the §7 table's five listed fields — and FORBIDS presets from
//!   touching the LR pair ("it must never silently set the LR pair"). The implemented
//!   mapping applies the preset THEN re-reads the individual --hidden/--slab/--eval-every/
//!   --warmup/--variant flags, so an explicitly-passed flag overrides the preset (§A.1
//!   CLI-priority: explicit CLI beats the preset). N_init is the §5.2/§7 half-capacity
//!   init law (N_init = N_max/2 — Exec::new's D-mask-init), not a CLI-settable count.
//!   V-B is a PRESET-SHAPED field only (config #3 carries V-B posture; --variant stays
//!   the explicit knob — a preset never rewrites a CLI flag the user did not pass for
//!   the variant, and §7's config #3 row is a posture row). The preset ROW is echoed to
//!   stdout ("preset first|mid|max: ..." — the §A.1 logged-CLI-priority pattern).
//! - **D-G2 (warmup/cooldown/age/k-split/k-prune denominations):** the §7 defaults row
//!   (65536 / 51200 / 25600 / 8 / 8) and the §5 constants table BOTH denominate the
//!   growth constants in TOKENS ("t_warm = 2^16 tokens", "T_cool = 400·T_evo =
//!   51,200 tokens", "A_min = 200·T_evo = 25,600 tokens"); the WAVE-A-OPEN question
//!   "A_min is token-denominated in §7 but the tracker burns +1/structural-tick" is
//!   resolved PER THE SPEC'S DEEPER SECTIONS (the system law: the deeper section wins,
//!   disclosed): the burn cadence is the §5.1 per-structural-tick law (D-struct-burn),
//!   the THRESHOLDS are token-denominated, and the CLI knobs set the THRESHOLDS only
//!   (structural_tick_bounded's GrowthBounds). The unit reconciliation is therefore
//!   spec-exact: A_min tokens ÷ (1 burn/tick at T_evo = 128 tokens) = the tick count
//!   needed (25,600 ticks at the default). Both --age-min's DEFAULT (25,600) and the
//!   burn cadence are byte-identical to the pre-G1 constants (wave-A pins hold).
//! - **D-G3 (--matter-run R1/R2 refusal):** the §7 row words the rung column as
//!   "R0 (R1/R2 only via §4.7 gates; --force-rung is the override)": R1/R2 are NOT free
//!   choices — the §4.7 gate drivers are the wave-G ladder item (D-rgate-weights), and
//!   --force-rung is the documented logged CLI override wave E implemented. The CLI
//!   therefore implements the §7 row EXACTLY: --matter-run R0 is accepted (it restates
//!   the §7 default rung; a logged row), R1/R2 are REFUSED exit 1 (a rung the gates
//!   never granted; never a silent R0 start). D-Note: the gate-driven R1/R2 upgrade
//!   remains the wave-G driver item; a --matter-run R1 refusal is the honest surface
//!   state until the gates exist.
//! - **D-G4 (--young-matter per-unit rung lookup):** §5.4's consumed law needs the
//!   GLOBAL weight rung ≥ R1 (the §5.4 sentence: "When on, and only when the global
//!   weight rung ≥ R1") AND the per-unit rung lookup in the §3.5 step-2 dequantize +
//!   §4.3 write paths — per-unit rung dequant does not exist in any read path (the
//!   §4.1 rung-uniformity law holds uniformly today), and R1 matter itself only exists
//!   via the §4.7 gates (wave-G driver item). The shipped ladder is the §7 default
//!   R0 (D-rgate-weights) — where §5.4 ITSELF states the exception is "vacuous —
//!   there is no finer rung". The flag is therefore implemented as the §7 row's
//!   opt-in: accepted (recorded in cfg), validated (the bare form = missing-value),
//!   CONSUMED as a logged vacancy disclosure when the global rung is R0, and honestly
//!   refused ONLY where its full read/write law is unimplementable TODAY (the CLI-
//!   priority law: never silently run a flag the knobs cannot consume). The full
//!   per-unit young-matter machinery (the §5.4 rung offset at the dequant + SR sites)
//!   rides the wave-G ladder driver item; until then the honest surface state is the
//!   refusal + the D-Note (a §5.4 R0 disclosure alone would be a fake-noop, the law-1
//!   honesty violation).
//! - **D-G5 (--save-every cadence law):** the §7 row words "--save-every N" with no
//!   unit; §A.2's [9]-adjacent snapshot machinery has no cadence row. D-note: the
//!   driver counts streamed TOKENS (the §3.5 loop's t), so N is the token interval
//!   (closest literal reading); snapshots ride the §3.5 structural-tick block (the
//!   per-tick boundaries the run log already stamps), clamped to ≥ T_evo (a sub-tick
//!   cadence has no boundary to ride). The persisted snapshot is the regular TEENV600
//!   savefile (the §A.2 machinery; the run log's snapshot row names the token).
//! - **D-G6 (--reset-rates / --reset-trackers):** §A.1 words the reset class as
//!   "--reset-rates-style overrides re-derive the affected timers from the CLI values
//!   and log the event" + the interrupt-set discipline §4.7 enumerates as an
//!   UNSCHEDULED interrupt family (matter-ladder override, --force-rung, ...). The
//!   implemented law: an IN-LOOP interrupt event at the first structural tick strictly
//!   AFTER the load point (t = 0 here — no mid-stream t exists in the CLI driver);
//!   --reset-rates zeroes Adam m, v (the optimizer timers restart: the fp32 moments
//!   §2.1); --reset-trackers zeroes the §5 trackers (age, cooldown, D_act, D_gate, m)
//!   while the §5.2 counters (births/prunes/noops; the run log's persisted truth) are
//!   NOT cleared, and the §5.2 K budgets ride the CLI values thereafter. Both log the
//!   §4.7 interrupt line + the R_gate window reset (the same law every interrupt obeys).
//!   The §2.1 moments-not-persisted law makes the m,v ← 0 arms the §A.2-load posture.
//! - **D-G7 (-d alias):** the §7 knob-mapping row words "Hidden N_h | `--hidden` / `-d`
//!   | 512" — the "-d" is the alias OF --hidden and of NOTHING else ("-d" stands in
//!   the hidden row). The alias is byte-identical: parse -d via argv.value("--hidden")
//!   (the alias is NORMALIZED to the canonical flag before every reader); the audit
//!   knows -d as a VALUE-flag on the same verbs --hidden is known to; the negative
//!   value "-3" is a legal VALUE argument to -d (the wave-E negative-value law).
//! - **D-G8 (--freq-lr, §4.5 Zipf):** the §7 row is "Zipf LR shaping | --freq-lr
//!   (optional, §4.5, off)"; the §4.5 law VERBATIM is "η_b = η/√(f_b + 0.01)"; the
//!   tracker's §2.1 carrier is "(m: 256 int32, n: 1 i64)" with f_b = m[b]/n. Scope:
//!   the per-token η_b is applied to the per-byte core/input maps (the §4.5 sentence's
//!   η_b is per-BYTE: the byte b of the token the step consumes — the input-side
//!   W_hv/W_inα spans), while W_hh/W_hhα/b (the recurrent spans + the shared bias) and
//!   the READOUT group (the §3.3 η_out factor law) keep the unshaped rate (the factor
//!   is not a Zipf target). The rate is read BEFORE the step's own tracker increments
//!   (the token does not raise its own rate). Default OFF: the flag-off arithmetic is
//!   BIT-IDENTICAL (eta_core everywhere, the pre-G1 law; pinned).
//! - **D-G9 (--gen-seed XOR law):** §6.1 words "the separate generation RNG --gen-seed
//!   — never the SR stream" and the §7 defaults row names "--gen-seed ... 0". The
//!   §A.2 [8] chain (the "generation/eval RNG position (--gen-seed chain)") carries
//!   the train run's gen-seed; the generation verb composes file ^ CLI (the §A.1
//!   CLI-priority pattern as the shipped XOR law: the savefile's chain state beats the
//!   built-in default 0; an explicit --gen-seed CLI value XORs the loaded chain). The
//!   flag ALSO feeds train --save's [8] (the carried chain, cfg.gen_seed → EvalMeta:
//!   the pre-existing [8]).
//! - **D-G10 (train --load warm-resume):** §A.1's --load law verbatim: "Loads weights,
//!   scales, trackers and eval state from a savefile (§A.2); Adam moments are NOT in
//!   the file, so m ← 0, v ← 0 on load ⇒ expect a first-window loss boost (t9
//!   precedent, documented behaviour); --load never resets t (SR seed and tick counters
//!   come from the file unless --reset-rates/--reset-trackers ask otherwise). On load
//!   mismatch (shape/dtype/checksum): abort with exit code 3, no partial state." The
//!   train verb wires EXACTLY that: the eval/gen load() machinery; the Exec (state +
//!   trackers + counters) and Params REPLACE the fresh ones; SR_seed/t/eval_shift come
//!   from the file; AdamMoments fresh (§4.6's never-persisted law). Interplay (§A.1's
//!   --load law): --reset-rates/--reset-trackers on the train verb DO ask otherwise
//!   (D-G6's reset interrupt at the first structural tick). NO default-path byte
//!   changes (a train without --load is the pre-G1 cold run).
//! - **D-G11 (train-verb --load × §5.5 echo, D-D9 continuation):** the wave-D echo
//!   priority already arms the θ from the LOADED savefile; the D-D7 reproduce gate
//!   runs BEFORE the train load replaces the engine: no change (the gate's "loaded
//!   echo" argument now refers to the TRAIN verb's --load, the same file the resume
//!   consumes).
//! ---------------------------------------------------------------------------

use crate::matter::{Rung, WritebackRule};
use crate::model::{NH_DEFAULT, SLAB_DEFAULT, WEVAL_DEFAULT_SHIFT};
use crate::train::TrainCfg;
use crate::u::h_phi_unused;

/// Parse helper: (flag name, value) table over argv (additive, explicit; unknown → exit 1).
pub struct Argv {
    pub args: Vec<String>,
}

impl Argv {
    pub fn from_env() -> Self {
        Self { args: std::env::args().skip(1).collect() }
    }
    pub fn value(&self, name: &str) -> Option<String> {
        let mut it = self.args.iter();
        while let Some(a) = it.next() {
            if a == name {
                return it.next().cloned();
            }
        }
        None
    }
    pub fn present(&self, name: &str) -> bool {
        self.args.iter().any(|a| a == name)
    }
}

// ---------------------------------------------------------------------------
// §A.1 flag governance (wave E): the AUDIT — every verb path rejects an
// UNRECOGNIZED --flag (exit 1 usage-class + a message naming the flag) so the
// parser can no longer silently no-op a misspelling (the audit-finding law).
//
// Failure-class taxonomy (the code's own vocabulary):
//   1. Unknown       — a token starting with '-' that is not the verb's KNOWN flag
//                      AND not the value-slot token the PREVIOUS value-flag consumes.
//   2. MissingValue  — a known value-taking flag whose NEXT token is itself a flag
//                      (or is absent) ⇒ the VALUE is missing (exit 1 as well: the
//                      flag's value-class failure shares the usage exit; the message
//                      names the flag + the class).
//   3. NoVerb        — a flag appears BEFORE the verb (there is no leading verb to
//                      bind it to; the run() match falls into unknown-verb exit 1).
// Value classification: a flag is Value-shaped when ANY argv reader calls .value()
// on it (the audit greps argv reads); Bare when only .present() (boolean semantics).
// Negative-looking VALUES are not misclassified: value flags consume by POSITION
// (the next token), so `--gen-temp --softcap` is a missing-value refusal, while a
// genuinely negative numeric value (`-0.5`) parses AS the value and is validated
// downstream.
// ---------------------------------------------------------------------------
/// The per-verb flag tables. Value = takes a successor token; Bare = presence-only.
/// A flag is KNOWN to a verb iff some argv reader of that verb's path names it
/// (the exact readers: build_cfg, track_refusals, validate_struct_theta, read_source,
/// cmd_train, cmd_gen, cmd_eval, cmd_gates, cmd_damage, cmd_vram, cmd_calibrate).
const FLAG_VALUE: bool = true;
const FLAG_BARE: bool = false;
type FlagTable = &'static [(&'static str, bool)];

/// COMMON: every flag build_cfg (hence train/gates/damage/calibrate) reads +
/// the shared --load/--save/--max-tokens/--heldout-frac cluster (the run()'s
/// per-verb vocabulary is the UNION of the readers each verb path actually
/// reaches; flags known-but-refused by a route keep their greppable refusal
/// lines — e.g. gates/damage's --track-* / --variant vb refusals — which is a
/// DOCUMENTED contract refusal, not a silent swallow).
const COMMON_FLAGS: FlagTable = &[
    ("--hidden", FLAG_VALUE),
    ("--slab", FLAG_VALUE),
    ("--eta-core", FLAG_VALUE),
    ("--eta-out-factor", FLAG_VALUE),
    ("--eval-every", FLAG_VALUE),
    ("--writeback", FLAG_VALUE),
    ("--seed", FLAG_VALUE),
    ("--struct-theta", FLAG_VALUE),
    ("--softcap", FLAG_VALUE),
    ("--variant", FLAG_VALUE),
    ("--track-eprop", FLAG_BARE),
    ("--track-force", FLAG_BARE),
    ("--track-decoll", FLAG_BARE),
    ("--force-dt", FLAG_VALUE),
    ("--track-decoll-adamax", FLAG_BARE),
    ("--state-rung", FLAG_VALUE),
    ("--gpu-batch", FLAG_VALUE),
    ("--force-rung", FLAG_VALUE),
    ("--backend", FLAG_VALUE),
    ("--source", FLAG_VALUE),
    ("--load", FLAG_VALUE),
    ("--save", FLAG_VALUE),
    ("--max-tokens", FLAG_VALUE),
    ("--heldout-frac", FLAG_VALUE),
    // ---- wave G1 (the §7 knob table; parser-honesty law — every new flag is
    // registered in the verb vocabulary so the audit consumes it exactly):
    ("--config", FLAG_VALUE),
    ("--matter-run", FLAG_VALUE),
    ("--young-matter", FLAG_BARE),
    ("--warmup", FLAG_VALUE),
    ("--cooldown-tokens", FLAG_VALUE),
    ("--age-min", FLAG_VALUE),
    ("--k-split", FLAG_VALUE),
    ("--k-prune", FLAG_VALUE),
    ("--save-every", FLAG_VALUE),
    ("--reset-rates", FLAG_BARE),
    ("--reset-trackers", FLAG_BARE),
    ("--freq-lr", FLAG_BARE),
    ("-d", FLAG_VALUE), // the §7 alias of --hidden (D-G7: "Hidden N_h | --hidden / -d | 512")
];

/// TRAIN-ONLY extras (§7 persistence row: train carries the gen-seed chain to [8]; the
/// generation verb composes its own chain from the savefile — the D-G9 law; gates/
/// damage/calibrate have no [8] writer, so --gen-seed stays out of their vocabularies).
const TRAIN_EXTRA_FLAGS: FlagTable =
    &[("--gen-seed", FLAG_VALUE), ("--vram-sample", FLAG_BARE)];

fn verb_flags(verb: &str) -> Vec<(&'static str, bool)> {
    let mut flags: Vec<(&'static str, bool)> = match verb {
        // gen/eval/gates/damage/vram do NOT reach build_cfg (source-verified):
        // they parse their own small flag sets, never the COMMON cluster.
        "gen" => vec![
            ("--load", FLAG_VALUE),
            ("--prompt-b", FLAG_VALUE),
            ("--prompt-text", FLAG_VALUE),
            ("--len", FLAG_VALUE),
            ("--gen-temp", FLAG_VALUE),
            ("--gen-softcap", FLAG_BARE),
            ("--seed", FLAG_VALUE), // cfg_seed(argv) is read on the gen path
            ("--gen-seed", FLAG_VALUE), // (§6.1/§7, wave G1): the generation chain term (D-G9)
        ],
        "eval" => vec![
            ("--load", FLAG_VALUE),
            ("--source", FLAG_VALUE),
            ("--heldout-frac", FLAG_VALUE),
            ("--eval-every", FLAG_VALUE),
        ],
        // vram: cmd_vram reads --hidden/--slab ONLY (plus the wave-K opt-in
        // --vram-sample, D-K-5: known, FLAG_BARE, default-invisible).
        "vram" => vec![("--hidden", FLAG_VALUE), ("--slab", FLAG_VALUE), ("--vram-sample", FLAG_BARE)],
        "damage" => vec![("--source", FLAG_VALUE)],
        // p5-compare (wave I, D-P5-2): the research harness's OWN small flag set (the
        // COMMON cluster is deliberately NOT part of it — D-P5-3 refuses the
        // out-of-scope flags loudly instead of consuming them).
        "p5-compare" => vec![
            ("--source", FLAG_VALUE),
            ("--tokens", FLAG_VALUE),
            ("--seed", FLAG_VALUE),
            ("--config", FLAG_VALUE),
            ("--hidden", FLAG_VALUE),
            ("--slab", FLAG_VALUE),
            ("--eval-every", FLAG_VALUE),
            ("--warmup", FLAG_VALUE),
            ("--age-min", FLAG_VALUE),
            ("--cooldown-tokens", FLAG_VALUE),
            ("--k-split", FLAG_VALUE),
            ("--k-prune", FLAG_VALUE),
            ("--heldout-frac", FLAG_VALUE),
            // the D-P5-3 KNOWN-BUT-REFUSED flags (each keeps a greppable exit-1 refusal
            // — the documented-contract-refusal precedent, never a silent swallow):
            ("--backend", FLAG_VALUE),
            ("--variant", FLAG_VALUE),
            ("--track-eprop", FLAG_BARE),
            ("--track-force", FLAG_BARE),
            ("--track-decoll", FLAG_BARE),
            ("--track-decoll-adamax", FLAG_BARE),
            ("--young-matter", FLAG_BARE),
            ("--gates", FLAG_VALUE),
            ("--damage", FLAG_VALUE),
            ("--save", FLAG_VALUE),
            ("--load", FLAG_VALUE),
            ("--save-every", FLAG_VALUE),
        ],
        _ => Vec::new(),
    };
    if matches!(verb, "train" | "gates" | "damage" | "calibrate") {
        flags.extend_from_slice(COMMON_FLAGS);
    }
    if verb == "train" {
        flags.extend_from_slice(TRAIN_EXTRA_FLAGS);
    }
    if verb == "gates" {
        flags.push(("--gate", FLAG_VALUE));
        // wave K (D-K-5): the gates verb's opt-in measured-VRAM flag (the same knob
        // family the train/vram verbs carry; default-invisible, the (iii) arm stays
        // None without it).
        flags.push(("--vram-sample", FLAG_BARE));
    }
    if verb == "calibrate" {
        flags.push(("--calibrate-source", FLAG_VALUE));
    }
    flags
}

/// A flag-position token: any '-'-prefixed token except a lone "-" (which is not a
/// flag anywhere in this CLI). At FLAG position every unrecognized dash-token is a
/// loud "unknown flag" (incl. `-d`, whose alias question is wave-G scope: today `-d`
/// is in no vocabulary, so it refuses rather than silently swallowing).
fn flag_shaped(tok: &str) -> bool {
    tok.starts_with('-') && tok != "-"
}

/// A VALUE-SLOT token: legitimate when it carries no '-' at all (a path, an enum, a
/// number), or when it IS a negative number (numeric literals are legitimate values,
/// e.g. `--gen-temp -1.0`); refused = any other flag-carrying token (the §A.1
/// missing-value class: `--gen-temp --softcap`, or the previously SILENTLY-DROPPED
/// `--gen-temp -softcap` (and_then-parse → default) — both now loud).
fn value_slot_ok(v: &str) -> bool {
    !v.starts_with('-') || v.parse::<f64>().is_ok()
}

const KNOWN_VERBS: [&str; 8] = ["train", "gen", "eval", "gates", "damage", "vram", "calibrate", "p5-compare"];

/// The unknown-flag audit. Returns Ok(()) when the argv consumes cleanly against
/// the verb's vocabulary; Err(exit_code) with the failure message ALREADY PRINTED
/// otherwise (§A.1 usage-class exit 1; the message names the flag + the class).
fn audit_argv(args: &[String]) -> Result<(), i32> {
    let verb = args.first().map(|s| s.as_str()).unwrap_or("");
    if !KNOWN_VERBS.contains(&verb) {
        // unknown/no verb: run()'s match prints its exact messages (exit 1);
        // flag-shaped leading tokens land here too (= the NoVerb class).
        return Ok(());
    }
    let table = verb_flags(verb);
    let known = |tok: &str| table.iter().any(|(f, _)| *f == tok);
    let takes_value = |tok: &str| table.iter().any(|(f, v)| *f == tok && *v);
    let mut i = 1usize; // args[0] = the verb
    while i < args.len() {
        let tok = args[i].as_str();
        if !flag_shaped(tok) {
            i += 1;
            continue;
        }
        if !known(tok) {
            eprintln!("unknown flag: {tok} (teen6 {verb}; see --help)");
            return Err(1);
        }
        if takes_value(tok) {
            // the value is POSITIONAL: the next token, EXCEPT when the slot is
            // EMPTY or carries another flag — the MISSING-VALUE class (a value
            // may never look like a flag; negative NUMBERS stay legal values).
            let val = args.get(i + 1);
            match val {
                None => {
                    eprintln!("missing value: {tok} (a value is required)");
                    return Err(1);
                }
                Some(v) if !value_slot_ok(v) => {
                    eprintln!("missing value: {tok} (the next token '{v}' is another flag; pass the value like '{tok} VALUE')");
                    return Err(1);
                }
                Some(_) => {
                    i += 2;
                    continue;
                }
            }
        }
        i += 1; // bare flag
    }
    Ok(())
}

const USAGE: &str = r#"teen6 — TEEN-UTF8 v6.0 (quantised online byte-stream learner)

verbs:
  train    --source PATH [--max-tokens N] [--heldout-frac 0.1]
  gen      --load PATH [--prompt-b hexbytes | --prompt-text S] [--len N] [--gen-temp T] [--gen-softcap]
  eval     --load PATH --source PATH [--eval-every k]
  gates    --source PATH [--gate p0|p2|p3|p4]
  damage   --source PATH
  vram     [--hidden N] [--slab N]
  p5-compare --source PATH [--tokens N] [--seed U64] [--config first|mid|max]
                     (§6.4 P5 research run: mitosis-growth (arm M) vs fixed-size
                     (arm F) over the SAME stream/seed/budget; NOT a gate; defaults
                     PINNED --tokens 65536 --seed 7 --config first (D-P5-2); CPU
                     V-A only (D-P5-3 refusals: --backend gpu / --variant vb /
                     --track-* / --young-matter / --gates / --damage / save+load;
                     no savefile tails — the research harness is ephemeral))

common flags:
  --hidden N --slab N --eta-core F --eta-out-factor F --eval-every k
  --writeback sr|rn --seed U64 --softcap on|off --force-rung R0|R1|R2
  --variant va|vb    (§3.4 spine: va = V-A minGRU default; vb = RWKV-7 delta-rule V-B;
                      implemented for `train` on the CPU backend only)
  --track-eprop | --track-force | --track-decoll   (Annex C learning tracks, CPU-path
                      only; eprop ⊕ decoll mutually exclusive; force composes;
                      state is per-session, never persisted)
  --force-dt N       (Annex C.2 RLS update interval in tokens; default 1)
  --track-decoll-adamax  (Annex C.3: the readout Adam group swaps to AdaMax with the
                      published DECOLLE constants lr 1e-9 / β1 0 / β2 0.95)
  --state-rung auto|fp32|fp16|int8   (§4.4 R_gate mode; default auto)
  --gpu-batch N                      (GPU route: 0 legacy per-token, 1 deferred, N>=2 batched; default 16; CPU route ignores)
  --config first|mid|max   (§7 preset rows: first = nh 512/slab 64/W_eval 2^14/warmup 65536,
                      mid = 1024/64/2^15/131072, max = 8192/128/2^16/262144; the preset
                      overrides ONLY its §7-listed topology+eval fields - an explicit
                      --hidden/--slab/--eval-every/--warmup/--variant beats it; the LR
                      pair is NEVER preset, §7 preset governance - logged one row)
  --matter-run R0    (§7 rung-column knob: R0 is the accepted explicit-default
                      restatement (logged); R1/R2 arrive only via the §4.7 gates
                      (the wave-H1 driver exists) and are REFUSED exit 1 as a START
                      choice — --force-rung remains the logged CLI override)
  --young-matter     (§5.4 age-differentiated matter maturity, default off, wave H2:
                      units with age_act < A_young = 25,600 tokens [NEW-default,
                      independent of --age-min] are held ONE RUNG FINER than the
                      global rung while it is R1/R2; the §4.1-registered exception.
                      Lawful on the CPU V-A train route at rung ≥ R1 (a --force-rung
                      R1|R2 start or a train --load of an R1+ savefile): REFUSED
                      exit 1 at R0 (the §5.4 vacuous law), on --variant vb, on
                      --backend gpu, and on gates/damage/calibrate (train-session
                      scope); a loaded young-matter savefile REQUIRES the flag
                      (CLI-priority restatement of the persisted posture))
  --warmup N --cooldown-tokens N --age-min N   (§5.2/§5.3 growth thresholds in TOKENS;
                      defaults 65536/51200/25600; the warmup override logs one row at
                      the conjunct opening)
  --k-split N --k-prune N                      (the §5.2/§5.3 per-tick event budgets;
                      defaults 8/8)
  --save-every N     (§7 persistence row: TEENV600 snapshots every N streamed tokens,
                      "<save>.snap<token>"; needs --save PATH; CPU train route only;
                      counted in the report row; default off)
  --reset-rates | --reset-trackers   (§A.1 reset class, WITH --load only: the optimizer
                      timers (m,v) / the §5 trackers + m re-derive at the load point,
                      logged §4.7 interrupt lines + run-log rows; the §5.2 counters are
                      persisted truth and are NOT cleared; refused on a cold run)
  --freq-lr          (§4.5 Zipf LR shaping, optional OFF by default: η_b = η/√(f_b+0.01)
                      per token on the input-side core maps W_hv/W_inα, from the §2.1
                      frequency tracker (m, n); the readout factor law unchanged)
  --gen-seed U64     (§6.1/§7: train persists the chain seed to savefile [8]; the gen
                      verb composes its generation chain = [8] XOR the CLI term; the
                      greedy decode consumes no draws; default 0)
  --force-rung R0|R1|R2  (§A.1 CLI-priority override of the START WEIGHT rung — the
                      TrainCfg.rung the Params::new constructor consumes at run start;
                      never mid-run. r0/r1/r2 accepted case-insensitive; anything else
                      = exit 1. Logged as a §4.7 G-weight interrupt; gate timers reset
                      (start-of-run r_gate_tick = 0). The R_gate scheduler (§4.4)
                      still lives on the STATE rung; on the GPU route a rung ≠ R0
                      start is refused exit 1 (the GPU streams fix matter at their
                      construction rung; a forced R1 start is a wave-G driver item).
  --hidden N | -d N  (-d is the §7 alias of --hidden; byte-identical)
  --backend cpu|gpu   (train only; Phase C1: the per-token engine step on device)
  --calibrate         (§5.5 structural-constant calibration: stream C_cal = 2^20 tokens
                      from --source [or --calibrate-source PATH], record D_act per
                      structural tick warmup-excluded, print θ_split := p99.9 /
                      θ_prune := p1.0 + the degeneracy state; NOT persisted; the walk
                      runs at §7 config #1 EXACTLY — a non-#1 effective cfg is refused
                      exit 1 with the fix command named, wave I D-D11)
  --calibrate-source PATH  (optional dedicated §5.5 corpus; default = --source)
  --struct-theta S,P  (§5.5 law: the calibrated pair is ONLY a reproduce knob — accepted
                      exactly when it matches the f32 bits of the LOADED savefile's
                      calibrated config echo; refused (exit 1) on a cold run (nothing to
                      reproduce) or on an echo mismatch; ad-hoc overrides are NOT a
                      sanctioned mode)
  --load PATH --save PATH   (--load on TRAIN is the §A.1 warm resume: weights, scales,
                      trackers and eval state from the savefile; Adam m,v ← 0 (never
                      persisted); SR seed + t + tick counters from the file; a shape
                      mismatch = exit 3; composes with the reset knobs above)
exit codes: 0 ok; 1 usage/config; 2 runtime I/O; 3 savefile integrity; 5 assertion"#;

/// Entry: returns the process exit code (§A.1 discipline).
pub fn run() -> i32 {
    let argv_raw = Argv::from_env();
    if argv_raw.args.is_empty() {
        eprintln!("{USAGE}");
        return 1;
    }
    // ---- wave G1 (D-G7): the §7 `-d` alias of `--hidden` ("Hidden N_h | --hidden / -d
    // | 512"). The alias is NORMALIZED before the audit and every reader: `-d VALUE`
    // becomes `--hidden VALUE` (byte-identical semantics; the audit consumes the
    // canonical spelling; a missing value class retains the flag name as passed).
    let mut args = argv_raw.args.clone();
    for a in args.iter_mut() {
        if a == "-d" {
            *a = "--hidden".to_string();
        }
    }
    let argv = Argv { args };
    // ---- wave E (§A.1 flag governance): the parser-honesty audit. EVERY verb path
    // rejects an unrecognized --flag (exit 1, message names the flag) and a known
    // value-flag whose value slot holds another flag (the missing-value class). The
    // audit precedes all verb dispatch: no misspelled flag can reach a reader as a
    // silent no-op any more.
    if let Err(code) = audit_argv(&argv.args) {
        return code;
    }
    let verb = argv.args[0].as_str();
    match verb {
        "train" => cmd_train(&argv),
        "gen" => cmd_gen(&argv),
        "eval" => cmd_eval(&argv),
        "gates" => cmd_gates(&argv),
        "damage" => cmd_damage(&argv),
        "vram" => cmd_vram(&argv),
        "calibrate" => cmd_calibrate(&argv),
        "p5-compare" => cmd_p5_compare(&argv),
        "help" | "--help" => {
            eprintln!("{USAGE}");
            0
        }
        _ => {
            eprintln!("unknown verb '{verb}'");
            1
        }
    }
}

fn build_cfg(argv: &Argv) -> Result<TrainCfg, i32> {
    let mut cfg = TrainCfg::default();
    // ---- §7 preset row (wave G1, D-G1): `--config first|mid|max` overrides ONLY its
    // §7-listed fields (topology + eval; the row's own "never silently set the LR pair"
    // law). The preset is applied FIRST; the explicit per-field flags are re-read below
    // and beat it (§A.1 CLI-priority: explicit flag beats the preset).
    if let Some(v) = argv.value("--config") {
        match v.as_str() {
            "first" => {
                cfg.nh = 512;
                cfg.slab = 64;
                cfg.eval_shift = 14;
                cfg.warmup = 65_536;
            }
            "mid" => {
                cfg.nh = 1024;
                cfg.slab = 64;
                cfg.eval_shift = 15;
                cfg.warmup = 131_072;
            }
            "max" => {
                cfg.nh = 8192;
                cfg.slab = 128;
                cfg.eval_shift = 16;
                cfg.warmup = 262_144;
            }
            _ => {
                eprintln!("--config: value must be first|mid|max (the §7 preset rows) — got '{v}'");
                return Err(1);
            }
        }
        cfg.config_preset = match v.as_str() {
            "first" => Some("first"),
            "mid" => Some("mid"),
            _ => Some("max"),
        };
        eprintln!(
            "preset {}: nh={} slab={} W_eval=2^{} warmup={} (the §7 preset: topology + eval fields only; the LR pair is NEVER preset — §7 governance)",
            v, cfg.nh, cfg.slab, cfg.eval_shift, cfg.warmup
        );
    }
    if let Some(v) = argv.value("--hidden") {
        let nh = match v.parse::<usize>() {
            Ok(n) => n,
            Err(_) => {
                eprintln!("--hidden: must be an unsigned integer");
                return Err(1);
            }
        };
        if nh == 0 {
            eprintln!("--hidden: must be ≥ 1");
            return Err(1);
        }
        cfg.nh = nh;
    }
    if let Some(v) = argv.value("--slab") {
        cfg.slab = v.parse::<usize>().map_err(|_| 1)?;
    }
    if let Some(v) = argv.value("--eta-core") {
        cfg.eta_core = v.parse::<f32>().map_err(|_| 1)?;
        if !(cfg.eta_core > 0.0 && cfg.eta_core.is_finite()) {
            return Err(1);
        }
    }
    if let Some(v) = argv.value("--eta-out-factor") {
        let f = v.parse::<f32>().map_err(|_| 1)?;
        if !(f > 0.0 && f <= 100.0 && f.is_finite()) {
            return Err(1); // §7: η_out = factor × η_core; ≤ 100×
        }
        cfg.eta_out_factor = f;
    }
    if let Some(v) = argv.value("--eval-every") {
        cfg.eval_shift = v.parse::<u32>().map_err(|_| 1)?;
    }
    if let Some(v) = argv.value("--writeback") {
        cfg.rule = match v.as_str() {
            "sr" => WritebackRule::SR,
            "rn" => WritebackRule::RN, // logged P2-only arm
            _ => return Err(1),
        };
    }
    if let Some(v) = argv.value("--seed") {
        cfg.seed = v.parse::<u64>().map_err(|_| 1)?;
    }
    if argv.value("--struct-theta").is_some() {
        // Wave D (--struct-theta retirement; spec line 1083 "--struct-theta (calibrated
        // values, §5.5 only)"; §5.5 "may override them only to reproduce an
        // already-calibrated run"): the OLD ad-hoc θ_prune := θ_split/5 mode is REMOVED —
        // cfg.theta_* keep the interim defaults; the knob is validated + armed by the
        // reproduce gate (validate_struct_theta) against the LOADED savefile's echo.
        // (The gate's own parse produces the exact refusal messages; nothing is stored
        // here — the cfg the caller built stays the interim one until the gate fires.)
    }
    if let Some(v) = argv.value("--softcap") {
        if !matches!(v.as_str(), "on" | "off") {
            return Err(1);
        }
    }
    cfg.softcap = !matches!(argv.value("--softcap").as_deref(), Some("off"));
    if let Some(v) = argv.value("--variant") {
        // §3.4 V-B is implemented on the CPU path (crate::vb): `--variant vb` routes the
        // train stream through the RWKV-7 delta-rule loop; `va` is the default spine.
        match v.as_str() {
            "va" => cfg.variant_vb = false,
            "vb" => cfg.variant_vb = true,
            _ => return Err(1),
        }
    }
    // ---- Annex C learning-track flags (opt-in; defaults OFF; TrackCtx law in annexc.rs):
    // eprop ⊕ decoll mutually exclusive; force composes with either; force-dt ≥ 1.
    cfg.track_eprop = argv.present("--track-eprop");
    cfg.track_force = argv.present("--track-force");
    cfg.track_decoll = argv.present("--track-decoll");
    if let Some(v) = argv.value("--force-dt") {
        let dt = v.parse::<u32>().map_err(|_| 1)?;
        if dt == 0 {
            eprintln!("--force-dt must be ≥ 1 (the update interval in tokens)");
            return Err(1);
        }
        cfg.force_dt = dt;
    }
    cfg.track_decoll_adamax = argv.present("--track-decoll-adamax");
    // AdaMax applies to the DECOLL readout (C.3); with the flag present but no decoll
    // (and no force — the readout replace), the flag has no readout group to govern: refuse.
    if cfg.track_decoll_adamax && !cfg.track_decoll && !cfg.track_force {
        eprintln!("--track-decoll-adamax governs the DECOLL/FORCE readout optimizer: arm --track-decoll or --track-force first");
        return Err(1);
    }
    // ---- §A.1 / §4.7 (wave E): --force-rung R0|R1|R2 — the matter-ladder manual
    // override. SPEC LAW (the four §A.1 clauses, quoted in the wave-E report):
    // (1) "--force-rung R1|R2 is CLI-priority" → the flag names the rung the run STARTS
    // the weight ladder at: cfg.rung is exactly the field Params::new consumes
    // (src/train.rs:206 "let mut params = Params::new(cfg.nh, cfg.slab, cfg.rung, &mut sm)"),
    // so this is a START-rung knob, never a mid-run free choice (§7 "R1/R2 only via §4.7
    // gates; --force-rung is a logged CLI-priority override"). Reconciled with the
    // D-rgate-weights note (src/r_gate.rs): that note documents THIS crate's shipped
    // ladder state — the §4.7 GATES that climb the weight rung mid-run are the wave-G
    // driver item; a CLI-forced start is the one override that exists NOW. CLI priority
    // beats the built-in default R0 (§7 table row: default R0); there is no savefile on
    // a cold train run to override.
    // (2) "logged as a §4.7 G-weight interrupt": the flag IS an interrupt-set member by
    // ITSELF (spec line 611, quoted): the §4.7 interrupt line is printed with the
    // CHOSEN RUNG (log format extended by the value after the flag — the pre-wave-E
    // stub printed the valueless line because it parsed no value; format change D-noted).
    // (3) "resets all gate timers": Exec::new inits r_gate_tick = 0 at run start
    // (src/model.rs) — the reset arm is satisfied BY THE RUN'S OWN START; no second,
    // duplicated reset exists.
    if let Some(v) = argv.value("--force-rung") {
        // (4) the VALUE: accept r0/r1/r2 ANY CASE (the "R1|R2" spelling is the §A.1
        // convention, not a case law; r0 is legitimate — the explicit CLI restatement
        // of the default). The old bare-flag form is MISSING-VALUE (exit 1, the
        // generic parser law); anything unparseable is a USAGE error (exit 1). One
        // honest gap: a forced R0/R1 START on a *cold* run has no pre-transition
        // reference CE to ablate (the §4.7 upgrade law's "+2% of the R0 reference (an
        // explicit ablation run must exist)" is the GATE's arm, wave G) — the CLI
        // override is the §4.7-listed interrupt and lawful by itself.
        let rung = match v.to_ascii_lowercase().as_str() {
            "r0" => Rung::R0,
            "r1" => Rung::R1,
            "r2" => Rung::R2,
            _ => {
                eprintln!("--force-rung: value must be R0|R1|R2 (case-insensitive r0|r1|r2) — got '{v}' (§A.1 CLI-priority rung override)");
                return Err(1);
            }
        };
        cfg.rung = rung;
        cfg.force_rung = true;
        // (§A.1 clause 2, quoted: "--force-rung R1|R2 is CLI-priority, logged as a
        // §4.7 G-weight interrupt and resets all gate timers"): the flag IS the
        // interrupt-set member by ITSELF (spec line 611); the LOG prints HERE ONCE —
        // every cfg consumer (train/gates/damage/calibrate all call build_cfg) logs
        // the override, and the train verb adds only its route refusals below (no
        // duplicated line).
        eprintln!(
            "--force-rung: matter-ladder manual override to START rung {:?} (logged §4.7 G-weight interrupt; gate timers reset at run start: r_gate_tick = 0)",
            cfg.rung
        );
    }
    // ------------------------------------------------------------------ wave G1 (§7):
    // --matter-run (D-G3): the §7 rung COLUMN knob. R0 = the explicit-default restatement
    // (accepted; the logged row documents that the CLI named the rung); R1/R2 are NOT free
    // choices ("R1/R2 only via §4.7 gates; --force-rung is the override"): refused with the
    // §7 semantics (never a silent R0 start; the §4.7 gate drivers are the wave-G item).
    if let Some(v) = argv.value("--matter-run") {
        match v.to_ascii_lowercase().as_str() {
            "r0" => {
                cfg.matter_run_named = true;
                eprintln!("--matter-run: R0 (the §7 default START rung; explicit restatement logged)");
            }
            "r1" | "r2" => {
                eprintln!(
                    "--matter-run: REFUSED — the §7 rung column admits ONLY R0 as a START choice (\"R1/R2 ONLY via the §4.7 gates (--force-rung is the logged CLI-priority override)\"); the §4.7 gate driver EXISTS (wave H1), so the refusal is the §7 column's start-choice law, not a missing surface — refused (exit 1), never a silent R0 start"
                );
                return Err(1);
            }
            _ => {
                eprintln!(
                    "--matter-run: value must be R0 (R1/R2 arrive only via the §4.7 gates; --force-rung remains the CLI-priority override) — got '{v}'"
                );
                return Err(1);
            }
        }
    }
    // --young-matter (§5.4, D-G4): the bare §7 opt-in; validated + refused-or-armed by
    // the §5.4 validator below (after the rung knobs are final).
    cfg.young_matter = argv.present("--young-matter");
    // --warmup / --cooldown-tokens / --age-min / --k-split / --k-prune (the §7 row
    // "Warmup / cooldown / age ... 65536 / 51200 / 25600"; "Growth extras ... 8 / 8";
    // D-G2: the denominations are TOKENS per the §5 constants table; the burn cadence
    // stays per structural tick — the §5.1 per-tick law; the CLI sets the thresholds).
    if let Some(v) = argv.value("--warmup") {
        let w = v.parse::<u64>().map_err(|_| 1)?;
        if w == 0 {
            eprintln!("--warmup: the t_warm guard must be ≥ 1 token (a 0-token warmup would disable the §5.2 trigger-1 guard)");
            return Err(1);
        }
        cfg.warmup = w;
    }
    if let Some(v) = argv.value("--cooldown-tokens") {
        let c = v.parse::<i64>().map_err(|_| 1)?;
        if c < 0 {
            eprintln!("--cooldown-tokens: the T_cool must be ≥ 0 (a negative cooldown is not a spec value)");
            return Err(1);
        }
        cfg.cooldown_tokens = c;
    }
    if let Some(v) = argv.value("--age-min") {
        let a = v.parse::<u32>().map_err(|_| 1)?;
        if a == 0 {
            eprintln!("--age-min: A_min must be ≥ 1 (A_min = 0 would make the §5.2 conjunct (3) vacuous at birth, contradicting the §5.2 age-guard law)");
            return Err(1);
        }
        cfg.age_min = a;
    }
    if let Some(v) = argv.value("--k-split") {
        let k = v.parse::<usize>().map_err(|_| 1)?;
        if k == 0 {
            eprintln!("--k-split: K_split must be ≥ 1 (K_split = 0 would disable the §5.2 mitosis budget)");
            return Err(1);
        }
        cfg.k_split = k;
    }
    if let Some(v) = argv.value("--k-prune") {
        let k = v.parse::<usize>().map_err(|_| 1)?;
        if k == 0 {
            eprintln!("--k-prune: K_prune must be ≥ 1 (K_prune = 0 would disable the §5.3 prune budget)");
            return Err(1);
        }
        cfg.k_prune = k;
    }
    // --save-every N (the §7 persistence row, D-G5: the token cadence; 0 = off).
    if let Some(v) = argv.value("--save-every") {
        let n = v.parse::<u64>().map_err(|_| 1)?;
        if n == 0 {
            eprintln!("--save-every: the cadence must be ≥ 1 (0 = the OFF default: omit the flag entirely)");
            return Err(1);
        }
        cfg.save_every = n;
    }
    // --reset-rates / --reset-trackers (§A.1, D-G6): a reset knob is lawful WITH a loaded
    // savefile (the re-derivation needs a §3.5 position to reset from — the §A.1 sentence
    // reads "--load never resets t ([7]) ... unless --reset-rates/--reset-trackers ask
    // otherwise": the reset-class presupposes the --load arm) — refused on a cold run.
    let reset_requested = argv.present("--reset-rates") || argv.present("--reset-trackers");
    if reset_requested && argv.value("--load").is_none() {
        eprintln!(
            "--reset-rates/--reset-trackers: refused — the §A.1 reset class re-derives the LOADED engine's timers (\"--load never resets t (…) unless --reset-rates/--reset-trackers ask otherwise\"); a cold run has nothing to re-derive (load a savefile first)"
        );
        return Err(1);
    }
    cfg.reset_rates = argv.present("--reset-rates");
    cfg.reset_trackers = argv.present("--reset-trackers");
    // --freq-lr (§4.5, D-G8): the §7 row "Zipf LR shaping | --freq-lr (optional, §4.5, off)".
    cfg.freq_lr = argv.present("--freq-lr");
    // --gen-seed (§6.1/§7 row, D-G9): the train verb's chain seed (persisted to [8]).
    if let Some(v) = argv.value("--gen-seed") {
        cfg.gen_seed = v.parse::<u64>().map_err(|_| 1)?;
    }
    // the §5.4 validator runs LAST (the rung knobs are final here)
    validate_young_matter(argv, &mut cfg)?;
    Ok(cfg)
}

/// §5.4 opt-in validation (wave H2, D-VY-1/D-VY-11): `--young-matter` is lawful on the
/// CPU V-A route AT global rung ≥ R1 (the §5.4 sentence + the per-unit rung paths
/// shipped with this wave), and REFUSED in every other posture:
/// (a) R0 → the §5.4 vacuous law (the spec's own sentence — "there is no finer rung";
///     now with the note the machinery EXISTS: the refusal is the vacuous-LAW refusal,
///     not a missing-surface one);
/// (b) V-B route → D-VY-11's scope refusal (§3.4/§2.3 row 4: V-B is the "R0 only"
///     posture — the §5.4 law consumes rung ≥ R1, which V-B cannot carry);
/// (c) GPU backend → D-VY-11's scope refusal (GPU_PORT_CONTRACT §5: the GPU stream
///     fixes matter at its construction rung; a per-unit rung is a CPU mechanism);
/// (d) a non-R0 rung on CPU V-A → ARM (the run logs the flag, the rung, A_young and
///     the at-arm young count inside the driver's builder — D-VY-3's arm seam).
fn validate_young_matter(_argv: &Argv, cfg: &mut TrainCfg) -> Result<(), i32> {
    if !cfg.young_matter {
        return Ok(());
    }
    // (b)/(c) the ROUTE refusals first (the track-flag annexc pattern: the routes the
    // law cannot live on are refused BEFORE the rung law is consulted).
    if cfg.variant_vb {
        eprintln!(
            "--young-matter: REFUSED — {} (D-VY-11)",
            crate::ladder::LADDER_SCOPE_VB_MSG
        );
        return Err(1);
    }
    if _argv.value("--backend").as_deref() == Some("gpu") {
        eprintln!(
            "--young-matter: REFUSED — {} (D-VY-11)",
            crate::ladder::YOUNG_SCOPE_GPU_MSG
        );
        return Err(1);
    }
    // (a) the R0-vACUOUS refusal (§5.4's own sentence, exact wording; the machinery's
    // existence noted so the refusal reads as the LAW's, not a missing surface).
    if matches!(cfg.rung, Rung::R0) {
        eprintln!(
            "--young-matter: REFUSED — the §5.4 law consumes the flag only when the global weight rung ≥ R1 (§5.4: \"only when the global weight rung ≥ R1\"; at the default R0 configuration \"the exception is vacuous — there is no finer rung\"). The machinery is implemented (the per-unit rung dispatch); the R0 refusal is the vacuous LAW."
        );
        return Err(1);
    }
    // (d) the ARM: the run consumes the flag at the CLI-priority rung (⇒ ≥ R1 here).
    eprintln!(
        "--young-matter: ARMED (the §5.4 law at global rung {:?} — units with age_act < A_young = {} tokens [NEW-default, independent of --age-min; D-VY-2] are held one rung finer; the at-arm young count follows the driver's arm log)",
        cfg.rung, crate::young::A_YOUNG
    );
    Ok(())
}

/// §5.5 reproduce gate (wave D, D-D7): the --struct-theta law. The flag is a REPRODUCE
/// knob ONLY: it is lawful exactly when (a) a savefile is loaded (--load), (b) the
/// savefile carries the §5.5 calibrated config echo, and (c) the flag's two values match
/// the echo's θ_split/θ_prune f32 bits EXACTLY. Anything else is refused (exit 1): a
/// COLD run has nothing to reproduce; a loaded-but-uncalibrated savefile has nothing to
/// reproduce; a mismatched pair is an ad-hoc override (the unsanctioned mode). On
/// success the run is armed with the ECHO's pair verbatim (CLI priority §A.1: the flag
/// re-states the persisted echo, it never replaces it) and the mode is logged.
fn validate_struct_theta(
    argv: &Argv,
    cfg: &mut TrainCfg,
    loaded_echo: Option<crate::calib::Calibration>,
) -> Result<(), i32> {
    let flag = match argv.value("--struct-theta") {
        Some(v) => v,
        None => return Ok(()), // no flag: interim or echo-priority path (cmd_train)
    };
    let parse = |x: &str| -> Result<f32, ()> {
        let f = x.trim().parse::<f32>().map_err(|_| ())?;
        if f.is_finite() && f > 0.0 {
            Ok(f)
        } else {
            Err(())
        }
    };
    let mut it = flag.split(',');
    let pair: Option<(f32, f32)> = match (it.next(), it.next(), it.next()) {
        (Some(s), Some(p), None) => match (parse(s), parse(p)) {
            (Ok(a), Ok(b)) => Some((a, b)),
            _ => None,
        },
        _ => None,
    };
    let (s, p) = match pair {
        Some(pair) => pair,
        None => {
            // the old θ_prune := θ_split/5 form (ONE value) is part of the retired ad-hoc
            // mode — refused with the §5.5 message (D-D7).
            eprintln!(
                "--struct-theta: exactly two comma-separated values (split,prune) — the §5.5 calibrated pair (the single-value θ_prune = θ_split/5 mode is retired: ad-hoc overrides are not a sanctioned mode)"
            );
            return Err(1);
        }
    };
    let match_bits = |a: f32, b: f32| -> bool {
        a.is_finite() && b.is_finite() && a.to_bits() == b.to_bits()
    };
    match &loaded_echo {
        None => {
            if argv.value("--load").is_none() {
                eprintln!(
                    "--struct-theta: refused — no savefile is loaded (a cold run has nothing to reproduce; the §5.5 calibrated pair exists only as the reproduce knob; ad-hoc overrides are not a sanctioned mode)"
                );
            } else {
                eprintln!(
                    "--struct-theta: refused — the loaded savefile carries no §5.5 calibrated config echo (nothing calibrated to reproduce; run --calibrate first)"
                );
            }
            Err(1)
        }
        Some(calib) => {
            if !(match_bits(s, calib.theta_split) && match_bits(p, calib.theta_prune)) {
                eprintln!(
                    "--struct-theta: refused — the flag's pair ({s}, {p}) does not match the loaded savefile's calibrated echo (θ_split={:.6}, θ_prune={:.6}); --struct-theta only reproduces an already-calibrated run (§5.5)",
                    calib.theta_split, calib.theta_prune
                );
                return Err(1);
            }
            // reproduce mode: the run consumes the echo's pair verbatim + the
            // calibrated-θ provenance (degenerate flag included, D-D5).
            cfg.theta_split = calib.theta_split;
            cfg.theta_prune = calib.theta_prune;
            cfg.calibrated_theta = Some(calib.clone());
            eprintln!(
                "struct-theta: reproduce mode (§5.5 calibrated echo matched; θ_split={:.6} θ_prune={:.6} degenerate={})",
                calib.theta_split, calib.theta_prune, calib.degenerate
            );
            Ok(())
        }
    }
}

/// Annex C track-flag read (D-A14 interplay law): eprop ⊕ decoll mutually exclusive;
/// any track ON with --backend gpu is refused (CPU-path-only scope; the --variant vb
/// refusal precedent); force composes with either core track. Returns Ok(()) or Err(1).
fn track_refusals(argv: &Argv) -> Result<(), i32> {
    let eprop = argv.present("--track-eprop");
    let force = argv.present("--track-force");
    let decoll = argv.present("--track-decoll");
    if eprop && decoll {
        eprintln!("--track-eprop and --track-decoll are mutually exclusive (Annex C interplay law: both replace the core credit assignment); compose --track-force with either");
        return Err(1);
    }
    if (eprop || force || decoll) && argv.value("--backend").as_deref() == Some("gpu") {
        eprintln!("--track-: Annex C learning tracks are CPU-path only (GPU_PORT_CONTRACT non-goal); --backend gpu with a track flag is refused");
        return Err(1);
    }
    if force && argv.value("--force-dt").is_none() {
        // default Δt = 1 (no refusal here; the knob is only validated when provided)
    }
    let _ = force;
    Ok(())
}

fn read_source(argv: &Argv) -> Result<Vec<u8>, i32> {
    let path = argv.value("--source").ok_or(1)?;
    std::fs::read(&path).map_err(|_| 2)
}

/// §5.5 calibration verb (wave D): run the structural-constant protocol on the caller's
/// stream, print the calibrated θ pair + the degeneracy state, and exit. The stdout row
/// IS the calibration record (the §5.5 "record the degeneracy in the run log" — the verb
/// prints the same row content; a `train --save` carries the θ into the §A.2 config echo
/// via a subsequent calibrated run, D-D6).
fn cmd_calibrate(argv: &Argv) -> i32 {
    // wave H2 (§5.4/D-VY-1): --young-matter has no read on a calibration pass (the
    // protocol measures the θ pair; the §5.4 matter law is a train-session concept,
    // the same train-session scope the track flags and the gates/damage verbs keep).
    if argv.present("--young-matter") {
        eprintln!("calibrate: --young-matter is unavailable on a calibration pass (§5.5 measures the θ pair; the §5.4 matter law is a train-session concept: train only)");
        return 1;
    }
    let src = argv.value("--calibrate-source").or_else(|| argv.value("--source"));
    let src = match src {
        Some(p) => p,
        None => {
            eprintln!("calibrate: --source PATH (or --calibrate-source PATH) required");
            return 1;
        }
    };
    let corpus = match std::fs::read(&src) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("I/O error reading calibration source ({e})");
            return 2;
        }
    };
    if corpus.len() < 4096 {
        // the §6.2 eval-burn-in law's minimum keeps the driver shape uniform (D-D1's
        // shortfall disclosure handles the 2^20 shortfall; below 4 KiB the walk itself
        // is vacuous: not even one burn-in window fits).
        eprintln!("calibrate: corpus too small (<4 KiB)");
        return 1;
    }
    let mut cfg = match build_cfg(argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error ({e})");
            return e;
        }
    };
    // ---- §5.5 (wave I, D-D11): the calibration walk runs at §7 config #1 EXACTLY. The
    // preregistered protocol is config-bound; the walk consumes the caller's effective
    // config, so a non-#1 config is REFUSED loudly (exit 1) with the exact working
    // command named — never a silent non-#1 walk (the --struct-theta/warm-resume
    // reproduce-only refusal family). Equality is field-for-field over the walk's
    // consumed surface (comparator: crate::calib::cfg_is_config1; the DEFAULT TrainCfg
    // IS #1 per D-G1, so the flagless/default calibrate stays byte-identical and the
    // --config first preset passes too). The comparator runs AFTER build_cfg so an
    // invalid preset value keeps its own parse-class refusal (the audit's order law).
    if !crate::calib::cfg_is_config1(&cfg) {
        eprintln!(
            "calibrate: REFUSED — the §5.5 protocol is preregistered \"with §7 config #1 exactly\"; the effective calibrate config differs from #1 (run: teen6 calibrate --config first --source {src})"
        );
        return 1;
    }
    // the --struct-theta knob has NO meaning on a calibration pass (the protocol MEASURES
    // the θ pair; ad-hoc overrides are not a sanctioned mode) — refuse loudly.
    if argv.value("--struct-theta").is_some() {
        eprintln!("calibrate: --struct-theta is refused on a calibration pass (the protocol measures the pair; ad-hoc overrides are not a sanctioned mode, §5.5)");
        return 1;
    }
    if argv.value("--backend").as_deref() == Some("gpu") {
        // the calibration walk is the CPU driver (train_stream_collect_calib); the GPU
        // route has no collector seam (documented scope, like vb).
        eprintln!("calibrate: CPU-path only (the §5.5 collector seam rides the CPU train driver)");
        return 1;
    }
    cfg.max_tokens = u64::MAX; // the walk itself is C_cal-clamped (calibrate(): min(2^20, len−1))
    let calib = crate::calib::calibrate(&cfg, &corpus);
    // D-D11: the config-#1 calibration echo (the additive §A.1 logged-CLI-priority row;
    // the pre-existing calib/θ rows keep their pre-wave-I bytes — the STEP-0 gold).
    println!("{}", crate::calib::CONFIG1_ECHO_LINE);
    println!("{}", calib.log_line());
    println!(
        "θ_split (p99.9) = {:.6} → used: {:.6}{}",
        calib.p999,
        calib.theta_split,
        if calib.degenerate { " (degenerate: interim fallback)" } else { "" }
    );
    println!(
        "θ_prune (p1.0) {:.6} → used: {:.6}{}",
        calib.p1,
        calib.theta_prune,
        if calib.degenerate { " (degenerate: interim fallback)" } else { "" }
    );
    println!(
        "recorded structural ticks: {} (warmup excluded: {} pre-warm ticks; 2^16-token guard)",
        calib.n_tokens_recorded,
        crate::engine::TWARM / crate::engine::TEVO
    );
    0
}

fn cmd_train(argv: &Argv) -> i32 {
    // Annex C interplay law (D-A14): track + gpu refused BEFORE any config work (exit 1,
    // greppable; the --variant vb precedent).
    if let Err(e) = track_refusals(argv) {
        return e;
    }
    let mut cfg = match build_cfg(argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error ({e})");
            return e;
        }
    };
    // wave D (§5.5): the loaded savefile's calibrated config echo is the ONLY lawful
    // source of --struct-theta (D-D7: the reproduce gate refuses exit 1 — cold run,
    // uncalibrated savefile, or bit mismatch).
    let loaded_echo: Option<crate::calib::Calibration> = match argv.value("--load") {
        Some(p) => {
            let bytes = match std::fs::read(&p) {
                Ok(b) => b,
                Err(_) => return 3, // savefile integrity-class read failure (§A.1)
            };
            match crate::savefile::load(&bytes) {
                Ok((_lp, _le, _lm)) => {
                    // the integrity is proven; the echo alone drives the reproduce law
                    crate::savefile::load_calib_echo(&bytes)
                }
                Err(e) => {
                    eprintln!("{e}");
                    return 3;
                }
            }
        }
        None => None,
    };
    if let Err(e) = validate_struct_theta(argv, &mut cfg, loaded_echo.clone()) {
        return e;
    }
    // D-D8). CLI-priority pattern (§A.1: the savefile beats the built-in default): a loaded
    // calibrated echo arms the run's θ EVEN WITHOUT --struct-theta (the knob equals the
    // echo by law, so no conflict exists). Callers with an UNCALIBRATED savefile (every
    // pre-wave-D file) see zero change: no echo ⇒ interim constants ⇒ the exact
    // pre-wave-D stream (the default-path byte law).
    if argv.value("--struct-theta").is_none() {
        if let Some(calib) = &loaded_echo {
            cfg.theta_split = calib.theta_split;
            cfg.theta_prune = calib.theta_prune;
            cfg.calibrated_theta = Some(calib.clone());
            eprintln!(
                "loaded calibrated echo (§5.5 CLI priority: savefile beats the interim default): θ_split={:.6} θ_prune={:.6} degenerate={}",
                calib.theta_split, calib.theta_prune, calib.degenerate
            );
        }
    }
    // ---- §A.1 (wave G1, D-G10): train --load — the WARM-RESUME law verbatim. The
    // eval/gen load machinery (savefile::load) provides (params, exec, meta); the
    // engine's Params + Exec REPLACE the fresh init (weights, scales, trackers AND eval
    // state come from the file), AdamMoments stay FRESH (§A.2/§4.6: m,v are not
    // persisted ⇒ m ← 0, v ← 0 — documented first-window boost), SR_seed / t / tick
    // counters / eval_shift come from the file ("--load never resets t"), and a load
    // integrity failure aborts exit 3 with NO partial state. The resume consumes the
    // TRAIN route: cfg still carries every CLI knob (η pair, θ regime, resets, cadence).
    let mut loaded_state: Option<(crate::model::Params, crate::model::Exec, crate::savefile::EvalMeta)> = None;
    if let Some(p) = argv.value("--load") {
        let bytes = match std::fs::read(&p) {
            Ok(b) => b,
            Err(_) => return 3, // savefile integrity-class read failure (§A.1)
        };
        match crate::savefile::load(&bytes) {
            Ok(state) => loaded_state = Some(state),
            Err(e) => {
                eprintln!("{e}");
                return 3;
            }
        }
        // §A.1 shape law (D-G10): "On load mismatch (shape/dtype/checksum): abort with
        // exit code 3, no partial state." The nh geometry must match the run's --hidden
        // (the engine's Adam spans index the CFG geometry; a resumed engine of another
        // size is not a trainable shape here).
        let state = loaded_state.as_ref().expect("the load state");
        if state.0.nh != cfg.nh {
            eprintln!(
                "train --load: refused — the savefile's shape (nh={}) does not match the run's --hidden {} (§A.1: on load mismatch shape/dtype/checksum, abort with exit 3, no partial state)",
                state.0.nh, cfg.nh
            );
            return 3;
        }
        // ---- §4.7 (wave H1): the ladder's SCOPE refusals at the loaded-matter surface
        // (D-VH-3/D-VH-8). The V-B/GPU routes ship R0-only matter (§3.4/"R0 only" row;
        // GPU_PORT_CONTRACT §5) — a savefile whose weight rung is R1/R2 must never
        // enter them (exit 1, loud; never a silent R0 remap).
        if state.0.w_hv.rung != crate::matter::Rung::R0 {
            let on_gpu = argv.value("--backend").as_deref() == Some("gpu");
            let on_vb = cfg.variant_vb;
            if on_gpu || on_vb {
                eprintln!(
                    "{}",
                    if on_vb { crate::ladder::LADDER_SCOPE_VB_MSG } else { crate::ladder::LADDER_SCOPE_GPU_MSG }
                );
                return 1;
            }
            // CLI-priority × the savefile's rung (D-VH-8): an explicit --force-rung that
            // conflicts with the LOADED rung is refused (a matter rung is not a timer:
            // honoring the flag would need a load-time re-quantization (a lossy §4.2
            // rewrite OUTSIDE the §4.4/§4.7 gated transition mechanic), and doing
            // nothing would silently run the CLI's flag as a fake-noop).
            if cfg.force_rung && cfg.rung != state.0.w_hv.rung {
                eprintln!(
                    "train --load: refused — the savefile's weight rung {:?} does not match the run's explicit --force-rung {:?} (§A.1 CLI-priority re-derives TIMERS, never matter through a lossy outside-the-gates re-quantization; resume at the savefile's rung without the mismatched flag or load the matching checkpoint)",
                    state.0.w_hv.rung, cfg.rung
                );
                return 1;
            }
        }
        // ---- §5.4 (wave H2, D-VY-10): the loaded-young state's resume law. A savefile
        // carrying the armed young state loaded WITHOUT --young-matter is REFUSED loudly
        // (the §A.1 CLI-priority echo pattern — "--struct-theta-style: the flag restates
        // the persisted posture"): never a silent young-rows-as-main treatment (it would
        // corrupt every subsequent read — the young codes live ONLY in the §A.2 tail).
        // A loaded young state WITH the flag resumES the persisted posture verbatim.
        // The GPU/VB routes are refused ABOVE on the rung (a young file's rung is ≥ R1);
        // the CPU V-A route is the ONLY lawful consumer.
        if state.0.young.as_ref().map_or(false, |y| y.armed) {
            if !cfg.young_matter {
                eprintln!(
                    "train --load: refused — the savefile carries the ARMED §5.4 young-matter state (the YNGM tail) but the run did not pass --young-matter (§A.1 CLI priority: the flag RESTATES the persisted posture, like --struct-theta; a young state resumed flag-less would silently treat its young rows as main matter and corrupt every read — never a silent posture mismatch)"
                );
                return 1;
            }
            // the rung the persisted posture rides must equal the file's rung (the
            // D-VY-3 own_rung law; a hand-edited tail is the integrity class)
            let fine = crate::young::own_rung(true, state.0.w_hv.rung);
            let ym = state.0.young.as_ref().expect("armed");
            if ym.tensors.as_ref().map_or(true, |t| t.rung_fine != fine) {
                eprintln!(
                    "train --load: savefile integrity failure — the YNGM tail's fine rung {:?} does not match the [1] rung's own_rung {:?} (exit 3)",
                    ym.tensors.as_ref().map(|t| t.rung_fine), fine
                );
                return 3;
            }
            eprintln!(
                "train --load (young matter): the persisted §5.4 posture resumes (A_young = {} tokens; the run's flag restates it)",
                crate::young::A_YOUNG
            );
        } else if cfg.young_matter {
            // a flag-on run loading a young-ABSENT savefile: the flag ARMS fresh at the
            // LOADED rung (the same rung-entry law as a cold run's promotion into R1+;
            // the loaded trackers drive the maturity seeding — the D-VY-3 arm seam).
            // The R0 arm is the D-VH-8 mismatch class above (the CLI's non-R0-loaded
            // surface); a loaded R0 with the flag is the vacuous law, refused below at
            // c2's rung via validate_young_matter's START-rung R0 arm (the flag's rung).
            if !matches!(state.0.w_hv.rung, crate::matter::Rung::R0) {
                eprintln!(
                    "train --load (young matter): the flag arms at the LOADED rung (the §5.4 rung-entry law; the loaded trackers seed the maturity)"
                );
            }
        }
        println!("train --load (warm resume): {p} (the §A.1 law: m,v ← 0 on load; t/SR-seed/trackers from the file)");
    } else if let Some(p) = argv.value("--save") {
        let _ = p; // (the pre-existing --save flow below persists the trained engine)
    }
    // ---- wave E (--force-rung): the route-refusal law. The CLI-priority override is
    // VALIDATED + LOGGED in build_cfg (every cfg consumer inherits the §4.7 interrupt
    // line); the TRAIN-verb routes decide support: V-B (§3.4's vb::train_stream_vb)
    // and the GPU train driver both construct their matter from cfg.rung, and BOTH
    // documented contracts scope the matter ladder out of their shipped streams (the
    // GPU §5 route fixes matter at its construction rung; the forced R1/R2 START needs
    // the §4.7 GATE driver = wave G). Refused loudly (exit 1, a tripping check never
    // silently runs R0).
    if cfg.force_rung {
        if cfg.variant_vb {
            eprintln!("--force-rung: not supported on the V-B delta-rule route (§3.4 scope: V-B ships the R0 matter; the §4.7 gate driver is wave-G scope) — refused");
            return 1;
        }
        if argv.value("--backend").as_deref() == Some("gpu") {
            eprintln!("--force-rung: not supported on the GPU train route (GPU_PORT_CONTRACT §5: the GPU stream fixes matter at its construction rung; the forced-rung START is a CPU-route knob, wave-G scope) — refused");
            return 1;
        }
    }
    // ---- §4.7 (wave H1): the ladder's DEFENSIVE route invariant. Every path that could
    // arm a non-R0 weight rung on the V-B/GPU routes is refused above (force-rung) and
    // at the loaded-matter surface below (the WLAD-rung check); this arm makes the
    // invariant explicit for ANY cfg-carried non-R0 rung that could otherwise reach the
    // drivers (a future knob cannot silently de-scope the law — the ladder is
    // CPU-V-A-only per D-VH-3).
    if (cfg.variant_vb || argv.value("--backend").as_deref() == Some("gpu"))
        && !matches!(cfg.rung, crate::matter::Rung::R0)
    {
        eprintln!(
            "{}",
            if cfg.variant_vb { crate::ladder::LADDER_SCOPE_VB_MSG } else { crate::ladder::LADDER_SCOPE_GPU_MSG }
        );
        return 1;
    }
    if let Some(v) = argv.value("--max-tokens") {
        let _ = v.parse::<u64>().map_err(|_| 1);
    }
    let corpus = match read_source(argv) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("I/O error reading --source ({e})");
            return e;
        }
    };
    if corpus.len() < 4096 {
        eprintln!("corpus too small (<4 KiB)");
        return 1;
    }
    let frac: f64 = argv.value("--heldout-frac").and_then(|v| v.parse().ok()).unwrap_or(0.1);
    let cut = ((corpus.len() as f64) * (1.0 - frac)) as usize;
    let (corr, held) = corpus.split_at(cut);
    let mut c2 = cfg.clone();
    c2.max_tokens = argv.value("--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(c2.max_tokens);
    // ---- wave K (D-K-4): the train route's opt-in measured-VRAM session. The flag
    // --vram-sample (or the TEEN6_VRAM_SAMPLE=1 env) arms the driver's out-of-band
    // fdinfo sampler at the registered D-K-4 cadence (the loop's own tick boundaries);
    // the DEFAULT (flag-less) path carries optin_vram_sample = false and is
    // byte-identical to the pre-wave-K driver (D-K-5; the STEP-0 latch proves it).
    if argv.present("--vram-sample")
        || matches!(std::env::var(crate::vram_probe::ENV_VRAM_SAMPLE).ok().as_deref(), Some("1"))
    {
        c2.optin_vram_sample = true;
    }
    // §4.4 CLI knob (BLK-9): --state-rung auto|fp32|fp16|int8 (default auto; logged override)
    if let Some(v) = argv.value("--state-rung") {
        match v.as_str() {
            "auto" => {}
            "fp32" => {
                c2.state_rung_override = Some(crate::state_matter::StateMatter::Fp32);
                c2.state_rung_auto = false;
            }
            "fp16" => {
                c2.state_rung_override = Some(crate::state_matter::StateMatter::Fp16Sr);
                c2.state_rung_auto = false;
            }
            "int8" => {
                c2.state_rung_override = Some(crate::state_matter::StateMatter::Int8Sr);
                c2.state_rung_auto = false;
            }
            _ => {
                eprintln!("--state-rung must be auto|fp32|fp16|int8");
                return 1;
            }
        }
    }
    // ---- Phase C1 (contract §5 G-T9): the train-only GPU backend knob. gen/eval/
    // gates/damage stay CPU: they are forward-only walks (no learning law) where the
    // GPU adds nothing at smoke scale — documented contract scope, not an omission.
    if let Some(v) = argv.value("--backend") {
        if !matches!(v.as_str(), "cpu" | "gpu") {
            eprintln!("--backend must be cpu|gpu");
            return 1;
        }
    }
    // ---- G-T13: the GPU train stream's batch mode (--gpu-batch N; GPU route only —
    // the CPU loop has no per-token sync so the knob is inert there; default 16).
    if let Some(v) = argv.value("--gpu-batch") {
        match v.parse::<usize>() {
            Ok(b) => c2.gpu_batch = b,
            Err(_) => {
                eprintln!("--gpu-batch must be an unsigned integer (0 = legacy per-token sync, 1 = deferred, N ≥ 2 = batched)");
                return 1;
            }
        }
    }
    // ---- §3.4 V-B backend law: VB is implemented for `train` on the CPU backend ONLY —
    // a GPU request is refused with exit 1 (documented scope: the V-B delta-rule state
    // update has no GPU route; the CPU path remains the default and always works).
    if c2.variant_vb && argv.value("--backend").as_deref() == Some("gpu") {
        eprintln!("--variant vb: CPU-path only (GPU port of V-B is out of the GPU contract scope)");
        return 1;
    }
    // SINGLE pass (M-10): train_stream runs once; the returned params/exec ARE the savefile
    // payload when --save is present (the old path trained a second time to produce it).
    // Phase C1: --backend gpu routes the SAME loop through gpu::train::train_stream_gpu —
    // the per-token step runs on device; every other cadence (structural ticks, R_gate,
    // eval protocol, report shape) is IDENTICAL. Adapter absence → exit 2 (contract §5
    // exit law: one clear line, the crate's 1/2/3/5 discipline is unchanged).
    // ---- wave G1 (D-G10): the warm-resume arm routes through train_stream_g with the
    // LOADED savefile state; --save-every arms the D-G5 snapshot callback (the existing
    // TEENV600 writer, one file per snapshot slot).
    let save_path = argv.value("--save");
    let snap_needed = c2.save_every > 0;
    if snap_needed && save_path.is_none() {
        eprintln!("--save-every: refused — the snapshot cadence needs a --save PATH base name (the snapshots are the same TEENV600 sections; the end-of-run --save file is the final snapshot)");
        return 1;
    }
    // the D-G5 snapshot callback: written to <save>.snap<token> at every cadence boundary
    // (declared at fn scope so the &mut borrow it hands the driver outlives the run)
    let mut snap_closure = move |tok: u64, p_: &crate::model::Params, e_: &crate::model::Exec, a_: &crate::model::AdamMoments, _rng: &mut crate::u::ChaCha8| {
        let base = save_path.clone().unwrap_or_default();
        let path = format!("{base}.snap{tok}");
        let meta = crate::savefile::EvalMeta {
            heldout_start: cut,
            eval_shift: cfg.eval_shift,
            seed_chain: cfg.seed,
            gen_seed: cfg.gen_seed,
            runlog_digest: 0, // the interim snapshot's digest slot stays 0 (the final --save carries the full log digest)
        };
        let bytes = crate::savefile::save(p_, e_, &meta, a_);
        if let Err(err) = std::fs::write(&path, &bytes) {
            eprintln!("I/O error writing --save-every snapshot ({err})");
        }
    };
    let snapshot_every: Option<&mut dyn FnMut(u64, &crate::model::Params, &crate::model::Exec, &crate::model::AdamMoments, &mut crate::u::ChaCha8)> =
        if snap_needed { Some(&mut snap_closure) } else { None };
    let resume_state: Option<(crate::model::Params, crate::model::Exec, crate::savefile::EvalMeta)> = loaded_state.map(|(p_, e_, m_)| (p_, e_, m_));
    let (rep, params, exec) = if argv.value("--backend").as_deref() == Some("gpu") {
        if resume_state.is_some() {
            eprintln!("--backend gpu: train --load warm resume is CPU-path only (the GPU route has no load splice; contract §5 scope) — refused");
            return 1;
        }
        if snapshot_every.is_some() {
            eprintln!("--backend gpu: --save-every is CPU-path only (the GPU route lacks the boundary snapshot seam; contract §5 scope) — refused");
            return 1;
        }
        match crate::gpu::train::train_stream_gpu(&c2, corr, held, false) {
            Ok(t) => t,
            Err(()) => {
                eprintln!("--backend gpu: no usable GPU adapter/device (contract §5 exit law — the CPU backend remains the default)");
                return 2;
            }
        }
    } else if c2.variant_vb {
        // §3.4 V-B route (CPU only): the RWKV-7 delta-rule training stream (crate::vb).
        if resume_state.is_some() {
            eprintln!("--variant vb: train --load warm resume is V-A-spine scope (the §A.1 load law is wired on the V-A driver) — refused");
            return 1;
        }
        if snapshot_every.is_some() {
            eprintln!("--variant vb: --save-every is V-A-spine scope (the snapshot callback rides the V-A driver) — refused");
            return 1;
        }
        crate::vb::train_stream_vb(&c2, corr, held, false)
    } else {
        let snapshot_cb = snapshot_every;
        crate::train::train_stream_g(
            &c2,
            corr,
            held,
            false,
            None,
            snapshot_cb,
            resume_state,
        )
    };
    println!("online CE (mean, nats): {:.6}", rep.online_ce_mean);
    println!("online CE (last 1024 tokens, nats): {:.6}", rep.online_ce_last_window);
    println!("online CE (final 4 eval ticks, nats): {:.6}", rep.online_ce_final);
    println!("H1 = {:.6}  H2 = {:.6} (held-out nats)", rep.h1, rep.h2);
    let escaped = rep.escaped_sustained;
    println!("eval ticks: {}", rep.eval_ticks.len());
    for t in rep.eval_ticks.iter() {
        if t.ce.is_nan() {
            println!("  tick {} [burn-in excluded, §6.2]", t.tick);
        } else {
            println!("  tick {} CE {:.6} (Δ1 {:+.6})", t.tick, t.ce, t.delta1);
        }
    }
    println!("H1-escape (sustained): {escaped}");
    // §6.4 P1 row (M-2): the REAL ‖W_out‖₁ instrument + the 2^21-token escape-window guard.
    // wave G2 (D-G2a): the GUARD consumes the at-escape-tick read (the §6.4 'by that
    // tick' law) when the report carries it; the PRINTED rows are byte-identical to the
    // pre-G2 report (the no-default-change pins must stay green UNCHANGED — the L1
    // rows live in the lib TrainReport fields w_out_l1_at_escape / w_out_l1_rows and
    // the D-note distinction; the CLI stdout does not gain rows).
    let p1 = crate::train::p1_within_budget(rep.escape_at, rep.w_out_l1, rep.w_out_l1_at_escape);
    let at = match rep.escape_at {
        Some(t) => t.to_string(),
        None => "none".to_string(),
    };
    println!(
        "P1: {} | escape: {} @ {} tokens (2^21-guard: {p1}); ||W_out||_1 = {:.6} (zero-init moved: {})",
        if p1 { "PASS" } else { "FAIL" },
        escaped,
        at,
        rep.w_out_l1,
        rep.w_out_l1 > 1e-2
    );
    println!(
        "growth: births={} prunes={} noops={} state-rung={:?} ||W_out||1={:.6} stuck-frac={:.6}",
        rep.births, rep.prunes, rep.birth_limited_noops, rep.state_matter, rep.w_out_l1, rep.stuck_frac
    );
    // §5.5 (wave D): the θ-source row (the enforcement point that exists for the §6.4
    // P3+ requirement — the row names the θ regime + provenance this run consumed).
    match &rep.calibrated_theta {
        Some(calib) => println!(
            "theta-source: calibrated (§5.5 echo; θ_split={:.6} θ_prune={:.6}; degenerate={}; p99.9={:.6} p1.0={:.6}; recorded ticks={})",
            calib.theta_split, calib.theta_prune, calib.degenerate, calib.p999, calib.p1, calib.n_tokens_recorded
        ),
        None => println!(
            "theta-source: interim (§5.5 calibrated protocol pending; θ_split=0.05 θ_prune=0.01)"
        ),
    }
    if rep.save_every_snapshots > 0 {
        println!("save-every: {} snapshots (§7 persistence row; the .snap<token> files ride the --save base)", rep.save_every_snapshots);
    }
    // §4.7 (wave H1): the ladder's outcome row — PRINTED ONLY when the run reached a
    // ladder gate (the default-path report keeps its pre-wave rows byte-identical;
    // the wave-H1 STEP-0 pin holds the golden profile's 17 rows).
    if rep.ladder_events > 0 {
        println!(
            "ladder: weight rung {:?} at end of run ({} §4.7 weight-ladder event(s); ladder_w_gate_tick={}; stuck-frac last window {:.6})",
            rep.ladder_rung, rep.ladder_events, rep.ladder_w_gate_tick, rep.stuck_frac_last_window
        );
    }
    println!("VRAM computed (config #1 table, nh={} slab={}): {} B", c2.nh, c2.slab, rep.vram_computed);
    // ---- wave K (D-K-2/D-K-4): the measured delta-peak row — PRINTED ONLY on an
    // opt-in run (the flag/env knob); the default report is byte-identical (D-K-5).
    if let Some(peak) = rep.vram_peak_delta {
        println!("{}", crate::vram_probe::measured_row(peak, rep.vram_computed));
    }
    if let Some(p) = argv.value("--save") {
        // §A.2 config-echo law (wave D, D-D6): a run that CONSUMED the calibrated θ
        // (--struct-theta reproduce mode / the §A.1 echo-priority path) persists the
        // same calibrated-θ echo (reproduce runs keep the calibration). An uncalibrated
        // run persists NO echo — exec.calibrated_theta stays None (the pre-wave-D
        // byte law, pinned by calib_cli.rs's section-[1]=32 pin).
        let mut exec = exec;
        exec.calibrated_theta = c2.calibrated_theta.clone();
        let meta = crate::savefile::EvalMeta {
            heldout_start: cut,
            eval_shift: cfg.eval_shift,
            seed_chain: cfg.seed,
            gen_seed: cfg.gen_seed,
            // D5 (§5.2): the per-structural-tick run log is persisted — its FNV-1a digest
            // rides the existing EvalMeta [9] slot (the lines live on TrainReport).
            runlog_digest: crate::u::fnv1a32(rep.struct_run_log.concat().as_bytes()) as u64,
        };
        let adam = crate::model::AdamMoments::new(crate::model::param_count(cfg.nh));
        let bytes = crate::savefile::save(&params, &exec, &meta, &adam);
        if let Err(e) = std::fs::write(&p, &bytes) {
            eprintln!("I/O error writing --save ({e})");
            return 2;
        }
    } else if let Some(p) = argv.value("--load") {
        let _ = p; // the warm-resume line is printed at the splice point (D-G10)
    }
    0
}

fn cmd_gen(argv: &Argv) -> i32 {
    let path = match argv.value("--load") {
        Some(p) => p,
        None => return 1,
    };
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(_) => return 3, // savefile integrity-class read failure
    };
    let (params, exec, meta) = match crate::savefile::load(&bytes) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{e}");
            return 3;
        }
    };
    let mut prompt: Vec<u8> = Vec::new();
    if let Some(h) = argv.value("--prompt-b") {
        if h.len() % 2 != 0 {
            return 1;
        }
        for i in (0..h.len()).step_by(2) {
            match u8::from_str_radix(&h[i..i + 2], 16) {
                Ok(b) => prompt.push(b),
                Err(_) => return 1,
            }
        }
    } else if let Some(s) = argv.value("--prompt-text") {
        prompt.extend_from_slice(s.as_bytes());
    } else {
        prompt.push(0x61); // deterministic default prompt byte (documented)
    }
    let len: usize = argv.value("--len").and_then(|v| v.parse().ok()).unwrap_or(64);
    if len == 0 {
        return 2;
    }
    let temp: Option<f32> = argv.value("--gen-temp").and_then(|v| v.parse().ok());
    let gen_softcap = argv.present("--gen-softcap");
    // §3.4 V-B routing: a savefile written by a VB train run (exec.vb / section [10]) is
    // generated through the VB forward walk, with the FIXED matrices deterministically
    // rebuilt from the persisted seed chain (they are never persisted — crate precedent)
    // and the state resumed from the persisted s_state.
    // ---- wave G1 (§6.1(b), gap-11 fix): the warm-session generation. A LOADED savefile
    // carries the §A.2 [5] h_t state; §6.1 mode (b) streams the prompt FROM that restored
    // state (the bootstrap(warm_h) seam — previously cmd_gen passed None, a cold session).
    // The V-B delta-rule arm keeps its own s_state walk (the VB state is S_t, not h_t).
    // Determinism law (pinned): same savefile + same prompt ⇒ the same bytes.
    // ---- wave G1 (D-G9): the generation RNG chain term. §6.1 names `--gen-seed` the
    // generation RNG's seed ("draws from the fp32 softmax via the separate generation
    // RNG --gen-seed — never the SR stream"); §A.2 [8] carries the train run's chain
    // (--gen-seed chain) as the persisted base. THE LAW (D-G9): the generation chain
    // = savefile-[8] XOR (the CLI's chain term), where the CLI term is --gen-seed when
    // the gen verb names it, else the historical --seed term (default 0x5EED6). With
    // NEITHER --gen-seed NOR a nonzero file chain the law is byte-identical to the
    // pre-G1 composition (meta.gen_seed ^ cfg_seed); the file chain is never discarded
    // (the §A.2 [8] resume identity).
    let chain_term = argv
        .value("--gen-seed")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or_else(|| cfg_seed(argv));
    let seed = meta.gen_seed ^ chain_term;
    let out = if exec.vb || exec.s_q.len() == params.nh * params.nh {
        let fixed = crate::vb::VbFixed::fixed_new(params.nh, meta.seed_chain);
        crate::vb::generate_vb(&params, &fixed, &exec.s_state, &prompt, len, gen_softcap, temp, seed)
    } else if exec.h.len() == params.nh {
        // the warm session (§6.1(b)): h_0 = the loaded h_t; the prompt streamed from it
        crate::gen::generate_warm(&params, exec.h.clone(), &prompt, len, gen_softcap, temp, seed)
    } else {
        // a degenerate/legacy savefile without an h state: the cold §6.1(a) session
        crate::gen::generate(&params, &prompt, len, gen_softcap, temp, seed)
    };
    // emit as hex (byte-native interface; no tokenizer anywhere, §1.0)
    println!("{}", out.iter().map(|b| format!("{b:02x}")).collect::<String>());
    0
}

fn cfg_seed(argv: &Argv) -> u64 {
    argv.value("--seed").and_then(|v| v.parse().ok()).unwrap_or(0x5EED6)
}

fn cmd_eval(argv: &Argv) -> i32 {
    let loaded = match argv.value("--load") {
        Some(p) => match std::fs::read(&p) {
            Ok(b) => match crate::savefile::load(&b) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("{e}");
                    return 3;
                }
            },
            Err(_) => return 2,
        },
        None => return 1,
    };
    let (params, exec, meta) = loaded;
    let corpus = match read_source(argv) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let frac: f64 = argv.value("--heldout-frac").and_then(|v| v.parse().ok()).unwrap_or(0.1);
    let cut = ((corpus.len() as f64) * (1.0 - frac)) as usize;
    let held = &corpus[cut..];
    let shift = argv.value("--eval-every").and_then(|v| v.parse().ok()).unwrap_or(WEVAL_DEFAULT_SHIFT);
    let h1 = crate::vbytes::h1_unigram(held);
    // §3.4 V-B routing: a VB savefile (exec.vb from section [10]) is evaluated through the
    // VB forward walk, with the FIXED matrices rebuilt from the persisted seed chain and a
    // zero-init S carried across the ticks (the standalone §6.2 protocol form; the training
    // path interleaves instead, like eval::eval_slice_tick does for V-A).
    let ticks = if exec.vb || exec.s_q.len() == params.nh * params.nh {
        let fixed = crate::vb::VbFixed::fixed_new(params.nh, meta.seed_chain);
        crate::vb::heldout_protocol_vb(&params, &fixed, held, shift, h1)
    } else {
        crate::eval::heldout_protocol(&params, held, shift, h1)
    };
    for t in ticks {
        println!("tick {} CE {:.6} (H1 {:+.6})", t.tick, t.ce, t.delta1);
    }
    0
}

fn cmd_gates(argv: &Argv) -> i32 {
    // §3.4 V-B scope: train/gen/eval only (documented) — the gates refusals keep the
    // "--variant vb" string greppable.
    if argv.value("--variant").as_deref() == Some("vb") {
        eprintln!("--variant vb: not supported by gates/damage (V-B scope: train/gen/eval)");
        return 1;
    }
    // Annex C scope (D-A14): track flags are a TRAIN-session concept — gates/damage run
    // full-engine A/Bs (P2/P4) or eval-protocol probes (P0) on the DEFAULT engine; a
    // track flag has no read here.
    if ["--track-eprop", "--track-force", "--track-decoll"].iter().any(|f| argv.present(f)) {
        eprintln!("--track-: Annex C learning tracks are unavailable for gates/damage (train-session scope: train only)");
        return 1;
    }
    // wave H2 (§5.4/D-VY-1): --young-matter is a TRAIN-session concept (a growth/
    // matter law of the streaming loop) — gates/damage run full-engine A/Bs on the
    // DEFAULT (flag-free) engine; the flag has no read here (the track-flag precedent).
    if argv.present("--young-matter") {
        eprintln!("--young-matter: unavailable for gates/damage (§5.4 age-differentiated matter is a train-session concept: train only)");
        return 1;
    }
    let cfg = match build_cfg(argv) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let corpus = match read_source(argv) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let gate = argv.value("--gate").unwrap_or_else(|| "p2".to_string());
    let cut = ((corpus.len() as f64) * 0.9) as usize;
    let (corr, held) = corpus.split_at(cut);
    match gate.as_str() {
        "p0" => {
            // §6.4 P0 (BLK-4): two INDEPENDENT evaluations of the ACTUAL deterministic
            // fixture through the crate's eval protocol path (engine-grade forward walk on
            // a small fixture; independent RNG instances reseeded identically), compared
            // bit-exactly (f32::to_bits, machine-summed tables only).
            // Fixture: an 8 KiB slice of the corpus (budget-friendly; deterministic). It
            // MUST extend past the §6.2 global 2^12 burn-in — with the old 2 KiB fixture
            // every tick CE was burn-in NaN and the row was a guaranteed vacuous PASS (D2).
            let take = 8192usize.min(corr.len().saturating_sub(1));
            let fix = corr[..take].to_vec();
            let eval_shift = 7u32; // W_eval = 128 B/tick ⇒ 64 ticks; ticks past byte 2^12 carry real CE bits
            let run_once = || -> (Vec<f32>, f64, f64) {
                // build a fresh engine (own RNG chain), train a tiny warm window through the
                // crate's TRAINING path, then run the held-out eval protocol on the fixture
                let mut c2 = crate::train::TrainCfg {
                    nh: 24,
                    slab: 8,
                    rung: crate::matter::Rung::R0,
                    eval_shift,
                    eta_core: 1e-3,
                    ..TrainCfg::default()
                };
                c2.seed = cfg.seed; // the gate's fixed seed (a seed change changes the trace)
                c2.max_tokens = take.saturating_sub(1) as u64; // consume the fixture online
                c2.state_rung_auto = false; // P0 is an eval-reproducibility probe, not R_gate
                // eval on the fixture itself: the "held-out" slice is the same bytes (the
                // probe checks BIT-reproducibility of the protocol, not generalization)
                let (_, p, _e) = crate::train::train_stream(&c2, &fix, &fix, true);
                let ticks = crate::eval::heldout_protocol(&p, &fix, eval_shift, 0.0)
                    .into_iter()
                    .map(|t| t.ce)
                    .collect::<Vec<f32>>();
                (ticks, 0.0, 0.0)
            };
            let (ticks1, _h1a, _h2a) = run_once();
            let (ticks2, _h1b, _h2b) = run_once();
            // D2 guard (this defect class must never silently return): at least one compared
            // tick must be non-NaN in BOTH arms, else the row is NaN==NaN vacuity — exit 3
            // with an explicit message instead of a guaranteed-pass P0 row.
            let nonvacuous = ticks1.iter().zip(ticks2.iter()).any(|(a, b)| !a.is_nan() && !b.is_nan());
            if !nonvacuous {
                eprintln!("vacuous P0: no compared tick is non-NaN in both arms (fixture ≤ 2^12 burn-in — enlarge the fixture)");
                return 3;
            }
            let real_pairs = ticks1
                .iter()
                .zip(ticks2.iter())
                .filter(|(a, b)| !a.is_nan() && !b.is_nan())
                .count();
            println!("P0 non-NaN tick pairs compared: {real_pairs}/{}", ticks1.len());
            // reference lines: H1/H2 of the gate corpus (present in output, §6.4 P0)
            let h1 = crate::vbytes::h1_unigram(held);
            let h2 = crate::vbytes::h2_bigram(held);
            let row = crate::gates::p0_diagnostics(&ticks1, &ticks2, h1, h2);
            println!("P0: {} | {}", if row.pass { "PASS" } else { "FAIL" }, row.detail);
            // the P0 row must be able to FAIL if the arms diverge (self-check on bit-identity)
            let _ = &ticks1;
            0
        }
        "p2" => {
            // §6.4 P2 (BLK-3): REAL probe — two independent training runs differing only in
            // the writeback rule; online CE = mean online CE over the final 4 eval ticks
            // (BLK-10 instrument); stuck fractions = measured changed-code fraction of the
            // writeback sweep over the streamed window (the gate can FAIL).
            let res = crate::train::p2_ab(&cfg, corr, held);
            let row = crate::gates::p2_sr_vs_rn(
                res.online_sr,
                res.online_rn,
                res.stuck_frac_sr,
                res.stuck_frac_rn,
            );
            println!("P2: {} | {}", if row.pass { "PASS" } else { "FAIL" }, row.detail);
            0
        }
        "p3" => {
            // §6.4 P3 (wave G2 revival, task.md gap #7): the full gate row — (i) sustained
            // escape, (iii) the measured-VRAM-peak arm (honestly NOT-DECIDABLE on this
            // harness: §A.3's buffer-usage query is "not exposed today — it is not a P3
            // VRAM peak"; the computed table + the ±2 % band are PUBLISHED instead, never
            // substituted), (iv) the measured wall-time/byte row (the CPU §3.5 seam's
            // MEASUREMENT via the real training walk on the caller's stream). A failed
            // gate is reported as failed (§A.1; the exit stays 0 — the gate row is the
            // report).
            // The escape + wall inputs come from a REAL driver run on the caller's
            // stream (the same fixture discipline the p2 arm executes): cfg consumed
            // unchanged (the gate is a REPORT row, never re-thresholded post hoc).
            let (rep, _p, _e) = crate::train::train_stream(&cfg, corr, held, true);
            let (_, data) = crate::cost::cost_rows(
                cfg.nh,
                cfg.rung,
                cfg.slab,
                cfg.eval_shift,
                rep.cost_measured.as_ref(),
            );
            // (iv): the measured wall-time/byte row, rendered (the measured rows of the
            // run's own COST block; the wall + tokens/s rows carry "measured …").
            let wall_report = rep
                .cost_rows
                .iter()
                .find(|(n, _)| n == "wall-time/byte")
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| "unavailable (no wall seam on this route)".to_string());
            // (iii): the wave-K opt-in measurement (D-K-2): when the verb was
            // invoked with --vram-sample (or the TEEN6_VRAM_SAMPLE=1 env), the
            // run MEASURED the delta peak via the out-of-band fdinfo session and
            // passes Some(peak) — the (iii) row consumes a real measurement with
            // a measured band verdict; the DEFAULT (flag-less/knob-absent) stays
            // None — the honest NOT-DECIDABLE arm (D-G2f), byte-identical (D-K-5).
            let opt_in_vram_gates = argv.present("--vram-sample")
                || matches!(
                    std::env::var(crate::vram_probe::ENV_VRAM_SAMPLE).ok().as_deref(),
                    Some("1")
                );
            let vram_measured_p3: Option<u64> = if opt_in_vram_gates {
                crate::vram_probe::measured_engine_session_flag(cfg.nh, cfg.slab, true).0
            } else {
                None // (iii): no measured peak on this harness — the honest arm (D-G2f)
            };
            let row = crate::gates::p3_backbone(
                rep.escaped_sustained,
                vram_measured_p3,
                data.computed_vram,
                true,
                &wall_report,
            );
            // D-K-2's disclosure: when the measurement exists, print the additive
            // measured row too (the same row the vram verb prints) — the verdict
            // is the gate row's own numbers, never a duplication of a computed row.
            if let Some(peak) = vram_measured_p3 {
                println!("{}", crate::vram_probe::measured_row(peak, data.computed_vram));
            }
            println!("P3: {} | {}", if row.pass { "PASS" } else { "FAIL" }, row.detail);
            // publish the computed VRAM row + band explicitly (§6.4 (iii) "VRAM tables
            // published"): the cost block's VRAM row (computed + band + the honest
            // un-measured-peak reason).
            if let Some((_, v)) = rep.cost_rows.iter().find(|(n, _)| n == "VRAM") {
                println!("P3 cost VRAM: {v}");
            }
            if let Some((_, v)) = rep.cost_rows.iter().find(|(n, _)| n == "MFLOPs/byte") {
                println!("P3 cost MFLOPs/byte: {v}");
            }
            0
        }
        "p4" => {
            // §6.4 P4 (wave C): the trained benches behind (i)/(ii) + the (iii) P4-H
            // comparator, all on the caller's stream. A tripping gate is a report (§A.1:
            // exit 0 + row emitted); P4-H keeps its (sr, rn) signature (p4_h = the (iii)
            // runner, now on the trained bench).
            let (sr, rn) = crate::damage::p4_h(&cfg, held);
            let (ri, rii, rh) = crate::damage::p4_report(&cfg, corr, held);
            for row in [ri, rii, rh] {
                println!("P4: {} | {}", if row.pass { "PASS" } else { "FAIL" }, row.detail);
            }
            let row = crate::gates::p4_hypothesis_h(sr, rn);
            println!("P4-H: {} | {}", if row.pass { "PASS" } else { "FAIL" }, row.detail);
            0
        }
        _ => {
            eprintln!("unknown gate '{gate}' (p0|p2|p3|p4)");
            1
        }
    }
}

fn cmd_damage(argv: &Argv) -> i32 {
    // §3.4 V-B scope: train/gen/eval only (documented; same refusal law as cmd_gates).
    if argv.value("--variant").as_deref() == Some("vb") {
        eprintln!("--variant vb: not supported by gates/damage (V-B scope: train/gen/eval)");
        return 1;
    }
    // Annex C scope (D-A14): the gates/damage track refusal (train-session scope).
    if ["--track-eprop", "--track-force", "--track-decoll"].iter().any(|f| argv.present(f)) {
        eprintln!("--track-: Annex C learning tracks are unavailable for gates/damage (train-session scope: train only)");
        return 1;
    }
    // wave H2 (§5.4/D-VY-1): --young-matter is a TRAIN-session concept (the gates/
    // damage track-flag precedent; the streaming-loop law has no read here).
    if argv.present("--young-matter") {
        eprintln!("--young-matter: unavailable for gates/damage (§5.4 age-differentiated matter is a train-session concept: train only)");
        return 1;
    }
    let cfg = match build_cfg(argv) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let corpus = match read_source(argv) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let cut = ((corpus.len() as f64) * 0.9) as usize;
    let (corr, held) = corpus.split_at(cut);
    // Wave C: the bench now TRAINS on the caller's stream (train = corr, the cut corpus;
    // the events walk the held tail = seed_stream; cmd_damage stays CPU-only per §3.4/§A.1).
    let results = crate::damage::damage_benchmark(&cfg, corr, held);
    println!("damage benchmark (spike nats | tau_rec tokens | learning) per class/p%");
    for r in results {
        let tau = match r.tau_rec {
            Some(t) => t.to_string(),
            None => format!(">{}", 1usize << 17),
        };
        println!("  {:?} p={}% spike={:.6} tau_rec={} learn={}", r.class, r.p_pct, r.spike, tau, r.learning_on);
    }
    // ---- the §6.3 replay F(d) protocol (wave C task.md: "wire ReplayStore/forgetting_curve
    // as the F(d) driver"). The store fills over the TRAINED window (the cadence needs
    // stream ≥ 1,024 bytes and the 64-segment reach ≥ 66·cadence bytes — at the §6.2 default
    // W_eval = 2^14 the 64 marks need ≥ 66·16·2^14 tokens; a smaller --eval-every k or a
    // longer stream fills the store further; the F table rows are bounded by the stream and
    // disclosed per row by the "N/64" population count).
    let rr = crate::damage::replay_curve(&cfg, corr);
    let cad = crate::gates::ReplayStore::sample_cadence_tokens(cfg.eval_shift);
    println!(
        "replay: segs={} cadence={} tokens/W_eval-16-ticks orig_mean(learn-on)={:.6} orig_mean(learn-off)={:.6}",
        rr.store.segs.len(),
        cad,
        rr.orig_mean,
        rr.orig_mean_off
    );
    let mut ladder = vec!["d=0".to_string()];
    for &d in crate::gates::REPLAY_D_LADDER.iter() {
        ladder.push(format!("d=2^{}", d.trailing_zeros()));
    }
    for (i, name) in ladder.iter().enumerate() {
        let (avg, pop) = match (rr.f_on.get(i), rr.populated.get(i)) {
            (Some(Some(v)), Some(&n)) => (format!("{v:+.6}"), n),
            (Some(None), _) => ("n/a".to_string(), 0usize),
            _ => ("n/a".to_string(), 0usize),
        };
        let avg_off = match rr.f_off.get(i) {
            Some(Some(v)) => format!("{v:+.6}"),
            _ => "n/a".to_string(),
        };
        println!("  F({name:5}) = {avg:+} (learn-on) | {avg_off:+} (learn-off) | segs measured: {}/{:?}", pop, rr.populated);
    }
    0
}

/// §6.4 P5 research harness (wave I): `p5-compare` — arm M (the shipped structural law)
/// vs arm F (fixed-size) over the SAME token stream, seed and token budget. NOT a gate
/// (P5 runs are explicitly not gated, §6.4); the D-VY-12 registered residual, BUILT.
/// Knob laws are D-P5-2 (defaults pinned) and the routes are D-P5-3 (loud exit-1
/// refusals; CPU V-A only). The run log of each arm carries the comparison section
/// (M into the returned log's stdout render; the honesty row for arm F is ALWAYS set).
fn cmd_p5_compare(argv: &Argv) -> i32 {
    // ---- D-P5-2: the pinned-defaults header (ALWAYS the first print of the verb, before
    // any flag work — the re-run reproducibility law and the §A.1 logged-priority echo).
    eprintln!("p5-compare defaults: --tokens 65536 --seed 7 --config first (D-P5-2; pinned for re-run reproducibility)");
    // ---- D-P5-3 (the route/scope refusals; the annexc/D-VY-11 loud-refusal family).
    // These are KNOWN flags in the vocabulary (the audit consumes them cleanly) whose
    // consumption is REFUSED — the documented-contract-refusal precedent (gates/damage
    // --track-* refusals), never a silent swallow.
    if argv.value("--backend").as_deref() == Some("gpu") {
        eprintln!("--backend gpu: REFUSED — the p5-compare harness is CPU V-A only (GPU_PORT_CONTRACT §5 scope; D-P5-3)");
        return 1;
    }
    if let Some(v) = argv.value("--backend") {
        if v != "cpu" {
            eprintln!("--backend: value must be cpu (the p5-compare harness is CPU V-A only; D-P5-3)");
            return 1;
        }
    }
    if argv.value("--variant").is_some() {
        eprintln!("--variant: REFUSED on p5-compare — the V-B route cannot carry the mitosis arm (V-B is the R0-only posture, §3.4; the harness is CPU V-A only; D-P5-3)");
        return 1;
    }
    for f in ["--track-eprop", "--track-force", "--track-decoll", "--track-decoll-adamax"] {
        if argv.present(f) {
            eprintln!("'{f}': REFUSED on p5-compare — the Annex-C learning tracks are train-session scope (D-A14; the harness arms are the plain §3.5 stream; D-P5-3)");
            return 1;
        }
    }
    if argv.present("--young-matter") {
        eprintln!("{}", crate::p5::young_matter_refusal_line());
        return 1;
    }
    if argv.value("--gates").is_some() || argv.value("--damage").is_some() {
        eprintln!("--gates/--damage: REFUSED on p5-compare — the gate/damage verbs are separate surfaces; the harness composes nothing (D-P5-3)");
        return 1;
    }
    // ---- the savefile law (D-P5-3): the research harness is ephemeral — no --save,
    // no --load, no --save-every. Refused loudly rather than silently ignored.
    if argv.value("--save").is_some() {
        eprintln!("--save: REFUSED on p5-compare — the research harness is ephemeral (no savefile tail of its own; the D-P5-3 interpretation: run `train` for a persisted run)");
        return 1;
    }
    if argv.value("--load").is_some() {
        eprintln!("--load: REFUSED on p5-compare — the research harness is ephemeral and runs COLD arms over the caller's stream (a warm resume would compare an undefined posture; D-P5-3)");
        return 1;
    }
    if argv.present("--save-every") {
        eprintln!("--save-every: REFUSED on p5-compare — the research harness is ephemeral (D-P5-3)");
        return 1;
    }
    // the harness's own pinned posture (D-P5-2): BOTH arms carry the SAME seed, the
    // INTERIM θ pair (no calibrated θ — the harness is not gated), the V-A spine.
    // --tokens 65536, --seed 7, --config first. The preset echo prints BEFORE the
    // stream read (the §A.1 logged-priority ordering the G1 preset pin established).
    let tokens: u64 = match argv.value("--tokens") {
        Some(v) => match v.parse::<u64>() {
            Ok(n) if n >= 128 => n, // at least ONE structural tick (T_evo = 128)
            Ok(_) => {
                eprintln!("--tokens: must be ≥ 128 (at least one T_evo structural tick must fit for arm M's cadence)");
                return 1;
            }
            Err(_) => {
                eprintln!("--tokens: must be an unsigned integer");
                return 1;
            }
        },
        None => 65_536, // THE PINNED DEFAULT (D-P5-2)
    };
    let seed: u64 = match argv.value("--seed") {
        Some(v) => match v.parse::<u64>() {
            Ok(s) => s,
            Err(_) => {
                eprintln!("--seed: must be an unsigned 64-bit integer");
                return 1;
            }
        },
        None => 7, // THE PINNED DEFAULT (D-P5-2)
    };
    // the preset (default "first") applies to BOTH arms (D-P5-2; the D-G1 law: topology
    // + eval fields ONLY — never the LR pair); optional per-field overrides ride after.
    let preset = argv.value("--config").unwrap_or_else(|| "first".to_string());
    if !matches!(preset.as_str(), "first" | "mid" | "max") {
        eprintln!("--config: value must be first|mid|max (the §7 preset rows; the default here is 'first', D-P5-2) — got '{preset}'");
        return 1;
    }
    // the arm cfg: the §7 preset row + the CLI-priority per-field overrides (the D-G1
    // mapping order; the DEFAULT TrainCfg is already the `first` row, D-G1) + the
    // pinned harness posture (the interim θ pair, the CPU V-A route; D-P5-2).
    let mut cfg = crate::train::TrainCfg {
        nh: 512,
        slab: 64,
        eval_shift: 14,
        warmup: 65_536,
        ..crate::train::TrainCfg::default()
    };
    match preset.as_str() {
        "mid" => {
            cfg.nh = 1024;
            cfg.slab = 64;
            cfg.eval_shift = 15;
            cfg.warmup = 131_072;
        }
        "max" => {
            cfg.nh = 8192;
            cfg.slab = 128;
            cfg.eval_shift = 16;
            cfg.warmup = 262_144;
        }
        _ => {} // "first": the defaults ARE the row (D-G1)
    }
    if let Some(v) = argv.value("--hidden") {
        let nh = match v.parse::<usize>() {
            Ok(n) => n,
            Err(_) => {
                eprintln!("--hidden: must be an unsigned integer");
                return 1;
            }
        };
        if nh == 0 {
            eprintln!("--hidden: must be ≥ 1");
            return 1;
        }
        cfg.nh = nh;
    }
    if let Some(v) = argv.value("--slab") {
        cfg.slab = match v.parse::<usize>() {
            Ok(s) => s,
            Err(_) => {
                eprintln!("--slab: must be an unsigned integer");
                return 1;
            }
        };
    }
    if let Some(v) = argv.value("--eval-every") {
        cfg.eval_shift = match v.parse::<u32>() {
            Ok(k) => k,
            Err(_) => {
                eprintln!("--eval-every: must be an unsigned integer");
                return 1;
            }
        };
    }
    eprintln!(
        "p5-compare preset {preset}: nh={} slab={} W_eval=2^{} warmup={} (applied to BOTH arms; topology+eval only, never the LR pair — D-P5-2/D-G1)",
        cfg.nh, cfg.slab, cfg.eval_shift, cfg.warmup
    );
    // ---- the stream (AFTER the header/preset echoes — the §A.1 logged-CLI ordering).
    let corpus = match read_source(argv) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("I/O error reading --source ({e})");
            return e;
        }
    };
    if corpus.len() < 4096 {
        eprintln!("p5-compare: corpus too small (<4 KiB; the §6.2 burn-in floor the eval law shares with every training route)");
        return 1;
    }
    if let Some(v) = argv.value("--warmup") {
        let w = match v.parse::<u64>() {
            Ok(w) => w,
            Err(_) => {
                eprintln!("--warmup: must be an unsigned integer");
                return 1;
            }
        };
        if w == 0 {
            eprintln!("--warmup: must be ≥ 1 tokens (a 0 warmup would disable the §5.2 trigger-1 guard)");
            return 1;
        }
        cfg.warmup = w;
    }
    if let Some(v) = argv.value("--cooldown-tokens") {
        let c = match v.parse::<i64>() {
            Ok(c) => c,
            Err(_) => {
                eprintln!("--cooldown-tokens: must be a signed integer (tokens)");
                return 1;
            }
        };
        if c < 0 {
            eprintln!("--cooldown-tokens: must be ≥ 0");
            return 1;
        }
        cfg.cooldown_tokens = c;
    }
    if let Some(v) = argv.value("--age-min") {
        let a = match v.parse::<u32>() {
            Ok(a) => a,
            Err(_) => {
                eprintln!("--age-min: must be an unsigned integer");
                return 1;
            }
        };
        if a == 0 {
            eprintln!("--age-min: must be ≥ 1");
            return 1;
        }
        cfg.age_min = a;
    }
    if let Some(v) = argv.value("--k-split") {
        let k = match v.parse::<usize>() {
            Ok(k) => k,
            Err(_) => {
                eprintln!("--k-split: must be an unsigned integer");
                return 1;
            }
        };
        if k == 0 {
            eprintln!("--k-split: must be ≥ 1");
            return 1;
        }
        cfg.k_split = k;
    }
    if let Some(v) = argv.value("--k-prune") {
        let k = match v.parse::<usize>() {
            Ok(k) => k,
            Err(_) => {
                eprintln!("--k-prune: must be an unsigned integer");
                return 1;
            }
        };
        if k == 0 {
            eprintln!("--k-prune: must be ≥ 1");
            return 1;
        }
        cfg.k_prune = k;
    }
    let heldout_frac: f64 = argv
        .value("--heldout-frac")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.1);
    if !(heldout_frac >= 0.0 && heldout_frac < 1.0) {
        eprintln!("--heldout-frac: must be in [0, 1)");
        return 1;
    }
    // the harness's own pinned posture (D-P5-2): BOTH arms carry the SAME seed, the
    // INTERIM θ pair (no calibrated θ — the harness is not gated), the V-A spine.
    cfg.seed = seed;
    cfg.max_tokens = tokens;
    // ---- the carve (the standard §6.2 law, cmd_train's shape): the held-out tail.
    let cut = ((corpus.len() as f64) * (1.0 - heldout_frac)) as usize;
    let (corr, held) = corpus.split_at(cut);
    // ---- run the arms (D-P5-1) + render (the comparison table, stdout).
    let (m, f) = crate::p5::run_arms(&cfg, corr, held);
    print!("{}", crate::p5::render(&m, &f));
    // the arm honesty row into stderr as the run-log-style record (the harness's
    // log surface; the stdout rows are the comparison table).
    eprintln!("{}", crate::p5::ARM_F_HONESTY_ROW);
    0
}

fn cmd_vram(argv: &Argv) -> i32 {
    // ---- wave K (D-K-5): the DEFAULT path is byte-identical to the pre-wave-K
    // verb (the D-G2e cost block); the measured session exists ONLY behind the
    // opt-in flag + the env knob (either is sufficient; the flag is the CLI form,
    // the knob the test-facing form — both documented in BUILD_NOTES §wave-K).
    let opt_in = argv.present("--vram-sample")
        || matches!(std::env::var(crate::vram_probe::ENV_VRAM_SAMPLE).ok().as_deref(), Some("1"));
    let nh = argv.value("--hidden").and_then(|v| v.parse().ok()).unwrap_or(NH_DEFAULT);
    let slab = argv.value("--slab").and_then(|v| v.parse().ok()).unwrap_or(SLAB_DEFAULT);
    println!("params = {}", crate::model::param_count(nh));
    println!("strict total (config #1 table) = {} B", crate::model::vram_table_bytes(nh, slab, crate::matter::Rung::R0, WEVAL_DEFAULT_SHIFT, false));
    // ---- wave G2 (D-G2e): the §6.5 COST ACCOUNTING block (additive; paper §8 row set —
    // bytes/param (storage, Q-matter), bytes/param (data), MFLOPs/byte, wall-time/byte,
    // VRAM). The vram verb is the cost surface that does NOT ride a training run, so the
    // measured-sense rows here are the HONEST UN-MEASURED disclosures (a training run's
    // measured rows live in its train-report COST block, D-G2e; law 7: never a fabricated
    // number): the storage/MFLOPs/VRAM rows are spec-pinned/computed and always exact.
    let (rows, _data) = crate::cost::cost_rows(nh, crate::matter::Rung::R0, slab, WEVAL_DEFAULT_SHIFT, None);
    for (name, value) in rows {
        println!("cost {name}: {value}");
    }
    // ---- wave K (D-K-2/D-K-4): the MEASURED session (opt-in only; the default
    // path above is untouched and byte-identical — D-K-5). The brief's additive
    // line format, exactly; the honest-unavailable line replaces it when the
    // host/run produced no measurement (D-K-1: never a fake pass).
    if opt_in {
        let computed = crate::model::vram_table_bytes(nh, slab, crate::matter::Rung::R0, WEVAL_DEFAULT_SHIFT, false);
        let (peak, reason) = crate::vram_probe::measured_engine_session_flag(nh, slab, true);
        match peak {
            Some(p) => println!("{}", crate::vram_probe::measured_row(p, computed)),
            None => {
                let why = reason.unwrap_or_else(|| "the measured session produced no reading (D-K-1)".to_string());
                println!("vram measured peak delta = UNAVAILABLE ({why})");
            }
        }
    }
    0
}

/// keepalive for the unused import (documented: Φ lives in crate::u; CLI doesn't need it).
#[allow(unused)]
fn _p() -> f64 {
    h_phi_unused()
}
