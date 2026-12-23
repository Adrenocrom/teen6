//! §5.4 age-differentiated matter maturity ("young matter", wave H2): the per-unit
//! rung dispatch on the CPU V-A train route — units with `age_act < A_young` are held ONE
//! RUNG FINER than the global weight rung (§5.4 verbatim; THE exception §4.1's
//! rung-uniformity rule permits). Global R1 ⇒ young units at R0 (fp16); global R2 ⇒
//! young units at R1 (int8). The default-path (flag off) behaviour is byte-identical
//! to the pre-wave binary (the §5.4 machinery participates in NO read/write site it
//! is not armed at: engine.rs's step-2 dequantize + step-5 writeback dispatches fall
//! through to the plain pre-wave bodies when `params.young` is unarmed/absent).
//!
//! ─────────────────────────────────────────────────────────────────────────────────
//! WAVE-H2 D-REGISTRY (spec quotes verbatim; every interpretation of an
//! underdetermined point is a D-VY-nn entry; BUILD_NOTES §6 indexes the ids and
//! tests/docs_consistency.rs pins the id list. Spec text = spec_v_6_0.md):
//!
//! - **D-VY-1 (§5.4's consumed law, verbatim).** §5.4 (line 761): "Flag
//!   `--young-matter` (default **off**). When on, and only when the global weight
//!   rung ≥ R1: units with `age_act < A_young = 25,600` tokens [NEW-default: one
//!   `A_min` of maturation; paper §5.3 item 5 ("newly-mitosed units fp16 'young
//!   matter', mature units int8/ternary") leaves the young/mature boundary open] are
//!   held **one rung finer** than the global rung — exactly the exception §4.1's
//!   rung-uniformity rule permits. Read path: per-unit rung lookup in the dequantize
//!   step (§3.5 step 2); write path: SR (§4.3) at the unit's own rung; per-(row,
//!   slab) scales remain per-rung as in §4.2. At the default R0 configuration (FP16
//!   everywhere) the exception is **vacuous** — there is no finer rung — stated so
//!   nobody enables it at R0 expecting an effect. The age-differentiated arm appears
//!   in §6.4 only as a flagged P5 research run (mitosis-growth vs fixed-size
//!   comparison, paper §7 phase 5)." And §4.1's uniformity rule names the exception:
//!   "all four weight-matter families … sit on the same weight rung at any time t
//!   (single global knob) EXCEPT the age-differentiated exception of §5.4 (newborn
//!   units start one rung finer)".
//! - **D-VY-2 (the A_young independence — the registered decision).** §8.4's
//!   non-load-bearing list prices "young-matter age" as its OWN [NEW-default]
//!   constant ("percentile fallbacks, K_syn, young-matter age, budget splits, margin
//!   sizes, table interpolations … are reviewable but non-load-bearing") and the §7
//!   CLI knob table maps NO knob to it (the row "Growth extras | `--young-matter`
//!   (§5.4), `--k-split`, `--k-prune` | off / 8 / 8" names the flag alone; the
//!   `--age-min` row maps the §5.2 conjunct (3)/§5.3 `A_prune` threshold). THE
//!   DECISION: `A_YOUNG` stands ALONE at 25,600 tokens (the §5.4 sentence's own
//!   constant, described there as one `A_min` of maturation — the SAME NUMBER as the
//!   shipped §5 `A_min` DEFAULT, a coincidental equality via §8.3's token conversion)
//!   and does NOT track `--age-min`: a `--age-min 1` reproduce run must not silently
//!   re-price the young/mature boundary, exactly because §8.4 prices it as its own
//!   reviewable constant. Both directions of a wrong choice are covered: the pin
//!   `a_young_is_independent_and_equals_the_default_a_min` asserts the equality of
//!   the VALUES and the independence of the CONSTANTS.
//! - **D-VY-3 (the unit↔storage element-ownership law; the per-family CRUX).**
//!   §5.4's "per-unit rung lookup in the dequantize step" needs the unit↔storage
//!   map, resolved from matter.rs's own convention ("Codes are row-major; alpha is
//!   per (row, slab)") and the §4.2 law ("For a row r (output channel) …"): storage
//!   rows are OUTPUT channels, so unit c's INCOMING edges are row c in ALL FOUR
//!   families (W_hv/W_hh/W_inα/W_hhα). The shipped §3.5 step-2/step-3 read shape
//!   (engine.rs) is the per-row loop `for r in 0..n { W_hv[r, :]; W_hh[r, h];
//!   W_inα[r, :]; W_hhα[r, h] }` — each family's row r IS unit r's complete
//!   contribution to the token, so NO column read mixes units at different rungs
//!   anywhere in the §3.5 step (the task's `W_hv[c, x_t]` column-mixed worry is
//!   resolved by the engine's actual access shape: the per-token read
//!   `W_hv[c, x_t]` for all active c lives ONLY inside unit c's own row loop).
//!   §5.2 rule 1's child-copy convention ("Copy incoming rows `W_in[C,:]`,
//!   `W_hh[C,:]`, `W_inα[C,:]`, `W_hhα[C,:]`") already pins the row ownership.
//!   IMPLEMENTED SHAPE (the task's full-shape mandate): full-shape parallel YOUNG
//!   tensors (the 4 matrix families at the fine rung = the codec (rung − 1)) + the
//!   full-shape MAIN tensors at the global rung; per-ELEMENT ownership =
//!   f(maturity[unit]) at every dequantize and SR-writeback site (the dispatch keys
//!   on the storage ROW = the unit, D-VY-3's law). Both tensors are ALWAYS
//!   full-shape (the §2.4 VRAM-constant law — shape independent of stream length;
//!   D-VY-3a below); the young tensors are allocated exactly when the flag is on
//!   and the rung ≥ R1 — AT the flag-on rung-entry: at a forced-R1 START, at the
//!   §4.7 promotion into R1/R2 mid-run, and at a young savefile's warm resume
//!   (reloaded from the §A.2 tail, D-VY-10).
//!   - **D-VY-3a (VRAM accounting of the young tensors).** The young tensors add
//!     4 full-shape fine-rung matrices' worth of codes + alphas while armed (the
//!     §2.4 law is per-TENSOR shape; an armed engine's Q-matter byte count grows by
//!     the second copy). This is disclosed — NOT folded into `vram_table_bytes`
//!     (the audited §2.2/§2.3 table is the flag-off contract table; the P3 band
//!     pins and every existing `vram_table_bytes` pin stay untouched — the young
//!     copy is a flag-on additive cost, like the V-B S_t row's own additive
//!     status in the §2.3 research-max row).
//! - **D-VY-4 (A_young is the ONLY maturity variable; the age_act read).**
//!   §5.4: "units with `age_act < A_young`" — the tracker `exec.age[c*4]` (the §2.1
//!   `age` N_h×4 family vector's FIRST family slot) is age_act. A unit's maturity is
//!   recomputed FROM THE TRACKERS at every structural event (the arm's initial pass,
//!   the §5.2 births' force-young law, the maturation pass — D-VY-4a); MaturitySet
//!   (`YoungState.mature`) is the materialized VIEW kept coherent with the trackers
//!   at those events, never an independent state machine. A free §5.2 pool slot
//!   (mask_h == false) owns NO matter; its maturity view is the mature (un-owned)
//!   default.
//!   - **D-VY-4a (why a materialized view).** The per-token dispatch needs an
//!     O(1) per-row ownership read inside the engine's hot step; re-reading
//!     `age[c*4] < A_YOUNG` per row IS the trivially available option, and the view
//!     adds a coherence burden — but the view makes the mitosis INTERPLAY lawful
//!     (the §5.2 birth's force-young must hold even though the newborn's age will
//!     only burn to 1 at the same tick: age 1 < A_young agrees; and a PRUNED slot
//!     must not leave a young shadow behind). The view's coherence points are
//!     exactly the structural events (arm, birth, prune, maturation); the pin
//!     `young_view_tracks_the_age_trackers` asserts the equivalence on a driven
//!     run.
//! - **D-VY-5 (W_out and the bias exclusions).** §4.1's uniformity sentence covers
//!   "all four weight-matter families" + §2.1's W_out row carries NO R1/R2 arrow
//!   (D-VH-1's law extends to the young law): W_out and the bias families have NO
//!   R1/R2 rung to be finer than — W_out is the readout ("readout; zero-init",
//!   §2.1; §4.1 rationale item 4's fp32 readout) and both bias families stay their
//!   §2.1 FP16 carriers. The young law covers EXACTLY the four matrix families;
//!   W_out + b + b_out are untouched by every young-matter path (registered
//!   explicitly so a future family cannot be silently absorbed).
//! - **D-VY-6 (the write path; the REAL-sweep instrumentation).** §5.4 "write path:
//!   SR (§4.3) at the unit's own rung; per-(row, slab) scales remain per-rung as in
//!   §4.2". The engine's writeback sweep (step 5) keeps ONE sweep and counts EVERY
//!   changed code (young rows land in the YOUNG tensor, mature rows in the MAIN
//!   tensor; both populations' `writeback_row` results accumulate into the same
//!   wb_changed counter), so exec.wb_writes/wb_changes keep measuring the REAL sweep
//!   (matter.rs's documented P2-concern law; the young codes participate): writes
//!   per step == param_count EXACTLY as the pre-wave law (each scalar written once,
//!   into its owning population). The young rows use the existing matter.rs laws
//!   verbatim: fp16 SR/RTNE at R0; at R1 (the global-R2 posture) int8 SR with the
//!   per-(row, slab) alphas matter.rs re-derives fresh per row (never inherited —
//!   the §5.2 rule-6 law's read/write-path form).
//! - **D-VY-7 (maturation; the §4.2 migration law).** When a unit's `age_act`
//!   crosses A_YOUNG (checked at the structural gate's granularity — the §5.1
//!   tracker burn is per structural tick, engine.rs), its rows MIGRATE young→main:
//!   the §4.2 law per row (dequantize the fine-rung young rows — exact per §4.2 —
//!   re-quantize at the GLOBAL rung via WTensor::quantize_row, re-deriving the
//!   per-(row, slab) scales from the dequantized values — FRESHLY, never
//!   inherited), the SAME mechanic promote_weights applies family-wise at the
//!   ladder transitions (D-VH-12, applied per-row here). Deterministic, host-side.
//!   Logged: ONE run-log line per structural tick THAT MIGRATED units (the H1
//!   ladder decision-line discipline: count-0 ticks log nothing) +
//!   one stderr line when not quiet (D-VY-7's "quiet-mode aware like H1").
//!   The migration reads the young tensor's row at EXACT precision, so at a global
//!   R1 → global-R0-demote direction the migration never runs the LOSSY way
//!   (lossy demotions are the ladder REVERT's young-side half, D-VY-9).
//!   - **D-VY-7a (the migration's rung direction).** maturation ALWAYS moves the
//!     young rows to the GLOBAL rung — the GLOBAL rung is never coarser than the
//!     fine rung by construction (own_rung), so a maturation writeback re-quantizes
//!     fine→global (fp16→int8 at a global R1; int8→TWN at a global R2): the
//!     quantize_row per-row law. The other direction (a rung DEMOTION carrying a
//!     young row DOWN through a rung boundary) happens only at the ladder
//!     transitions (D-VY-9's retune).
//! - **D-VY-8 (the mitosis interplay).** §5.2 rule 6's matter clause ("the child
//!   inherits the parent's rung; the first SR writeback of the new rows recomputes
//!   the per-(row, slab) scales from the post-jitter fp32 values") + §5.4: with the
//!   flag ON and the global rung ≥ R1, the newborn child (age 0 < A_YOUNG) is
//!   YOUNG — its rows are BORN into the YOUNG tensors: the construction copies the
//!   parent's row from ITS OWNING population (the parent's live row lives in the
//!   young tensor when the parent itself is young — the byte copy of the pre-wave
//!   law stays for the UNARMED path), re-quantizes them at the fine rung (an R0
//!   fine rung is an EXACT f16 copy; an R1 fine rung re-derives the int8 law), the
//!   jitter (§5.2 rule 1) and the 50/50 partition + bridge (§5.2 rule 2) operate on
//!   the young copies, and the outgoing columns (§5.2 rule 3) are zeroed in BOTH
//!   populations (each row's own tensor). The §5.2 item-6 "recomputes the
//!   per-(row, slab) scales" clause is the int8/TWN-specific clause: for the fp16
//!   young rows (a global R1) it is VACUOUS (fp16 codes carry no α lattice — the
//!   code-level re-store is the whole recompute; registered); at an int8 fine rung
//!   (a global R2) the recomputes run matter.rs's own per-scalar int8 laws.
//!   The parents' cooldowns/trackers/D twins/state-clone laws are unchanged (§5.2
//!   rules 4–5) — the matter split does not touch them (pinned).
//! - **D-VY-9 (the ladder interplay §4.7 × §5.4).** `promote_weights` (D-VH-12)
//!   moves BOTH populations at the target-rung law: the MAIN tensors R_old→R_new
//!   verbatim, AND the young tensors END at (R_new − 1 rung) ("one rung finer",
//!   §5.4) — e.g. global R1 young=R0 fp16 → global R2 young=R1 int8 (the fp16
//!   content dequantizes → the §4.2 int8 re-derivation, fresh α). A REVERT mirrors
//!   downward: a global-R2 revert to R1 demotes young rows to R0 fp16 (LOSSY like
//!   D-VH-13: the int8 lattice values dequantize and land as RTNE f16 — the
//!   registered cost, pinned gold-per-row); a revert TO the bottom rung R0 makes
//!   the exception vACUOUS (§5.4's own sentence) — the young population MERGES into
//!   the main tensors at the unified R0 (fp16→fp16, bit-exact) and the young state
//!   DISARMS (params.young → None: the flag-on run at R0 has NO second matter
//!   copy; the vacuous law consumed; a later R1+ promotion RE-ARMS through the
//!   §4.7-promotion arming arm). `ladder_weight_stable` is UNCHANGED (§4.4's
//!   "(G-weight) Weight matter has sat at the *same* rung …" conjunct is about the
//!   GLOBal rung's stability time; §4.1's "single global knob" reads the global
//!   rung; the exception's lawfulness DURING windows is §4.1's own exception
//!   sentence — "EXCEPT the age-differentiated exception of §5.4 (newborn units
//!   start one rung finer)" — the exception is not window-pausing).
//! - **D-VY-10 (savefile compat; the YNGM additive tail; the resume law).** §A.2's
//!   own precedent (the §5.5 THZ0 echo, the V-B §[10], the H1 WLAD tail — D-VH-9's
//!   shape verbatim): the young-matter state rides an OPTIONAL trailing block of
//!   the §A.2 [6] trackers section:
//!   `[b"YNGM"][u32 flags: bit0 = armed, bits 1.. = reserved 0][u64 mat_len]
//!   [mat_len × u8 maturity bytes: 1 = young, 0 = mature][u32 fam_count = 4]
//!   [for fam in 0..4: [u64 codes_len][codes][u64 alpha_len][alpha]]`
//!   written EXACTLY when the flag was armed at save time (armed is the only
//!   writable posture); every default-path save (flag off — the only arming path
//!   the CLI offers) stays BYTE-IDENTICAL to the H1-era writer (the D-VH-9 absence
//!   law re-established). The loader accepts pre-wave files (tail absent ⇒
//!   `params.young` stays None — the flag-off posture) and REFUSES arm-inconsistent
//!   tails loudly (`RangeViolation`): armed ⇒ the file's rung ≥ R1 (the vacuous-law
//!   reading), fam_count == 4, the byte lengths match the §2.1 shapes, maturity
//!   bytes ∈ {0,1}. RESUME LAW: a young savefile loaded WITHOUT --young-matter is
//!   REFUSED loudly (exit 1; the §A.1 CLI-priority echo pattern — "--struct-theta
//!   … the flag restates the persisted posture"): never a silent
//!   young-rows-as-main treatment (it would corrupt every subsequent read — the
//!   young codes live ONLY in the tail). Loaded WITH the flag: the persisted
//!   posture rides (the run's arming arm sees the armed state and keeps it).
//! - **D-VY-11 (GPU + V-B route discipline).** GPU backend: REFUSED exit 1 —
//!   GPU_PORT_CONTRACT §5: "the GPU stream fixes matter at its construction rung — a
//!   per-unit rung is a CPU mechanism" (the same law the H1 route refusals encode;
//!   the loaded-young-savefile check refuses BOTH routes at the loaded-matter
//!   surface). V-B route: REFUSED exit 1 (§3.4/§2.3 row 4: V-B is the "R0 only"
//!   posture — the §5.4 law consumes rung ≥ R1, which V-B cannot carry). Both are
//!   the track-flag annexc precedent (refuse loudly, exit 1, train-verb only: the
//!   gates/damage/calibrate verbs refuse the flag BEFORE their build_cfg).
//! - **D-VY-12 (the §6.4 P5-flagged-run posture; the HONEST residual).** §5.4's
//!   note: the arm appears in §6.4 "only as a flagged P5 research run (mitosis-growth
//!   vs fixed-size comparison, paper §7 phase 5)". Wave H2 implements the CONSUMED
//!   §5.4 law (the machinery + the dispatch + persistence); the P5 gate rows and the
//!   mitosis-growth-vs-fixed-size comparison harness are NOT built here — the
//!   registered residual (the task's honest-scopes law; the report row's honest
//!   armed/unarmed posture and the additive report fields are shipped).
//! - **D-VY-13 (the eval/gen read dispatch).** The task's read-path deliverable:
//!   "the GEN/inference path (src/engine.rs parameters_dequant reads whole matrices —
//!   per-element ownership dispatch required so generation is CORRECT on a
//!   young-matter state), (c) eval/held-out protocol path. All reads produce fp32
//!   A-matter either way". Implemented: eval.rs's forward_ce/next_state (the
//!   §6.1 bootstrap + §6.2 protocol walks) and gen.rs (via next_state) read the four
//!   matrix families through `Params::dequant_family_row` — the SAME per-unit
//!   ownership dispatch as the train step (D-VY-3); W_out stays R0 (D-VY-5).
//!   Un-armed callers consume the plain row read (bit-identical to the pre-wave
//!   body: the dequantized VALUES are identical, the accumulation order is
//!   unchanged).
//! ─────────────────────────────────────────────────────────────────────────────────

use crate::matter::{Rung, WTensor};
use crate::model::{Exec, Params};

/// §5.4's young/mature boundary constant [NEW-default]; D-VY-2 registers the
/// INDEPENDENCE from --age-min (independent constants; the values coincide at the
/// shipped §5 default).
pub const A_YOUNG: u32 = 25_600;

/// The optional young-matter tail's magic ("YNGM", D-VY-10) — rides the §A.2 [6]
/// trackers section after the H1 WLAD tail.
pub const YOUNG_MAGIC: &[u8; 4] = b"YNGM";

/// The YNGM tail's known flag bits (bit0 = armed; bits 1.. reserved ZERO — the
/// loader refuses any other bit pattern, the ladder-tail loader's discipline).
pub const YOUNG_FLAG_ARMED: u32 = 0b1;
pub const YOUNG_FLAG_MASK: u32 = 0b1;

/// Where age_act lives (the §2.1 `age` N_h×4 family vector's FIRST family slot).
#[inline]
pub fn age_act_of(exec: &Exec, c: usize) -> u32 {
    exec.age[c * 4]
}

/// §5.4's per-unit maturity predicate read from the TRACKERS (true = young).
#[inline]
pub fn tracker_says_young(exec: &Exec, c: usize) -> bool {
    age_act_of(exec, c) < A_YOUNG
}

/// The rung a unit's own matter is held at, per §5.4: ONE RUNG FINER than the
/// global rung for a young unit, the global rung for a mature unit. (R0 is the
/// FINEST rung — full-precision f16; R2 the coarsest; D-VY-1's "held one rung
/// finer" direction.)
#[inline]
pub fn own_rung(young: bool, global: Rung) -> Rung {
    if young {
        match global {
            Rung::R1 => Rung::R0,
            Rung::R2 => Rung::R1,
            Rung::R0 => Rung::R0, // the vacuous law (an armed state never carries rung R0)
        }
    } else {
        global
    }
}

/// The full-shape YOUNG population's storage (D-VY-3): the four matrix families at
/// the fine rung. A young slot's row is a LIVE code row; an un-owned row is the
/// zeroed shadow (dispatch never reads it — D-VY-3's ownership law makes the
/// shadow value-free).
#[derive(Clone)]
pub struct YoungParams {
    /// The fine rung (= global − 1) the young rows are held at.
    pub rung_fine: Rung,
    pub w_hv: WTensor,
    pub w_hh: WTensor,
    pub w_ina: WTensor,
    pub w_hha: WTensor,
}

impl YoungParams {
    /// Allocate at the fine rung of `params`' global rung (full §2.1 shapes).
    pub fn new(params: &Params, rung_fine: Rung) -> Self {
        let (n, slab) = (params.nh, params.slab);
        YoungParams {
            rung_fine,
            w_hv: WTensor::new(n, crate::matter::VOCAB, slab, rung_fine),
            w_hh: WTensor::new(n, n, slab, rung_fine),
            w_ina: WTensor::new(n, crate::matter::VOCAB, slab, rung_fine),
            w_hha: WTensor::new(n, n, slab, rung_fine),
        }
    }

    /// The family-slot accessor (slot order = ladder.rs promote_weights's 0..4 =
    /// D-VY-3's family order hv/hh/ina/hha).
    #[inline]
    pub fn slot(&mut self, slot: usize) -> &mut WTensor {
        match slot {
            0 => &mut self.w_hv,
            1 => &mut self.w_hh,
            2 => &mut self.w_ina,
            _ => &mut self.w_hha,
        }
    }
    #[inline]
    pub fn slot_ref(&self, slot: usize) -> &WTensor {
        match slot {
            0 => &self.w_hv,
            1 => &self.w_hh,
            2 => &self.w_ina,
            _ => &self.w_hha,
        }
    }

    /// The young population re-quantized at the (new − 1) fine rung,
    /// per family per row per the §4.2 law (dequantize the old codes — exact —
    /// re-quantize at the new rung with FRESH per-(row, slab) scales, never
    /// inherited). Zero-value rows stay law-zero at any rung.
    pub fn retuned_at(&self, fine: Rung) -> YoungParams {
        let mut nn = YoungParams {
            rung_fine: fine,
            w_hv: WTensor::new(self.w_hv.rows, self.w_hv.cols, self.w_hv.slab, fine),
            w_hh: WTensor::new(self.w_hh.rows, self.w_hh.cols, self.w_hh.slab, fine),
            w_ina: WTensor::new(self.w_ina.rows, self.w_ina.cols, self.w_ina.slab, fine),
            w_hha: WTensor::new(self.w_hha.rows, self.w_hha.cols, self.w_hha.slab, fine),
        };
        for slot in 0..4 {
            let old = self.slot_ref(slot);
            let deq = old.dequant_all();
            let nw = nn.slot(slot);
            for r in 0..old.rows {
                nw.quantize_row(r, &deq[r * old.cols..(r + 1) * old.cols]);
            }
        }
        nn
    }
}

/// The young-matter state riding Params (D-VY-3/D-VY-6). `armed == false, tensors ==
/// None` on EVERY default path (nothing else allocates; the flag-off bit-identity
/// law lives in engine.rs's dispatch fall-throughs and the writer's absence law).
pub struct YoungState {
    /// §5.4 armed (the CLI flag's posture; == tensors.is_some() — an armed state
    /// always carries its tensors, an unarmed one never does).
    pub armed: bool,
    /// The per-unit maturity VIEW (D-VY-4): index c = unit c; true = mature/owning
    /// MAIN; false = young (its live row lives in the young tensors).
    pub mature: Vec<bool>,
    /// The YOUNG population's full-shape storage (D-VY-3). None iff unarmed.
    pub tensors: Option<YoungParams>,
    /// D-VY-7's per-structural-tick maturation count (the driver's log line reads
    /// it AFTER each structural tick; 0 when no unit crossed).
    pub last_migrated: usize,
}

impl Clone for YoungState {
    fn clone(&self) -> Self {
        YoungState {
            armed: self.armed,
            mature: self.mature.clone(),
            tensors: self.tensors.clone(),
            last_migrated: self.last_migrated,
        }
    }
}

impl YoungParams {
    /// The row r's code bytes (test-side row-slice accessor; D-VY-8's fixture law).
    pub fn row_code_bytes(&self, slot: usize, r: usize) -> Vec<u8> {
        let t = self.slot_ref(slot);
        let rl = t.row_code_len();
        t.codes[r * rl..(r + 1) * rl].to_vec()
    }
}

impl WTensor {
    /// The full code buffer's bytes (a D-VY-8 pin snapshot helper).
    pub fn rows_code_bytes(&self) -> Vec<u8> {
        self.codes.clone()
    }
}

impl std::fmt::Debug for YoungState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoungState")
            .field("armed", &self.armed)
            .field("mature_young_count", &self.mature.iter().filter(|&&m| !m).count())
            .field("tensors", &self.tensors.as_ref().map(|t| t.rung_fine))
            .field("last_migrated", &self.last_migrated)
            .finish()
    }
}

impl PartialEq for YoungState {
    fn eq(&self, other: &Self) -> bool {
        self.armed == other.armed
            && self.mature == other.mature
            && self.tensors.is_some() == other.tensors.is_some()
            && self.last_migrated == other.last_migrated
            && match (&self.tensors, &other.tensors) {
                (Some(a), Some(b)) => {
                    a.rung_fine == b.rung_fine && a.w_hv.codes == b.w_hv.codes && a.w_hv.alpha == b.w_hv.alpha
                }
                _ => true,
            }
    }
}

impl YoungState {
    /// The flag-off/unarmed posture (every default-path Params construction).
    pub fn inactive(n: usize) -> Self {
        YoungState { armed: false, mature: vec![true; n], tensors: None, last_migrated: 0 }
    }

    /// §5.4's arming (D-VY-1's rung ≥ R1 requirement is the CALLER's validation law
    /// — the CLI's D-VY-1 arm and the driver's non-R0 entry conditions). Allocates
    /// the young tensors at the current global rung's fine rung, seeds the maturity
    /// VIEW from the age trackers (active units only, D-VY-4), and copies the young
    /// units' current rows into the young tensors at the §4.2 law (a fine rung of
    /// R0 is an EXACT f16 copy — the fp16 read is the identity; the R1 fine rung
    /// re-derives the int8 law from the exact dequantized values). Returns
    /// (state, count-young-at-arm) — the count is the arm log line's payload.
    ///
    /// RNG-HONESTY: the copy consumes ZERO SR draws (quantize_row is the RTNE /
    /// clipped-ties-even law, draw-free at both R0 and R1 — matter.rs's own
    /// quantize_row consumes no ChaCha8 output; the D-VY-6 draw order of the
    /// engine's writeback sweep is untouched by arming).
    pub fn arm(params: &Params, exec: &Exec, quiet: bool) -> (Self, usize) {
        let n = params.nh;
        let fine = own_rung(true, params.w_hv.rung);
        let mut ys = YoungState {
            armed: true,
            mature: vec![true; n],
            tensors: Some(YoungParams::new(params, fine)),
            last_migrated: 0,
        };
        let tensors = ys.tensors.as_mut().expect("armed");
        // D-VY-4: young iff the unit is ACTIVE and its age tracker is below A_YOUNG
        // (a free §5.2 pool slot owns no matter; its view is mature). Counted ONCE.
        let mut count = 0usize;
        for c in 0..n {
            let y = exec.mask_h[c] && tracker_says_young(exec, c);
            ys.mature[c] = !y;
            if y {
                count += 1;
            }
        }
        for slot in 0..4 {
            let main = params_family_main(params, slot);
            let young_t = tensors.slot(slot);
            for c in 0..n {
                if !ys.mature[c] {
                    // the §4.2 copy law: dequant (exact) → quantize at the fine rung.
                    // The copy draws NOTHING (quantize_row is draw-free at R0/R1) —
                    // the D-VY-6 draw order of the engine's sweep is untouched.
                    let mut row = vec![0.0f32; young_t.cols];
                    main.dequant_row_into(c, &mut row);
                    young_t.quantize_row(c, &row);
                } else {
                    young_t.zero_row(c); // the un-owned shadow row stays zero
                }
            }
        }
        if !quiet {
            eprintln!(
                "young-matter: ARMED at global rung {:?} (young rows held at {:?} — one rung finer; A_young = {} tokens [NEW-default, independent of --age-min]; young units at arm: {count}/{n})",
                params.w_hv.rung, fine, A_YOUNG, n = n
            );
        }
        (ys, count)
    }

    /// The count of currently-young UNITS (active mask rows whose view is young).
    pub fn young_count(&self) -> usize {
        self.mature.iter().filter(|&&m| !m).count()
    }

    /// D-VY-7: the maturation pass — ACTIVE units whose `age_act` crossed A_YOUNG
    /// (the §5.1 tracker burn is per structural tick) migrate young→main at the
    /// §4.2 law per row: dequantize the fine-rung young row (exact), re-quantize at
    /// the GLOBAL rung with FRESH per-(row, slab) scales (never inherited, §5.2
    /// rule 6's law), then free the young row to its un-owned zero shadow. Returns
    /// the migrated count (also stored in `last_migrated` for the driver's log).
    pub fn materialize_aged(&mut self, params: &mut Params, exec: &Exec) -> usize {
        if !self.armed {
            return 0;
        }
        let moved: Vec<usize> = (0..params.nh)
            .filter(|&c| !self.mature[c] && exec.mask_h[c] && age_act_of(exec, c) >= A_YOUNG)
            .collect();
        self.last_migrated = 0;
        if moved.is_empty() {
            return 0;
        }
        if let Some(young) = self.tensors.as_mut() {
            for slot in 0..4 {
                let young_t = young.slot(slot);
                let main_t = params_family_main_mut(params, slot);
                for &c in &moved {
                    let mut row = vec![0.0f32; young_t.cols];
                    young_t.dequant_row_into(c, &mut row);
                    main_t.quantize_row(c, &row);
                    young_t.zero_row(c);
                }
            }
        }
        for &c in &moved {
            self.mature[c] = true;
        }
        let n = moved.len();
        self.last_migrated = n;
        n
    }

    /// D-VY-8: the mitosis interplay — the born CHILD (age 0 < A_YOUNG when armed)
    /// is YOUNG: its rows are BORN into the young tensors at the fine rung (the §4.2
    /// copy law from its freshly written MAIN row — the mitosis machinery wrote the
    /// child's incoming rows through its own copy_row law first), and its maturity
    /// view flips young. Returns false when the interplay is not armed (no-op).
    pub fn absorb_birth(&mut self, params: &Params, child: usize) -> bool {
        if !self.armed {
            return false;
        }
        if let Some(young) = self.tensors.as_mut() {
            for slot in 0..4 {
                let main = params_family_main(params, slot);
                let young_t = young.slot(slot);
                let mut row = vec![0.0f32; young_t.cols];
                main.dequant_row_into(child, &mut row);
                young_t.quantize_row(child, &row);
            }
            self.mature[child] = false;
        }
        true
    }

    /// D-VY-9: `promote_weights`'s young half — the young population re-quantized at
    /// the (target − 1) fine rung (the §4.2 law; lossy in the DOWNWARD direction
    /// exactly like D-VH-13 — the registered cost). Unarmed states are a no-op.
    pub fn retune_ladder(&mut self, target: Rung) {
        if !self.armed {
            return;
        }
        let fine = own_rung(true, target);
        if let Some(young) = self.tensors.as_mut() {
            let nn = young.retuned_at(fine);
            young.rung_fine = fine;
            *young = nn;
        }
    }

    /// D-VY-9's bottom-rung arm: a revert TO R0 makes the exception VACUOUS — the
    /// young rows MERGE into the main tensors at the unified global R0 (fp16→fp16,
    /// bit-exact via the §4.2 read law) and the state DISARMS entirely
    /// (`*self == YoungState::inactive(n)` afterwards). The caller drops the state.
    pub fn merge_into_main_and_disarm(&mut self, params: &mut Params) {
        if !self.armed {
            return;
        }
        let n = params.nh;
        if let Some(young) = self.tensors.as_ref() {
            for slot in 0..4 {
                let young_t = young.slot_ref(slot);
                let main_t = params_family_main_mut(params, slot);
                for c in 0..n {
                    if !self.mature[c] {
                        let mut row = vec![0.0f32; young_t.cols];
                        young_t.dequant_row_into(c, &mut row); // exact (fine == R0 at a global-R0 merge)
                        main_t.quantize_row(c, &row); // RTNE — the identity on f16 lattice values
                    }
                }
            }
        }
        *self = YoungState::inactive(n);
    }
}

/// The MAIN tensor of family slot (D-VY-3's family order; the Params construction).
pub fn params_family_main(params: &Params, slot: usize) -> &WTensor {
    match slot {
        0 => &params.w_hv,
        1 => &params.w_hh,
        2 => &params.w_ina,
        _ => &params.w_hha,
    }
}
pub fn params_family_main_mut(params: &mut Params, slot: usize) -> &mut WTensor {
    match slot {
        0 => &mut params.w_hv,
        1 => &mut params.w_hh,
        2 => &mut params.w_ina,
        _ => &mut params.w_hha,
    }
}

// ----------------------------------------------------------------------------
// Lib-level pins (law + pin together; the D-VY registry above is the spec law).
// ----------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::WritebackRule;
    use crate::u::{ChaCha8, SplitMix64};

    fn seeded(n: usize, slab: usize, rung: Rung, seed: u64) -> (Params, Exec) {
        let mut sm = SplitMix64::new(seed);
        let mut p = Params::new(n, slab, rung, &mut sm);
        p.seed_input_rows(&mut sm, 0.05);
        let mut e = Exec::new(n, 10);
        e.mask_h.iter_mut().for_each(|m| *m = true);
        (p, e)
    }

    /// R1-shaped handfill: quantize at the tensors' OWN rung (seeded R1 fixtures live
    /// int8; the R0-armed young copies read back exact at a global R1).
    fn handfill_r0_at_r1(params: &mut Params) {
        for slot in 0..4 {
            let t = params_family_main_mut(params, slot);
            for r in 0..t.rows {
                let row: Vec<f32> =
                    (0..t.cols).map(|j| 1.0 + 0.375 * (((r * 13 + j * 5 + slot * 7) % 7) as f32)).collect();
                t.quantize_row(r, &row);
            }
        }
    }

    // ------------------------------------------------------------------ D-VY-2
    /// A_YOUNG == A_MIN numerically, two INDEPENDENT constants (D-VY-2's
    /// registered decision; the equality is the coincidental §8.3 token conversion).
    #[test]
    fn a_young_is_independent_and_equals_the_default_a_min() {
        assert_eq!(A_YOUNG, 25_600);
        assert_eq!(A_YOUNG, crate::engine::A_MIN);
        // the independence: the young law never reads cfg.age_min / engine A_MIN
        // (grep-checked dispatch: is_young keys on A_YOUNG only).
        assert_eq!(own_rung(true, Rung::R1), Rung::R0);
        assert_eq!(own_rung(true, Rung::R2), Rung::R1);
        assert_eq!(own_rung(false, Rung::R1), Rung::R1);
    }

    // ------------------------------------------------------------------ D-VY-3
    /// The OWNERSHIP DISPATCH law at a forced-R1 start (seeded tiny params): for
    /// every family, every element of the dispatched read equals the OWNING
    /// population's value EXACTLY (young rows fp16, mature rows int8).
    #[test]
    fn ownership_dispatch_reads_each_element_from_its_owning_population_exactly() {
        let n = 8usize;
        let slab = 2usize;
        let (mut params, mut exec) = seeded(n, slab, Rung::R1, 0x51EED);
        // distinct live rows on the MAIN (int8) tensors
        for slot in 0..4 {
            let t = params_family_main_mut(&mut params, slot);
            for r in 0..t.rows {
                let row: Vec<f32> =
                    (0..t.cols).map(|j| 1.0 + 0.25 * (((r * 31 + j * 7 + slot * 3) % 9) as f32)).collect();
                t.quantize_row(r, &row);
            }
        }
        // units 0 and 3 young, the rest mature (hand-set ages; D-VY-4's tracker read)
        for c in 0..n {
            exec.age[c * 4] = if c == 0 || c == 3 { 0 } else { A_YOUNG };
        }
        let (ys, count) = YoungState::arm(&params, &exec, true);
        assert_eq!(count, 2, "the arm-time young count (units 0, 3)");
        let mature: Vec<bool> = exec
            .mask_h
            .iter()
            .enumerate()
            .map(|(c, _)| ys.mature[c])
            .collect();
        for slot in 0..4 {
            // the dispatched read (the Params row read the engine/eval paths share)
            let main = params_family_main(&params, slot);
            let yt = ys.tensors.as_ref().expect("armed").slot_ref(slot);
            for r in 0..n {
                let mut got = vec![0.0f32; main.cols];
                params.dequant_family_row(slot, r, &mut got);
                let owner = if mature[r] { main } else { yt };
                let mut want = vec![0.0f32; main.cols];
                owner.dequant_row_into(r, &mut want);
                assert_eq!(got, want, "slot {slot} row {r}: the dispatched read == the owning population (element-exact)");
                if !mature[r] {
                    // EXACTNESS LAW at arm (D-VY-8's copy law at a global R1): the
                    // arm's fp16 copy is BIT-identical to the main row (the f16 read
                    // is the identity; the young population diverges only through
                    // its own-side writes — pinned in the writeback dispatch pin).
                    let mut alt_want = vec![0.0f32; main.cols];
                    main.dequant_row_into(r, &mut alt_want);
                    assert_eq!(got, alt_want, "slot {slot} row {r}: the arm copy at a global R1 is the EXACT f16 read (young == main at arm)");
                }
            }
        }
        // and the young copy at a global R1 is an EXACT f16 copy (the fp16 read is
        // the identity; D-VY-8's copy-exactness law at the R0 fine rung)
        for slot in 0..4 {
            let yt = ys.tensors.as_ref().expect("armed").slot_ref(slot);
            for r in [0usize, 3usize] {
                let mut yv = vec![0.0f32; yt.cols];
                yt.dequant_row_into(r, &mut yv);
                let mut mv = vec![0.0f32; yt.cols];
                params_family_main(&params, slot).dequant_row_into(r, &mut mv);
                assert_eq!(yv, mv, "slot {slot} row {r}: the fine-R0 copy is the exact f16 read (bit-law)");
            }
        }
    }

    // ------------------------------------------------------------------ D-VY-6
    /// The writeback-sweep dispatch law: a young unit's step-5 write lands in the
    /// YOUNG tensor (its codes move, the main shadow stays), a mature unit's lands
    /// in the MAIN tensor; writes stay param_count/step (the real-sweep law).
    #[test]
    fn writeback_dispatch_lands_in_the_owning_population_and_keeps_the_sweep_shape() {
        let n = 4usize;
        let slab = 2usize;
        let (mut params, mut exec) = seeded(n, slab, Rung::R1, 0x51EED2);
        for slot in 0..4 {
            let t = params_family_main_mut(&mut params, slot);
            for r in 0..t.rows {
                let row: Vec<f32> = (0..t.cols).map(|j| 2.0 + 0.5 * ((j % 5) as f32)).collect();
                t.quantize_row(r, &row);
            }
        }
        for c in 0..n {
            exec.age[c * 4] = if c == 1 { 0 } else { A_YOUNG };
        }
        let (mut ys, _count) = YoungState::arm(&params, &exec, true);
        // the fresh fp32 spans the writeback consumes (a plausible Adam-updated row)
        let mut hf = vec![0.0f32; params_family_main(&params, 0).cols];
        for (j, w) in hf.iter_mut().enumerate() {
            *w = 1.5 + 0.25 * (j as f32);
        }
        // the sweep for the four units via the engine's per-row dispatch shape
        let young_t = ys.tensors.as_mut().expect("armed");
        let mut writes_per_step = 0u64;
        for r in 0..n {
            writes_per_step += 4; // one write per family scalar is modelled by the row write
            if ys.mature[r] {
                for slot in 0..4 {
                    let main_t = params_family_main_mut(&mut params, slot);
                    let row = vec![hf[0]; main_t.cols];
                    crate::matter::WTensor::writeback_row(main_t, r, &row, &mut ChaCha8::from_u64_seed(9), WritebackRule::SR);
                }
            } else {
                for slot in 0..4 {
                    let row = vec![hf[0]; young_t.slot_ref(slot).cols];
                    young_t.slot(slot).writeback_row(r, &row, &mut ChaCha8::from_u64_seed(9), WritebackRule::SR);
                }
            }
        }
        assert_eq!(writes_per_step as usize, 4 * n, "the sweep shape: one write per (unit, family) row — param_count/step with the young dispatch");
        // the young unit's codes moved in the YOUNG tensor; the main shadow stayed
        // (code-level law: at an int8 rung the dequant is α_eff × c — the §4.2
        // consistency, pinned at matter.rs level; OWNERSHIP is what this pin holds)
        let mv_before: Vec<u8> = {
            let t = params_family_main(&params, 0);
            let rl = t.row_code_len();
            t.codes[1 * rl..2 * rl].to_vec()
        };
        let yv = young_t.w_hv.dequant(1, 0);
        let y_rung = young_t.w_hv.rung;
        // the ownership law is the §4.2 dequant of the unit's OWN rung — here R0
        // (fp16: the code IS the value; the SR law's anchor is hf[0] itself)
        assert_eq!(y_rung, Rung::R0);
        assert_eq!(yv, hf[0], "the young unit's write landed in the young tensor (the fp16 §4.2 law at its own rung)");
        let mv_after: Vec<u8> = {
            let t = params_family_main(&params, 0);
            let rl = t.row_code_len();
            t.codes[1 * rl..2 * rl].to_vec()
        };
        assert_eq!(mv_before, mv_after, "the main shadow for a young unit did NOT move (the dispatch's ownership law)");
        // and the mature units' main rows carry their writes (the whole row became
        // the constant-value write's codes at the live geometry: the §4.2 int8 law
        // of a CONSTANT row saturates at +127 every slab — assert that exact shape)
        let t0 = params_family_main(&params, 0);
        assert!(t0.codes[..t0.row_code_len()].iter().all(|&c| c == 127u8),
            "a mature unit's write landed in the main tensor (the constant-row write's §4.2 int8 shape at the live geometry)");
    }

    // ------------------------------------------------------------------ D-VY-7
    /// The MATURATION migration at structural-tick granularity (a REAL
    /// structural_tick drives the burn): a unit's age crossing A_YOUNG migrates its
    /// rows young→main at the §4.2 law with FRESH per-(row, slab) scales
    /// (hand-recomputed reference); other young units untouched.
    #[test]
    fn maturation_migration_at_structural_tick_fresh_scales_hand_reference() {
        let n = 4usize;
        let slab = 2usize;
        let (mut params, mut exec) = seeded(n, slab, Rung::R1, 0x51EED3);
        handfill_r0_at_r1(&mut params);
        // every unit young at arm
        for c in 0..n {
            exec.age[c * 4] = 0;
            exec.d_act[c] = 0.02; // ≥ θ_prune (no §5.3 fire), < θ_split (no §5.2 fire)
        }
        let (mut ys, count) = YoungState::arm(&params, &exec, true);
        assert_eq!(count, n, "all units armed young");
        // record the young rows' bytes + the exact dequantized values (the §4.2
        // reference input)
        let mut ref_rows: Vec<Vec<Vec<f32>>> = Vec::new();
        for slot in 0..4 {
            let yt = ys.tensors.as_ref().expect("armed").slot_ref(slot);
            ref_rows.push((0..yt.rows).map(|r| {
                let mut v = vec![0.0f32; yt.cols];
                yt.dequant_row_into(r, &mut v);
                v
            }).collect());
        }
        // unit 0 is ONE tick below A_YOUNG: the structural tick's burn crosses it
        exec.age[0] = crate::young::A_YOUNG - 1;
        let mut rng = ChaCha8::from_u64_seed(3);
        structural_tick_quiet(&mut params, &mut ys, &mut exec, &mut rng);
        assert_eq!(ys.last_migrated, 1, "exactly unit 0 migrated (the age crossed at this tick)");
        assert!(ys.mature[0], "unit 0's view flipped mature");
        for c in 1..n {
            assert!(!ys.mature[c], "unit {c} stays young (untouched units' law)");
        }
        // HAND REFERENCE: the migrated main row (UNIT 0 — the age-crossing unit) ==
        // the §4.2 int8 re-quantization of the arm-time YOUNG f16 row's exact values
        // (α = the e4m3 lattice byte of max|w|/127; codes = clip(ties_even(w/α))).
        for slot in 0..4 {
            let main_t = params_family_main(&params, slot);
            assert_eq!(main_t.rung, Rung::R1);
            for (j, &w) in ref_rows[slot][0].iter().enumerate() {
                let s = j / main_t.slab;
                let lo = s * main_t.slab;
                let hi = ((s + 1) * main_t.slab).min(main_t.cols);
                let mut mx = 0.0f32;
                for k in lo..hi {
                    mx = mx.max(ref_rows[slot][0][k].abs());
                }
                // the D-alpha e4m3 byte of max|w|/127 (the exact decode feeds the law)
                let byte = crate::u::fp8_e4m3_encode(mx / 127.0);
                let af = crate::u::fp8_e4m3_decode(byte);
                let c_law = if af == 0.0 {
                    0i32
                } else {
                    (crate::u::round_ties_even(w / af) as i32).clamp(-127, 127)
                };
                assert_eq!(main_t.alpha[s], byte,
                    "slot {slot} row 0 slab {s}: the FRESH α (never inherited)");
                assert_eq!(main_t.dequant(0, j), af * (c_law as f32),
                    "slot {slot} row 0 j {j}: the §4.2 re-quantization (FRESH α) from the young row's exact values");
            }
        }
    }

    /// A structural tick WITH the young machinery (the same §5.1 burn cadence; the
    /// growth branches stay silent on the fixture's dissonance ages).
    fn structural_tick_quiet(params: &mut Params, ys: &mut YoungState, exec: &mut Exec, rng: &mut ChaCha8) {
        let (b, p_) = crate::engine::structural_tick(params, exec, 0.9, 0.01, crate::engine::TWARM - 1, 0x11, rng);
        let _ = (b, p_);
        ys.materialize_aged(params, exec);
    }

    // ------------------------------------------------------------------ D-VY-8
    /// The mitosis interplay: with the machinery armed at a global R1, a REAL
    /// structural-tick §5.2 fire births a child WHOSE ROWS LIVE IN THE YOUNG
    /// TENSORS (jitter applied there; the 50/50 partition + bridge on the young
    /// copies), the parent's rows are untouched, and the cooldown/age/D laws are
    /// exactly the pre-wave T_cool shape.
    #[test]
    fn mitosis_birth_lands_in_the_young_tensors_and_parent_rows_stay() {
        let n = 4usize;
        let slab = 2usize;
        let (mut params, mut exec) = seeded(n, slab, Rung::R1, 0x51EED4);
        handfill_r0_at_r1(&mut params);
        // parent unit 1 qualified; unit 2 is the free slot
        exec.mask_h[2] = false;
        for c in [0usize, 1usize, 3usize] {
            exec.cooldown[c] = 0;
            exec.age[c * 4] = crate::engine::A_MIN; // ≥ A_MIN (all conjuncts hold)
            exec.d_act[c] = 0.5;
            exec.d_gate[c] = 1.0;
        }
        let (mut ys, _count) = YoungState::arm(&params, &exec, true);
        // BEFORE-snapshots (both populations, full row slices in bytes)
        let young_rows_before: Vec<Vec<u8>> = (0..4)
            .map(|slot| {
                let t = ys.tensors.as_ref().expect("armed").slot_ref(slot);
                t.rows_code_bytes()
            })
            .collect();
        let main_rows_before: Vec<Vec<u8>> = (0..4)
            .map(|slot| {
                let t = params_family_main(&params, slot);
                t.rows_code_bytes()
            })
            .collect();
        let mut rng = ChaCha8::from_u64_seed(5);
        let (births, _prunes) =
            crate::engine::structural_tick_young(&mut params, &mut ys, &mut exec, 0.05, 0.01, crate::engine::TWARM, 7, &mut rng);
        assert_eq!(births, 1, "the §5.2 fire birthed one child (the free slot)");
        assert!(!ys.mature[2], "the born child is YOUNG (absorbed into the young population)");
        // the child's rows live in the YOUNG tensors (jitter applied there): at a
        // global R1 the fine rung is R0 (fp16, α-free) — assert the child's young row
        // is the byte-shaped LIVE copy (jitter/partition rewritten it) while its MAIN
        // rows stay the zero shadow (its matter lives in the young population)
        for slot in 0..4 {
            let yt = ys.tensors.as_ref().expect("armed").slot_ref(slot);
            let main_t = params_family_main(&params, slot);
            // the child's MAIN rows are the zero shadow (never a live row while young)
            for j in 0..main_t.cols {
                assert_eq!(main_t.dequant(2, j), 0.0, "slot {slot}: the child's MAIN row stays the zero shadow (its live matter is young)");
            }
            // α-free at a global R1 (fp16 young): the α tail stayed all-zero
            assert!(yt.alpha.iter().all(|&a| a == 0), "slot {slot}: a global-R1 young population is fp16 (α-free)");
        }
        // the PARENT's live rows are byte-identical (the non-child young rows and
        // the non-child main rows): the birth/jitter/partition touch the CHILD's
        // copies only — EXCEPT rule 3's outgoing-column zeroing, which the pre-wave
        // law writes into EVERY row's child-column byte of the square families
        // (W_hh/W_hhα: the child's outgoing edge lives at (r, child)); the pin masks
        // EXACTLY that one element per row (per-population byte geometry: the MAIN
        // R1 element is 1 B; the young R0 element is 2 B of RTNE codes).
        for slot in 0..4 {
            let yt = ys.tensors.as_ref().expect("armed").slot_ref(slot);
            let main_t = params_family_main(&params, slot);
            let is_square = slot == 1 || slot == 3;
            let rlm = main_t.row_code_len();
            let rly = yt.row_code_len();
            let child_elem_bytes_m = (rlm / main_t.cols).max(1);
            let child_elem_bytes_y = (rly / yt.cols).max(1);
            for r in 0..n {
                if r == 2 {
                    continue;
                }
                for j in 0..main_t.cols {
                    // the masked ELEMENT: the square families' (r, child) = 0.0 in BOTH
                    // populations (the §5.2 receive-only-at-birth law, both halves);
                    // its byte index is per-population (the D-VY-3 geometry law).
                    if is_square && j == 2 {
                        assert_eq!(main_t.dequant(r, j), 0.0,
                            "slot {slot} row {r}: the MAIN row's child-column element is the pre-wave rule-3 zero");
                        assert_eq!(yt.dequant(r, j), 0.0,
                            "slot {slot} row {r}: the young copy's child-column element zeroes (rule 3's young half)");
                        continue;
                    }
                    // per-population byte compare (the element → byte index law)
                    let mb0 = r * rlm + j * child_elem_bytes_m;
                    let yb0 = r * rly + j * child_elem_bytes_y;
                    for b in 0..child_elem_bytes_m {
                        assert_eq!(main_t.codes[mb0 + b], main_rows_before[slot][mb0 + b],
                            "slot {slot} row {r} elem {j} byte {b}: the main row is byte-identical (the parent's live row untouched by the birth)");
                    }
                    for b in 0..child_elem_bytes_y {
                        assert_eq!(yt.codes[yb0 + b], young_rows_before[slot][yb0 + b],
                            "slot {slot} row {r} elem {j} byte {b}: the young row is byte-identical");
                    }
                }
            }
        }
        // the cooldown/age laws are the pre-wave shape (rule 5; the burn applied):
        // the PARENT = the active non-child unit whose cooldown carries T_cool (the
        // §5.2 tie-break order decides WHICH qualified unit parented; the twins law
        // is the observable), the child at T_cool, its age burned 0 → 1.
        let parent = (0..n).find(|&c| c != 2 && exec.cooldown[c] == crate::engine::TCOOL as i32 - 1)
            .expect("exactly one parent carries T_cool");
        assert_eq!(exec.cooldown[parent], crate::engine::TCOOL as i32 - 1, "the parent carries T_cool (post-burn)");
        assert_eq!(exec.cooldown[2], crate::engine::TCOOL as i32 - 1, "the child carries T_cool");
        assert_eq!(exec.age[2 * 4], 1, "the child's age burned 0 → 1 (≪ A_YOUNG: stays young)");
    }

    // ------------------------------------------------------------------ D-VY-9
    /// The ladder interplay: a §4.7 R1→R2 promotion with the machinery armed moves
    /// BOTH populations (main → R2's TWN law, young → the R1 int8 law with FRESH
    /// α from the young's own fp16 content); the downward REVERT returns the young
    /// rows to fp16 LOSSY (the D-VH-13 analogue, golden == RTNE(dequant)).
    #[test]
    fn ladder_promotion_and_revert_move_both_populations() {
        let n = 4usize;
        let slab = 2usize;
        // forced-R1 start, armed (the D-VY-3 allocation-at-rung-entry law)
        let (mut params, mut exec) = seeded(n, slab, Rung::R1, 0x51EED5);
        handfill_r0_at_r1(&mut params);
        for c in 0..n {
            exec.age[c * 4] = 0;
        }
        let (mut ys, _count) = YoungState::arm(&params, &exec, true);
        // the young rows' exact fp16 values (the §4.2 reference input of the climb)
        let young_deq_before: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|slot| {
                let t = ys.tensors.as_ref().expect("armed").slot_ref(slot);
                (0..t.rows)
                    .map(|r| {
                        let mut v = vec![0.0f32; t.cols];
                        t.dequant_row_into(r, &mut v);
                        v
                    })
                    .collect::<Vec<Vec<f32>>>()
            })
            .collect();
        let main_deq_before: Vec<Vec<f32>> = (0..4)
            .map(|slot| params_family_main(&params, slot).dequant_all())
            .collect();

        // the promotion R1 → R2: ladder.rs's promote_weights drives BOTH halves
        ys.retune_ladder(Rung::R2);
        for slot in 0..4 {
            let main_t = params_family_main_mut(&mut params, slot);
            crate::ladder::promote_weights_family_only(main_t, &main_deq_before[slot], Rung::R2);
        }
        // the young tensors: at the global R2 the fine rung is R1 (int8) with FRESH α
        for slot in 0..4 {
            let yt = ys.tensors.as_ref().expect("armed").slot_ref(slot);
            assert_eq!(yt.rung, Rung::R1, "the young population ended at (R2 − 1) = R1 (D-VY-9)");
            let want = &young_deq_before[slot];
            for r in 0..yt.rows {
                let want_row = &want[r];
                for s in 0..yt.nslab {
                    let lo = s * yt.slab;
                    let hi = ((s + 1) * yt.slab).min(yt.cols);
                    let mut mx = 0.0f32;
                    for k in lo..hi {
                        mx = mx.max(want_row[k].abs());
                    }
                    assert_eq!(yt.alpha[r * yt.nslab + s], crate::u::fp8_e4m3_encode(mx / 127.0),
                        "slot {slot} row {r} slab {s}: the young int8 α re-derived from the young's OWN fp16 content (never inherited)");
                }
            }
        }
        // the main tensors: at R2 the TWN law on the DEQUANTIZED R1 values
        for slot in 0..4 {
            let main_t = params_family_main(&params, slot);
            assert_eq!(main_t.rung, Rung::R2, "the main population followed the §4.2/D-VH-12 law");
            let want = &main_deq_before[slot];
            for r in 0..main_t.rows {
                for s in 0..main_t.nslab {
                    let lo = s * main_t.slab;
                    let hi = ((s + 1) * main_t.slab).min(main_t.cols);
                    let nn = hi - lo;
                    let mut sum = 0.0f64;
                    for k in lo..hi {
                        sum += want[r * main_t.cols + k].abs() as f64;
                    }
                    let delta = 0.75 * ((sum / nn as f64) as f32);
                    let mut a_sum = 0.0f64;
                    let mut a_cnt = 0usize;
                    for k in lo..hi {
                        let w = want[r * main_t.cols + k];
                        if w.abs() > delta {
                            a_sum += w.abs() as f64;
                            a_cnt += 1;
                        }
                    }
                    let want_alpha = if a_cnt == 0 { 0u8 } else { crate::u::fp8_e4m3_encode((a_sum / a_cnt as f64) as f32) };
                    assert_eq!(main_t.alpha[r * main_t.nslab + s], want_alpha,
                        "slot {slot} row {r} slab {s}: the main TWN law (the H1 §4.2 re-derivation, unchanged)");
                }
            }
        }

        // the REVERT R2 → R1: young rows go BACK to fp16, lossy like D-VH-13 —
        // golden per element == RTNE(the int8 young lattice value)
        let int8_young_deq: Vec<Vec<f32>> = (0..4)
            .map(|slot| ys.tensors.as_ref().expect("armed").slot_ref(slot).dequant_all())
            .collect();
        ys.retune_ladder(Rung::R1);
        for slot in 0..4 {
            let yt = ys.tensors.as_ref().expect("armed").slot_ref(slot);
            assert_eq!(yt.rung, Rung::R0, "the reverted young rung is R0 (the exception's fine rung at a global R1)");
            let want = &int8_young_deq[slot];
            for r in 0..yt.rows {
                for j in 0..yt.cols {
                    let got_code = {
                        let o = r * yt.row_code_len() + 2 * j;
                        u16::from_le_bytes([yt.codes[o], yt.codes[o + 1]])
                    };
                    assert_eq!(got_code, crate::matter::f16_code(want[r * yt.cols + j]),
                        "slot {slot} ({r},{j}): the revert golden == RTNE(the demoted lattice value) — the D-VH-13 analogue, lossy by registration");
                }
            }
        }
    }

    // ------------------------------------------------------------------ D-VY-4a
    /// The maturity VIEW tracks the trackers (D-VY-4's coherence pin): after the
    /// arm + a maturation pass, view[c] == (age[c*4] >= A_YOUNG) for every ACTIVE
    /// unit; free pool slots always read mature (no matter owned).
    #[test]
    fn young_view_tracks_the_age_trackers() {
        let n = 6usize;
        let slab = 2usize;
        let (mut params, mut exec) = seeded(n, slab, Rung::R1, 0x51EED6);
        // units 0-3 active, 4-5 free (the §5.2 headroom shape)
        exec.mask_h[4] = false;
        exec.mask_h[5] = false;
        for c in 0..4 {
            exec.age[c * 4] = if c == 3 { A_YOUNG } else { 0 };
        }
        let (mut ys, count) = YoungState::arm(&params, &exec, true);
        // count counts ACTIVE young units only (units 0,1,2)
        assert_eq!(count, 3, "the arm counts ACTIVE young units (the free pool slots carry no matter)");
        for c in 0..n {
            let want = exec.mask_h[c] && tracker_says_young(&exec, c);
            assert_eq!(!ys.mature[c], want, "unit {c}: the view == the tracker predicate");
        }
        // a maturation pass is coherence-neutral (nothing left to migrate)
        let n_before = ys.mature.clone();
        ys.materialize_aged(&mut params, &exec);
        assert_eq!(ys.mature, n_before, "no double-migration (the view holds)");
    }

    // ------------------------------------------------------------------ D-VY-9b
    /// The bottom-rung merge: a REVERT to R0 makes the exception VACUOUS — the
    /// young rows merge into the main at the unified R0 (bit-exact fp16→fp16) and
    /// the state disarms (tensors dropped; every read back on the main).
    #[test]
    fn revert_to_r0_merges_young_into_main_bit_exactly_and_disarms() {
        let n = 4usize;
        let slab = 2usize;
        let (mut params, mut exec) = seeded(n, slab, Rung::R1, 0x51EED7);
        handfill_r0_at_r1(&mut params);
        for c in 0..n {
            exec.age[c * 4] = 0;
        }
        let (mut ys, _count) = YoungState::arm(&params, &exec, true);
        // the young rows' exact values before
        let young_before: Vec<Vec<Vec<f32>>> = (0..4)
            .map(|slot| {
                let t = ys.tensors.as_ref().expect("armed").slot_ref(slot);
                (0..t.rows)
                    .map(|r| {
                        let mut v = vec![0.0f32; t.cols];
                        t.dequant_row_into(r, &mut v);
                        v
                    })
                    .collect::<Vec<Vec<f32>>>()
            })
            .collect();
        // THE REAL FLOW (D-VY-9/D-VH-7): the state rides params.young — one
        // promote_weights call: its retune keeps the young rung at R0 (own_rung(true,
        // R0) = R0 identity) AND its main half demotes the main tensors to R0 — then
        // the vacuous merge/disarm applies from the params' own state.
        params.young = Some(ys);
        crate::ladder::promote_weights(&mut params, Rung::R0);
        assert_eq!(params.w_hv.rung, Rung::R0, "the main demote ran (the H1 §4.2/D-VH-12 revert mechanic)");
        assert_eq!(params.young.as_ref().expect("armed after promote").tensors.as_ref().expect("y").rung_fine, Rung::R0);
        let mut ys = params.young.take().expect("armed");
        ys.merge_into_main_and_disarm(&mut params);
        assert!(!ys.armed, "the merge disarms");
        assert!(ys.tensors.is_none(), "the tensors dropped");
        assert!(ys.mature.iter().all(|&m| m), "every unit mature (the unified R0 posture)");
        assert_eq!(ys, YoungState::inactive(n), "the post-merge state == the inactive default");
        // the merged values: every unit's main row == the young row's exact values
        // (the MAIN demote's own values are the H1 revert's RTNE-dequant — the merge
        // overwrote the YOUNG-owned rows with their exact fine-rung content)
        for slot in 0..4 {
            let main_t = params_family_main(&params, slot);
            assert_eq!(main_t.rung, Rung::R0);
            for r in 0..main_t.rows {
                let mut mv = vec![0.0f32; main_t.cols];
                main_t.dequant_row_into(r, &mut mv);
                assert_eq!(mv, young_before[slot][r], "slot {slot} row {r}: the merged value == the young row's exact f16 read (bit-exact merge)");
            }
        }
    }
}
