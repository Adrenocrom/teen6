//! src/annexc.rs — spec_v_6_0.md ANNEX C. Optional Learning Tracks (README §11 item 2):
//! CPU-path, opt-in per-session learning-track state + hand-reference math helpers.
//!
//! Tracks (spec Annex C, lines 1521–1627):
//! - C.1 `--track-eprop`: eligibility-trace three-factor credit assignment REPLACING the
//!   §3.3 one-step-truncated core gradient. Per (unit c, synapse j):
//!   ε̄[c][j](t) = 0.95·ε̄[c][j](t−1) + src_j(t)·ψ_c(t), ψ_c = (1 − cand²) on candidate-path
//!   spans (W_hv, W_hh) and ψ^g_c = g(1−g)(cand − h_prev) on gate-path spans (W_inα,
//!   W_hhα); src_j = oh(x_t)_j on input rows, h_{t−1,j} on recurrent rows. Learning signal
//!   L_t = B·δ_t with δ_t IDENTICAL to §3.3's delta (W_outᵀ·(resid ⊙ softcap-Jacobian), the
//!   engine's exact rk-weighted accumulation — NOT re-derived) and B a FIXED random
//!   sparse-binary N×N broadcast matrix (exactly 2 nonzeros/row, ±1, fp32, NEVER persisted),
//!   drawn from SplitMix64::new(cfg.seed ^ 0xACC_C1) at run start. Update:
//!   Δw[c][j] = −η_core·L_{t,c}·ε̄[c][j](t) fed into the SAME Adam core group spans and SR
//!   writeback as §3.3 step 4–5 (the three-factor form realizes exactly ONE effective
//!   learning rate — the shared Adam group's η_core).
//! - C.2 `--track-force`: FORCE/RLS diagonal-P per class k on r(t) = h_t REPLACING the
//!   readout optimizer (composes with either core track). e⁻ = w_k·r − f_k;
//!   p_k ← p_k ⊙ (1 − (p_k⊙r)⊙r/(1 + rᵀ(p_k⊙r))); w_k ← w_k − e⁻·(p_k ⊙ r); p_k(0) = 1/α,
//!   α = n(fhidden size). Δt = 1 token default (--force-dt). RLS w rows write through the
//!   SAME SR writeback path (dequantized fp32 row → writeback_row, one-draw-per-scalar law).
//!   Honesty note (spec-cited, MANDATORY): FORCE-on-softmax-categorical-LM is an untested
//!   design; softmax + CE remain the loss/metric; printed as a one-time stderr line.
//! - C.3 `--track-decoll`: DECOLLE-style local fixed random readout Y = G·h_t
//!   (G ∈ R^{256×N}, fp32, FROZEN, never persisted; drawn from
//!   SplitMix64::new(cfg.seed ^ 0xACC_C3), entries (next_f32_unit() − 0.5)·2σ with
//!   σ = DECOLL_G_SIGMA = 0.15 — the VbFixed::fixed_new generator precedent). Per token
//!   e^G = Gᵀ(Y − y) (y one-hot); CHANGE 1: the core credit vector δ_t is REPLACED by e^G
//!   (hidden credit assignment routes through the frozen random projection instead of
//!   W_outᵀ); CHANGE 2: the readout is UNCHANGED (exact §3.3 readout gradient on true CE:
//!   zero-init, 100× LR, softcap all apply). Per-PRESYNAPTIC traces P_j (NOT per synapse):
//!   P_j ← 0.95·P_j + src_j(t) (same src law as C.1, two spaces: the 256-dim one-hot space
//!   and the n-dim hidden space); core fed gradient g[c][j] = −e^G_c·P_j (Widrow-Hoff
//!   "one addition and two products per connection"). Optional --track-decoll-adamax
//!   swaps the readout Adam group to AdaMax with the published DECOLLE constants
//!   (lr 1e-9, β1 = 0, β2 = 0.95) — `adamax_step` next to the engine's `adam_step`.
//!
//! Persistence/quantization law (§A.2): track state (traces, P matrices, RLS w/p, and the
//! fixed B/G matrices) is per-SESSION — never quantized, never persisted, never in the
//! savefile. savefile.rs is untouched. gen/eval run on a track-trained savefile unchanged
//! (the forward law is identical; forward walks never touch tracks).
//!
//! DOCUMENTED DEVIATIONS / INTERPRETATIONS REGISTRY (the readings this build made; each
//! mirrors the src/vb.rs module-header style):
//! - D-A1 (B/G seeding resolution): C.1/C.3's "deterministic reinit on load from the
//!   persisted seeded-RNG [6b] state" resolves, for the offline training session, to a
//!   deterministic pure function of cfg.seed (the same value the savefile persists as
//!   meta.seed_chain, the V-A structural-salt precedent). No savefile field is added
//!   (savefile.rs untouched); the B/G matrices are rebuilt identically at every run start
//!   from SplitMix64::new(cfg.seed ^ 0xACC_C1) / (cfg.seed ^ 0xACC_C3). The VbFixed
//!   build already made the identical reading. For a hypothetical multi-arm session the
//!   [7] seed_chain is the authoritative rebuild key — identical reading, zero code impact.
//! - D-A2 (B topology draw order): row-ascending; per row two draws of the column
//!   (next_u64 % n) — the second column is REDRAWN when equal to the first (B's law
//!   demands exactly 2 nonzeros/row) — and two sign draws (next_u64 & 1; 1 → +1). Entries
//!   are exactly ±1 (sparse-binary). Draw order is part of the determinism law.
//! - D-A3 (C.1 trace span coverage): traces cover ONLY the 4 core weight tensors
//!   (2·n·256 + 2·n² synapses = 786,432 traces at n = 512 ≈ 1.5 MiB fp32) plus two
//!   per-path bias traces (the shared §2.1 core bias is in the core Adam group). The
//!   spec's ≈1.75 MiB / 918,272-syn estimate counts the READOUT rows too, which C.1
//!   leaves on the exact §3.3 path (the readout is not part of the e-prop replace set).
//! - D-A4 (C.1 ψ asymmetry + bias): ψ is implemented EXACTLY as the spec text prints it:
//!   candidate spans get (1 − cand²) WITHOUT the engine-gc law's gate-mix factor g, gate
//!   spans get the full g(1−g)(cand − h_prev) — both cited verbatim; the asymmetry is the
//!   spec's, not an implementation drift. The shared core bias carries two per-path
//!   traces (always-on src = 1); its fed gradient is L_c·(ε̄_b,cand + ε̄_b,gate), the
//!   engine's ∂L/∂b = δc + δg convention (engine.rs core span o4).
//! - D-A5 (single effective η): Δw = −η_core·L·ε̄ feeds the shared Adam group; the spec's
//!   "−η_core ... feeding the same Adam group" realizes exactly ONE effective learning
//!   rate (the group's η_core); the vector FED to Adam is +L·ε̄ (Adam's own descent
//!   applies the minus — Δw/η_core = −(L ⊗ ε̄) exactly, which is what the pin asserts).
//! - D-A6 (trace precision): ε̄/P traces are the spec's fp16-class, precision-critical,
//!   NEVER-int8 state, stored fp32 (the fp16-class fp32 option; a u16-f16 lattice
//!   crossing is explicitly NOT applied — §A.2 forbids quantizing track state).
//! - D-A7 (C.2 RLS bypass-Adam reading): FORCE trains the linear W rows by RLS and
//!   REPLACES the W_out-row optimizer: the W_out Adam (m, v) spans are BYPASSED (not
//!   updated) while the track is on. b_out stays on its existing §3.3 Adam readout path
//!   (100× LR, standard readout gradient) — the spec-literal reading of "zero-init
//!   W_out still applies ... inherit the bias-pathway warmup": the warmup sentence only
//!   remains coherent if b_out (the bias-pathway carrier) is still Adam-trained on this
//!   track. w_k is mirrored at session start from the dequantized W_out rows (zero rows
//!   at t = 0 ⇒ the spec's zero-init law is observed; any warm-load start mirrors the
//!   loaded matter). The RLS w updates write through the SAME SR writeback path.
//! - D-A8 (FORCE target): f_k(t) = y_{t+1}[k] = one-hot target component (1 iff the next
//!   byte equals class k) — the one-hot squared-error surrogate of spec C.2.
//! - D-A9 (FORCE α): α = n (hidden size), p_k(0) = 1/α (the spec's P(0) = I/α, α ≈ N).
//! - D-A10 (FORCE update order + cadence): per class the w step consumes the PRE-update
//!   p (the spec's listed equation order: e⁻/w-step first, P rank-1 update last) — the
//!   reading that makes the spec-cited first-step identity e⁺(Δt) = −α·f/(α + rᵀr) hold
//!   EXACTLY (P(0) scalar-diagonal ⇒ the diagonal gain (p⊙r)·scale = r·scale equals the
//!   full-matrix RLS gain P(0)r/(1 + rᵀP(0)r)). Update interval Δt = --force-dt
//!   (default 1); a token updates iff (t+1) % Δt == 0.
//! - D-A11 (C.3 G generator): G entries = (next_f32_unit() − 0.5)·2·DECOLL_G_SIGMA with
//!   σ = 0.15, the VbFixed::fixed_new generator ("unit-ish entries scaled by an explicit
//!   documented constant"); row-major over the 256 × n matrix.
//! - D-A12 (C.3 core fed gradient): fed_grad[c][j] = −e^G_c·P_j uniformly over ALL FOUR
//!   core spans (the ψ path factors do NOT multiply the trace — the per-presyn O(N)
//!   DECOLLE point); the shared core bias folds both paths: fed_grad_b[c] = −2·e^G_c
//!   (always-on src = 1, the engine's δc + δg summing convention). The realized weight
//!   step is Δw = +η_core·e^G·src — the Widrow-Hoff LMS form ("one addition and two
//!   products per connection").
//! - D-A13 (Adamax substitution + scope): --track-decoll-adamax swaps ONLY the readout
//!   Adam group to AdaMax with the published constants (lr 1e-9, β1 = 0, β2 = 0.95) —
//!   the DECOLLE constants are an OUTPUT-layer optimizer law, and spec C.3's closing
//!   sentence ("v6 keeps the §3.3 Adam groups") keeps the core group on the plain Adam
//!   η_core step in every arm. m̂ normalization:
//!   v ← max(β2·v, |g|); w ← w − lr·m/(1 − β1^t)/v. Zero-grad guard: v == 0 ⇒ no motion
//!   (the published update's value; defensive only — m = 0 there as well).
//! - D-A14 (interplay/scoping): --track-eprop ⊕ --track-decoll are MUTUALLY EXCLUSIVE
//!   (CLI exit 1, greppable); --track-force composes with either (readout-only replace);
//!   track flags are CPU-path only (train --backend gpu + any track flag → exit 1,
//!   greppable — the --variant vb refusal precedent); gates/damage refuse track flags
//!   (exit 1, "--track-" greppable); track state survives the §6.2 eval pause untouched
//!   (the pause is forward-only and never calls the learning arms).
//! - D-A15 (session scoping): TrackCtx is constructed at run start by train_stream and
//!   destroyed at run end; TrackCtx::reset zeroes the ADAPTIVE per-session state
//!   (traces/P/w/p) but NOT the fixed B/G structural draws. No CLI flag consumes reset
//!   today; it exists for the test law and future warm-load reuse.
//! - D-A16 (pre-existing draw quirk under FORCE, documented not changed): the crate's
//!   §4.3 `sr_f16_code` consumes a Bernoulli draw ONLY for lattice-ambiguous values —
//!   the exact-zero point returns early with NO draw (pre-existing zero-init/structural
//!   behaviour). FORCE's RLS mirror keeps non-target W_out rows at exactly 0.0 for many
//!   tokens, so under the SR rule the FORCE arm's draw stream advances SLOWER than the
//!   plain-Adam arm's (whose fresh rows move off zero). This is deterministic per run
//!   (the P0 same-run bit-identity pins cover it) and draw-count-law-consistent per
//!   scalar (a scalar whose lattice degenerates needs no draw); cross-ARM SR
//!   comparisons are therefore only meaningful through the RN (draw-free) law, which
//!   is what the b_out-path pin uses.

use crate::matter::VOCAB;
use crate::u::SplitMix64;

/// C.1/C.3 trace decay (Annex C.1 ε-filter; the spec's single mid-range ᾱ = 0.95).
pub const TRACE_DECAY: f32 = 0.95;
/// D-A11: σ of the fixed random DECOLL readout G (the VB_FIXED_SIGMA analog).
pub const DECOLL_G_SIGMA: f32 = 0.15;
/// D-A1: seed XOR constants for the two FIXED random matrices (never persisted; §A.2).
pub const SEED_XOR_EPROP_B: u64 = 0xACC_C1; // "ACCESS-CLAIM 1" mnemonic; part of the law
pub const SEED_XOR_DECOLL_G: u64 = 0xACC_C3; // "ACCESS-CLAIM 3" mnemonic; part of the law
/// D-A13: the published DECOLLE AdaMax constants (paper "lr 1e-9, β1 = 0, β2 = 95").
pub const ADAMAX_LR: f32 = 1e-9;
pub const ADAMAX_B1: f32 = 0.0;
pub const ADAMAX_B2: f32 = 0.95;

/// The active core track (C.1 eprop vs C.3 decoll are mutually exclusive, D-A14).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TrackMode {
    /// No core track: the exact §3.3 one-step-truncated core (also the flag-off path).
    None,
    /// C.1 e-prop eligibility traces replace the core credit assignment.
    Eprop,
    /// C.3 DECOLLE: frozen random readout G replaces the core credit assignment.
    Decoll,
}

/// Per-session Annex C track state (D-A15). B/G are FIXED structural constants of the
/// session (seeded, frozen, never persisted); traces/P/w/p are adaptive per-session
/// state (reset law D-A15; never persisted, never quantized — §A.2).
pub struct TrackCtx {
    pub mode: TrackMode,
    pub force_on: bool,
    pub force_dt: u32, // ≥ 1 (CLI law); the RLS update interval in tokens
    pub decoll_adamax: bool,
    /// C.1 B (n × n sparse binary, exactly 2 nonzeros/row): flat column indices
    /// (b_cols[2c], b_cols[2c+1] for row c) and the ±1 signs (b_signs[2c], b_signs[2c+1]).
    pub b_cols: Vec<usize>,
    pub b_signs: Vec<i8>,
    /// C.3 G (256 × n, row-major, FROZEN fp32; D-A11 generator).
    pub g: Vec<f32>,
    // C.1 traces (fp32; D-A3/D-A6): candidate-path spans (W_hv, W_hh) and gate-path
    // spans (W_inα, W_hhα), row-major per unit c over the presyn j of each tensor.
    pub eprop_tr_hv: Vec<f32>,
    pub eprop_tr_hh: Vec<f32>,
    pub eprop_tr_ina: Vec<f32>,
    pub eprop_tr_hha: Vec<f32>,
    /// C.1 per-path bias traces (the shared core bias; D-A4), always-on src = 1.
    pub eprop_tr_b_cand: Vec<f32>,
    pub eprop_tr_b_gate: Vec<f32>,
    /// C.2 RLS state: w (256 × n, row-major = the dequantized W_out row mirror at track
    /// start) and the diagonal P (p, 256 × n, initialized 1/α, α = n).
    pub force_w: Vec<f32>,
    pub force_p: Vec<f32>,
    /// C.3 per-presyn traces P_j (two spaces, D-A12): the one-hot input space (256) and
    /// the hidden space (n).
    pub decoll_p_oh: Vec<f32>,
    pub decoll_p_h: Vec<f32>,
}

impl TrackCtx {
    /// Track-off shaper (never allocates the big state; the flag-off path stays
    /// bit-identical and zero-cost).
    pub fn none() -> TrackCtx {
        TrackCtx {
            mode: TrackMode::None,
            force_on: false,
            force_dt: 1,
            decoll_adamax: false,
            b_cols: Vec::new(),
            b_signs: Vec::new(),
            g: Vec::new(),
            eprop_tr_hv: Vec::new(),
            eprop_tr_hh: Vec::new(),
            eprop_tr_ina: Vec::new(),
            eprop_tr_hha: Vec::new(),
            eprop_tr_b_cand: Vec::new(),
            eprop_tr_b_gate: Vec::new(),
            force_w: Vec::new(),
            force_p: Vec::new(),
            decoll_p_oh: Vec::new(),
            decoll_p_h: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Init: the seeded FIXED matrices + the adaptive state (D-A1/D-A2/D-A11)
// ---------------------------------------------------------------------------

impl TrackCtx {
    /// C.1 B seeding (D-A2): n rows; each row draws two DISTINCT column indices and two
    /// signs (exactly 2 nonzeros/row, values in {−1, +1}); B is fp32 in spirit — the
    /// flat u8/i8 form is the exact sparse encoding of those ±1 entries (fp32 values
    /// are reconstructable as sign as f32); the engine consumes the index/sign form.
    /// Pure deterministic function of (n, seed) — the D-A1 reinit law.
    pub fn b_new(n: usize, seed: u64) -> (Vec<usize>, Vec<i8>) {
        let mut rng = SplitMix64::new(seed ^ SEED_XOR_EPROP_B);
        let mut cols = Vec::with_capacity(2 * n);
        let mut signs = Vec::with_capacity(2 * n);
        for _c in 0..n {
            let c0 = (rng.next() as usize) % n;
            let mut c1 = (rng.next() as usize) % n;
            while c1 == c0 {
                c1 = (rng.next() as usize) % n; // redraw: EXACTLY 2 nonzeros/row (D-A2)
            }
            cols.push(c0);
            cols.push(c1);
            signs.push(if rng.next() & 1 == 1 { 1 } else { -1 });
            signs.push(if rng.next() & 1 == 1 { 1 } else { -1 });
        }
        (cols, signs)
    }

    /// D-A2 test law: B as a dense fp32 n×n row-major matrix (each row exactly its two
    /// ±1 entries; the hand-reference form the tests consume).
    pub fn b_dense(n: usize, seed: u64) -> Vec<f32> {
        let (cols, signs) = Self::b_new(n, seed);
        let mut b = vec![0.0f32; n * n];
        for c in 0..n {
            for k in 0..2 {
                let j = cols[2 * c + k];
                b[c * n + j] = signs[2 * c + k] as f32;
            }
        }
        b
    }

    /// C.3 G seeding (D-A11): 256 × n row-major, entries (next_f32_unit() − 0.5)·2σ,
    /// σ = DECOLL_G_SIGMA — the VbFixed::fixed_new generator precedent. Pure (D-A1).
    pub fn g_new(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed ^ SEED_XOR_DECOLL_G);
        let mut g = vec![0.0f32; VOCAB * n];
        for v in g.iter_mut() {
            *v = (rng.next_f32_unit() - 0.5) * 2.0 * DECOLL_G_SIGMA;
        }
        g
    }

    /// Track ON for mode = Eprop: B drawn, traces zeroed. (Traces start at 0; first
    /// token's trace = src·ψ — the plain first-recursion law.)
    pub fn eprop_new(n: usize, seed: u64) -> TrackCtx {
        let (b_cols, b_signs) = Self::b_new(n, seed);
        TrackCtx {
            mode: TrackMode::Eprop,
            force_on: false,
            force_dt: 1,
            decoll_adamax: false,
            b_cols,
            b_signs,
            g: Vec::new(),
            eprop_tr_hv: vec![0.0; n * VOCAB],
            eprop_tr_hh: vec![0.0; n * n],
            eprop_tr_ina: vec![0.0; n * VOCAB],
            eprop_tr_hha: vec![0.0; n * n],
            eprop_tr_b_cand: vec![0.0; n],
            eprop_tr_b_gate: vec![0.0; n],
            force_w: Vec::new(),
            force_p: Vec::new(),
            decoll_p_oh: Vec::new(),
            decoll_p_h: Vec::new(),
        }
    }

    /// Track ON for mode = Decoll: G drawn (frozen), traces zeroed.
    pub fn decoll_new(n: usize, seed: u64) -> TrackCtx {
        TrackCtx {
            mode: TrackMode::Decoll,
            force_on: false,
            force_dt: 1,
            decoll_adamax: false,
            b_cols: Vec::new(),
            b_signs: Vec::new(),
            g: Self::g_new(n, seed),
            eprop_tr_hv: Vec::new(),
            eprop_tr_hh: Vec::new(),
            eprop_tr_ina: Vec::new(),
            eprop_tr_hha: Vec::new(),
            eprop_tr_b_cand: Vec::new(),
            eprop_tr_b_gate: Vec::new(),
            force_w: Vec::new(),
            force_p: Vec::new(),
            decoll_p_oh: vec![0.0; VOCAB],
            decoll_p_h: vec![0.0; n],
        }
    }

    /// Compose a C.2 FORCE arm onto any ctx (mutually independent of the core mode).
    /// w mirrors the DEQUANTIZED W_out rows at track start (D-A7: zero rows at t = 0 —
    /// the zero-init law is observed; a warm load mirrors the loaded matter); p(0) = 1/α
    /// with α = n (D-A9).
    pub fn with_force(mut ctx: TrackCtx, params_w_out_deq: &[f32], n: usize, force_dt: u32) -> TrackCtx {
        debug_assert_eq!(params_w_out_deq.len(), VOCAB * n, "w_out mirror must be the 256×n dequant");
        ctx.force_on = true;
        ctx.force_dt = force_dt.max(1);
        ctx.force_w = params_w_out_deq.to_vec();
        ctx.force_p = vec![1.0 / n as f32; VOCAB * n]; // p_k(0) = 1/α, α = n (D-A9)
        ctx
    }

    /// Flip the composed C.2 arm onto the AdaMax readout group (D-A13).
    pub fn with_adamax(mut ctx: TrackCtx) -> TrackCtx {
        ctx.decoll_adamax = true;
        ctx
    }

    /// D-A15 reset law: zeroes the ADAPTIVE per-session state (traces/P/w/p); the FIXED
    /// B/G draws are structural session constants and stay.
    pub fn reset(&mut self) {
        for v in self.eprop_tr_hv.iter_mut() {
            *v = 0.0;
        }
        for v in self.eprop_tr_hh.iter_mut() {
            *v = 0.0;
        }
        for v in self.eprop_tr_ina.iter_mut() {
            *v = 0.0;
        }
        for v in self.eprop_tr_hha.iter_mut() {
            *v = 0.0;
        }
        for v in self.eprop_tr_b_cand.iter_mut() {
            *v = 0.0;
        }
        for v in self.eprop_tr_b_gate.iter_mut() {
            *v = 0.0;
        }
        for v in self.force_w.iter_mut() {
            *v = 0.0;
        }
        for v in self.force_p.iter_mut() {
            *v = 0.0;
        }
        for v in self.decoll_p_oh.iter_mut() {
            *v = 0.0;
        }
        for v in self.decoll_p_h.iter_mut() {
            *v = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// Hand-reference math helpers (the §C equations, test-consumable form)
// ---------------------------------------------------------------------------

/// C.1 trace recursion (one span): ε̄[j] ← 0.95·ε̄[j] + src_j·ψ (D-A6: fp32 traces).
pub fn eprop_trace_step(tr: &mut [f32], src: &[f32], psi: f32) {
    for (t, s) in tr.iter_mut().zip(src.iter()) {
        *t = TRACE_DECAY * *t + *s * psi;
    }
}

/// D-A2 hand reference: L = B·δ for one row c (dense-B reading; O(n) via the 2 cols).
pub fn b_row_apply(ctx: &TrackCtx, c: usize, delta: &[f32]) -> f32 {
    let (bc, bs) = (&ctx.b_cols, &ctx.b_signs);
    let j0 = bc[2 * c];
    let j1 = bc[2 * c + 1];
    bs[2 * c] as f32 * delta[j0] + bs[2 * c + 1] as f32 * delta[j1]
}

/// D-A8/D-A10: one FORCE per-class RLS token (r = h_t; f = the one-hot target component).
/// Order (the spec-literal equation order; the reading that makes the spec-cited
/// first-step identity EXACT — see D-A10): e⁻ = wᵀr − f (PRE-update w); the w step
/// w ← w − e⁻·(p ⊙ r) consumes the PRE-update p; THEN the diagonal-P rank-1 update
/// p ← p ⊙ (1 − (p⊙r)⊙r/(1 + rᵀ(p⊙r))). With w(0) = 0, p(0) = 1/α the first update
/// realizes e⁺ = −α·f/(α + rᵀr) exactly (P(0) scalar-diagonal ⇒ the diagonal gain
/// (p⊙r)/(1 + rᵀ(p⊙r)) = r/(α + rᵀr) equals the full-matrix gain). Returns e⁻.
#[allow(clippy::needless_range_loop)]
pub fn force_class_step(
    w: &mut [f32],
    p: &mut [f32],
    r: &[f32],
    f: f32,
    alpha: f32,
) -> f32 {
    let n = w.len();
    debug_assert_eq!(p.len(), n);
    debug_assert_eq!(r.len(), n);
    if n == 0 {
        return 0.0;
    }
    let _ = alpha; // α enters only through p(0) = 1/α (the caller initializes)
    // ---- e⁻ = wᵀr − f (PRE-update w):
    let mut wr = 0.0f32;
    for j in 0..n {
        wr += w[j] * r[j]; // wᵀr, j-ascending
    }
    let e = wr - f;
    // ---- the normalization denominator (PRE-update p):
    let mut rpr = 0.0f32;
    for j in 0..n {
        rpr += r[j] * (p[j] * r[j]); // rᵀ(p ⊙ r), j-ascending
    }
    let scale = 1.0 / (1.0 + rpr);
    // ---- w step FIRST (consumes the PRE-update p; the first-step identity's reading):
    for j in 0..n {
        w[j] -= e * (p[j] * r[j] * scale);
    }
    // ---- THEN the diagonal-P rank-1 update (same PRE-update p consumed):
    for j in 0..n {
        let pr = p[j] * r[j];
        p[j] -= scale * pr * r[j]; // p ← p · (1 − (p⊙r)⊙r / (1 + rᵀ(p⊙r)))
    }
    e
}

// the tests anchor fills in below (empty module until Section 7's pins land)
#[cfg(test)]
mod tests {
    use super::*;

    /// D-A15 reset law: the ADAPTIVE state zeroes; the FIXED B/G draws survive.
    #[test]
    fn reset_zeroes_adaptive_keeps_fixed() {
        let n = 6usize;
        let mut ctx = TrackCtx::eprop_new(n, 0x123);
        let (gc, gs) = (ctx.b_cols.clone(), ctx.b_signs.clone());
        // dirty the adaptive state
        ctx.eprop_tr_hv[0] = 3.5;
        ctx.eprop_tr_hv[3 * n + 7] = -1.25;
        ctx.eprop_tr_ina[11] = 0.5;
        ctx.eprop_tr_hh[5] = 2.0;
        ctx.eprop_tr_hha[9] = -0.75;
        ctx.eprop_tr_b_cand[1] = 1.75;
        ctx.eprop_tr_b_gate[2] = -2.25;
        ctx.reset();
        assert!(ctx.eprop_tr_hv.iter().all(|&v| v == 0.0), "hv traces zeroed");
        assert!(ctx.eprop_tr_hh.iter().all(|&v| v == 0.0), "hh traces zeroed");
        assert!(ctx.eprop_tr_ina.iter().all(|&v| v == 0.0), "ina traces zeroed");
        assert!(ctx.eprop_tr_hha.iter().all(|&v| v == 0.0), "hha traces zeroed");
        assert!(ctx.eprop_tr_b_cand.iter().all(|&v| v == 0.0), "bias cand zeroed");
        assert!(ctx.eprop_tr_b_gate.iter().all(|&v| v == 0.0), "bias gate zeroed");
        // the FIXED draws survive (structural session constants)
        assert_eq!(ctx.b_cols, gc, "B topology survives reset");
        assert_eq!(ctx.b_signs, gs, "B signs survive reset");
        // a decoll ctx's fixed G + its traces reset only in the one-hot/hidden vectors
        let mut ctx2 = TrackCtx::decoll_new(n, 0x456);
        ctx2.decoll_p_oh[3] = 1.25;
        ctx2.decoll_p_h[4] = -2.5;
        ctx2.reset();
        assert!(ctx2.decoll_p_oh.iter().all(|&v| v == 0.0), "decoll one-hot trace zeroed");
        assert!(ctx2.decoll_p_h.iter().all(|&v| v == 0.0), "decoll hidden trace zeroed");
        assert!(!ctx2.g.is_empty() && ctx2.g.iter().any(|&v| v != 0.0), "the fixed G is untouched");
    }

    /// D-A3 trace memory coverage: exactly the 4 core tensors + the 2 bias paths.
    #[test]
    fn trace_state_covers_only_the_core_tensors() {
        let n = 8usize;
        let ctx = TrackCtx::eprop_new(n, 0x789);
        assert_eq!(ctx.eprop_tr_hv.len(), n * VOCAB, "hv: n·256 synapses");
        assert_eq!(ctx.eprop_tr_ina.len(), n * VOCAB, "ina: n·256 synapses");
        assert_eq!(ctx.eprop_tr_hh.len(), n * n, "hh: n² synapses");
        assert_eq!(ctx.eprop_tr_hha.len(), n * n, "hha: n² synapses");
        assert_eq!(ctx.eprop_tr_b_cand.len(), n, "the core bias trace path");
        assert_eq!(ctx.eprop_tr_b_gate.len(), n, "the core bias trace path (gate)");
        // at n = 512 this is the documented 786,432-syn ≈ 1.5 MiB (2·n·256 + 2·n²)
        let n512 = 512usize;
        let syns = 2 * n512 * VOCAB + 2 * n512 * n512;
        assert_eq!(syns, 786_432, "the §C trace memory estimate at n = 512 (readout rows excluded, D-A3)");
    }

    /// D-A16: the pre-existing zero-point draw quirk — a 0.0 SR write consumes NO draw
    /// (the stream sits at counter 0), while a plain next_u32 consumes one (counter 1).
    #[test]
    fn sr_zero_point_consumes_no_draw_documented() {
        use crate::u::ChaCha8;
        let mut r1 = ChaCha8::from_u64_seed(0xA17);
        let _ = crate::u::sr_f16_code(0.0, &mut r1);
        let mut r2 = ChaCha8::from_u64_seed(0xA17);
        let next = r2.next_u32(); // the plain stream consumes exactly one draw
        let _ = next;
        assert_eq!(
            (r1.counter(), r2.counter()),
            (0, 1),
            "D-A16: the zero SR write drew NOTHING; the plain draw consumed one"
        );
        assert_eq!(r1.true_draws(), 0, "true_draws stays 0 (no draw consumed at the zero point)");
    }
}
// <!-- ANCHOR: tests -->

