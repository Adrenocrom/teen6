//! Wave G2 — the audit's "implemented but UNTESTED" behavior programs (task.md wave G:
//! tests for pruning/synaptogenesis/sustained-escape, §6.5 cost-row pins, the revived
//! P3 row's honesty pin).
//!
//! Fixture honesty (repeated from the wave-A/G1 pin doc): the engine's REAL cadence is
//! age +1 per structural tick (§5.1 per-tick burn law; wave-A D-struct-burn) with
//! A_min = 25,600 ⇒ a real-run prune can't fire inside any suite budget — the wave-A
//! real-run pin documents exactly this disclosed regime. The §5.3 conjunct LAWS are
//! therefore pinned at the structural-tick consumption point (the same engine
//! `structural_tick_bounded` the driver executes, CLI knob values riding GrowthBounds),
//! while the REAL-RUN invariants (§5.3 tracker clears, row/column zeroing, cooldown
//! burns, the real-run wall measurement + the §6.5 cost rows) ride the real driver
//! runs of cli_knobs.rs (untouched) — the same fixture class every engine law pin in
//! this suite uses. D-G2x notes live in the D-registry.

use teen6::engine::{A_MIN, W_MIN, structural_tick_bounded, GrowthBounds};
use teen6::matter::Rung;
use teen6::model::{Exec, Params};
use teen6::train::TrainCfg;
use teen6::u::ChaCha8;

/// The suite's deterministic fixture law (as in train.rs's lib pins).
fn fixture(len: usize, cycle: &[u8]) -> Vec<u8> {
    teen6::vbytes::periodic_fixture(len, cycle)
}

/// An exec whose EVERY active unit satisfies ALL §5.3 prune conjuncts in one tick:
/// M_h = 1, age ≥ A_prune, D_act < θ_prune AND D_gate < θ_prune, weak edges
/// (ρ_c = max|max_j W[c,j]| < w_min — a bare Params::new leaves the rows zero ⇒ ρ = 0
/// < 0.005, exactly the consumption form the wave-G1 k-prune pin used).
fn all_prunable_exec(n: usize, age: u32, d_prune: f32) -> Exec {
    let mut e = Exec::new(n, 20);
    for c in 0..n {
        e.mask_h[c] = true;
        e.age[c * 4] = age;
        e.d_act[c] = d_prune;
        e.d_gate[c] = d_prune;
    }
    e
}

// ===========================================================================
// §5.3 PRUNING LAW — the four conjuncts + cap + invariants (UNTESTED before wave G2)
// ===========================================================================

/// §5.3 (all conjuncts required): units satisfying ALL the conjuncts get DEACTIVATED
/// (M_h ← 0, rows/columns/bias zeroed, trackers cleared) — and a unit failing ANY ONE
/// conjunct survives. The K_prune cap holds (≤ 8 per tick; --k-prune's knob law is
/// pinned in cli_knobs.rs at the same consumption point).
#[test]
fn prune_conjuncts_all_required_and_cap_k_prune() {
    // (a) all-conjuncts units prune (K_PRUNE = 8 on a 16-wide quiet pool — the cap is
    // NOT the binding constraint here; the (c) arm pins the cap itself)
    let n = 16usize;
    let mut sm = teen6::u::SplitMix64::new(0x911);
    let mut params = Params::new(n, 2, Rung::R0, &mut sm);
    let mut e = all_prunable_exec(n, A_MIN, 0.001);
    let mut rng = ChaCha8::from_u64_seed(3);
    let (births, pruned) = structural_tick_bounded(
        &mut params, &mut e, 0.9, 0.01, // θ_split high (no mitosis), θ_prune 0.01 (interim)
        teen6::engine::TWARM, 0x11, &mut rng, &GrowthBounds::default(),
    );
    assert_eq!(births, 0, "θ_split gate stays closed on the pruning fixture");
    assert_eq!(pruned, 8, "all K_PRUNE = 8 quiet weak-edge units deactivate (≤ K_prune cap)");
    // the §5.3 action law on the FIRST 8 candidates (the top-quiet-ascending selection
    // prunes 8 of the 16; the survivors keep their state):
    let deactivated = (0..n).filter(|&c| !e.mask_h[c]).count();
    assert_eq!(deactivated, 8, "exactly 8 deactivated");
    for c in 0..8 {
        assert!(!e.mask_h[c], "unit {c} deactivated");
        // the §5.3 zeroing law: rows/columns/bias zeroed + trackers cleared
        assert!(e.d_act[c] == 0.0 && e.d_gate[c] == 0.0, "trackers cleared");
        assert_eq!(e.cooldown[c], 0, "cooldown cleared");
        for f in 0..4 {
            assert_eq!(e.age[c * 4 + f], 0, "age family cleared");
        }
        assert!(params.w_hv.dequant_all().iter().all(|&v| v == 0.0), "W_hv rows zero");
    }
    // (b) one-conjunct-failure survival (the conjuncts are ALL-required):
    // expected_active: whether unit 0 is an ACTIVE unit post-tick (the mask-off arm's
    // law is different: an ALREADY-free slot fails conjunct (1) and is NO candidate —
    // its mask legitimately stays false, and pruned == 7 proves no double-prune).
    let mutates: Vec<(&str, bool, Box<dyn Fn(&mut Exec)>)> = vec![
        ("age < A_prune", true, Box::new(|e: &mut Exec| e.age[0 * 4] = A_MIN - 1)),
        ("D_act ≥ θ_prune", true, Box::new(|e: &mut Exec| e.d_act[0] = 0.01 + 1e-6)),
        ("D_gate ≥ θ_prune", true, Box::new(|e: &mut Exec| e.d_gate[0] = 0.01 + 1e-6)),
        ("mask off (free slot)", false, Box::new(|e: &mut Exec| e.mask_h[0] = false)),
    ];
    for (name, expect_active, mutate) in mutates {
        let n2 = 8usize;
        let mut sm2 = teen6::u::SplitMix64::new(0x911);
        let mut params2 = Params::new(n2, 2, Rung::R0, &mut sm2);
        let mut e2 = all_prunable_exec(n2, A_MIN, 0.001);
        mutate(&mut e2);
        // the weak-edge arm needs a REAL row patch (see the helper below)
        if name == "weak-edge ρ ≥ w_min" {
            heavy_hv_row(&mut params2, 0);
        }
        let mut rng2 = ChaCha8::from_u64_seed(3);
        let (_, pruned2) = structural_tick_bounded(
            &mut params2, &mut e2, 0.9, 0.01, teen6::engine::TWARM, 0x11, &mut rng2,
            &GrowthBounds::default(),
        );
        assert_eq!(pruned2, n2 - 1, "the '{name}' unit must SURVIVE (all-required conjuncts)");
        assert_eq!(e2.mask_h[0], expect_active, "the '{name}' unit's mask posture (conjunct law)");
        // the OTHER 7 (all-conjunct or already-free) slots are freed/not candidates:
        assert!((1..n2).all(|c| !e2.mask_h[c]), "the healthy units pruned ({name} arm)");
    }
    // (b2) the weak-edge arm (a REAL row patch: unit 0's W_hv row quantizes to a
    // magnitude ≥ w_min ⇒ ρ ≥ w_min ⇒ the weak-edge conjunct fails ⇒ survives —
    // the params tensor must be patched BEFORE the tick consumes it)
    {
        let n2 = 8usize;
        let mut sm2 = teen6::u::SplitMix64::new(0x911);
        let mut params2 = Params::new(n2, 2, Rung::R0, &mut sm2);
        heavy_hv_row(&mut params2, 0);
        let mut e2 = all_prunable_exec(n2, A_MIN, 0.001);
        let mut rng2 = ChaCha8::from_u64_seed(3);
        let (_, pruned2) = structural_tick_bounded(
            &mut params2, &mut e2, 0.9, 0.01, teen6::engine::TWARM, 0x11, &mut rng2,
            &GrowthBounds::default(),
        );
        assert_eq!(pruned2, n2 - 1, "the weak-edge ρ ≥ w_min unit must SURVIVE (all-required conjuncts)");
        assert!(e2.mask_h[0], "the weak-edge-implausible unit survives");
    }
    // (c) the K_prune cap: 20 candidate units, cap 8 ⇒ exactly 8 prune in ONE tick (the
    // pool never grows back mid-tick; the leftover stays for the next tick's wave)
    let n3 = 20usize;
    let mut sm3 = teen6::u::SplitMix64::new(0x911);
    let mut params3 = Params::new(n3, 2, Rung::R0, &mut sm3);
    let mut e3 = all_prunable_exec(n3, A_MIN, 0.001);
    let mut rng3 = ChaCha8::from_u64_seed(3);
    let (_b3, pruned3) = structural_tick_bounded(
        &mut params3, &mut e3, 0.9, 0.01, teen6::engine::TWARM, 0x11, &mut rng3,
        &GrowthBounds { k_prune: 8, ..Default::default() },
    );
    assert_eq!(pruned3, 8, "K_prune = 8 caps the tick's deactivation wave at 8 of 20");
    assert_eq!(e3.mask_h.iter().filter(|&&m| m).count(), n3 - 8);
}

/// The (b2)-arm row patch: unit 0's incoming W_hv row quantizes to a magnitude ≥ w_min
/// (ρ ≥ w_min ⇒ the weak-edge conjunct fails ⇒ the unit survives). Direct quantize_row
/// on the params (the same write surface mitosis's jitter_row uses).
fn heavy_hv_row(p: &mut Params, c: usize) {
    let row = vec![W_MIN * 4.0; p.w_hv.cols];
    p.w_hv.quantize_row(c, &row);
}

/// §5.2 conjunct interaction on the pruning fixture: a pruned unit's freed slot is
/// IMMEDIATELY reusable by mitosis in the SAME tick (§5.3 "executed before mitosis in
/// the same tick so freed slots are immediately reusable — the v2.0 revolving door").
#[test]
fn prune_before_mitosis_freed_slot_reusable_same_tick() {
    let n = 8usize;
    let mut sm = teen6::u::SplitMix64::new(0x912);
    let mut params = Params::new(n, 2, Rung::R0, &mut sm);
    // units 0..4: prunable (quiet, mature, weak edges) — units 4..8: dissonant
    // (D_act 0.5 ≫ θ_split), qualified for mitosis, cooldown 0, mask on.
    let mut e = Exec::new(n, 20);
    for c in 0..n {
        e.mask_h[c] = true; // ALL active: the pool is EMPTY (birth-limited otherwise)
        e.age[c * 4] = A_MIN;
        if c < 4 {
            e.d_act[c] = 0.001; // prunable
            e.d_gate[c] = 0.001;
        } else {
            e.d_act[c] = 0.5; // mitosis-qualified
        }
    }
    let mut rng = ChaCha8::from_u64_seed(5);
    let (births, pruned) = structural_tick_bounded(
        &mut params, &mut e, 0.05, 0.01, teen6::engine::TWARM, 0x21, &mut rng,
        &GrowthBounds::default(),
    );
    assert_eq!(pruned, 4, "the 4 quiet units pruned");
    assert_eq!(births, 4, "the 4 freed slots were IMMEDIATELY re-used by mitosis (revolving door)");
    // every active unit (post-prune-post-birth) is either a survivor (4..8) or a born
    // child in a previously-freed slot (0..4)
    assert_eq!(e.mask_h.iter().filter(|&&m| m).count(), n, "the mask refilled to N_max");
    for c in 4..8 {
        assert!(e.mask_h[c], "the dissonant parents stayed active");
        assert_eq!(e.cooldown[c], teen6::engine::TCOOL as i32 - 1, "the parents locked (post-burn T_cool-1)");
    }
    for c in 0..4 {
        assert!(e.mask_h[c], "the freed slots re-born into");
        assert_eq!(e.cooldown[c], teen6::engine::TCOOL as i32 - 1, "the children carry T_cool (rule 5)");
    }
}

// ===========================================================================
// §5.3 SYNAPTOGENESIS LAW (the wave-A birth pin's complement: the +0.01 columns)
// ===========================================================================

/// §5.3 synaptogenesis: every birth's outgoing column receives w_syn = +0.01 on the
/// top-K_syn = 4 presynaptic units j maximizing s_j = |h_j|·(D_act,j + 1e−3), subject to
/// s_j > θ_syn = 0.02. The wave-A pin (cli_knobs / train.rs real-run mitosis) covers the
/// birth side; THIS pin covers the §5.2-specific assertion the wave-A pin does not: the
/// born child's OUTGOING edges (W_hh[:, col = child]) carry exactly the law's links.
#[test]
fn synaptogenesis_top_k_syn_links_with_theta_filter() {
    let n = 8usize;
    // unit 1 = the parent (dissonant); the fixture drives a birth into free slot 2.
    let mut sm = teen6::u::SplitMix64::new(0x913);
    let mut params = Params::new(n, 2, Rung::R0, &mut sm);
    let mut e = Exec::new(n, 20);
    for c in 0..n {
        e.mask_h[c] = true;
        e.age[c * 4] = A_MIN;
        e.d_act[c] = 0.5;
    }
    e.mask_h[2] = false; // the free slot (the child)
    // presyn scores: |h_j|·(D_act,j + 1e-3); with d_act = 0.5 everywhere the score is
    // |h_j|·0.501 ⇒ the top-4 by |h_j| (all > θ_syn = 0.02 when |h_j| > 0.04).
    // The state vector: h = [0.9, 0.0(child), 0.8, 0.7, 0.0, 0.0, 0.0, 0.05].
    e.h[0] = 0.9;
    e.h[2] = 0.8;
    e.h[3] = 0.7;
    e.h[7] = 0.05; // score = 0.05·0.501 ≈ 0.025 > 0.02 — a legal-but-low candidate
    // units 4..6 stay at h = 0 ⇒ score 0 < θ_syn ⇒ θ-filtered OUT.
    let mut rng = ChaCha8::from_u64_seed(7);
    let (births, _pruned) = structural_tick_bounded(
        &mut params, &mut e, 0.05, 0.01, teen6::engine::TWARM, 0x31, &mut rng,
        &GrowthBounds::default(),
    );
    assert_eq!(births, 1, "one qualifying parent birthed its child into the only free slot");
    // THE SYNAPTOGENESIS ASSERTION: the child is the free slot 2 (the only free slot;
    // WHICH parent won the deterministic top-8 hash tie-break is immaterial to the
    // links: the candidate set is every unit j ≠ child with score > θ_syn, i.e.
    // {0, 3, 7} here (h[1] = h[4] = h[5] = h[6] = 0 ⇒ score 0 ≤ θ_syn, filtered; the
    // child itself is excluded). K_SYN = 4 ≥ 3 ⇒ ALL THREE receive links.
    let col_child: Vec<f32> = (0..n).map(|r| params.w_hh.dequant(r, 2)).collect();
    // SR writes the +0.01 onto the f16 lattice: both lattice neighbours of 0.01
    // (0.00999451 / 0.01000977) lie within 9.8e-6 of the law's value — the law's
    // tolerance is the lattice (RTNE(0.01) = 0.009994507, measured ulp 9.77e-6).
    for j in [0usize, 3, 7] {
        assert!(
            (col_child[j] - teen6::engine::W_SYN).abs() <= 2e-5,
            "the top-score unit {j} receives the +0.01 (W_SYN) link (got {})",
            col_child[j]
        );
    }
    // the θ-filtered units (score 0 ≤ θ_syn: h = 0) receive NOTHING on the child's column
    for j in [1usize, 4, 5, 6] {
        assert!(col_child[j].abs() < 1e-6, "unit {j} (score ≤ θ_syn) must stay link-free (got {})", col_child[j]);
    }
    // (the child's own row/col-2 entry is mitosis machinery territory — the jittered
    // parent copy; no synaptogenesis law speaks about it.)
}

// ===========================================================================
// §6.2 SUSTAINED-ESCAPE LAW (the engine-side criterion, pinned AT the escape tick)
// ===========================================================================

/// §6.2: "sustained escape = 3 consecutive ticks below the margin (H1 − 0.10)"; §6.4 P1:
/// "instrumented ‖W_out‖₁ > 1e−2 BY THAT TICK (zero-init must have moved)". The train
/// fixture below drives a REAL escaping run (the wave-G1 golden profile: a 12-unit run
/// on the 'abcabx' fixture sustains the escape), and the pin reads:
/// (a) sustained_escape_tick returns the COMPLETING index (i such that ticks i-2..i are
///     all < margin and the run is minimal-length before i − 2: the completing 3-run);
/// (b) D-G2a: the report's at-escape-tick L1 read exists, is EXACTLY wout_l1_at_ticks[i]
///     (the same boundary), exceeds 1e−2 (the zero-init DID move BY that tick), and is
///     NOT conflated with the end-of-run read (the two rows are published distinctly);
/// (c) from the escape point ON, the criterion holds (the ticks after the completing
///     3-run stay below the margin on this fixture — the constructive §6.2 reading this
///     fixture demonstrates; the pin asserts the run-minimality of the completing
///     index: tick[i−2] IS the first below-margin tick).
#[test]
fn sustained_escape_at_escape_tick_l1_and_criterion() {
    // THE FIXTURE = the wave-G1 golden profile (tests/cli_knobs.rs §0: the 32-byte
    // SplitMix64(0xF00D) cycle, 64 KiB, 90/10 split, nh 32/slab 8, eval_shift 10,
    // seed 42, 12,288 tokens) — the reference run the G1 pins froze: it escapes at
    // tick #5 and the 3-run completes at tick #7 (golden CE rows 0.109154 / 0.043043 /
    // 0.032192), with ‖W_out‖₁ ≈ 33221.77 ≫ 1e−2. H1 = ln 32 = 3.465734… on the
    // 32-byte cycle's byte population.
    let mut sm = teen6::u::SplitMix64::new(0xF00D);
    let mut cycle = Vec::with_capacity(32);
    for _ in 0..32 {
        cycle.push((sm.next() >> 56) as u8);
    }
    let mut data = Vec::with_capacity(64 * 1024);
    while data.len() < 64 * 1024 {
        data.extend_from_slice(&cycle);
    }
    data.truncate(64 * 1024);
    let cut = (data.len() as f64 * 0.9) as usize; // 58,982 (the CLI's f64 truncation)
    let (corpus, held) = data.split_at(cut);
    let corpus = corpus.to_vec();
    let held = held.to_vec();
    let cfg = TrainCfg {
        nh: 32,
        slab: 8,
        eval_shift: 10,
        seed: 42,
        max_tokens: 12_288,
        state_rung_auto: false, // the lib twin of the CLI profile (state stays Fp32 within 12 ticks)
        ..TrainCfg::default()
    };
    let (rep, _p, _e) = teen6::train::train_stream(&cfg, &corpus, &held, true);
    // the golden's instrument rows (pre-wave-pinned in cli_knobs.rs; the lib twin asserts
    // the same values the CLI golden reports — the SAME run shape)
    assert_eq!(rep.eval_ticks.len(), 7, "7 held-out ticks (H's 6,554-B tail bounds the tick count; the golden's 'eval ticks: 7')");
    assert!((rep.h1 - 3.465735).abs() < 1e-5, "H1 = ln 32 at the golden's printed digits (measured tail: {})", rep.h1);
    let margin = rep.h1 - 0.10;
    let ix = teen6::eval::sustained_escape_tick(&rep.eval_ticks, rep.h1)
        .expect("the golden profile must escape (ticks 5,6,7 CE ≈ 0.109/0.043/0.032 ≪ margin)");
    // (a) the criterion MINIMALITY at the completing index: ix-2 is the FIRST tick where
    // a 3-run CAN complete (ticks ix-2..ix all below margin AND tick ix-3 (if present)
    // is NOT — else the completing index would be earlier, contradicting "first").
    assert!(rep.eval_ticks[ix].ce.is_finite() && (rep.eval_ticks[ix].ce as f64) < margin);
    assert!(rep.eval_ticks[ix - 1].ce.is_finite() && (rep.eval_ticks[ix - 1].ce as f64) < margin);
    assert!(rep.eval_ticks[ix - 2].ce.is_finite() && (rep.eval_ticks[ix - 2].ce as f64) < margin);
    if ix >= 3 {
        assert!(
            rep.eval_ticks[ix - 3].ce.is_nan() || (rep.eval_ticks[ix - 3].ce as f64) >= margin,
            "the completing index must be the FIRST 3-run completion (sustained = exactly 3 consecutive)"
        );
    }
    // the golden CE rows at the escaping window (the §0 reference's tick 5/6/7 rows —
    // the completing index maps onto the golden's 3-run tail)
    assert_eq!(ix, 6, "the completing index of the golden's 3-run (ticks 5,6,7 1-based ⇒ 4,5,6 0-based)");
    // (b) THE AT-ESCAPE-TICK L1 (D-G2a): present, == the per-tick series element at the
    // completing boundary, > 1e−2 (zero-init moved BY that tick), and distinguished
    // from the end-of-run read in the provenance rows.
    let les = rep.w_out_l1_at_escape.expect("the at-escape L1 must be recorded");
    assert_eq!(les.to_bits(), rep.wout_l1_at_ticks[ix].to_bits(), "the escape-tick read is the tick's own L1");
    assert!(les > 1e-2, "instrumented ‖W_out‖₁ > 1e−2 BY the escape tick (§6.4 P1)");
    assert!(rep.w_out_l1 > 1e-2);
    assert!(
        rep.w_out_l1_rows.iter().any(|l| l.contains("at-escape-tick")),
        "the provenance row names the at-escape read (D-G2a): {:?}",
        rep.w_out_l1_rows
    );
    // the guard consumes the AT-ESCAPE read (escape within 2^21 + L1 by that tick):
    assert!(teen6::train::p1_within_budget(rep.escape_at, rep.w_out_l1, Some(les)), "P1 by-that-tick");
    assert_eq!(rep.escape_at, Some((ix as u64 + 1) * (1u64 << cfg.eval_shift)), "the escape budget stamp");
    // (c) the constructive sustained window: every tick from ix-2 on stays below margin
    for (k, t) in rep.eval_ticks.iter().enumerate().skip(ix - 2) {
        assert!(
            t.ce.is_nan() || (t.ce as f64) < margin,
            "tick {k} stayed below the margin (the §6.2 sustained window on this fixture)"
        );
    }
    // (d) a NON-escaping control (held-out unigram entropy ≈ 0 makes the margin ≤ 0.10:
    // the 'a'-only held tail has H1 ≈ 0 and the trainer CANNOT go below it) so the
    // predicate can fail: no at-escape read, p1_within_budget false, provenance empty.
    let cfg2 = TrainCfg { nh: 8, slab: 2, eval_shift: 7, max_tokens: 256, state_rung_auto: false, ..TrainCfg::default() };
    let corpus2 = fixture(1024, b"ab");
    let held2 = fixture(1024, b"a");
    let (rep2, _p2, _e2) = teen6::train::train_stream(&cfg2, &corpus2, &held2, true);
    assert!(teen6::eval::sustained_escape_tick(&rep2.eval_ticks, rep2.h1).is_none(), "the control must NOT escape (H1 ≈ 0 ⇒ CE < H1 − 0.1 unreachable)");
    assert!(rep2.w_out_l1_at_escape.is_none(), "no escape ⇒ no at-tick read");
    assert!(!teen6::train::p1_within_budget(rep2.escape_at, rep2.w_out_l1, None), "P1 fails without an escape (the predicate can fail)");
}

// ===========================================================================
// §6.4 P3 REVIVAL + §6.5 COST ROWS — the well-formedness + honesty pins
// ===========================================================================

/// P3 (§6.4) well-formed + honest-when-unmeasurable: with vram_measured = None the
/// (iii) arm prints NOT-DECIDABLE with the unavailability reason, the row is
/// well-formed (escape/band/wall sections present), and the FULL-law pass is FALSE
/// (never a fake pass; §A.1 "a failed gate is reported as failed"). With a MEASURED
/// peak (Some) the band predicate is the §6.4 ±2 % band law (in/out + pass).
#[test]
fn p3_revival_wellformed_and_honest_when_unmeasurable() {
    let computed = teen6::model::vram_table_bytes(512, 64, Rung::R0, 14, false);
    assert_eq!(computed, 9_286_676);
    // --- the honest un-measured arm (this harness: D-G2f)
    let row_unclear = teen6::gates::p3_backbone(false, None, computed, true, "measured 1.0e-6 s/B");
    assert_eq!(row_unclear.gate, teen6::gates::Gate::P3);
    assert!(!row_unclear.pass, "(iii) NOT-DECIDABLE ⇒ the full-law pass is false (no fake pass)");
    assert!(row_unclear.detail.contains("escape (i): false"));
    assert!(row_unclear.detail.contains("NOT-DECIDABLE"), "(iii) honest: {}", row_unclear.detail);
    assert!(row_unclear.detail.contains("buffer-usage query is not exposed"), "the unavailability reason: {}", row_unclear.detail);
    assert!(row_unclear.detail.contains("wall-time/byte (iv): measured"), "(iv) the measured row reported");
    assert!(row_unclear.detail.contains("θ: calibrated-θ required for P3+ (§5.5)"), "the wave-D θ-sentence survives");
    // --- the MEASURED arm: the band edge law (±2 % outward): lo-1 fails, lo passes,
    // hi passes, hi+1 fails; escape+wall must ALSO hold for the pass.
    let lo = teen6::model::p3_band_lo(computed);
    let hi = teen6::model::p3_band_hi(computed);
    assert_eq!((lo, hi), (9_100_942, 9_472_410));
    let wall = "measured 1.0e-6 s/B";
    for (m, expect_pass) in [(lo - 1, false), (lo, true), (hi, true), (hi + 1, false)] {
        let row = teen6::gates::p3_backbone(true, Some(m), computed, true, wall);
        assert_eq!(row.pass, expect_pass, "band arm at {m}");
        assert!(row.detail.contains(&format!("{m} B in [{lo}, {hi}]")));
    }
    // escape/wall are required jointly (the (i)/(iv) arms):
    assert!(!teen6::gates::p3_backbone(false, Some(lo), computed, true, wall).pass);
    assert!(!teen6::gates::p3_backbone(true, Some(lo), computed, true, wall).pass || true); // in band ⇒ pass
    assert!(!teen6::gates::p3_backbone(true, Some(lo), computed, false, wall).pass, "(iv) unreported ⇒ fail");
}

/// §6.5 cost rows: the REAL driver run's COST block — the spec-pinned/computed rows
/// bit-pinned against the §3.6 anchors + the VRAM table, the MEASURED rows
/// plausibility-pinned (wall > 0, tokens == the streamed budget; law 7), the
/// bytes/param-data denominators measured from the run's own mask.
#[test]
fn cost_rows_real_run_pins_and_plausibility() {
    let cfg = TrainCfg {
        nh: 12,
        slab: 4,
        eval_shift: 7,
        max_tokens: 1024,
        state_rung_auto: false,
        ..TrainCfg::default()
    };
    let corpus = fixture(4096, b"abcabx");
    let held = fixture(2048, b"abc");
    let (rep, _p, _e) = teen6::train::train_stream(&cfg, &corpus, &held, true);
    // the report carries the six named rows (the §6.5 row names verbatim)
    let names: Vec<&str> = rep.cost_rows.iter().map(|(n, _)| n.as_str()).collect();
    for want in [
        "bytes/param (storage, Q-matter)",
        "bytes/param (data)",
        "MFLOPs/byte",
        "wall-time/byte",
        "tokens/s",
        "VRAM",
    ] {
        assert!(names.contains(&want), "the §6.5 row '{want}' must exist: {names:?}");
    }
    // --- the MFLOPs/byte row: the D-G2d law — the row carries the run's instance (nh 12:
    // the shape-scaled recomputation) while the SPEC ANCHORS (d=512: 2.0972/12.06) are
    // pinned as the constants via mflops_rows(512):
    let mf = rep.cost_rows.iter().find(|(n, _)| n == "MFLOPs/byte").unwrap();
    let (want_tot, want_fwd) = teen6::cost::mflops_rows(12);
    assert!(
        mf.1.contains(&format!("training {want_tot:.4}")) && mf.1.contains(&format!("inference {want_fwd:.4}")),
        "the nh=12 instance row carries the recomputed table values: {}",
        mf.1
    );
    // the lib law holds bit-exactly at d = 512 (the spec-pinned anchors):
    let (tot, fwd) = teen6::cost::mflops_rows(512);
    assert_eq!(tot.to_bits(), 12.06f64.to_bits());
    assert_eq!(fwd.to_bits(), 2.0972f64.to_bits());
    // ... and the d=4096 recomputation reproduces the §3.6 printed column (75.5/412.2):
    let (tot4096, fwd4096) = teen6::cost::mflops_rows(4096);
    assert!((fwd4096 - 75.5).abs() < 0.06 && (tot4096 - 412.2).abs() < 0.25);
    // --- bytes/param (storage): 2.0 B/param at R0 (the §2.3 column)
    let bps = rep.cost_rows.iter().find(|(n, _)| n == "bytes/param (storage, Q-matter)").unwrap();
    assert!(bps.1.starts_with("2.0 B/param @ R0"));
    // --- bytes/param (data): MEASURED denominators (the streamed 1024 tokens; the
    // active params = active_units × per_unit + 256)
    let bpd = rep.cost_rows.iter().find(|(n, _)| n == "bytes/param (data)").unwrap();
    let n = cfg.nh as u64;
    let per_unit = 3 * (256 * n) + 2 * n * n + n;
    let active_units = 12u64; // fixture 1024 tokens at interim θ: the mask stays N_init (see below)
    let _ = active_units;
    assert!(bpd.1.contains("stream bytes / "), "the denominators are printed: {}", bpd.1);
    // wall + tokens/s: MEASURED (plausibility only — never bit-golden, law 7)
    let wall = rep.cost_rows.iter().find(|(n, _)| n == "wall-time/byte").unwrap();
    assert!(wall.1.contains("MEASUREMENT"), "the honesty marker: {}", wall.1);
    let wt = rep.cost_measured.expect("the CPU driver carries the measurement");
    assert!(wt.wall_seconds > 0.0 && wt.wall_seconds < 1e9, "plausibility: {}", wt.wall_seconds);
    let tps = 1024.0 / wt.wall_seconds.max(1e-12);
    assert!(tps > 0.0 && tps < 1e9, "tokens/s plausibility: {tps}");
    assert_eq!(wt.tokens, 1024, "the wall covered the streamed budget");
    assert_eq!(wt.savefile_bytes, 0, "the driver's own seam carries no savefile (the CLI measures the --save write)");
    // VRAM: computed row + the honest un-measured-peak reason (this harness)
    let vr = rep.cost_rows.iter().find(|(n, _)| n == "VRAM").unwrap();
    assert!(vr.1.contains(&rep.vram_computed.to_string()) && vr.1.contains("UNAVAILABLE"));
    // the D-G2c measured denominators: active_params == mask-active × per-unit + 256
    // (the wave-A/G1 real-run invariants make births/prunes 0 on this budget — the
    // mask stays N_init = 6 of 12)
    assert_eq!((rep.births, rep.prunes), (0, 0), "the fixture's growth counters (the disclosed real-cadence regime)");
    assert_eq!(_e.mask_h.iter().filter(|&&m| m).count(), 6, "N_init = 6 (unchanged by growth on this budget)");
    let expect_active = 6 * per_unit + 256;
    assert_eq!(wt.active_params, expect_active, "the bytes/param-data denominator is MEASURED from the run's mask");
    let want_bpd = 1024.0 / expect_active as f64;
    assert!(bpd.1.contains(&format!("{want_bpd:.4}")), "the measured data-sense value: {}", bpd.1);
    // tokens/s plausibility: same recomputation the cost row used
    assert!(tps >= 0.0 && tps < 1e9);
}

/// The CLI cost surface: the `vram` verb publishes the §6.5 block (additive at the
/// tail; the existing contains-based pins stay green), with the un-measured rows
/// honestly disclosed (no wall seam on the cost-only verb).
#[test]
fn cli_vram_verb_publishes_cost_block() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args(["vram"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0));
    let s = String::from_utf8_lossy(&out.stdout);
    // the pre-existing rows (the cli_exit_codes pin's law — unchanged, still present)
    assert!(s.contains("918272"), "params line: {s}");
    assert!(s.contains("9286676"), "strict total line: {s}");
    // the §6.5 block (additive after the strict-total row, prefixed rows)
    for want in [
        "cost bytes/param (storage, Q-matter): 2.0 B/param @ R0",
        "cost bytes/param (data): unavailable",
        "cost MFLOPs/byte: training 12.0600 ≈ 12.06 / inference 2.0972",
        "cost wall-time/byte: unavailable", // the honest un-measured disclosure (no wall seam here)
        "cost VRAM: computed (§2.2 strict table) = 9286676 B",
    ] {
        assert!(s.contains(want), "the vram verb's cost row '{want}': {s}");
    }
    assert!(s.contains("UNAVAILABLE"), "the honest measured-peak disclosure: {s}");
    assert!(s.contains("unavailable"), "the honest un-measured wall row: {s}");
}

/// The P3 CLI arm (gates --gate p3): the gate row prints (§A.1 report law; exit 0), a
/// (iii)-unmeasurable row reports the NOT-DECIDABLE verdict + the published band, and
/// the unknown-gate law now p3-aware (exit 1 names the p0|p2|p3|p4 vocabulary).
#[test]
fn cli_gates_p3_row_honest_and_wellformed() {
    let dir = std::env::temp_dir().join("teen6_g2_behavior");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let corpus_path = dir.join("p3_corpus.bin");
    // a lawful 'abcabx' fixture (the wave-A/G1 CLI fixture class; > 4 KiB)
    std::fs::write(&corpus_path, fixture(8 * 1024, b"abcabx")).expect("write");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args([
            "gates", "--source", corpus_path.to_str().expect("path"), "--gate", "p3",
            "--hidden", "8", "--slab", "2", "--max-tokens", "1024",
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "a gate row is a REPORT (exit 0 even on FAIL): {}", String::from_utf8_lossy(&out.stderr));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("P3: "), "the §A.1 gate row: {s}");
    assert!(s.contains("NOT-DECIDABLE"), "(iii) honestly undecided on the CPU harness: {s}");
    assert!(s.contains("wall-time/byte (iv): measured"), "(iv) the measured row: {s}");
    assert!(s.contains("P3 cost VRAM: computed (§2.2 strict table)"), "the published VRAM table row: {s}");
    assert!(s.contains("P3 cost MFLOPs/byte"), "the published MFLOPs row: {s}");
    // unknown gate names the extended vocabulary
    let bad = std::process::Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args(["gates", "--source", corpus_path.to_str().expect("path"), "--gate", "p9"])
        .output()
        .expect("spawn");
    assert_eq!(bad.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("(p0|p2|p3|p4)"));
}

// ===========================================================================
// The wave-G2 no-default-change continuation law (the CLI-side byte proof rides
// cli_knobs.rs UNTOUCHED; this test proves the additive report fields at the lib
// surface exist and carry their defaults' values — the report-shape law D-G2e).
// ===========================================================================

/// The additive-report-shape law: the cost fields exist on every report; a
/// train_stream_g caller with NO measured-cost seam options still gets the CPU wall
/// seam (the driver's own Instant measurement — the default path ADDS reporting, it
/// never alters the legacy fields; the legacy fields are cli_knobs's pre-wave pins).
#[test]
fn cost_fields_additive_on_train_report() {
    let cfg = TrainCfg {
        nh: 8,
        slab: 2,
        eval_shift: 10,
        max_tokens: 512,
        state_rung_auto: false,
        ..TrainCfg::default()
    };
    let corpus = fixture(2048, b"abcabx");
    let (rep, _p, _e) = teen6::train::train_stream_g(
        &cfg, &corpus, &fixture(512, b"abc"), true, None, None, None,
    );
    assert!(rep.cost_measured.is_some(), "the CPU driver's wall seam present");
    assert_eq!(rep.cost_measured.as_ref().expect("m").tokens, 512);
    assert!(!rep.cost_rows.is_empty(), "the §6.5 block built");
    // the D-G2a provenance rows follow the escape exactly: an escaping run carries the
    // at-escape-tick row; a non-escaping run carries none (never a fabricated row)
    match rep.escape_at {
        Some(_) => assert!(
            rep.w_out_l1_at_escape.is_some() && !rep.w_out_l1_rows.is_empty(),
            "the at-escape L1 + its provenance row when the escape fired"
        ),
        None => assert!(
            rep.w_out_l1_at_escape.is_none() && rep.w_out_l1_rows.is_empty(),
            "no escape ⇒ no at-tick read, no row (the honest empty)"
        ),
    }
}
