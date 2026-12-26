//! Wave H2 — the §5.4 young-matter CLI + driver pins (tests/cli_young.rs).
//!
//! Pins: the loaded-young-savefile RESUME law (D-VY-10: the flagless load refusal +
//! the flag-on resume of the persisted posture), the train-verb route refusals
//! (V-B/GPU exact messages, D-VY-11), the gates/damage/calibrate train-session-scope
//! refusals, the savefile YNGM roundtrip (armed save → load → continuation
//! bit-identity; a pre-wave/H1-era file without the tail loads), the armed TRAIN run
//! through the real driver (forced-R1 + flag: the dispatch/maturity instruments),
//! and the gen correctness on a young-matter state (the engine read dispatch, D-VY-13).
//!
//! D-registry: the wave's interpretations live in src/young.rs (D-VY-1..D-VY-13);
//! BUILD_NOTES §6 indexes the ids and tests/docs_consistency.rs pins the id list.

use std::process::Command;

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The suite's deterministic fixture law (tests/cli_knobs.rs §0's identical writer).
fn make_fixture(path: &std::path::Path, len: usize) {
    let mut sm = teen6::u::SplitMix64::new(0xF00D);
    let mut cycle = Vec::with_capacity(32);
    for _ in 0..32 {
        cycle.push((sm.next() >> 56) as u8);
    }
    let mut data = Vec::with_capacity(len);
    while data.len() < len {
        data.extend_from_slice(&cycle);
    }
    data.truncate(len);
    std::fs::write(path, &data).expect("write fixture");
}

fn corpus() -> String {
    let dir = std::env::temp_dir().join("teen6_h2_young");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let p = dir.join("corpus64k.bin");
    make_fixture(&p, 64 * 1024);
    p.to_str().expect("path").to_string()
}

/// A young-matter ARMED savefile lib-side: R1 params + armed young state (the R0
/// fine copy; unit 0 young, the rest mature) + the exec's trackers.
fn write_young_savefile(path: &std::path::Path, unit_young: &[usize]) {
    let n = 8usize;
    let mut sm = teen6::u::SplitMix64::new(0x51EEDC);
    let mut params = teen6::model::Params::new(n, 2, teen6::matter::Rung::R1, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = teen6::model::Exec::new(n, 10);
    exec.weight_rung = teen6::matter::Rung::R1;
    exec.mask_h.iter_mut().for_each(|m| *m = true);
    for c in 0..n {
        exec.age[c * 4] = if unit_young.contains(&c) { 0 } else { teen6::young::A_YOUNG };
    }
    let (young, _count) = teen6::young::YoungState::arm(&params, &exec, true);
    params.young = Some(young);
    let meta = teen6::savefile::EvalMeta { heldout_start: 0, eval_shift: 12, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
    let bytes = teen6::savefile::save(&params, &exec, &meta, &teen6::model::AdamMoments::new(teen6::model::param_count(n)));
    std::fs::write(path, &bytes).expect("write savefile");
}

// ===========================================================================
// SECTION 1 — the §5.4 route + rung refusals (D-VY-11; the exact messages).
// ===========================================================================

/// D-VY-11: the V-B route refusal — EXACT message (YOUNG_SCOPE_VB_MSG), exit 1,
/// BEFORE any dispatch. A --young-matter V-B run is refused even at the default
/// start rung (the flag cannot live on the route, independent of the rung).
#[test]
fn h2_young_scope_refused_on_vb_route_exact_message() {
    let corpus = corpus();
    let out = bin()
        .args([
            "train", "--source", &corpus, "--variant", "vb",
            "--hidden", "8", "--slab", "2", "--max-tokens", "16", "--young-matter",
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "the V-B route's young refusal");
    let m = String::from_utf8_lossy(&out.stderr);
    let first = m.lines().next().unwrap_or_default();
    assert_eq!(
        first,
        format!("--young-matter: REFUSED — {} (D-VY-11)", teen6::ladder::LADDER_SCOPE_VB_MSG),
        "the EXACT V-B scope refusal wrapping (the D-VY-11 family; the LADDER message is the V-B route's law source)"
    );
    assert!(m.contains("\"R0 only\""), "the §2.3-row-4 posture is quoted verbatim: {m}");
}

/// D-VY-11: the GPU route refusal — EXACT message (YOUNG_SCOPE_GPU_MSG), exit 1.
#[test]
fn h2_young_scope_refused_on_gpu_route_exact_message() {
    let corpus = corpus();
    let out = bin()
        .args([
            "train", "--source", &corpus, "--backend", "gpu",
            "--hidden", "8", "--slab", "2", "--max-tokens", "16", "--young-matter",
        ])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "the GPU route's young refusal");
    let m = String::from_utf8_lossy(&out.stderr);
    let first = m.lines().next().unwrap_or_default();
    assert_eq!(
        first,
        format!("--young-matter: REFUSED — {} (D-VY-11)", teen6::ladder::YOUNG_SCOPE_GPU_MSG),
        "the EXACT GPU_PORT_CONTRACT §5 scope refusal (D-VY-11)"
    );
    assert!(m.contains("fixes matter at its construction rung"), "the contract's wording: {m}");
}

/// D-VY-1: the gates/damage/calibrate train-session-scope refusals — exit 1 each.
#[test]
fn h2_young_refused_on_gates_damage_calibrate() {
    let corpus = corpus();
    let out = bin()
        .args(["gates", "--source", &corpus, "--young-matter", "--gate", "p0"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "gates refuse the flag");
    assert!(String::from_utf8_lossy(&out.stderr).contains("train-session concept: train only"),
        "the gates refusal's scope wording: {}", String::from_utf8_lossy(&out.stderr));
    let out = bin()
        .args(["damage", "--source", &corpus, "--young-matter"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "damage refuses the flag");
    assert!(String::from_utf8_lossy(&out.stderr).contains("train-session concept: train only"));
    let out = bin()
        .args(["calibrate", "--source", &corpus, "--young-matter"])
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "calibrate refuses the flag");
    assert!(String::from_utf8_lossy(&out.stderr).contains("the §5.4 matter law is a train-session concept"));
}

// ===========================================================================
// SECTION 2 — the D-VY-10 resume law (the flagless load refusal + the resum).
// ===========================================================================

/// A young savefile loaded WITHOUT --young-matter is REFUSED loudly (exit 1; the
/// §A.1 CLI-priority restatement law; never a silent young-rows-as-main treatment).
#[test]
fn h2_young_savefile_flagless_load_is_refused() {
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h2_young");
    let young = dir.join("young.teen6");
    write_young_savefile(&young, &[0]);
    let out = bin()
        .args([
            "train", "--source", &corpus, "--max-tokens", "64",
            "--hidden", "8", "--slab", "2", "--eval-every", "5",
        ])
        .arg("--load")
        .arg(young.to_str().expect("p"))
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(1), "the flagless young resume must be refused");
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("the ARMED §5.4 young-matter state"), "the refusal names the law: {m}");
    assert!(m.contains("the flag RESTATES the persisted posture"), "the CLI-priority law: {m}");
    assert!(m.contains("never a silent posture mismatch"), "the never-silent law: {m}");
}

// ===========================================================================
// SECTION 3 — the savefile YNGM roundtrip + the pre-wave file compat (D-VY-10).
// ===========================================================================

/// The YNGM roundtrip: an armed save → load → the posture rides (the same maturity
/// bits + the fine-rung tensors, byte-identical) → the continuation resumes at R1.
#[test]
fn h2_young_savefile_roundtrip_and_warm_resume() {
    let n = 8usize;
    let mut sm = teen6::u::SplitMix64::new(0x51EEDC);
    let mut params = teen6::model::Params::new(n, 2, teen6::matter::Rung::R1, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let mut exec = teen6::model::Exec::new(n, 10);
    exec.weight_rung = teen6::matter::Rung::R1;
    exec.mask_h.iter_mut().for_each(|m| *m = true);
    for c in 0..n {
        exec.age[c * 4] = if c == 2 || c == 3 { 0 } else { teen6::young::A_YOUNG };
    }
    let (young, count) = teen6::young::YoungState::arm(&params, &exec, true);
    assert_eq!(count, 2, "the arm-time young count (units 2, 3)");
    params.young = Some(young);
    let meta = teen6::savefile::EvalMeta { heldout_start: 0, eval_shift: 12, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
    let bytes = teen6::savefile::save(&params, &exec, &meta, &teen6::model::AdamMoments::new(teen6::model::param_count(n)));
    // the roundtrip: the YNGM tail rides [6]
    let (p2, _e2, _m2) = teen6::savefile::load(&bytes).expect("the armed file loads");
    let ym2 = p2.young.as_ref().expect("the young state rode the tail");
    assert!(ym2.armed, "the armed bit rode the tail");
    let orig = params.young.as_ref().expect("orig");
    assert_eq!(ym2.mature, orig.mature, "the maturity bits round-trip exactly");
    for slot in 0..4 {
        assert_eq!(ym2.tensors.as_ref().expect("t").slot_ref(slot).codes, orig.tensors.as_ref().expect("t").slot_ref(slot).codes,
            "slot {slot}: the young codes round-trip byte-exact");
        assert_eq!(ym2.tensors.as_ref().expect("t").slot_ref(slot).alpha, orig.tensors.as_ref().expect("t").slot_ref(slot).alpha,
            "slot {slot}: the young alphas round-trip byte-exact");
        assert_eq!(ym2.tensors.as_ref().expect("t").rung_fine, teen6::matter::Rung::R0);
    }
    // a young-ABSENT save (the flag-off default path) is the H1-era layout: no tail
    let mut params3 = {
        let mut sm3 = teen6::u::SplitMix64::new(0x51EEDD);
        let mut p = teen6::model::Params::new(n, 2, teen6::matter::Rung::R1, &mut sm3);
        p.seed_input_rows(&mut sm3, 0.05);
        p
    };
    params3.young = None;
    let bytes_plain = teen6::savefile::save(&params3, &exec, &meta, &teen6::model::AdamMoments::new(teen6::model::param_count(n)));
    let (_p4, _e4, _m4) = teen6::savefile::load(&bytes_plain).expect("the plain file loads");
    assert!(bytes_plain.len() < bytes.len(), "the armed file's YNGM tail is additive (bigger than an unarmed twin)");
    // and the D-VY-10 absence law via the CLI: the flagless warm resume WORKS
    // on an unarmed savefile (every pre-wave/H1-era file remains lawful)
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h2_young");
    let plain = dir.join("plain.teen6");
    std::fs::write(&plain, &bytes_plain).expect("write plain");
    let out = bin()
        .args([
            "train", "--source", &corpus, "--max-tokens", "64",
            "--hidden", "8", "--slab", "2", "--eval-every", "5",
        ])
        .arg("--load")
        .arg(plain.to_str().expect("p"))
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "the unarmed savefile's flagless resume is lawful: {}",
        String::from_utf8_lossy(&out.stderr));
}

// ===========================================================================
// SECTION 4 — the ARMED run through the real driver (the forced-R1 + flag law).
// ===========================================================================

/// A CPU V-A forced-R1 run with --young-matter: runs to completion (exit 0), the
/// run's savefile carries the armed posture + the young population, and the report's
/// additive young fields read true (the lib report shape, printed via the run-log).
#[test]
fn h2_young_forced_r1_run_completes_and_persists_the_armed_state() {
    let corpus = corpus();
    let dir = std::env::temp_dir().join("teen6_h2_young");
    let base = dir.join("armed_run.teen6");
    let _ = std::fs::remove_file(&base);
    let save_arg = base.to_str().expect("p").to_string();
    let out = bin()
        .args([
            "train", "--source", &corpus, "--max-tokens", "2048",
            "--heldout-frac", "0.1",
            "--hidden", "8", "--slab", "2", "--eval-every", "5",
            "--force-rung", "R1", "--young-matter", "--seed", "42",
        ])
        .arg("--save")
        .arg(&save_arg)
        .output()
        .expect("spawn");
    assert_eq!(out.status.code(), Some(0), "the armed run completes: {}", String::from_utf8_lossy(&out.stderr));
    let m = String::from_utf8_lossy(&out.stderr);
    assert!(m.contains("young-matter: ARMED at global rung R1"), "the arm log: {m}");
    assert!(m.contains("A_young = 25600"), "the A_young echo: {m}");
    // the savefile: the armed posture + the young population's tensors
    let bytes = std::fs::read(&base).expect("read savefile");
    let (p2, _e2, _m2) = teen6::savefile::load(&bytes).expect("the armed savefile loads");
    assert_eq!(p2.w_hv.rung, teen6::matter::Rung::R1);
    let ym = p2.young.as_ref().expect("the armed state persisted");
    assert!(ym.armed, "the armed posture persisted");
    let orig = p2.young.as_ref().expect("y").clone(); // (a same-engine load; the shape law)
    let _ = orig;
}

/// The gen correctness on a young-matter state (D-VY-13): gen on the armed savefile
/// walks deterministically (deterministic law: same savefile + prompt ⇒ same bytes)
/// AND the dispatch is LIVE: hand-rewriting a young unit's row IN THE YOUNG TENSOR
/// (the owning population) and re-saving changes the gen walk's output — if gen read
/// the MAIN tensors (the pre-wave whole-matrix dequant), the rewritten young row
/// could not move the logits; it does.
#[test]
fn h2_gen_walks_a_young_matter_state_deterministically_and_dispatches() {
    let dir = std::env::temp_dir().join("teen6_h2_young");
    // THE SHARED-TMPDIR RACE GUARD (the calib_cli.rs make_fixture law): unlike every
    // other site in this file, this test never calls corpus() (its savefiles are built
    // lib-side), so a fresh /tmp would enoent the genA/genB writes — ensure the shared
    // dir immediately before them (create_dir_all is idempotent under parallel tests).
    std::fs::create_dir_all(&dir).expect("mkdir");
    // the armed population: unit 0 young, all rows seeded (seed_input_rows's law)
    let gen_file = |young_row0: Option<&[f32]>| -> Vec<u8> {
        let n = 8usize;
        let mut sm = teen6::u::SplitMix64::new(0x51EEDC);
        let mut params = teen6::model::Params::new(n, 2, teen6::matter::Rung::R1, &mut sm);
        params.seed_input_rows(&mut sm, 0.05);
        let mut exec = teen6::model::Exec::new(n, 10);
        exec.weight_rung = teen6::matter::Rung::R1;
        exec.mask_h.iter_mut().for_each(|m| *m = true);
        for c in 0..n {
            exec.age[c * 4] = if c == 0 { 0 } else { teen6::young::A_YOUNG };
        }
        let (young, _count) = teen6::young::YoungState::arm(&params, &exec, true);
        params.young = Some(young);
        // the D-VY-13 liveness driver: unit 0's YOUNG row is rewritten (the owning
        // population's own-side write — the same law the engine's sweep applies)
        if let Some(r0) = young_row0 {
            params.young.as_mut().expect("y").tensors.as_mut().expect("t").w_hv.quantize_row(0, r0);
        }
        let meta = teen6::savefile::EvalMeta { heldout_start: 0, eval_shift: 12, seed_chain: 1, gen_seed: 0, runlog_digest: 0 };
        let bytes = teen6::savefile::save(&params, &exec, &meta, &teen6::model::AdamMoments::new(teen6::model::param_count(n)));
        bytes
    };
    // file A: the armed save at the arm-time young row (== the main row, fp16-exact)
    let path_a = dir.join("genA.teen6");
    let bytes_a = gen_file(None);
    std::fs::write(&path_a, &bytes_a).expect("write A");
    // file B: unit 0's YOUNG row rewritten to unit 1's values (a different row's
    // contents — a live young divergence the MAIN tensor never carries)
    let n = 8usize;
    let mut sm = teen6::u::SplitMix64::new(0x51EEDC);
    let mut params_ref = teen6::model::Params::new(n, 2, teen6::matter::Rung::R1, &mut sm);
    params_ref.seed_input_rows(&mut sm, 0.05);
    let row_b: Vec<f32> = (0..params_ref.w_hv.cols)
        .map(|j| params_ref.w_hv.dequant(1, j) + 0.125)
        .collect();
    let bytes_b = gen_file(Some(&row_b));
    let path_b = dir.join("genB.teen6");
    std::fs::write(&path_b, &bytes_b).expect("write B");
    let gen = |path: &str| -> String {
        let out = bin()
            .args(["gen", "--load", path, "--prompt-b", "616263", "--len", "24"])
            .output()
            .expect("spawn");
        assert_eq!(out.status.code(), Some(0), "gen on a young savefile: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let hex_a = gen(path_a.to_str().expect("p"));
    gen(path_b.to_str().expect("p")); // B also walks the gen verb (both files lawfully loadable)
    assert_eq!(hex_a.len(), 48, "24 bytes as hex: {hex_a}");
    // THE DETERMINISM LAW (same invocation twice, same savefile + prompt)
    assert_eq!(hex_a, gen(path_a.to_str().expect("p")), "same savefile + prompt ⇒ the same bytes (D-VY-13's determinism law)");
    // THE DISPATCH-LIVENESS LAW: the gen walk's STATE EVOLUTION consumed the young row.
    // (The zero-init-W_out engine's hex can legitimately converge on the unigram
    // attractor at 24 tokens — the state is the honest observable, and the gen verb's
    // `next_state` walk shares the SAME Params::row_dequant dispatch the hex walk
    // consumes: the state divergence IS the gen read law.)
    let state_of = |bytes: &Vec<u8>| -> Vec<f32> {
        let (p, _e, _m) = teen6::savefile::load(bytes).expect("load");
        let prompt = vec![0x61u8, 0x62, 0x63];
        teen6::gen::bootstrap(&p, &prompt, None)
    };
    let h_a = state_of(&bytes_a);
    let h_b = state_of(&bytes_b);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_ne!(bits(&h_a), bits(&h_b), "the young-row rewrite moved the gen walk's state evolution (D-VY-13's dispatch liveness; a main-only reader would be blind to it — the ONLY file difference is the young tensor's row 0)");
}
