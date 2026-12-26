//! Docs-consistency pins (task.md wave F): documentation here is a pinned artifact,
//! not prose. Three tiny, honest checks:
//!
//! (1) BUILD_NOTES.md exists and cites EVERY D- deviation-registry id grep-derivable
//!     from src/ + tests/ — the anti-drift pin. The in-code registry is authoritative
//!     (each D- id lives at full length in its home file); BUILD_NOTES.md §6 is the
//!     master index, and a id missing from the index fails the suite. A new registry
//!     id added in code MUST appear in this const list AND in the notes.
//! (2) GPU_PORT_CONTRACT.md §8 must not claim the shipped G-T7 is "NOT BUILT" — the
//!     C2-era staleness wave F corrected; G-T7 exists as tests/gpu_drift_trace.rs
//!     (both arms hardware-executed on the RADV adapter, green).
//! (3) BUILD_NOTES.md stays a lawful `train --source` corpus (the CLI's 4 KiB floor):
//!     tests/cli_exit_codes.rs::exit_train_bad_eta_is_1 trains on this file, so its
//!     exit-1 must keep meaning "η validation", never a missing/too-small source.

#[test]
fn build_notes_exists_and_cites_every_d_registry_id() {
    let notes = std::fs::read_to_string("BUILD_NOTES.md").expect("BUILD_NOTES.md must exist at the crate root");
    // the §6 section title src/r_gate.rs quotes ('Deviations & decisions')
    assert!(notes.contains("Deviations & decisions"), "the r_gate.rs-cited section title must exist");
    // The D- masters (grep-derivable today from src/ + tests/): core/rgate/engine ids,
    // the Annex C registry D-A1..D-A16 (src/annexc.rs), the damage registry D-C1..C10
    // (src/damage.rs), the calibration registry D-D1..D-D11 (src/calib.rs), the parser
    // honesty note D-E2 (tests/parser_honesty.rs), the wave-I P5 registry D-P5-1..3
    // (src/p5.rs), the wave-J GPU-Annex registry D-J-1..D-J-5 (+ the D-J-3-A..E
    // per-path classes; tests/gpu_calib.rs + src/gpu/mod.rs + src/gpu/shaders/
    // engine.wgsl + tests/gpu_engine_parity.rs + tests/gpu_rung_parity.rs), the
    // wave-K measured-VRAM registry D-K-1..D-K-5 (src/vram_probe.rs) and the
    // wave-L dispatch-decomposition registry D-L-1..D-L-5 (src/gpu/mod.rs).
    // The const count stays 119 (the wave-L law: keep the format EXACTLY per the
    // established per-wave list style).
    const IDS: [&str; 119] = [
        "D-alpha",
        "D-twn",
        "D-init",
        "D-core-bias",
        "D-softcap-grad",
        "D-mask-init",
        "D-struct-burn",
        "D-rgate-weights",
        "D-rgate-gce-ref",
        "D-A1", "D-A2", "D-A3", "D-A4", "D-A5", "D-A6", "D-A7", "D-A8", "D-A9", "D-A10",
        "D-A11", "D-A12", "D-A13", "D-A14", "D-A15", "D-A16",
        "D-C1", "D-C2", "D-C3", "D-C4", "D-C5", "D-C6", "D-C7", "D-C8", "D-C9", "D-C10",
        "D-D1", "D-D2", "D-D3", "D-D4", "D-D5", "D-D6", "D-D7", "D-D8", "D-D9", "D-D10", "D-D11",
        "D-E2",
        "D-G1", "D-G2", "D-G3", "D-G4", "D-G5", "D-G6", "D-G7", "D-G8", "D-G9", "D-G10",
        "D-G11",
        "D-G2a", "D-G2b", "D-G2c", "D-G2d", "D-G2e", "D-G2f", "D-G2g",
        // wave H1 (§4.7 ladder driver; the registry lives in src/ladder.rs)
        "D-VH-1", "D-VH-2", "D-VH-3", "D-VH-4", "D-VH-5", "D-VH-6", "D-VH-7", "D-VH-8",
        "D-VH-9", "D-VH-10", "D-VH-11", "D-VH-12", "D-VH-13", "D-VH-14",
        // wave H2 (§5.4 young matter; the registry lives in src/young.rs)
        "D-VY-1", "D-VY-2", "D-VY-3", "D-VY-3a", "D-VY-4", "D-VY-4a", "D-VY-5",
        "D-VY-6", "D-VY-7", "D-VY-7a", "D-VY-8", "D-VY-9", "D-VY-9b", "D-VY-10",
        "D-VY-11", "D-VY-12", "D-VY-13",
        // wave I (§6.4 P5 research harness; the registry lives in src/p5.rs)
        "D-P5-1", "D-P5-2", "D-P5-3",
        // wave J (GPU Annex A.3/A.4 residual closure; the registries live in
        // tests/gpu_calib.rs (D-J-1 calibration probe / D-J-2 dynamic-offset law
        // mirrored at src/gpu/mod.rs), src/gpu/shaders/engine.wgsl (D-J-3 FMA
        // audit), tests/gpu_engine_parity.rs (D-J-4 CE conditionality) and
        // tests/gpu_rung_parity.rs (D-J-5 the R1 CE-residual causal isolation))
        "D-J-1", "D-J-2", "D-J-3", "D-J-3-A", "D-J-3-B", "D-J-3-C", "D-J-3-D", "D-J-3-E",
        "D-J-4", "D-J-5",
        // wave K (the measured-VRAM-peak fdinfo instrument; the registry lives in
        // src/vram_probe.rs — D-K-1 host-capability probe + fallback ladder
        // (MEASURED: fdinfo live, debugfs root-only, sudo -n unavailable),
        // D-K-2 the delta-sampling law, D-K-3 the wgpu-30 non-exposure
        // MEASURED (…/wgpu-30.0.2/src/api/device.rs public-fn list), D-K-4 the
        // sampling cadence + zero-touch law, D-K-5 the default-path
        // byte-identity law (tests/zz_wavek_step0_probe.rs latch))
        "D-K-1", "D-K-2", "D-K-3", "D-K-4", "D-K-5",
        // wave L (the measured dispatch decomposition + the two landed micro-opts;
        // the registry lives in src/gpu/mod.rs — D-L-1 the STEP-0 latch law
        // (tests/zz_wavel_step0_probe.rs), D-L-2 the dispatch-record table
        // (OPT-1; the WGSL-text lockstep pin in tests/gpu_codegen.rs), D-L-3 the
        // deferred-route bind-group cache (OPT-2; the construction-sweep law),
        // D-L-4 the MEASURED decomposition (the [temp] instrument, reverted;
        // target/waveL_dispatch_probe.txt; the 33/row instrument count), D-L-5
        // the REGISTERED wave-L2 fusion plan (not applied; the contract-amendment
        // precondition + the §A.3 value-parity carve-out sentence))
        "D-L-1", "D-L-2", "D-L-3", "D-L-4", "D-L-5",
    ];
    let mut missing: Vec<&str> = Vec::new();
    for id in IDS {
        if !notes.contains(id) {
            missing.push(id);
        }
    }
    assert!(missing.is_empty(), "BUILD_NOTES.md §6 must cite every D- registry id (missing: {missing:?}); the in-code registry is authoritative — add the id to the index");
}

#[test]
fn gpu_port_contract_s8_does_not_claim_gt7_not_built() {
    let contract = std::fs::read_to_string("GPU_PORT_CONTRACT.md").expect("GPU_PORT_CONTRACT.md must exist");
    let s8 = contract
        .split("## 8.")
        .nth(1)
        .expect("§8 marker")
        .split("## 9.")
        .next()
        .expect("§9 marker (G-T13 addendum bounds the §8 slice)");
    assert!(
        !s8.contains("NOT BUILT"),
        "§8 staleness guard: G-T7 shipped as tests/gpu_drift_trace.rs \
         (gt7_drift_trace_n512_r0_fp32state_64_steps / gt7_drift_trace_r1_int8weights_int8state_n512_32_steps, \
         both hardware-green) — §8 must not reintroduce the C2-era 'NOT BUILT' status"
    );
    // the affirmative side of the guard: the shipped pin names must be what §8 cites
    assert!(s8.contains("gt7_drift_trace"), "§8 must cite the shipped G-T7 pin");
}

#[test]
fn build_notes_stays_a_lawful_train_source_for_the_eta_pin() {
    // tests/cli_exit_codes.rs::exit_train_bad_eta_is_1 uses BUILD_NOTES.md as the
    // train --source; §A.1: the corpus must clear the 4 KiB floor so the exit-1 is
    // the η verdict. (Existence is re-asserted here as the file's third duty.)
    let notes = std::fs::read_to_string("BUILD_NOTES.md").expect("BUILD_NOTES.md must exist at the crate root");
    assert!(
        notes.len() >= 4096,
        "BUILD_NOTES.md must stay ≥ 4 KiB (the CLI corpus floor) so the eta pin exercises the eta-validation path"
    );
}
