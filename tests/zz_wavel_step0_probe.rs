//! WAVE-L STEP-0 latch — the pre-edit-binary capture probe (the wave-K
//! D-K-5 / tests/zz_wavek_step0_probe.rs shape, wave-L instance).
//!
//! ONE test. On the FIRST run (the PRE-wave-L binary) it parks the combined
//! transcript at `target/waveL_step0_before.txt` — NEVER rewritten afterwards —
//! and on every run it re-captures the SAME transcript from the CURRENT binary
//! into `target/waveL_step0_now.txt` and asserts BYTE-EQUALITY. A mismatch
//! fails here — STOP and fix, never weaken (wave L touches only host-side
//! dispatch lookup/bind-creation caches; every pinned byte must hold).
//!
//! The transcript's three lanes (all deterministic; law 7 — no wall-clock in
//! any compared byte):
//! - A: the flagless default-path CPU train transcript (the wave-K shape: the
//!   cycle32 fixture, `--hidden 32 --slab 8 --max-tokens 12288 --seed 42`) —
//!   the stdout+stderr byte pair the wave-K latch pinned.
//! - B: `teen6 p5-compare --source <8 KiB cycle32> --tokens 512 --seed 42` —
//!   the §6.4-P5 two-arm digest (arm M vs arm F; the D-P5-2 harness law: the
//!   ONE machine-dependent row is the `measured wall:` line and is EXCLUDED
//!   exactly as the wave-I determinism pin excludes it).
//! - C: a deterministic GPU two-route digest IN-PROCESS (the routes wave L
//!   touches): the SAME seeded stream driven through `train_stream_gpu_on` at
//!   gpu_batch = 1 (the DEFERRED route — per-step `bind_with_g13` creation)
//!   and at gpu_batch = 16 (the BATCHED route — the per-batch `bind_group_dyn`
//!   + the per-row +dyn dispatch plan) at n=32/slab=8, 2048 tokens; the lane
//!   records the CE-bit stream / packed matter bytes / instruments digests of
//!   BOTH routes and asserts the two equal (the G-T13 three-way bit law at
//!   this geometry). Any wave-L drift in dispatch order, bindings or kernel
//!   arithmetic shifts BOTH route digests and fails the byte-equality.
//!
//! Adapter-bearing-host law: lane C requires an adapter; adapterless hosts
//! skip the whole probe gracefuly (contract §0/§5 skip law) unless
//! TEEN6_REQUIRE_GPU=1 is set (then absence is the hard failure, the ci law).

// ANCHOR:CORE — the latch body (filled per the skeleton+anchor write protocol).
use std::process::Command;

const LATCH: &str = "target/waveL_step0_before.txt";
const NOW: &str = "target/waveL_step0_now.txt";

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    // the DEFAULT-path capture (both knobs removed from the child env):
    c.env_remove("TEEN6_VRAM_SAMPLE"); // the wave-K measured session stays off
    c.env_remove("TEEN6_REQUIRE_GPU"); // CPU-only child verbs; fixed env
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The deterministic 32-byte-cycle fixture (tests/smoke_train.rs's law:
/// SplitMix64(0xF00D) one cycle, repeated; the smoke/zz_wavek probe's shape).
fn cycle32_fixture(len: usize) -> Vec<u8> {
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
    data
}

/// Lane A + B: the two CLI child invocations (train transcript + p5-compare
/// digest; the measured-wall line excluded from B by the law above).
fn capture_cli_lanes() -> Vec<u8> {
    std::fs::write("target/waveL_step0_fixture.bin", cycle32_fixture(8192))
        .expect("fixture write");
    let mut out = Vec::new();
    // LANE A: the flagless default-path CPU train transcript (the wave-K cmd-B
    // shape verbatim: hidden 32 / slab 8 / max-tokens 12288 / seed 42).
    let a = bin()
        .args([
            "train",
            "--source",
            "target/waveL_step0_fixture.bin",
            "--hidden",
            "32",
            "--slab",
            "8",
            "--max-tokens",
            "12288",
            "--seed",
            "42",
        ])
        .output()
        .expect("spawn train");
    out.extend_from_slice(b"# lane A: teen6 train --source target/waveL_step0_fixture.bin --hidden 32 --slab 8 --max-tokens 12288 --seed 42\n");
    out.extend_from_slice(format!("exit={}\n", a.status.code().unwrap_or(-1)).as_bytes());
    out.extend_from_slice(b"stdout:\n");
    out.extend_from_slice(&a.stdout);
    out.extend_from_slice(b"stderr:\n");
    out.extend_from_slice(&a.stderr);
    // LANE B: the §6.4-P5 two-arm digest (D-P5-2; the 512-token budget keeps the
    // lane cheap; --config first is the pinned default, spelled for the record).
    let b = bin()
        .args([
            "p5-compare",
            "--source",
            "target/waveL_step0_fixture.bin",
            "--tokens",
            "512",
            "--seed",
            "42",
        ])
        .output()
        .expect("spawn p5-compare");
    out.extend_from_slice(b"# lane B: teen6 p5-compare --source target/waveL_step0_fixture.bin --tokens 512 --seed 42\n");
    out.extend_from_slice(format!("exit={}\n", b.status.code().unwrap_or(-1)).as_bytes());
    out.extend_from_slice(b"stdout:\n");
    for line in String::from_utf8_lossy(&b.stdout).lines() {
        // law 7 (D-P5-2): the `measured wall:` row is the ONLY machine-dependent
        // line — EXCLUDED (the wave-I determinism pin's exact filter shape).
        if line.starts_with("measured wall:") {
            out.extend_from_slice(b"measured wall: <excluded (machine-dependent; the D-P5-2 law)>\n");
        } else {
            out.extend_from_slice(line.as_bytes());
            out.push(b'\n');
        }
    }
    out.extend_from_slice(b"stderr:\n");
    out.extend_from_slice(&b.stderr);
    out
}

/// Lane C: the deterministic GPU two-route digest (the routes wave L touches).
/// Both arms go through the REAL driver (train_stream_gpu_on) at the same seed;
/// the lane records fnv digests of every byte-golden surface, then the arms'
/// equality is asserted in-process (the three-way bit law at this geometry).
fn capture_gpu_lane() -> Option<Vec<u8>> {
    use teen6::gpu::train::train_stream_gpu_on;
    use teen6::model::{param_count, AdamMoments};

    // the adapter gate (skip-graceful; REQUIRE_GPU turns skip into failure —
    // the contract §0/§5 law, the gpu_batched_stream::gpu_guard shape).
    // A lock guards the single adapter session (the suite's GPU-lock law).
    static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let g = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let gpu = pollster::block_on(teen6::gpu::Gpu::try_new());
    let Some(_gpu_guard) = gpu else {
        drop(g);
        if std::env::var("TEEN6_REQUIRE_GPU").is_ok() {
            panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5)");
        }
        eprintln!("zz_wavel_step0_probe: no adapter; the GPU lane is skipped (contract §5 skip path; the latch remains lanes A+B)");
        return None;
    };

    let corpus = cycle32_fixture(4096);
    let held = cycle32_fixture(1024);
    // the pin_cfg law (tests/gpu_batched_stream.rs): full-literal cfg, R_gate OFF,
    // fp32 state throughout (the pure-host-path comparison), eval_shift 7.
    let cfg = |batch: usize| teen6::train::TrainCfg {
        nh: 32,
        slab: 8,
        rung: teen6::matter::Rung::R0,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        eval_shift: 7,
        rule: teen6::matter::WritebackRule::SR,
        softcap: true,
        seed: 0x1DEA_600D,
        gen_seed: 0,
        theta_split: 0.05,
        theta_prune: 0.01,
        max_tokens: 2048,
        salt: 0x600D_CAFE,
        state_rung_auto: false,
        state_rung_override: None,
        gpu_batch: batch,
        variant_vb: false,
        track_eprop: false,
        track_force: false,
        track_decoll: false,
        force_dt: 1,
        track_decoll_adamax: false,
        calibrated_theta: None,
        force_rung: false,
        config_preset: None,
        matter_run_named: false,
        young_matter: false,
        warmup: 65_536,
        cooldown_tokens: 51_200,
        age_min: 25_600,
        k_split: 8,
        k_prune: 8,
        save_every: 0,
        reset_rates: false,
        reset_trackers: false,
        freq_lr: false,
        structural_enabled: true,
        fixed_n_init: false,
        optin_vram_sample: false,
    };

    // the run (the driver is a pure function of the cfg + stream: same-seed
    // two runs are the G-T8 bit law, so the lane digest is deterministic).
    let arm = |batch: usize| -> (teen6::train::TrainReport, teen6::model::Params, teen6::model::Exec) {
        train_stream_gpu_on(&cfg(batch), &corpus, &held, true).expect("adapter present")
    };
    let (r_def, p_def, e_def) = arm(1); // the DEFERRED route (per-step bind_with_g13)
    let (r_bat, p_bat, e_bat) = arm(16); // the BATCHED route (per-batch bind_group_dyn)

    // the byte surfaces: CE bits + packed matter bytes + save + instruments.
    let packed_of = |p: &teen6::model::Params| -> (Vec<u8>, Vec<u8>) {
        let mut codes = Vec::new();
        let mut alpha = Vec::new();
        for t in [&p.w_hv, &p.w_ina, &p.w_hh, &p.w_hha, &p.w_out] {
            codes.extend_from_slice(&t.codes);
            alpha.extend_from_slice(&t.alpha);
        }
        for c in p.b.iter().chain(p.b_out.iter()) {
            codes.extend_from_slice(&c.to_le_bytes());
        }
        (codes, alpha)
    };
    let bits_series = |r: &teen6::train::TrainReport| -> Vec<u8> {
        let mut b = Vec::with_capacity(r.gpu_ce_series.len() * 4);
        // gpu_ce_series IS the u32 f32::to_bits series (the report accessor's law).
        for ce in &r.gpu_ce_series {
            b.extend_from_slice(&ce.to_le_bytes());
        }
        b
    };
    let save_of = |p: &teen6::model::Params, e: &teen6::model::Exec, r: &teen6::train::TrainReport| -> Vec<u8> {
        let meta = teen6::savefile::EvalMeta {
            heldout_start: 0,
            eval_shift: 7,
            seed_chain: 0x1DEA_600D,
            gen_seed: 0,
            runlog_digest: teen6::u::fnv1a32(r.struct_run_log.concat().as_bytes()) as u64,
        };
        let adam = AdamMoments::new(param_count(32));
        teen6::savefile::save(p, e, &meta, &adam)
    };

    // ROUTE EQUALITY first (the G-T13 three-way bit law at this geometry):
    assert_eq!(
        bits_series(&r_def), bits_series(&r_bat),
        "wave-L step0 lane C: deferred vs batched CE bits deviate (the three-way law)"
    );
    let (cd, ad) = packed_of(&p_def);
    let (cb, ab) = packed_of(&p_bat);
    assert_eq!(cd, cb, "lane C: deferred vs batched packed codes deviate");
    assert_eq!(ad, ab, "lane C: deferred vs batched packed alphas deviate");
    assert_eq!(
        e_def.e_state_ema.to_bits(), e_bat.e_state_ema.to_bits(),
        "lane C: deferred vs batched e_state EMA bits deviate"
    );
    assert_eq!(r_def.changes, r_bat.changes, "lane C: wb_changes deviate");
    // NON-VACUITY: the digest is sensitive (a different seed must diverge).
    {
        let mut cx = cfg(1);
        cx.seed = 0x1DEA_600E;
        let (rx, _px, _ex) =
            train_stream_gpu_on(&cx, &corpus, &held, true).expect("adapter present");
        assert!(
            bits_series(&r_def) != bits_series(&rx),
            "the lane CE bits must be seed-sensitive (non-vacuity)"
        );
    }

    // the digest rows (fnv1a32 of each surface — the compact latch form).
    let row = |name: &str, data: &[u8]| {
        format!(
            "lane C {name}: fnv={:010x} len={}\n",
            teen6::u::fnv1a32(data),
            data.len()
        )
    };
    let mut out = String::new();
    out.push_str("# lane C: the GPU two-route digest (deferred gpu_batch=1 vs batched gpu_batch=16; n=32 slab=8; 2048 tokens; seed 0x1DEA600D; the G-T13 geometry)\n");
    out.push_str(&row("deferred.ce_bits", &bits_series(&r_def)));
    out.push_str(&row("deferred.codes", &cd));
    out.push_str(&row("deferred.alphas", &ad));
    out.push_str(&row("deferred.save", &save_of(&p_def, &e_def, &r_def)));
    out.push_str(&row("batched.ce_bits", &bits_series(&r_bat)));
    out.push_str(&row("batched.codes", &cb));
    out.push_str(&row("batched.alphas", &ab));
    out.push_str(&row("batched.save", &save_of(&p_bat, &e_bat, &r_bat)));
    out.push_str(&format!(
        "lane C instruments: writes={} changes={} ema_bits={:08x} eval_ticks={} batch_log_rows={}\n",
        r_bat.writes, r_bat.changes, e_bat.e_state_ema.to_bits(),
        r_bat.eval_ticks.len(), r_bat.gpu_batch_len_log.len()
    ));
    drop(_gpu_guard);
    drop(g);
    Some(out.into_bytes())
}

#[test]
fn wavel_step0_latch_and_byte_identity() {
    // 1. the latch (the PRE-wave-L binary ran this once; never rewritten after)
    let gpu_lane = capture_gpu_lane();
    if let Some(lane_c) = gpu_lane {
        if !std::path::Path::new(LATCH).exists() {
            let mut buf = capture_cli_lanes();
            buf.extend_from_slice(&lane_c);
            std::fs::write(LATCH, &buf).expect("latch write");
            println!("waveL step0: LATCH CREATED (target/waveL_step0_before.txt, {} B)", buf.len());
        }
        // 2. the current binary's capture (refreshed every run)
        let mut now = capture_cli_lanes();
        now.extend_from_slice(&lane_c);
        std::fs::write(NOW, &now).expect("now write");
        // 3. the wave-L byte-identity comparison
        let before = std::fs::read(LATCH).expect("latch read");
        println!("waveL step0: latch_bytes={} now_bytes={}", before.len(), now.len());
        assert_eq!(
            before, now,
            "wave-L STEP-0 byte identity — a wave-L edit changed a pinned default-path \
             byte surface; STOP and fix before proceeding (never weaken; the OPT-1/OPT-2 \
             caches must be byte-invisible: same dispatch order, same WGSL, same bindings)"
        );
    } else {
        // adapterless: the CLI lanes still run through the latch machinery with the
        // lanes A+B form ONLY — the latch (if it exists) was captured GPU-attached;
        // a GPU-less run compares only the CLI lanes against their own now-capture
        // (deterministic on the CPU route) and skips the C-lane rows.
        if std::path::Path::new(LATCH).exists() {
            // cannot byte-compare against a GPU-attached latch without lane C;
            // the honest adapterless posture: lanes A+B determinism only.
            let now = capture_cli_lanes();
            let now_again = capture_cli_lanes();
            assert_eq!(now, now_again, "adapterless run: the CLI lanes must be self-deterministic");
        }
    }
}
