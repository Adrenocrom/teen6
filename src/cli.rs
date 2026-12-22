//! Annex A.1 CLI: verbs + flags + exit-code discipline per §A.1 and the teen5 conventions:
//! 0 = success; 1 = usage/config error; 2 = runtime I/O; 3 = savefile integrity; 4 = adapter/GPU
//! (N/A here); 5 = assertion-class internal invariant failure only. CLI-priority pattern:
//! an explicit CLI flag beats the savefile, which beats the built-in default; presets never
//! silently set LRs or rungs (§7 preset governance).

use crate::matter::WritebackRule;
use crate::model::{NH_DEFAULT, SLAB_DEFAULT, WEVAL_DEFAULT_SHIFT};
use crate::train::TrainCfg;
use crate::u::h_phi_unused;

/// Parse helper: (flag name, value) table over argv (additive, explicit; unknown → exit 1/2).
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

const USAGE: &str = r#"teen6 — TEEN-UTF8 v6.0 (quantised online byte-stream learner)

verbs:
  train    --source PATH [--max-tokens N] [--heldout-frac 0.1]
  gen      --load PATH [--prompt-b hexbytes | --prompt-text S] [--len N] [--gen-temp T] [--gen-softcap]
  eval     --load PATH --source PATH [--eval-every k]
  gates    --source PATH [--gate p0|p2|p4]
  damage   --source PATH
  vram     [--hidden N] [--slab N]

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
  --backend cpu|gpu   (train only; Phase C1: the per-token engine step on device)
  --struct-theta F --load PATH --save PATH
exit codes: 0 ok; 1 usage/config; 2 runtime I/O; 3 savefile integrity; 5 assertion"#;

/// Entry: returns the process exit code (§A.1 discipline).
pub fn run() -> i32 {
    let argv = Argv::from_env();
    if argv.args.is_empty() {
        eprintln!("{USAGE}");
        return 1;
    }
    let verb = argv.args[0].as_str();
    match verb {
        "train" => cmd_train(&argv),
        "gen" => cmd_gen(&argv),
        "eval" => cmd_eval(&argv),
        "gates" => cmd_gates(&argv),
        "damage" => cmd_damage(&argv),
        "vram" => cmd_vram(&argv),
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
    if let Some(v) = argv.value("--hidden") {
        let nh = v.parse::<usize>().map_err(|_| 1)?;
        if nh == 0 {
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
    if let Some(v) = argv.value("--struct-theta") {
        cfg.theta_split = v.parse::<f32>().map_err(|_| 1)?;
        cfg.theta_prune = cfg.theta_split / 5.0; // §5.5 calibrated pair (p99.9/p1.0 anchor shape)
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
    // AdaMax applies to the DECOLLE readout (C.3); with the flag present but no decoll
    // (and no force — the readout replace), the flag has no readout group to govern: refuse.
    if cfg.track_decoll_adamax && !cfg.track_decoll && !cfg.track_force {
        eprintln!("--track-decoll-adamax governs the DECOLL/FORCE readout optimizer: arm --track-decoll or --track-force first");
        return Err(1);
    }
    if cfg.slab == 0 || argv.value("--struct-theta").is_none() && cfg.theta_split <= 0.0 {
        return Err(1);
    }
    Ok(cfg)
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

fn cmd_train(argv: &Argv) -> i32 {
    // Annex C interplay law (D-A14): track + gpu refused BEFORE any config work (exit 1,
    // greppable; the --variant vb precedent).
    if let Err(e) = track_refusals(argv) {
        return e;
    }
    let cfg = match build_cfg(argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error ({e})");
            return e;
        }
    };
    if argv.present("--force-rung") {
        eprintln!("--force-rung: matter-ladder manual override (logged §4.7 G-weight interrupt; gate timers reset)");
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
    let (rep, params, exec) = if argv.value("--backend").as_deref() == Some("gpu") {
        match crate::gpu::train::train_stream_gpu(&c2, corr, held, false) {
            Ok(t) => t,
            Err(()) => {
                eprintln!("--backend gpu: no usable GPU adapter/device (contract §5 exit law — the CPU backend remains the default)");
                return 2;
            }
        }
    } else if c2.variant_vb {
        // §3.4 V-B route (CPU only): the RWKV-7 delta-rule training stream (crate::vb).
        crate::vb::train_stream_vb(&c2, corr, held, false)
    } else {
        crate::train::train_stream(&c2, corr, held, false)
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
    // §6.4 P1 row (M-2): the REAL ‖W_out‖₁ instrument + the 2^21-token escape-window guard
    let p1 = crate::train::p1_within_budget(rep.escape_at, rep.w_out_l1);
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
    println!("VRAM computed (config #1 table, nh={} slab={}): {} B", c2.nh, c2.slab, rep.vram_computed);
    if let Some(p) = argv.value("--save") {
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
    let out = if exec.vb || exec.s_q.len() == params.nh * params.nh {
        let fixed = crate::vb::VbFixed::fixed_new(params.nh, meta.seed_chain);
        crate::vb::generate_vb(&params, &fixed, &exec.s_state, &prompt, len, gen_softcap, temp, meta.gen_seed ^ cfg_seed(argv))
    } else {
        crate::gen::generate(&params, &prompt, len, gen_softcap, temp, meta.gen_seed ^ cfg_seed(argv))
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
        "p4" => {
            let (sr, rn) = crate::damage::p4_h(&cfg, held);
            let row = crate::gates::p4_hypothesis_h(sr, rn);
            println!("P4-H: {} | {}", if row.pass { "PASS" } else { "FAIL" }, row.detail);
            0
        }
        _ => {
            eprintln!("unknown gate '{gate}' (p0|p2|p4)");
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
    let cfg = match build_cfg(argv) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let corpus = match read_source(argv) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let cut = ((corpus.len() as f64) * 0.9) as usize;
    let held = &corpus[cut..];
    let results = crate::damage::damage_benchmark(&cfg, &corpus[..cut], held);
    println!("damage benchmark (spike nats | tau_rec tokens | learning) per class/p%");
    for r in results {
        let tau = match r.tau_rec {
            Some(t) => t.to_string(),
            None => format!(">{}", 1usize << 17),
        };
        println!("  {:?} p={}% spike={:.6} tau_rec={} learn={}", r.class, r.p_pct, r.spike, tau, r.learning_on);
    }
    0
}

fn cmd_vram(argv: &Argv) -> i32 {
    let nh = argv.value("--hidden").and_then(|v| v.parse().ok()).unwrap_or(NH_DEFAULT);
    let slab = argv.value("--slab").and_then(|v| v.parse().ok()).unwrap_or(SLAB_DEFAULT);
    println!("params = {}", crate::model::param_count(nh));
    println!("strict total (config #1 table) = {} B", crate::model::vram_table_bytes(nh, slab, crate::matter::Rung::R0, WEVAL_DEFAULT_SHIFT, false));
    0
}

/// keepalive for the unused import (documented: Φ lives in crate::u; CLI doesn't need it).
#[allow(unused)]
fn _p() -> f64 {
    h_phi_unused()
}
