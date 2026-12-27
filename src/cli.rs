use crate::config::{MatterRung, StateRung, TrainCfg};
use crate::gpu::driver::TrainFail;

struct Argv {
    args: Vec<String>,
}

impl Argv {
    fn from_env() -> Self {
        Self { args: std::env::args().skip(1).collect() }
    }
    fn value(&self, name: &str) -> Option<String> {
        let mut it = self.args.iter();
        while let Some(a) = it.next() {
            if a == name {
                return it.next().cloned();
            }
        }
        None
    }
}

const USAGE: &str = "usage: teen6 train --source PATH [--max-tokens N] [--heldout-frac F] [--hidden/-d N] [--slab N] [--eta-core F] [--eta-out-factor F] [--matter-rung R0|R1|R2] [--state-rung fp32|fp16|int8] [--seed S] [--save-every N] [--save PATH] [--keep-snapshots K] [--resume PATH] [--budget N] | teen6 eval --load PATH --source PATH [--heldout-frac F] | teen6 gen --load PATH [--prompt-b HEXBYTES | --prompt-text S] [--len N] [--gen-temp F] [--gen-seed U64 | --seed U64] (exit codes: 0 ok; 1 usage, unknown or malformed flag, or a configuration the device refuses; 2 no adapter or runtime I/O; 3 savefile/sidecar integrity)";

const TRAIN_FLAGS: &[&str] = &[
    "--source", "--max-tokens", "--heldout-frac", "--hidden", "-d", "--slab", "--seed",
    "--save-every", "--eta-core", "--eta-out-factor", "--matter-rung", "--state-rung", "--save",
    "--keep-snapshots", "--resume", "--budget",
];

const EVAL_FLAGS: &[&str] = &["--load", "--source", "--heldout-frac"];

const GEN_FLAGS: &[&str] = &[
    "--load", "--prompt-b", "--prompt-text", "--len", "--gen-temp", "--gen-seed", "--seed",
];

fn verb_flags(verb: &str) -> &'static [&'static str] {
    match verb {
        "train" => TRAIN_FLAGS,
        "eval" => EVAL_FLAGS,
        _ => GEN_FLAGS,
    }
}

fn flag_shaped(tok: &str) -> bool {
    tok.starts_with('-') && tok != "-"
}

fn value_slot_ok(v: &str) -> bool {
    !v.starts_with('-') || v.parse::<f64>().is_ok()
}

fn audit_argv(verb: &str, args: &[String]) -> Result<(), i32> {
    let table = verb_flags(verb);
    let mut i = 0usize;
    while i < args.len() {
        let tok = args[i].as_str();
        if !flag_shaped(tok) {
            i += 1;
            continue;
        }
        if !table.contains(&tok) {
            eprintln!("unknown flag: {tok} (teen6 {verb})");
            return Err(1);
        }
        match args.get(i + 1) {
            None => {
                eprintln!("missing value: {tok} (a value is required)");
                return Err(1);
            }
            Some(v) if !value_slot_ok(v) => {
                eprintln!(
                    "missing value: {tok} (the next token '{v}' is another flag; pass the value like '{tok} VALUE')"
                );
                return Err(1);
            }
            Some(_) => i += 2,
        }
    }
    Ok(())
}

fn pnum<T: std::str::FromStr>(flag: &str, v: &str, kind: &str) -> Result<T, i32> {
    match v.parse::<T>() {
        Ok(n) => Ok(n),
        Err(_) => {
            eprintln!("{flag}: value must be {kind} — got '{v}'");
            Err(1)
        }
    }
}

fn prung(flag: &str, v: &str) -> Result<MatterRung, i32> {
    match v.to_ascii_lowercase().as_str() {
        "r0" => Ok(MatterRung::R0),
        "r1" => Ok(MatterRung::R1),
        "r2" => Ok(MatterRung::R2),
        _ => {
            eprintln!("{flag}: value must be R0|R1|R2 (case-insensitive r0|r1|r2) — got '{v}'");
            Err(1)
        }
    }
}

fn pstate(flag: &str, v: &str) -> Result<StateRung, i32> {
    match v {
        "fp32" => Ok(StateRung::Fp32),
        "fp16" => Ok(StateRung::Fp16),
        "int8" => Ok(StateRung::Int8),
        _ => {
            eprintln!("{flag}: value must be fp32|fp16|int8 — got '{v}'");
            Err(1)
        }
    }
}

fn opt_row(name: &str, v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{name}={x:.6}"),
        None => format!("{name}=n/a"),
    }
}

fn read_flag_file(flag: &str, path: &str) -> Result<Vec<u8>, i32> {
    match std::fs::read(path) {
        Ok(b) => Ok(b),
        Err(e) => {
            eprintln!("{flag}: I/O error reading {path} ({e})");
            Err(2)
        }
    }
}

fn load_savefile(
    bytes: &[u8],
) -> Result<(crate::model::Params, crate::model::Exec, crate::savefile::EvalMeta), i32> {
    match crate::savefile::load(bytes) {
        Ok(t) => Ok(t),
        Err(e) => {
            eprintln!("{e}");
            Err(3)
        }
    }
}

fn hex_prompt(v: &str) -> Result<Vec<u8>, i32> {
    let mut prompt = Vec::new();
    if v.len() % 2 != 0 {
        eprintln!("--prompt-b: value must be an even-length hex byte string — got '{v}'");
        return Err(1);
    }
    for c in v.as_bytes().chunks(2) {
        let parsed = std::str::from_utf8(c)
            .ok()
            .and_then(|s| u8::from_str_radix(s, 16).ok());
        if let Some(b) = parsed {
            prompt.push(b);
        } else {
            eprintln!("--prompt-b: malformed hex byte pair after {} bytes", prompt.len());
            return Err(1);
        }
    }
    Ok(prompt)
}

pub fn run() -> i32 {
    let argv_raw = Argv::from_env();
    if argv_raw.args.is_empty() {
        eprintln!("{USAGE}");
        return 1;
    }
    // F-8 help path: `-h`/`--help` anywhere after the program name (before or after the
    // verb) prints the usage on STDOUT and exits 0 — help is not a usage error, so it
    // must not ride the stderr+exit-1 path. `teen6` with no args keeps usage-on-stderr
    // + exit 1.
    if argv_raw.args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return 0;
    }
    let verb = argv_raw.args[0].as_str();
    match verb {
        "train" | "eval" | "gen" => {}
        _ => {
            eprintln!("{USAGE}");
            return 1;
        }
    }
    let mut args = argv_raw.args.clone();
    for a in args.iter_mut() {
        if a == "-d" {
            *a = "--hidden".to_string();
        }
    }
    let argv = Argv { args };
    if let Err(c) = audit_argv(verb, &argv.args[1..]) {
        return c;
    }
    let res = match verb {
        "train" => cmd_train(&argv),
        "eval" => cmd_eval(&argv),
        _ => cmd_gen(&argv),
    };
    match res {
        Ok(c) | Err(c) => c,
    }
}

fn cmd_train(argv: &Argv) -> Result<i32, i32> {
    let source = match argv.value("--source") {
        Some(s) => s,
        None => {
            eprintln!("train: --source PATH is required");
            return Err(1);
        }
    };
    let mut cfg = TrainCfg {
        source,
        max_tokens: 1u64 << 18,
        heldout_frac: 0.1,
        hidden: 512,
        slab: 64,
        eta_core: 1e-4,
        eta_out_factor: 100.0,
        seed: 0x5EED6,
        matter_rung: MatterRung::R0,
        state_rung: StateRung::Fp32,
        save: None,
        save_every: None,
        keep_snapshots: 2,
        resume: None,
        budget: 0,
        prompt_b: None,
        prompt_text: None,
        gen_temp: None,
        gen_seed: None,
    };
    if let Some(v) = argv.value("--max-tokens") {
        cfg.max_tokens = pnum::<u64>("--max-tokens", &v, "an unsigned 64-bit integer")?;
        if cfg.max_tokens == 0 {
            eprintln!("--max-tokens: must be ≥ 1 (0 would train nothing; omit the flag for the default)");
            return Err(1);
        }
    }
    if let Some(v) = argv.value("--heldout-frac") {
        let f = pnum::<f64>("--heldout-frac", &v, "a float (f64)")?;
        // m.2 THE FINITE/RANGE GATE: the driver's `clamp(0.0, 0.999999)` does NOT
        // catch NaN (it survives clamp), and ±inf/out-of-range values silently
        // remap to a near-whole-corpus carve — exit 0 with a lie. Refuse at parse
        // like --eta-core/--gen-temp; every in-range value is bit-identical.
        if !(f.is_finite() && f >= 0.0 && f < 1.0) {
            eprintln!("--heldout-frac: must be a finite float in [0,1) — got '{v}'");
            return Err(1);
        }
        cfg.heldout_frac = f;
    }
    if let Some(v) = argv.value("--hidden") {
        let n = pnum::<usize>("--hidden", &v, "an unsigned integer")?;
        if n == 0 {
            eprintln!("--hidden: must be ≥ 1");
            return Err(1);
        }
        cfg.hidden = n;
    }
    if let Some(v) = argv.value("--slab") {
        cfg.slab = pnum::<u32>("--slab", &v, "an unsigned integer (u32)")?;
        if cfg.slab == 0 {
            eprintln!("--slab: must be ≥ 1 (0 would leave no slab columns to allocate)");
            return Err(1);
        }
        if cfg.slab > 256 {
            let slab = cfg.slab;
            eprintln!("--slab: must be ≤ 256 (the R1/R2 writeback trit scratch is a fixed array<u32, 256>); got {slab}");
            return Err(1);
        }
    }
    if let Some(v) = argv.value("--seed") {
        cfg.seed = pnum::<u64>("--seed", &v, "an unsigned 64-bit integer")?;
    }
    if let Some(v) = argv.value("--save-every") {
        let n = pnum::<u64>("--save-every", &v, "an unsigned 64-bit integer")?;
        if n == 0 {
            eprintln!("--save-every: the cadence must be ≥ 1 (0 means off: omit the flag)");
            return Err(1);
        }
        cfg.save_every = Some(n);
    }
    if let Some(v) = argv.value("--eta-core") {
        let f = pnum::<f64>("--eta-core", &v, "a float (f64)")?;
        if !(f > 0.0 && f.is_finite()) {
            eprintln!("--eta-core: must be finite and > 0 — got '{v}'");
            return Err(1);
        }
        cfg.eta_core = f;
    }
    if let Some(v) = argv.value("--eta-out-factor") {
        let f = pnum::<f64>("--eta-out-factor", &v, "a float (f64)")?;
        if !(f > 0.0 && f <= 100.0 && f.is_finite()) {
            eprintln!("--eta-out-factor: must be finite, > 0 and ≤ 100 — got '{v}'");
            return Err(1);
        }
        cfg.eta_out_factor = f;
    }
    if let Some(v) = argv.value("--matter-rung") {
        cfg.matter_rung = prung("--matter-rung", &v)?;
    }
    if let Some(v) = argv.value("--state-rung") {
        cfg.state_rung = pstate("--state-rung", &v)?;
    }
    if let Some(v) = argv.value("--save") {
        cfg.save = Some(v);
    }
    // W6 KEEP-LAST-K: at least one snapshot must survive a prune (K = 0 would delete
    // EVERY snapshot including the one just written — a usage-level refusal). The
    // prune itself runs after each successful snapshot write (src/gpu/driver.rs).
    if let Some(v) = argv.value("--keep-snapshots") {
        let k = pnum::<usize>("--keep-snapshots", &v, "an unsigned integer")?;
        if k < 1 {
            eprintln!("--keep-snapshots: must be ≥ 1 (0 would delete every snapshot)");
            return Err(1);
        }
        cfg.keep_snapshots = k;
    }
    // W6 F-A2 BUDGET: the total token budget B for the LR schedule. 0 is LAWFUL (= the
    // schedule is off: constant eta, bit-identical to the pre-W6 path) — so unlike
    // --max-tokens there is no "must be ≥ 1" refusal here; the flag is simply absent
    // (cfg.budget stays the 0 default) when the caller wants no schedule.
    if let Some(v) = argv.value("--budget") {
        cfg.budget = pnum::<u64>("--budget", &v, "an unsigned 64-bit integer (0 = off on fresh runs; on --resume 0 falls back to the stored budget)")?;
    }
    // W6 RESUME: --resume PATH names the savefile to continue from; the sidecar is
    // PATH + ".opt" and is loaded automatically by the driver (a missing sidecar is a
    // natural I/O error there → exit 2). --resume MAY coexist with --save (the
    // continued run writes its OWN artifacts at /save); the shape laws (nh/slab/rung/
    // state must match the file, checked in driver.rs) surface as exit 3.
    if let Some(v) = argv.value("--resume") {
        cfg.resume = Some(v);
    }
    if cfg.save_every.is_some() && cfg.save.is_none() {
        eprintln!("--save-every: refused — the snapshot cadence needs a --save PATH base name");
        return Err(1);
    }
    match crate::gpu::driver::train_stream_gpu(cfg) {
        Ok(rep) => {
            println!(
                "tokens={} ce_window={:.6} wall_secs={:.6} tok_per_sec={:.6} {} {}",
                rep.tokens,
                rep.ce_window,
                rep.wall_secs,
                rep.tok_per_sec,
                opt_row("h1", rep.h1),
                opt_row("h2", rep.h2)
            );
            Ok(0)
        }
        Err(TrainFail::NoAdapter) => {
            eprintln!("gpu train stream: no usable adapter/device (exit 2)");
            Err(2)
        }
        Err(TrainFail::Load(msg)) => {
            eprintln!("gpu train stream: load failure: {msg} (exit 3)");
            Err(3)
        }
        Err(TrainFail::Io(e)) => {
            eprintln!("gpu train stream: I/O error: {e} (exit 2)");
            Err(2)
        }
        // F-20 PRE-GATE: a width the device cannot lawfully hold is a USAGE refusal
        // (impossible configuration), not a runtime I/O — the caller asked for
        // something impossible before a single token was trained (README exit-code
        // table: usage-level refusals exit 1 with one stderr line naming the problem).
        Err(TrainFail::Usage(msg)) => {
            eprintln!("{msg}");
            Err(1)
        }
    }
}

fn cmd_eval(argv: &Argv) -> Result<i32, i32> {
    let path = match argv.value("--load") {
        Some(p) => p,
        None => {
            eprintln!("eval: --load PATH is required");
            return Err(1);
        }
    };
    let bytes = read_flag_file("--load", &path)?;
    let (params, exec, meta) = load_savefile(&bytes)?;
    let src = match argv.value("--source") {
        Some(s) => s,
        None => {
            eprintln!("eval: --source PATH is required");
            return Err(1);
        }
    };
    let corpus = read_flag_file("--source", &src)?;
    let passed_frac = match argv.value("--heldout-frac") {
        Some(v) => {
            let f = pnum::<f64>("--heldout-frac", &v, "a float (f64)")?;
            // m.2 mirror: the same finite/[0,1) gate as train — a NaN here would
            // silently suppress the F-30 disagreement note below.
            if !(f.is_finite() && f >= 0.0 && f < 1.0) {
                eprintln!("--heldout-frac: must be a finite float in [0,1) — got '{v}'");
                return Err(1);
            }
            f
        }
        None => 0.1,
    };
    let stored = meta.heldout_start.min(corpus.len());
    // F-30 eval-honesty: --heldout-frac has NO effect on behavior (the stored carve is
    // law); when the passed value disagrees with the carve the stored bytes imply, say
    // so exactly once and continue (silent overrides are what the old dead flag was).
    if corpus.len() > 0 {
        let implied = (corpus.len() - stored) as f64 / corpus.len() as f64;
        if (passed_frac - implied).abs() > 1e-6 {
            eprintln!(
                "eval: note --heldout-frac {passed_frac} differs from the stored carve ({implied:.6}) — the stored carve is used"
            );
        }
    }
    // M.3(a) THE EVAL-SIDE CARVE-OVERLAP NOTE (bit-exact: stderr only, once per
    // walk): the artifact records how many tokens were trained (s7 n_tokens) and
    // where its carve starts; when the trained span reaches the carve, the walk
    // below is (partly) IN-SAMPLE and must not be read as held-out CE. The
    // condition mirrors the train-time note's target >= heldout_start law.
    let trained_end = exec.n_tokens.min(corpus.len() as u64);
    if (stored as u64) < trained_end {
        eprintln!(
            "eval: note the stored carve (heldout_start={stored}) overlaps the trained span (n_tokens={}); walk CE is (partly) in-sample",
            exec.n_tokens
        );
    }
    if stored == corpus.len() {
        eprintln!("eval: the stored carve (heldout_start={stored}) leaves nothing held out of {src} ({n} bytes)", n = corpus.len());
        return Err(2);
    }
    let held = &corpus[stored..];
    let h1 = crate::vbytes::h1_unigram(held);
    let ticks = crate::eval::heldout_protocol(&params, held, meta.eval_shift, h1);
    for t in ticks {
        println!("tick {} CE {:.6} (H1 {:+.6})", t.tick, t.ce, t.delta1);
    }
    Ok(0)
}

fn cmd_gen(argv: &Argv) -> Result<i32, i32> {
    let path = match argv.value("--load") {
        Some(p) => p,
        None => {
            eprintln!("gen: --load PATH is required");
            return Err(1);
        }
    };
    let bytes = read_flag_file("--load", &path)?;
    let (params, exec, meta) = load_savefile(&bytes)?;
    let prompt: Vec<u8> = if let Some(h) = argv.value("--prompt-b") {
        hex_prompt(&h)?
    } else if let Some(s) = argv.value("--prompt-text") {
        s.as_bytes().to_vec()
    } else {
        vec![0x61]
    };
    let len: usize = match argv.value("--len") {
        Some(v) => {
            let n = pnum::<usize>("--len", &v, "an unsigned integer")?;
            if n == 0 {
                eprintln!("--len: must be ≥ 1");
                return Err(1);
            }
            // M.4(a) THE CAPACITY CEILING: gen pre-allocates `Vec::with_capacity(n)`
            // (and the per-byte walk is O(n·n) host work), so a CLI-lawful usize at
            // the top of the range panics with "capacity overflow" (exit 101) or
            // aborts on a multi-terabyte allocation. 2^28 bytes is already far past
            // any real generation; every smaller lawful value is bit-identical.
            if n > (1usize << 28) {
                eprintln!("--len: must be ≤ 268435456 (2^28); got {n}");
                return Err(1);
            }
            n
        }
        None => 64,
    };
    let temp: Option<f32> = match argv.value("--gen-temp") {
        Some(v) => {
            // Gen-temp law (F-32): gen.rs divides 1/t — and 1/subnormal == +Inf, which
            // would poison the sampling softmax — so the value must be finite and > 0.
            // Validate on the parsed f64 (rejecting 0, negatives, NaN, ±inf) BEFORE the
            // cast, then re-check the f32 result: a f64 ≤ ~3.4e38 that rounds up past
            // f32::MAX at cast time would arrive as +Inf.
            let t64 = pnum::<f64>("--gen-temp", &v, "a float (f64)")?;
            if !(t64 > 0.0 && t64.is_finite()) {
                eprintln!("--gen-temp: must be finite and > 0 — got '{v}' (temperature sampling divides 1/t)");
                return Err(1);
            }
            let t32 = t64 as f32;
            if !t32.is_finite() || !(t32 > 0.0) {
                eprintln!("--gen-temp: value '{v}' is not representable as a finite f32 > 0");
                return Err(1);
            }
            Some(t32)
        }
        None => None,
    };
    let chain_term: u64 = match argv.value("--gen-seed") {
        Some(v) => pnum::<u64>("--gen-seed", &v, "an unsigned 64-bit integer")?,
        None => match argv.value("--seed") {
            Some(v) => pnum::<u64>("--seed", &v, "an unsigned 64-bit integer")?,
            None => 0x5EED6,
        },
    };
    let seed = meta.gen_seed ^ chain_term;
    let out = if exec.h.len() == params.nh {
        crate::gen::generate_warm(&params, exec.h.clone(), &prompt, len, false, temp, seed)
    } else {
        crate::gen::generate(&params, &prompt, len, false, temp, seed)
    };
    println!("{}", out.iter().map(|b| format!("{b:02x}")).collect::<String>());
    Ok(0)
}
