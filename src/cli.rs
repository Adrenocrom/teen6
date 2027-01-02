use crate::config::{AdamFormat, MatterRung, StateRung, TrainCfg};
use crate::gpu::driver::TrainFail;

struct Argv {
    args: Vec<String>,
}

impl Argv {
    fn from_env() -> Self {
        Self {
            args: std::env::args().skip(1).collect(),
        }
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

const USAGE: &str = "usage: teen6 train --source PATH [--max-tokens N] [--heldout-frac F] [--hidden/-d N] [--slab N] [--layers N] [--chunk N] [--mixed-rungs] [--scan] [--ssd] [--dstate N] [--swa-every N] [--swa-window N] [--patch-every N] [--adam-state fp32|int8] [--eta-core F] [--eta-out-factor F] [--matter-rung R0|R1|R2] [--state-rung fp32|fp16|int8] [--seed S] [--save-every N] [--save PATH] [--keep-snapshots K] [--resume PATH] [--budget N] | teen6 eval --load PATH --source PATH [--heldout-frac F] | teen6 gen --load PATH [--prompt-b HEXBYTES | --prompt-text S] [--len N] [--gen-temp F] [--gen-seed U64 | --seed U64] [--repetition-penalty F] [--rep-window N] [--top-p F] [--min-p F] [--raw] [--cold-start] (exit codes: 0 ok; 1 usage, unknown or malformed flag, or a configuration the device refuses; 2 no adapter or runtime I/O; 3 savefile/sidecar integrity)";

const TRAIN_FLAGS: &[&str] = &[
    "--source",
    "--max-tokens",
    "--heldout-frac",
    "--hidden",
    "-d",
    "--slab",
    "--layers",
    "--chunk",
    "--mixed-rungs",
    "--scan",
    "--ssd",
    "--dstate",
    "--swa-every",
    "--swa-window",
    "--patch-every",
    "--adam-state",
    "--seed",
    "--save-every",
    "--eta-core",
    "--eta-out-factor",
    "--matter-rung",
    "--state-rung",
    "--save",
    "--keep-snapshots",
    "--resume",
    "--budget",
];

const EVAL_FLAGS: &[&str] = &["--load", "--source", "--heldout-frac"];

const GEN_FLAGS: &[&str] = &[
    "--load",
    "--prompt-b",
    "--prompt-text",
    "--len",
    "--gen-temp",
    "--gen-seed",
    "--seed",
    "--repetition-penalty",
    "--rep-window",
    "--top-p",
    "--min-p",
    "--raw",
    "--cold-start",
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

fn is_bool_flag(verb: &str, tok: &str) -> bool {
    (verb == "train"
        && (tok == "--mixed-rungs" || tok == "--scan" || tok == "--ssd"))
        || (verb == "gen" && (tok == "--raw" || tok == "--cold-start"))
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
        if is_bool_flag(verb, tok) {
            i += 1;
            continue;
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

// LAW (stray tokens). audit_argv only inspects flag-shaped tokens: a bare
// value slot it consumes (e.g. the `3` in `--cold-start 3`) passes the audit
// unchecked, because a boolean flag needs no value. cmd_gen additionally
// rejects every plain (non flag-shaped) token that is not a known value: only
// value-flag slots may hold plain tokens, so anything else is refused with
// exit 1. This keeps `--cold-start 3` (a boolean taking a value) unlawful
// without weakening the negative-number value exemption (`--source -1`).
fn stray_tokens(args: &[String], known_value_flags: &[&str]) -> Vec<String> {
    let mut stray = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        let tok = args[i].as_str();
        if !flag_shaped(tok) {
            if !(i > 0 && known_value_flags.contains(&args[i - 1].as_str())) {
                stray.push(tok.to_string());
            }
            i += 1;
            continue;
        }
        if is_bool_flag("gen", tok) {
            i += 1;
            continue;
        }
        match args.get(i + 1) {
            Some(v) if value_slot_ok(v) => i += 2,
            None => i += 1,
            Some(_) => i += 1,
        }
    }
    stray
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

fn padam(flag: &str, v: &str) -> Result<AdamFormat, i32> {
    match v {
        "fp32" => Ok(AdamFormat::Fp32),
        "int8" => Ok(AdamFormat::Int8),
        _ => {
            eprintln!("{flag}: value must be fp32|int8 — got '{v}'");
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
) -> Result<
    (
        crate::model::Params,
        crate::model::Exec,
        crate::savefile::EvalMeta,
    ),
    i32,
> {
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
            eprintln!(
                "--prompt-b: malformed hex byte pair after {} bytes",
                prompt.len()
            );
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
    };
    let mut deep = crate::config::DeepOptions::default();
    if let Some(v) = argv.value("--max-tokens") {
        cfg.max_tokens = pnum::<u64>("--max-tokens", &v, "an unsigned 64-bit integer")?;
        if cfg.max_tokens == 0 {
            eprintln!(
                "--max-tokens: must be ≥ 1 (0 would train nothing; omit the flag for the default)"
            );
            return Err(1);
        }
    }
    if let Some(v) = argv.value("--heldout-frac") {
        let f = pnum::<f64>("--heldout-frac", &v, "a float (f64)")?;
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
        if n as u64 > crate::savefile::MAX_LAWFUL_NH {
            eprintln!(
                "--hidden: must be ≤ {} (u32 draw-stream ceiling); got {n}",
                crate::savefile::MAX_LAWFUL_NH
            );
            return Err(1);
        }
        // swa_enabled is evaluated NOW, at the FIRST --hidden value slot: the
        // whole swa geometry block below is order-sensitive by design (a
        // later --hidden slot's swa refusal only fires if this slot set
        // cfg.hidden first — see the round-5 block comment at GQA head
        // integrity for the full audit).
        let swa_enabled = deep.swa_every != 0;
        if deep.swa_every != 0 && (n % 2 != 0 || n < 8) {
            eprintln!(
                "--swa-every with --hidden {n}: SWA layers need an even hidden width of at least 8 (model::swa_geom derives the head dim d from n; an odd n has no lawful head split)"
            );
            return Err(1);
        }
        // ROUND-5 PIN (the GQA head-group law) — a REAL gate, not a comment:
        // swa_geom(n) with n = 64·k yields h_q = k and h_kv = 2 the moment
        // h_q ≥ 4 (swa_hkv_for is `if h_q >= 4 { 2 } else { 1 }`), while the
        // query→key-head mapping in BOTH the host mirror (eval::swa_block_step)
        // and the WGSL kernels is the head-group integer division
        //   kvh = h / (h_q / h_kv),  key reads at [kvh·d .. (kvh+1)·d].
        // That law only covers every query head when
        //   h_q % h_kv == 0.
        // The first broken width is n = 320 = 64·5: h_q = 5 ≥ 4 → h_kv = 2,
        // heads_per_kv = 5/2 = 2 (rounds DOWN), so query head h=4 maps to
        // kvh = 2 ≥ h_kv — on the GPU the dot lands on the W_o block (wrong
        // keys, silently), on the host mirror the kh/v slice indices RUN PAST
        // the hkvd = h_kv·d = 128-word staging vec (a panic). n = 320 passes
        // every other arm (even, ≥ 8, ≤ MAX_LAWFUL_NH) and every today-tested
        // width (n ≤ 256 ⇒ h_q ≤ 4 = 2·h_kv) is sound, which is exactly why
        // no existing pin caught it. We do NOT try to make the kernels GQA-
        // complete here: an unsupportable geometry is refused with exit 1,
        // and --hidden order is irrelevant (this arm reads deep.swa_every
        // directly, not cfg.hidden). ROUND-7 (R7-1): the law is now
        // enforced at ALL THREE boundaries — the two CLI arms (this block
        // gate and the post-parse consistency arm, covering both flag
        // orders with exit 1), the device's deep_pregate (the library
        // entry and the resume path — TrainFail::Usage, also exit 1), and
        // the section-28 savefile loader (a crafted savefile refuses with
        // a clean SaveError before any tensor is parsed).
        if deep.swa_every != 0 && n % 64 == 0 && n / 64 >= 4 {
            let (dd, h_kv, h_q) = crate::model::swa_geom(n);
            if h_q % h_kv != 0 {
                eprintln!(
                    "--swa-every with --hidden {n}: the derived GQA geometry (d {dd}, h_kv {h_kv}, h_q {h_q}) has h_q % h_kv != 0 (head-group integrity: the query->key-head map kvh = h/(h_q/h_kv) of eval::swa_block_step and the WGSL kernels does not cover every query head); refuse — no lawful h_kv exists for h_q {h_q} under the h_kv ≤ 2 law (swa_hkv_for)"
                );
                return Err(1);
            }
        }
        // GQA head integrity (round-5 pin, still true at the old widths):
        // swa_geom(n) with n = 64·k gives h_q = k and h_kv = 2 as soon as
        // h_q ≥ 4 (swa_hkv_for), while BOTH the host mirror (eval.rs) and the
        // WGSL kernels map a query head to its key head by kvh = h / (h_q /
        // h_kv) — the GQA invariant h_q % h_kv == 0 must hold, or the
        // heads-per-group integer division rounds DOWN and the last query
        // heads read past the key-head set (n = 320 ⇒ h_q = 5, h_kv = 2:
        // 5 % 2 != 0, so that is the first broken width).
        debug_assert!(
            !swa_enabled || {
                let (d, h_kv, h_q) = crate::model::swa_geom(n);
                d != 0 && (h_kv == 1 || h_q % h_kv == 0)
            },
            "--swa-every at --hidden {n}: swa_geom derived h_kv with h_q % h_kv != 0 (the GQA head-group law); the host mirror and the kernels map query -> key head by integer division and would read past the key-head set"
        );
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
    if let Some(v) = argv.value("--layers") {
        let n = pnum::<usize>("--layers", &v, "an unsigned integer")?;
        if n == 0 || n > 64 {
            eprintln!("--layers: must be in 1..=64 (a stack of pre-RMSNorm residual minGRU blocks); got {n}");
            return Err(1);
        }
        deep.layers = n;
    }
    if let Some(v) = argv.value("--chunk") {
        let n = pnum::<usize>("--chunk", &v, "an unsigned integer")?;
        if n == 0 || n > 4096 {
            eprintln!("--chunk: must be in 1..=4096 (bytes per BPTT chunk/update); got {n}");
            return Err(1);
        }
        deep.chunk = n;
    }
    if argv.args.iter().any(|a| a == "--mixed-rungs") {
        deep.mixed_rungs = true;
    }
    if argv.args.iter().any(|a| a == "--scan") {
        deep.scan = true;
    }
    if argv.args.iter().any(|a| a == "--ssd") {
        deep.ssd = true;
    }
    if let Some(v) = argv.value("--dstate") {
        let n = pnum::<usize>("--dstate", &v, "an unsigned integer")?;
        if n < crate::model::SSD_DSTATE_MIN || n > crate::model::SSD_DSTATE_MAX {
            eprintln!(
                "--dstate: must be in {}..={} (the ssd state dimension p); got {n}",
                crate::model::SSD_DSTATE_MIN,
                crate::model::SSD_DSTATE_MAX
            );
            return Err(1);
        }
        deep.dstate = n;
        deep.dstate_set = true;
    }
    if let Some(v) = argv.value("--swa-every") {
        let n = pnum::<usize>("--swa-every", &v, "an unsigned integer")?;
        // item-3 (wave C): `--swa-every N` is value-required and its PRESENCE
        // turns SWA on; N = 0 is refused (omit the flag to turn SWA off).
        if !(crate::model::SWA_EVERY_MIN..=crate::model::SWA_EVERY_MAX).contains(&n) {
            eprintln!(
                "--swa-every: must be in {}..={} (the SWA interleave period N; presence of the flag turns SWA on — omit it for a swa-off stack); got {n}",
                crate::model::SWA_EVERY_MIN,
                crate::model::SWA_EVERY_MAX
            );
            return Err(1);
        }
        deep.swa_every = n;
    }
    if let Some(v) = argv.value("--swa-window") {
        let n = pnum::<usize>("--swa-window", &v, "an unsigned integer")?;
        if !(crate::model::SWA_WINDOW_MIN..=crate::model::SWA_WINDOW_MAX).contains(&n) {
            eprintln!(
                "--swa-window: must be in {}..={} (the unified causal window W of an interleaved SWA layer); got {n}",
                crate::model::SWA_WINDOW_MIN,
                crate::model::SWA_WINDOW_MAX
            );
            return Err(1);
        }
        if deep.swa_every == 0 {
            eprintln!(
                "--swa-window: requires --swa-every N (the window only rides an interleaved SWA layer; the master switch is --swa-every)"
            );
            return Err(1);
        }
        deep.swa_window = n;
    }
    // item-4 (patch): `--patch-every N` is value-required and its PRESENCE
    // turns patching on; N = 0 is refused (omit the flag for a patch-off
    // stack — the SWA precedent). The range is 1..=64 (the patch token
    // length in bytes).
    if let Some(v) = argv.value("--patch-every") {
        let n = pnum::<usize>("--patch-every", &v, "an unsigned integer")?;
        if !(crate::model::PATCH_EVERY_MIN..=crate::model::PATCH_EVERY_MAX).contains(&n) {
            eprintln!(
                "--patch-every: must be in {}..={} (the patch token length P in bytes; presence of the flag turns patching on — omit it for a patch-off stack); got {n}",
                crate::model::PATCH_EVERY_MIN,
                crate::model::PATCH_EVERY_MAX
            );
            return Err(1);
        }
        deep.patch_every = n;
        deep.patch_every_set = true;
    }
    if deep.patch_every != 0 && !deep.ssd {
        eprintln!(
            "--patch-every: ignored off the ssd spine — add --ssd (the flag pools patched layers on the ssd stack; sections 26/27 carry no patch law)"
        );
        return Err(1);
    }
    if deep.patch_every != 0 && deep.scan {
        eprintln!(
            "--patch-every: refused with --scan (the patch pooling rides the ssd spine, sections 28; the scan spine, section 27, is exclusive)"
        );
        return Err(1);
    }
    if deep.swa_every != 0 && !deep.ssd {
        eprintln!(
            "--swa-every: ignored off the ssd spine — add --ssd (the flag interleaves hybrid SWA layers into the ssd stack; sections 26/27 carry no SWA)"
        );
        return Err(1);
    }
    if deep.swa_every != 0 && deep.scan {
        eprintln!(
            "--swa-every: refused with --scan (the SWA interleave rides the ssd spine, sections 28; the scan spine, section 27, is exclusive)"
        );
        return Err(1);
    }
    // item-3 (wave C): the default-window normalization. DeepOptions::default()
    // carries swa_window 256, so a plain `--ssd` train (no --swa-every) would
    // hand the driver a (swa_every 0, swa_window 256) pair that violates the
    // pairing law — the pregate would refuse the run outright. When the
    // interleave is OFF the window collapses to 0 (mirrors the constructor's
    // swa-off collapse). An explicit --swa-window is never erased here: the
    // flag parse above already refuses --swa-window without --swa-every, so
    // reaching this line with swa_window != 0 implies the caller passed
    // --swa-every.
    if deep.swa_every == 0 {
        deep.swa_window = 0;
    }
    // ROUND-5 GQA head-group law in BOTH flag orders: the geometry gate in
    // the --hidden block reads deep.swa_every before --swa-every is parsed,
    // so an order like --hidden 320 --swa-every 2 skips it; this arm
    // re-checks the SAME law (h_q % h_kv != 0 via model::swa_geom — the
    // first broken width is n = 320: d 64, h_kv 2, h_q 5) after all parses,
    // reusing the block gate's message verbatim.
    if deep.swa_every != 0 && cfg.hidden % 64 == 0 && cfg.hidden / 64 >= 4 {
        let (dd, h_kv, h_q) = crate::model::swa_geom(cfg.hidden);
        if h_q % h_kv != 0 {
            eprintln!(
                "--swa-every with --hidden {}: the derived GQA geometry (d {}, h_kv {}, h_q {}) has h_q % h_kv != 0 (head-group integrity: the query->key-head map kvh = h/(h_q/h_kv) of eval::swa_block_step and the WGSL kernels does not cover every query head); refuse — no lawful h_kv exists for h_q {} under the h_kv ≤ 2 law (swa_hkv_for)",
                cfg.hidden, dd, h_kv, h_q, h_q
            );
            return Err(1);
        }
    }
    // item-4 (patch): the final consistency checks — placed AFTER all parses
    // (the law's "simplest is a final exclusivity/consistency check": both
    // orders of --layers/--patch-every, --hidden/--patch-every and
    // --chunk/--patch-every must refuse identically). (c) the mutual
    // exclusion, (d) the L ≥ 3 rule, (e) the even-n ≥ 4 rule (q = n/4 has no
    // lawful odd n), (f) chunk < P.
    if deep.patch_every != 0 && deep.swa_every != 0 {
        eprintln!(
            "--patch-every: refused with --swa-every (the SWA interleave and the patch pooling both re-rate layers; this build supports at most one rate modifier)"
        );
        return Err(1);
    }
    if deep.patch_every != 0 && deep.layers < 3 {
        eprintln!(
            "--patch-every: needs --layers ≥ 3 (byte stem 0, patched 1..=L−2, byte decoder L−1); got --layers {}",
            deep.layers
        );
        return Err(1);
    }
    if deep.patch_every != 0 && (cfg.hidden % 2 != 0 || cfg.hidden < 4) {
        // --hidden maps -d already; the message mirrors the swa even-n message
        // with patch wording.
        eprintln!(
            "--patch-every with --hidden {}: patched layers need an even hidden width of at least 4 (patch q = n/4 has no lawful odd n)",
            cfg.hidden
        );
        return Err(1);
    }
    if deep.patch_every != 0 && (deep.chunk == 0 || deep.chunk < deep.patch_every) {
        eprintln!(
            "--patch-every: --chunk must be ≥ P (a chunk shorter than the patch length has no patch tokens); --chunk {} vs --patch-every {}",
            deep.chunk, deep.patch_every
        );
        return Err(1);
    }
    if deep.ssd && deep.scan {
        eprintln!(
            "--ssd and --scan are mutually exclusive spines (savefile sections 28 and 27); pick one"
        );
        return Err(1);
    }
    if deep.dstate_set && !deep.ssd {
        eprintln!(
            "--dstate: ignored off the ssd spine — add --ssd (the flag names the ssd state dimension p; sections 26/27 carry no dstate)"
        );
        return Err(1);
    }
    if let Some(v) = argv.value("--adam-state") {
        deep.adam_state = padam("--adam-state", &v)?;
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
    if let Some(v) = argv.value("--keep-snapshots") {
        let k = pnum::<usize>("--keep-snapshots", &v, "an unsigned integer")?;
        if k < 1 {
            eprintln!("--keep-snapshots: must be ≥ 1 (0 would delete every snapshot)");
            return Err(1);
        }
        cfg.keep_snapshots = k;
    }
    if let Some(v) = argv.value("--budget") {
        cfg.budget = pnum::<u64>("--budget", &v, "an unsigned 64-bit integer (0 = off on fresh runs; on --resume 0 falls back to the stored budget)")?;
    }
    if let Some(v) = argv.value("--resume") {
        cfg.resume = Some(v);
    }
    if cfg.save_every.is_some() && cfg.save.is_none() {
        eprintln!("--save-every: refused — the snapshot cadence needs a --save PATH base name");
        return Err(1);
    }
    match crate::gpu::driver::train_stream_gpu_ex(cfg, deep) {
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
            if !(f.is_finite() && f >= 0.0 && f < 1.0) {
                eprintln!("--heldout-frac: must be a finite float in [0,1) — got '{v}'");
                return Err(1);
            }
            f
        }
        None => 0.1,
    };
    let stored = meta.heldout_start.min(corpus.len());
    if corpus.len() > 0 {
        let implied = (corpus.len() - stored) as f64 / corpus.len() as f64;
        if (passed_frac - implied).abs() > 1e-6 {
            eprintln!(
                "eval: note --heldout-frac {passed_frac} differs from the stored carve ({implied:.6}) — the stored carve is used"
            );
        }
    }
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
    let ticks = crate::eval::deep_heldout_protocol(&params.deep, held, meta.eval_shift, h1);
    for t in ticks {
        println!("tick {} CE {:.6} (H1 {:+.6})", t.tick, t.ce, t.delta1);
    }
    Ok(0)
}

fn cmd_gen(argv: &Argv) -> Result<i32, i32> {
    let known_value_flags: &[&str] = &[
        "--load",
        "--prompt-b",
        "--prompt-text",
        "--len",
        "--gen-temp",
        "--gen-seed",
        "--seed",
        "--repetition-penalty",
        "--rep-window",
        "--top-p",
        "--min-p",
    ];
    let stray = stray_tokens(&argv.args[1..], known_value_flags);
    if let Some(tok) = stray.first() {
        if argv
            .args
            .windows(2)
            .any(|w| w[0] == "--cold-start" && w[1].as_str() == tok.as_str())
        {
            eprintln!("--cold-start: is a boolean flag and takes no value — got '{tok}'");
        } else {
            eprintln!("gen: unexpected argument '{tok}' (only flags and flag values belong here)");
        }
        return Err(1);
    }
    let cold_start = argv.args.iter().any(|a| a == "--cold-start");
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
    let rep_penalty: Option<f32> = match argv.value("--repetition-penalty") {
        Some(v) => {
            let f = pnum::<f64>("--repetition-penalty", &v, "a float (f64)")?;
            if !(f.is_finite() && f >= 1.0) {
                eprintln!("--repetition-penalty: must be a finite float ≥ 1.0 (1.0 = off) — got '{v}'");
                return Err(1);
            }
            let p32 = f as f32;
            if !p32.is_finite() {
                eprintln!("--repetition-penalty: value '{v}' is not representable as a finite f32");
                return Err(1);
            }
            Some(p32)
        }
        None => None,
    };
    let rep_window: usize = match argv.value("--rep-window") {
        Some(v) => {
            let n = pnum::<usize>("--rep-window", &v, "an unsigned integer")?;
            if !(1..=4096).contains(&n) {
                eprintln!("--rep-window: must be in 1..=4096 (rolling history window in bytes); got {n}");
                return Err(1);
            }
            n
        }
        None => 64,
    };
    let top_p: Option<f32> = match argv.value("--top-p") {
        Some(v) => {
            let f = pnum::<f64>("--top-p", &v, "a float (f64)")?;
            if !(f.is_finite() && f > 0.0 && f <= 1.0) {
                eprintln!("--top-p: must be a finite float in (0, 1] (1.0 ≡ off) — got '{v}'");
                return Err(1);
            }
            let p32 = f as f32;
            if !p32.is_finite() {
                eprintln!("--top-p: value '{v}' is not representable as a finite f32");
                return Err(1);
            }
            Some(p32)
        }
        None => None,
    };
    let min_p: Option<f32> = match argv.value("--min-p") {
        Some(v) => {
            let f = pnum::<f64>("--min-p", &v, "a float (f64)")?;
            if !(f.is_finite() && f >= 0.0 && f < 1.0) {
                eprintln!("--min-p: must be a finite float in [0, 1) (0 = off) — got '{v}'");
                return Err(1);
            }
            let p32 = f as f32;
            if !p32.is_finite() {
                eprintln!("--min-p: value '{v}' is not representable as a finite f32");
                return Err(1);
            }
            Some(p32)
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
    let samp = crate::gen::Sampling {
        temp,
        rep_penalty,
        rep_window,
        top_p,
        min_p,
    };
    // --cold-start boots the walk from zeros (the cold path) even when the
    // savefile carries matching per-layer states, dropping the training-tail
    // state that would otherwise contaminate the run.
    let out = if !cold_start && exec.h_layers.len() == params.deep.layers {
        crate::gen::deep_generate_warm(
            &params.deep,
            exec.h_layers.clone(),
            &prompt,
            len,
            false,
            samp,
            seed,
            exec.n_tokens,
        )
    } else {
        crate::gen::deep_generate(&params.deep, &prompt, len, false, samp, seed)
    };
    let raw = argv.args.iter().any(|a| a == "--raw");
    if raw {
        use std::io::Write;
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        if let Err(e) = lock.write_all(&out).and_then(|()| lock.flush()) {
            if e.kind() == std::io::ErrorKind::BrokenPipe || e.raw_os_error() == Some(32) {
                return Ok(0);
            }
            eprintln!("gen: stdout write failed: {e}");
            return Err(2);
        }
    } else {
        println!(
            "{}",
            out.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
    }
    Ok(0)
}
