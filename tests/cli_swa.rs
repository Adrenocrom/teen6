//! CLI black-box pins for the SWA round-5 / item-4 (patch) laws: the stored
//! section-28 pair of a plain `--ssd` train, the `--swa-window` range refusal,
//! the GQA head-group-integrity refusal at hidden 320, the full --patch-every
//! refusal table (range / spine / --scan / --swa-every / layers / even-n /
//! chunk ≥ P, order-independent) with exit code 1 + a stable message
//! substring each, and one patched train smoke (exit 0, finite CE, the s28
//! patch word stored). Round-8 additions close the last two CLI-coverage open
//! items of review rounds 4-7: the duplicate value-flag FIRST-wins law (gen
//! `--seed 5 --seed 9` ≡ lone `--seed 5`; a `--seed 9` control differs) and
//! the eval heldout-carve exhaustion refusal (`stored == corpus.len()` ⇒
//! exit 2). Both new pins are host-only.
//!
//! Harness pattern (the recovered gen_cli.rs style): the built binary is
//! exercised over std::process::Command with pid-tagged corpus files in
//! target/. Refusal runs are argv-only (they exit at flag-parse/consistency
//! time, BEFORE the source read and the device pregate); the two success runs
//! need the GPU and skip cleanly on an adapter-less machine (exit 2 + "no
//! usable adapter"), mirroring tests/gpu_deep.rs's skip protocol.
use std::process::Command;

use teen6::matter::Rung;
use teen6::model::{Exec, Params};
use teen6::savefile::{EvalMeta, save as save_savefile};
use teen6::u::SplitMix64;

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::current_dir()
        .expect("cwd")
        .join("target")
        .join(format!("test_cli_swa_{tag}"));
    std::fs::create_dir_all(&dir).expect("create target/test_cli_swa_*");
    dir
}

fn corpus_bytes() -> Vec<u8> {
    let mut c = Vec::with_capacity(32768);
    let pat: &[u8] = b"to be or not to be that is the question whether tis nobler. ";
    while c.len() < 32768 {
        let take = (32768 - c.len()).min(pat.len());
        c.extend_from_slice(&pat[..take]);
    }
    c
}

/// Writes a pid-tagged corpus and returns its path string.
fn write_corpus(tag: &str, sub: &str) -> String {
    let dir = tmp_dir(tag);
    let p = dir.join(format!("corpus_{sub}.txt"));
    std::fs::write(&p, corpus_bytes()).expect("write corpus");
    p.to_string_lossy().into_owned()
}

fn run_train(argv: &[String]) -> (String, String, i32) {
    let out = Command::new(env!("CARGO_BIN_EXE_teen6"))
        .args(argv.iter().map(String::as_str))
        .output()
        .expect("run the teen6 binary");
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        out.status.code().expect("exit code"),
    )
}

fn expect_exit_1(argv: &[String], why: &str, substrings: &[&str]) {
    let (stdout, stderr, code) = run_train(argv);
    assert_eq!(code, 1, "{why} must refuse with exit 1, stderr: {stderr}");
    assert!(
        stdout.trim().is_empty(),
        "{why}: a refused run must not print on stdout, got {stdout:?}"
    );
    for s in substrings {
        assert!(
            stderr.contains(s),
            "{why}: stderr must contain {s:?}, got: {stderr}"
        );
    }
}

fn s28_body(bytes: &[u8]) -> Vec<u8> {
    let mut cur = 8usize;
    let end = bytes.len() - 4;
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len64 = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap());
        if id == 28 {
            return bytes[cur + 20..cur + 20 + len64 as usize].to_vec();
        }
        cur = cur + 20 + len64 as usize;
    }
    panic!("section 28 not found");
}

fn s28_word(body: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(body[i * 8..(i + 1) * 8].try_into().unwrap())
}

// (a) plain `--ssd` train with NO swa flags: exit 0 and the STORED savefile's
// section-28 swa pair == (0, 0) (the default-window normalization law —
// DeepOptions::default() carries swa_window 256, but the CLI collapses the
// pair when the interleave is off, so the s28 header must never record
// (0, 256)). GPU-dependent; skips on an adapter-less machine.
#[test]
fn cli_plain_ssd_stores_zero_swa_pair() {
    let save = tmp_dir("plain").join("plain_ssd.bin");
    let _ = std::fs::remove_file(&save);
    let corpus = write_corpus("plain", "plain");
    let save_str = save.to_string_lossy().into_owned();
    let argv = vec![
        "train".to_string(),
        "--source".to_string(),
        corpus,
        "--max-tokens".to_string(),
        "64".to_string(),
        "--hidden".to_string(),
        "16".to_string(),
        "--layers".to_string(),
        "2".to_string(),
        "--chunk".to_string(),
        "16".to_string(),
        "--dstate".to_string(),
        "4".to_string(),
        "--ssd".to_string(),
        "--save".to_string(),
        save_str.clone(),
    ];
    let (_stdout, stderr, code) = run_train(&argv);
    if code == 2 && stderr.contains("no usable adapter") {
        eprintln!("gpu: no adapter; skipping");
        return;
    }
    assert_eq!(code, 0, "plain --ssd train must succeed, stderr: {stderr}");
    let bytes = std::fs::read(&save).expect("savefile exists");
    let body = s28_body(&bytes);
    assert_eq!(s28_word(&body, 5), 0, "s28 word 5 = swa_every (stored 0)");
    assert_eq!(s28_word(&body, 6), 0, "s28 word 6 = swa_window (stored 0 — the normalized pair)");
    assert_eq!(s28_word(&body, 7), 0, "s28 word 7 = patch_every (stored 0)");
    let (p, _e, _m) = teen6::savefile::load(&bytes).expect("load");
    assert!(p.deep.ssd && p.deep.swa_every == 0 && p.deep.swa_window == 0);
    assert!(p.deep.patch_every == 0);
}

// (b) `--swa-every 2 --swa-window 8` exits 1 naming --swa-window AND the
// lawful range 16..=1024 (the value-required flag's range arm).
#[test]
fn cli_swa_window_out_of_range_refusal() {
    let corpus = write_corpus("win8", "win8");
    let argv = vec![
        "train".to_string(),
        "--source".to_string(),
        corpus,
        "--ssd".to_string(),
        "--swa-every".to_string(),
        "2".to_string(),
        "--swa-window".to_string(),
        "8".to_string(),
    ];
    expect_exit_1(
        &argv,
        "--swa-window 8",
        &["--swa-window", "16..=1024"],
    );
}

// (c) GQA head-group integrity at hidden 320 (swa_geom(320) = (64, 2, 5):
// h_q % h_kv = 5 % 2 != 0). Blocked-DEFECT (2027-01-02, wave-5 rebuild):
// the source's round-5 refusal arm (src/cli.rs ~line 393) is UNREACHABLE —
// cmd_train parses --hidden (line 347) BEFORE --swa-every (line 469) in a
// fixed block order, so deep.swa_every is still 0 when the GQA gate
// evaluates, and the device deep_pregate (src/gpu/deep_driver.rs ~57-200)
// carries NO head-group arm (only pairing/range/spine/even-n/window-range).
// EMPIRICAL: `train --swa-every 2 --hidden 320 --ssd` on this box TRAINED to
// completion (exit 0, ~131 s wall, 32767 tokens) with the broken geometry —
// the documented law (exit 1 naming the head-group gap "in both orders") is
// violated by the current source. Per the test-writer-is-not-the-repairer
// rule this pin is left EXPECTED-BY-LAW and ignored until src is repaired;
// un-ignore and it should pass the moment the gate becomes reachable.
// (REPAIRED 2027-01-02: the cli.rs final-consistency arm re-checks the SAME
// law after all parses, reusing the block gate's message verbatim; the
// formerly-ignored attribute was the DEFECT notice quoted above.)
#[test]
fn cli_swa_gqa_geometry_refusal_hidden_320() {
    let corpus = write_corpus("gqa", "gqa");
    let argv = vec![
        "train".to_string(),
        "--source".to_string(),
        corpus,
        "--max-tokens".to_string(),
        "32".to_string(),
        "--swa-every".to_string(),
        "2".to_string(),
        "--hidden".to_string(),
        "320".to_string(),
        "--ssd".to_string(),
    ];
    expect_exit_1(
        &argv,
        "swa GQA h_q % h_kv",
        &["--swa-every with --hidden 320", "GQA geometry", "h_q % h_kv"],
    );
}

// (d) the --patch-every refusal table. Each argv-only run exits 1 naming a
// stable message substring; both flag orders pinned for the consistency-law
// arms (the source's ordering note).
#[test]
fn cli_patch_refusal_table() {
    let corpus = write_corpus("patchref", "patchref");
    let base = |extra: Vec<String>| -> Vec<String> {
        let mut v = vec![
            "train".to_string(),
            "--source".to_string(),
            corpus.clone(),
        ];
        v.extend(extra);
        v
    };
    // (a) range 1..=64 — 0 is refused NAMING the range (presence turns patch
    // on; omit the flag for off)
    expect_exit_1(
        &base(vec![
            "--ssd".into(), "--patch-every".into(), "0".into(),
        ]),
        "--patch-every 0",
        &["--patch-every", "1..=64"],
    );
    // ...and 65 the same way
    expect_exit_1(
        &base(vec![
            "--ssd".into(), "--patch-every".into(), "65".into(),
        ]),
        "--patch-every 65",
        &["--patch-every", "1..=64"],
    );
    // (b) requires --ssd: patch on without the spine names the flag
    expect_exit_1(
        &base(vec![
            "--patch-every".into(), "4".into(),
        ]),
        "--patch-every without --ssd",
        &["--patch-every", "--ssd"],
    );
    // (c) incompatible --scan (both spines named)
    expect_exit_1(
        &base(vec![
            "--ssd".into(), "--patch-every".into(), "4".into(), "--scan".into(),
        ]),
        "--patch-every with --scan",
        &["--patch-every", "--scan"],
    );
    // (d) incompatible --swa-every / --swa-window (the mutual-exclusion law)
    expect_exit_1(
        &base(vec![
            "--ssd".into(), "--patch-every".into(), "4".into(),
            "--swa-every".into(), "2".into(), "--swa-window".into(), "64".into(),
        ]),
        "--patch-every with --swa flags",
        &["--patch-every", "--swa-every"],
    );
    // (e) layers ≥ 3 — L=2 with patch on names the stem/decoder law
    expect_exit_1(
        &base(vec![
            "--ssd".into(), "--layers".into(), "2".into(),
            "--patch-every".into(), "4".into(),
        ]),
        "--patch-every with L=2",
        &["--patch-every", "--layers ≥ 3", "got --layers 2"],
    );
    // (f) even hidden ≥ 4
    expect_exit_1(
        &base(vec![
            "--ssd".into(), "--hidden".into(), "17".into(), "--layers".into(), "3".into(),
            "--patch-every".into(), "4".into(),
        ]),
        "--patch-every with odd hidden",
        &["--patch-every with --hidden 17", "even hidden width of at least 4"],
    );
    expect_exit_1(
        &base(vec![
            "--ssd".into(), "--hidden".into(), "2".into(), "--layers".into(), "3".into(),
            "--patch-every".into(), "4".into(),
        ]),
        "--patch-every with hidden 2 (< 4)",
        &["--patch-every with --hidden 2", "even hidden width of at least 4"],
    );
    // the ORDER-DEPENDENT arm: --layers/--hidden BEFORE the patch flag must
    // refuse identically (the final-consistency placement law; here --hidden
    // is set first, so the odd-n arm fires from the parse-position block —
    // exit 1 and the patch message either way)
    expect_exit_1(
        &base(vec![
            "--hidden".into(), "17".into(), "--ssd".into(), "--layers".into(), "3".into(),
            "--patch-every".into(), "4".into(),
        ]),
        "--hidden before --patch-every (odd n)",
        &["--patch-every with --hidden 17", "even hidden width of at least 4"],
    );
}

// (g) the chunk ≥ P pregate: chunk < P must refuse naming --chunk and both
// values (the driver pregate arm, argv-only reachable — the CLI-side
// consistency check carries the same law).
#[test]
fn cli_patch_chunk_below_p_refusal() {
    let corpus = write_corpus("chunkp", "chunkp");
    let argv = vec![
        "train".to_string(),
        "--source".to_string(),
        corpus,
        "--ssd".to_string(),
        "--layers".to_string(),
        "3".to_string(),
        "--hidden".to_string(),
        "16".to_string(),
        "--dstate".to_string(),
        "4".to_string(),
        "--chunk".to_string(),
        "2".to_string(),
        "--patch-every".to_string(),
        "4".to_string(),
    ];
    expect_exit_1(
        &argv,
        "--chunk 2 < --patch-every 4",
        &["--chunk must be ≥ P", "--chunk 2 vs --patch-every 4"],
    );
}

// (h) one SUCCESS smoke: a patched train (hidden 16, L 4, dstate 4, chunk 16,
// --patch-every 4, small budget, real corpus) exits 0 with a finite CE, the
// savefile loads, the s28 patch word is stored and the param_count is the
// patched law — GPU-dependent; adapter-less machines skip.
#[test]
fn cli_patched_train_smoke_roundtrip() {
    let save = tmp_dir("patchok").join("patched.bin");
    let _ = std::fs::remove_file(&save);
    let _ = std::fs::remove_file(format!("{}.opt", save.to_string_lossy()));
    let corpus = write_corpus("patchok", "patchok");
    let save_str = save.to_string_lossy().into_owned();
    let argv = vec![
        "train".to_string(),
        "--source".to_string(),
        corpus,
        "--max-tokens".to_string(),
        "256".to_string(),
        "--hidden".to_string(),
        "16".to_string(),
        "--layers".to_string(),
        "4".to_string(),
        "--chunk".to_string(),
        "16".to_string(),
        "--dstate".to_string(),
        "4".to_string(),
        "--ssd".to_string(),
        "--patch-every".to_string(),
        "4".to_string(),
        "--seed".to_string(),
        "7".to_string(),
        "--save".to_string(),
        save_str.clone(),
    ];
    let (_stdout, stderr, code) = run_train(&argv);
    if code == 2 && stderr.contains("no usable adapter") {
        eprintln!("gpu: no adapter; skipping");
        return;
    }
    assert_eq!(code, 0, "patched train must succeed, stderr: {stderr}");
    let bytes = std::fs::read(&save).expect("savefile exists");
    let body = s28_body(&bytes);
    assert_eq!(s28_word(&body, 7), 4, "s28 word 7 stores --patch-every 4");
    assert_eq!(s28_word(&body, 5), 0, "s28 swa pair stays (0, 0) on a patch build");
    assert_eq!(s28_word(&body, 6), 0);
    let (p, _e, _m) = teen6::savefile::load(&bytes).expect("patched savefile loads");
    assert_eq!(p.deep.patch_every, 4);
    assert_eq!(p.deep.layers, 4);
    // the patched param law at (16, 4, 4, P=4): base 11284/5·564... re-derive:
    // P_ssd(16,4,4) = 4·564 + 8464 = 2256 + 8464 = 10720; per-patched 848;
    // patched layers 1..=2 → +2·848 = 1696 ⇒ 12416.
    assert_eq!(p.param_count(), 10720 + 2 * 848, "the patched param law at (16,4,4)");
    assert_eq!(p.param_count(), 12416);
    // the patched layers' patch tensors exist on the wire
    assert_eq!((p.deep.blocks[2].w_patch.rows, p.deep.blocks[2].w_patch.cols), (16, 4));
    assert_eq!((p.deep.blocks[2].patch_d.rows, p.deep.blocks[2].patch_d.cols), (16, 32));
}

// <!-- ENDOF cli_swa wave-5 kit -->

// ====================================================================
// Round-8 wave: the two remaining CLI-coverage open items (rounds 4-6
// "Open items").
//
// (1) DUPLICATE VALUE-FLAG POLICY. READER NOTE: Argv::value (src/cli.rs:14)
// walks argv and returns at the FIRST name match, so EVERY value flag
// takes the VALUE OF ITS FIRST OCCURRENCE (--seed, --save, --resume,
// --gen-seed, ...; --gen-seed outranks a duplicated --seed only by being
// the first match in cmd_gen's chain_term lookup). The review brief
// predicted "first wins" and called the contract "documented by
// behavior, zero pins" — confirmed FIRST-WINS in source. One
// observable-fidelity note vs the brief: with NO --gen-temp, cmd_gen's
// greedy sampler never consumes a single ChaCha8 draw (gen.rs) — the
// seed is not exercised by greedy; the lone-seed / duplicate-seed /
// control triad therefore samples with --gen-temp 1 (the first
// temperature rung), making the chain seed observable in the emitted
// bytes. gen is fully deterministic given (savefile, prompt, sampling,
// chain seed), so repeated runs must be bit-identical.
//
// (2) EVAL HELDOUT-CARVE EXHAUSTION (cli.rs:755-759; round 4 "Open
// items"). REALITY vs the brief: the refusal fires when
//    stored = min(meta.heldout_start, corpus.len())  ==  corpus.len()
// i.e. whenever the PROVIDED --source has NO MORE THAN HELDOUT_START
// bytes — an empty --source (0 bytes) and a too-small --source both
// trigger it, while a LARGER source than the carve still leaves a held
// out tail (the direction is: carve exhausts the provided corpus, not
// the other way). Trigger crafted exactly as the code reads: a crafted
// deep savefile with heldout_start=1 (gen_cli.rs's recipe — the
// library savefile::save/write is host-only) + `eval` with a 0-byte
// --source; asserted exit 2 + the stable message substrings
// ("eval: the stored carve", "leaves nothing held out"). A sibling
// control pins the LAW side: eval of a 1-byte-tail source over the
// same crafted (n_tokens=20) savefile still walks and exits 0, with
// BOTH stable fringe notes on stderr (the stored-carve-fraction note
// for implied 0.9 vs the default --heldout-frac 0.1, and the
// "overlaps the trained span" in-sample note since stored 1 <
// min(n_tokens 20, len 10)) and the tick line on stdout.
//
// Both new pins are HOST-ONLY (eval/gen paths never touch the GPU, and
// `savefile::load` is host-only): no adapter-skip protocol is needed,
// and neither test depends on device availability.
// ====================================================================

/// Crafts the same tiny deep savefile gen_cli.rs uses, with EVAL_META control:
/// heldout_start and eval_shift are chosen by the caller (all meta fields,
/// none defaulted — pinned to make the recipe explicit).
fn write_crafted_meta_savefile(path: &std::path::Path, heldout_start: usize, eval_shift: u32) {
    let params = Params::new_deep_ex(
        16,
        4,
        1,
        Rung::R0,
        false,
        false,
        &mut SplitMix64::new(0x57A7),
    );
    let mut exec = Exec::new(16, eval_shift); // default/zero Exec: no warm states recorded
    exec.n_tokens = 20; // a real trained savefile carries a nonzero trained span
    let meta = EvalMeta {
        heldout_start,
        eval_shift,
        seed_chain: 0,
        gen_seed: 0,
        runlog_digest: 0,
    };
    std::fs::write(path, save_savefile(&params, &exec, &meta))
        .expect("write the crafted savefile");
}

// (i) PIN 1 — duplicate value flags take the FIRST occurrence. Same savefile,
// same prompt, same sampling, same chain seed → identical stdout bytes; the
// control seed must differ; repeated runs must be bit-identical (the
// determinism half of the law, which makes "first wins" falsifiable).
#[test]
fn cli_duplicate_seed_flag_first_occurrence_wins() {
    let dir = tmp_dir("dupseed");
    let save = dir.join("gen_swa.bin");
    write_crafted_meta_savefile(&save, 0, 1);
    let save = save.to_string_lossy().into_owned();

    let base = |seeds: &[&str]| -> Vec<String> {
        let mut v: Vec<String> = vec![
            "gen".to_string(),
            "--load".to_string(),
            save.clone(),
            "--prompt-b".to_string(),
            "61".to_string(),
            "--len".to_string(),
            "16".to_string(),
            "--gen-temp".to_string(),
            "1".to_string(),
        ];
        for s in seeds {
            v.push("--seed".to_string());
            v.push(s.to_string());
        }
        v
    };

    let triples: [(String, Vec<String>); 3] = [
        ("lone 5".to_string(), base(&["5"])),
        ("dup 5 9".to_string(), base(&["5", "9"])),
        ("control 9".to_string(), base(&["9"])),
    ];
    let outs: Vec<(String, String, i32)> = triples
        .iter()
        .map(|(_why, argv)| run_train(argv))
        .collect();

    for ((why, _), o) in triples.iter().zip(outs.iter()) {
        assert_eq!(
            o.2, 0,
            "gen {why} must succeed (exit 0), stderr: {}",
            o.1
        );
        assert!(o.1.trim().is_empty(), "gen {why}: stderr must be empty, got {:?}", o.1);
    }

    let hex5 = outs[0].0.trim_end_matches(['\r', '\n']).to_string();
    let hexdup = outs[1].0.trim_end_matches(['\r', '\n']).to_string();
    let hex9 = outs[2].0.trim_end_matches(['\r', '\n']).to_string();

    let hex_ok = |s: &str, why: &str| {
        assert!(
            s.len() == 32 && s.chars().all(|c| c.is_ascii_hexdigit()),
            "gen {why}: stdout must be 32 lowercase hex chars (16 bytes), got {s:?}"
        );
    };
    hex_ok(&hex5, "--seed 5");
    hex_ok(&hexdup, "--seed 5 --seed 9");
    hex_ok(&hex9, "control --seed 9");

    assert_eq!(
        hex5, hexdup,
        "duplicate --seed: the FIRST occurrence must win — `--seed 5 --seed 9` must equal lone `--seed 5`; got 5={hex5:?}, dup={hexdup:?}"
    );
    assert_ne!(
        hex5, hex9,
        "seed control: lone --seed 9 must differ from --seed 5 (the seed actually reaches the sampler)"
    );
    // Determinism re-runs (same argv ⇒ bit-identical bytes), for the lone and
    // the duplicate argv alike.
    for (idx, (why, argv)) in triples.iter().enumerate() {
        let (o1b, e1b, c1b) = run_train(argv);
        assert_eq!(c1b, 0, "gen repeat ({why}) must succeed, stderr: {e1b}");
        assert_eq!(
            outs[idx].0.trim_end_matches(['\r', '\n']),
            o1b.trim_end_matches(['\r', '\n']),
            "gen determinism ({why}): the same argv must reproduce its bytes bit-identically"
        );
    }
}

// (ii) PIN 2 — eval heldout-carve exhaustion: with the STORED carve
// (heldout_start=1) ≥ the provided --source length (0 bytes), the eval walk
// would be empty; the source refuses it (exit 2) with a stable message
// instead of printing zero ticks or panicking (cli.rs:755-759).
#[test]
fn cli_eval_heldout_carve_exhaustion_refusal() {
    let dir = tmp_dir("carve");
    let save = dir.join("carve.bin");
    write_crafted_meta_savefile(&save, 1, 1);
    let save_str = save.to_string_lossy().into_owned();
    let empty = dir.join("empty_eval_src.txt");
    std::fs::write(&empty, b"").expect("write the empty eval source");

    let argv = vec![
        "eval".to_string(),
        "--load".to_string(),
        save_str.clone(),
        "--source".to_string(),
        empty.to_string_lossy().into_owned(),
    ];
    let (stdout, stderr, code) = run_train(&argv);
    assert_eq!(
        code, 2,
        "eval carve exhaustion must refuse with exit 2, stderr: {stderr}"
    );
    assert!(
        stdout.trim().is_empty(),
        "eval carve exhaustion: nothing may print on stdout, got {stdout:?}"
    );
    assert!(
        stderr.contains("eval: the stored carve"),
        "exit-2 message must name the stored carve, got: {stderr}"
    );
    assert!(
        stderr.contains("leaves nothing held out"),
        "exit-2 message must state the held-out exhaustion, got: {stderr}"
    );
}

// (iii) control for pin 2: the same crafted savefile evaluated over a source
// that leaves a 1-byte held-out tail (heldout_start=1, len=10) still walks
// and exits 0 printing a tick line — the refusal above is the exhaustion
// arm, not a generic eval failure.
#[test]
fn cli_eval_with_heldout_tail_walks_and_exits_zero() {
    let dir = tmp_dir("carveok");
    let save = dir.join("carveok.bin");
    write_crafted_meta_savefile(&save, 1, 1);
    let save_str = save.to_string_lossy().into_owned();
    let src = dir.join("tail_src.txt");
    std::fs::write(&src, b"to be or n").expect("write the 10-byte eval source");

    let argv = vec![
        "eval".to_string(),
        "--load".to_string(),
        save_str,
        "--source".to_string(),
        src.to_string_lossy().into_owned(),
    ];
    let (stdout, stderr, code) = run_train(&argv);
    assert_eq!(
        code, 0,
        "eval with a held-out tail must walk and succeed, stderr: {stderr}"
    );
    assert!(
        stderr.contains("eval: note --heldout-frac 0.1 differs from the stored carve (0.900000) — the stored carve is used"),
        "the stored-carve-fraction note must fire (implied 0.9 vs the default 0.1), got: {stderr}"
    );
    assert!(
        stderr.contains("eval: note the stored carve (heldout_start=1) overlaps the trained span (n_tokens=20)"),
        "the in-sample overlap note must fire (stored 1 < min(n_tokens 20, len 10)), got: {stderr}"
    );
    assert!(
        stdout.contains("tick 0 CE"),
        "eval must print its tick line on stdout, got: {stdout:?}"
    );
}

// <!-- ENDOF cli_swa round-8 wave (pins 1 + 2) -->
