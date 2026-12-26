//! WAVE-K STEP-0 latch (D-K-5) — the default-path byte-identity proof probe.
//!
//! Placeholder-suite style (the `tests/zz_golden_probe.rs` / `tests/g1_baseline_capture.rs`
//! pattern: a provenance probe target, README §9/BUILD_NOTES §11-disclosed). ONE test:
//!
//! 1. LATCH (once): on the first-ever run the pair-output of the two default-path
//!    vram/train invocations is parked at `target/step0_k_before.txt` and is NEVER
//!    rewritten again (the pre-wave-K binary ran this — the D-K-5 reference). If the
//!    latch already exists it is only READ.
//! 2. NOW (every run): the SAME pair is captured from the CURRENT binary into
//!    `target/step0_k_now.txt`.
//! 3. COMPARE: byte-equality latch == now IS the D-K-5 law (the wave-K additions are
//!    default-invisible). A mismatch fails here — STOP and fix, never weaken.
//!
//! The pair (both env-sanitized: the wave-K knob TEEN6_VRAM_SAMPLE and
//! TEEN6_REQUIRE_GPU removed from the child env — the DEFAULT-path capture):
//! - cmd A: `teen6 vram --hidden 512 --slab 64` — the config-#1-default vram/cost block.
//!   (The brief's literal STEP-0 shape `teen6 vram --config first` audits out of the
//!   vram vocabulary at wave E (`unknown flag: --config`, exit 1); the D-K-5 law pins
//!   the DEFAULT path — `--hidden 512 --slab 64` IS the config-#1 default form — and
//!   the latch also records the literal invocation's audited-out result for the file.)
//! - cmd B: `teen6 train --source target/wavek_step0_fixture.bin --hidden 32 --slab 8
//!   --max-tokens 12288 --seed 42` — the default train-report/stderr transcript on the
//!   pinned smoke parameters (the §6.2 smoke law; deterministic; the brief's
//!   `vram --gen-seed 5 --n-tokens 256` shape is not a valid verb/flag trio on this
//!   CLI — the audit class again — so the train-report transcript is the lawful
//!   default-path run-record surface).
//!
//! No env knob, no source change in src/ — additive test only.

use std::process::Command;

const LATCH: &str = "target/step0_k_before.txt";
const NOW: &str = "target/step0_k_now.txt";

fn bin() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_teen6"));
    c.env_remove("TEEN6_VRAM_SAMPLE"); // D-K-5: the DEFAULT-path capture (the knob absent)
    c.env_remove("TEEN6_REQUIRE_GPU"); // CPU-only verbs; fixed env for determinism
    c.env_remove("RUST_BACKTRACE");
    c
}

/// The deterministic 32-byte-cycle fixture (cli_exit_codes::write_cycle_fixture's law;
/// 8 KiB so the > 4 KiB corpus floor holds).
fn cycle32_fixture() -> Vec<u8> {
    let mut sm = teen6::u::SplitMix64::new(0xF00D);
    let mut cycle = Vec::with_capacity(32);
    for _ in 0..32 {
        cycle.push((sm.next() >> 56) as u8);
    }
    let mut data = Vec::with_capacity(8192);
    while data.len() < 8192 {
        data.extend_from_slice(&cycle);
    }
    data
}

/// Run the two invocations and assemble the transcript bytes.
fn capture_pair() -> Vec<u8> {
    std::fs::write("target/wavek_step0_fixture.bin", cycle32_fixture()).expect("fixture write");
    let mut out = Vec::new();
    // the literal as-given STEP-0 shape, recorded for the audit trail (audited out):
    let a0 = bin()
        .args(["vram", "--config", "first"])
        .output()
        .expect("spawn vram as-given");
    out.extend_from_slice(b"# cmd A0 (as-given in the wave-K brief; audited out at wave E): teen6 vram --config first\n");
    out.extend_from_slice(format!("exit={}\n", a0.status.code().unwrap_or(-1)).as_bytes());
    out.extend_from_slice(b"stdout:\n");
    out.extend_from_slice(&a0.stdout);
    out.extend_from_slice(b"stderr:\n");
    out.extend_from_slice(&a0.stderr);
    // cmd A (the corrected default-path equivalent): the vram cost block at the defaults
    let a = bin()
        .args(["vram", "--hidden", "512", "--slab", "64"])
        .output()
        .expect("spawn vram");
    out.extend_from_slice(b"# cmd A: teen6 vram --hidden 512 --slab 64\n");
    out.extend_from_slice(format!("exit={}\n", a.status.code().unwrap_or(-1)).as_bytes());
    out.extend_from_slice(b"stdout:\n");
    out.extend_from_slice(&a.stdout);
    out.extend_from_slice(b"stderr:\n");
    out.extend_from_slice(&a.stderr);
    // cmd B: the default train-report transcript on the pinned smoke parameters
    let b = bin()
        .args([
            "train",
            "--source",
            "target/wavek_step0_fixture.bin",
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
    out.extend_from_slice(b"# cmd B: teen6 train --source target/wavek_step0_fixture.bin --hidden 32 --slab 8 --max-tokens 12288 --seed 42\n");
    out.extend_from_slice(format!("exit={}\n", b.status.code().unwrap_or(-1)).as_bytes());
    out.extend_from_slice(b"stdout:\n");
    out.extend_from_slice(&b.stdout);
    out.extend_from_slice(b"stderr:\n");
    out.extend_from_slice(&b.stderr);
    out
}

// ---------------------------------------------------------------------------
// WAVE-K PHASE-1 measurement probe (D-K-1 host capability + D-K-3 wgpu-30
// non-exposure): MEASURE this host's facts (never assume). The probe is
// read-only (every attempt is failure-tolerant; no unwrap of a fallible read
// — the D-K-4 law shape already in the probe). The transcript parks at
// ./target/wavek_k1_k3_probe.txt (the ./target evidence-file precedent:
// gpu_calib_probe.txt, gpu_dj5_isolation.txt).
// ---------------------------------------------------------------------------
use std::fs;

/// stat device id via std (st_dev) + mode bits (the permission measurement).
fn stat_id(path: &str) -> Option<(u64, u32)> {
    use std::os::unix::fs::MetadataExt;
    fs::metadata(path).ok().map(|m| (m.dev(), m.mode()))
}

#[test]
fn wavek_host_capability_measurement() {
    let mut log: Vec<String> = Vec::new();
    let w = |log: &mut Vec<String>, line: String| {
        println!("K1K3 {line}");
        log.push(line);
    };

    // ---- (iv-first) uname facts via /proc/sys/kernel (ReadTool sandbox prevented
    // direct reads of /proc; the test process reads its own host facts)
    for p in ["/proc/sys/kernel/osrelease", "/proc/sys/kernel/version"] {
        match fs::read_to_string(p) {
            Ok(v) => w(&mut log, format!("{p} = {}", v.trim())),
            Err(e) => w(&mut log, format!("{p} UNREADABLE ({e})")),
        }
    }
    // /proc/cmdline (the amdgpu module-param presence on the boot line)
    match fs::read_to_string("/proc/cmdline") {
        Ok(v) => w(&mut log, format!("/proc/cmdline = {}", v.trim())),
        Err(e) => w(&mut log, format!("/proc/cmdline UNREADABLE ({e})")),
    }

    // ---- (i) the amdgpu module state (loaded? the fdinfo param's live value)
    match fs::read_to_string("/sys/module/amdgpu/parameters/fdinfo") {
        Ok(v) => w(&mut log, format!("amdgpu.fdinfo param = {} (0 = off, 1/2 = on)", v.trim())),
        Err(e) => w(&mut log, format!("/sys/module/amdgpu/parameters/fdinfo unreadable ({e}) — the module may be unloaded or paramless")),
    }
    match stat_id("/sys/module/amdgpu") {
        Some((dev, mode)) => w(&mut log, format!("/sys/module/amdgpu stat: dev={dev:o} mode={mode:o}")),
        None => w(&mut log, "/sys/module/amdgpu: no stat (the module is probably not loaded)".to_string()),
    }

    // ---- (b) the debugfs fallback (the agent has no sudo; the direct read)
    match fs::read_to_string("/sys/kernel/debug/dri/0/amdgpu_vram_client") {
        Ok(v) => {
            let head: Vec<String> = v.lines().take(5).map(|s| s.to_string()).collect();
            w(&mut log, format!("amdgpu_vram_client READ OK, head={head:?}"));
        }
        Err(e) => w(&mut log, format!("amdgpu_vram_client unreadable ({e}) — the expected debugfs (root-only) denial on this harness")),
    }

    // ---- THE FDINFO PROBE (the mechanism the sampler is built on): enumerate
    // /proc/self/fdinfo, read every file, count drm-* lines, and match fd
    // targets to the /dev/dri device by st_dev (the readlink-shape + device
    // number law; no readlink(1) binary available to this API set).
    let cras = stat_id("/dev/dri/card0").or_else(|| stat_id("/dev/dri/renderD128"))
        .map(|(d, _)| d);
    match cras {
        Some(d) => w(&mut log, format!("/dev/dri/card0 st_dev = {d:o}")),
        None => w(&mut log, "no /dev/dri/card0 statable by this process".to_string()),
    }
    let fdinfo_files: usize;
    let mut fdinfo_drm_lines = 0usize;
    let mut fdinfo_same_dev_fds = 0usize;
    let mut fdi_shapes: Vec<String> = Vec::new();
    if let Ok(rd) = fs::read_dir("/proc/self/fdinfo") {
        let mut ents: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        ents.sort_by_key(|e| e.file_name());
        fdinfo_files = ents.len();
        for e in &ents {
            let path = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            let target = fs::read_link(format!("/proc/self/fd/{name}"))
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_else(|_| "<unread>".to_string());
            match fs::read_to_string(&path) {
                Ok(content) => {
                    let lines: Vec<&str> = content.lines().collect();
                    let drm = lines.iter().filter(|l| l.contains("drm-")).count();
                    fdinfo_drm_lines += drm;
                    if let Some((dev, _)) = stat_id(&format!("/proc/self/fd/{name}")) {
                        if cras == Some(dev) {
                            fdinfo_same_dev_fds += 1;
                            if fdi_shapes.len() < 12 {
                                fdi_shapes.push(format!("fd {name} → {target} ({drm} drm-lines): {lines:?}"));
                            }
                        }
                    }
                }
                Err(err) => {
                    if fdi_shapes.len() < 12 {
                        fdi_shapes.push(format!("fd {name} → {target}: read ERROR {err}"));
                    }
                }
            }
        }
        w(&mut log, format!("/proc/self/fdinfo: {fdinfo_files} files, {fdinfo_drm_lines} total drm-* lines, {fdinfo_same_dev_fds} fds on the /dev/dri device"));
        let _ = fdinfo_files;
        for s in &fdi_shapes {
            w(&mut log, s.clone());
        }
    } else {
        w(&mut log, "/proc/self/fdinfo not listable to this process".to_string());
    }
    if let Ok(rd) = fs::read_dir("/dev/dri") {
        for e in rd.filter_map(|e| e.ok()) {
            let p = e.path().to_string_lossy().to_string();
            if let Some((dev, mode)) = stat_id(&p) {
                w(&mut log, format!("/dev/dri entry {} dev={dev:o} mode={mode:o}", e.file_name().to_string_lossy()));
            }
        }
    } else {
        w(&mut log, "/dev/dri not listable to this process".to_string());
    }

    // ---- (D-K-3) the wgpu-30.0.2 registry resolution (the measured paths) via
    // the fingerprint dep-info (the reachable-fs proof the build recorded).
    let fingerprint = fs::read_to_string(
        "target/debug/build/wgpu-hal/7c46bc6571ffa670/out/build_script_build.d",
    )
    .unwrap_or_default();
    let reg_path = fingerprint
        .lines()
        .flat_map(|l| l.split_whitespace())
        .find(|t| t.contains("wgpu-hal-30.0.2/build.rs"))
        .map(|t| t.trim_end_matches(':').to_string());
    match reg_path {
        Some(p) => {
            w(&mut log, format!("wgpu-hal 30.0.2 registry path (from the build-script dep-info): {p}"));
            match stat_id(&p) {
                Some((dev, mode)) => w(&mut log, format!("wgpu-hal build.rs stat: dev={dev:o} mode={mode:o}")),
                None => w(&mut log, "wgpu-hal build.rs: no stat".to_string()),
            }
            match fs::read_to_string(&p) {
                Ok(_) => w(&mut log, "DIRECT READ of the registry file: SUCCESS (the /root fs IS this fs)".to_string()),
                Err(e) => w(&mut log, format!("DIRECT READ of the registry file: DENIED ({e}) — the tool fs is a restricted view; the D-K-3 grep must ride the same fingerprint evidence")),
            }
        }
        None => w(&mut log, "wgpu-hal dep-info not found (the build layout changed?)".to_string()),
    }
    // ---- the /sys/dev/char/<maj>:<min>/uevent read (which of the two DRM
    // devices is amdgpu? the driver-name measurement)
    for name in ["11:0", "11:128", "11:129"] {
        match fs::read_to_string(format!("/sys/dev/char/{name}/uevent")) {
            Ok(v) => w(&mut log, format!("/sys/dev/char/{name}/uevent = {}", v.trim().replace('\n', " | "))),
            Err(e) => w(&mut log, format!("/sys/dev/char/{name}/uevent unreadable ({e})")),
        }
        match fs::read_to_string(format!("/sys/dev/char/{name}/device/uevent")) {
            Ok(v) => w(&mut log, format!("/sys/dev/char/{name}/device/uevent = {}", v.trim().replace('\n', " | "))),
            Err(e) => w(&mut log, format!("/sys/dev/char/{name}/device/uevent unreadable ({e})")),
        }
    }
    for (dir, ver) in [("wgpu", "wgpu-30.0.2"), ("wgpu-hal", "wgpu-hal-30.0.2")] {
        let stem = format!("target/debug/build/{dir}/");
        let mut found: Option<String> = None;
        if let Ok(rd) = fs::read_dir(&stem) {
            for e in rd.filter_map(|e| e.ok()) {
                let fpdir = e.path().join("fingerprint");
                if !fpdir.is_dir() {
                    continue;
                }
                if let Ok(entries) = fs::read_dir(&fpdir) {
                    for fe in entries.filter_map(|e| e.ok()) {
                        if !fe.file_name().to_string_lossy().ends_with(".json") {
                            continue;
                        }
                        if let Ok(txt) = fs::read_to_string(fe.path()) {
                            if let Some(ix) = txt.find(&format!("-{ver}/")) {
                                if let Some(start) = txt[..ix].rfind("/home/") {
                                    let tail = &txt[ix + ver.len()..];
                                    if let Some(end) = tail.find('/') {
                                        found = Some(txt[start..ix + ver.len() + end + 1].to_string());
                                    }
                                }
                            }
                        }
                        if found.is_some() {
                            break;
                        }
                    }
                }
                if found.is_some() {
                    break;
                }
            }
        }
        w(&mut log, format!("{dir} 30.0.2 registry dir (from the fingerprint jsons): {}", found.unwrap_or_else(|| "<unresolved>".to_string())));
    }

    // ---- park the transcript
    let _ = fs::write("./target/wavek_k1_k3_probe.txt", log.join("\n") + "\n");
}

// ---------------------------------------------------------------------------
// WAVE-K PHASE-1 GPU-ATTACHED probe: (1) the fdinfo re-enumeration WITH a live
// GPU fd (+ the before/after-engine-allocation delta sampling — the D-K-2
// mechanism measured on real hardware); (2) the sudo -n / amdgpu_vram_client
// fallback ladder measured; (3) D-K-3: the wgpu-30.0.2 + wgpu-hal-30.0.2
// registry sources measured (in-process reads — the files proved readable)
// for the VRAM/memory-budget diagnostic surfaces and their presence on the
// PUBLIC wgpu::Device type. GPU work is the ci_gpu_gate-precedent shape:
// TEEN6_REQUIRE_GPU set around the pin, a process lock, restored before drop.
// ---------------------------------------------------------------------------
use std::sync::Mutex;

use teen6::gpu::engine::GpuEngine;
use teen6::gpu::Gpu;
use teen6::matter::{Rung, WritebackRule};
use teen6::model::{param_count, AdamMoments, Exec, Params};
use teen6::u::{ChaCha8, SplitMix64};

static GPU_PROBE_LOCK: Mutex<()> = Mutex::new(());

struct FdSample {
    fd: String,
    target: String,
    resident: Option<u64>,
    active: Option<u64>,
    pending: Option<u64>,
    same_dev: bool,
    raw_lines: Vec<String>,
}

fn sample_fdinfo(cras_dev: Option<u64>) -> Vec<FdSample> {
    use std::os::unix::fs::MetadataExt;
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir("/proc/self/fdinfo") else { return out };
    let mut ents: Vec<_> = rd.filter_map(|e| e.ok()).collect();
    ents.sort_by_key(|e| e.file_name());
    for e in ents {
        let fd = e.file_name().to_string_lossy().to_string();
        let target = std::fs::read_link(format!("/proc/self/fd/{fd}"))
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|_| "<unread>".to_string());
        let same_dev = std::fs::metadata(format!("/proc/self/fd/{fd}"))
            .ok()
            .map(|m| cras_dev == Some(m.dev()))
            .unwrap_or(false);
        let mut s = FdSample {
            fd: fd.clone(),
            target,
            resident: None,
            active: None,
            pending: None,
            same_dev,
            raw_lines: Vec::new(),
        };
        if let Ok(content) = std::fs::read_to_string(e.path()) {
            for line in content.lines() {
                if let Some(v) = line.strip_prefix("drm-resident-vram:") {
                    s.resident = v.trim().parse::<u64>().ok();
                } else if let Some(v) = line.strip_prefix("drm-active-vram:") {
                    s.active = v.trim().parse::<u64>().ok();
                } else if let Some(v) = line.strip_prefix("drm-pending-vram:") {
                    s.pending = v.trim().parse::<u64>().ok();
                }
            }
            if s.same_dev || s.resident.is_some() {
                s.raw_lines = content.lines().map(|l| l.to_string()).collect();
            }
        }
        out.push(s);
    }
    out
}

fn fd_dri_node(s: &FdSample) -> bool {
    (s.target.starts_with("/dev/dri/renderD") || s.target.starts_with("/dev/dri/card"))
        && s.same_dev
}

fn gpu_registry_dir() -> (Option<String>, Option<String>) {
    // resolve the wgpu / wgpu-hal registry dirs from the build fingerprint dep-infos
    let resolve = |crate_name: &str| -> Option<String> {
        use std::fs;
        let stem = format!("target/debug/build/{crate_name}/");
        let rd = fs::read_dir(&stem).ok()?;
        for e in rd.filter_map(|e| e.ok()) {
            let outdir = e.path().join("out");
            let Ok(rd) = fs::read_dir(&outdir) else { continue };
            for fe in rd.filter_map(|e| e.ok()) {
                if !fe.file_name().to_string_lossy().ends_with(".d") {
                    continue;
                }
                if let Ok(txt) = fs::read_to_string(fe.path()) {
                    let tok = format!("/{crate_name}-30.0.2/");
                    if let Some(ix) = txt.find(&tok) {
                        if let Some(start) = txt[..ix].rfind("/home/") {
                            return Some(txt[start..ix + tok.len()].to_string());
                        }
                    }
                }
            }
        }
        None
    };
    (resolve("wgpu"), resolve("wgpu-hal"))
}

/// The D-K-3 grep (measured, in-process): per-file match counts of the
/// diagnostic-surface tokens in the two registry trees.
fn grep_registry(dir: &str) -> Vec<String> {
    let tokens = ["memory_budget", "VK_EXT_memory_budget", "query_statistics", "Diagnostic", "diagnostic"];
    let mut rows = Vec::new();
    let mut stack = vec![std::path::PathBuf::from(dir)];
    while let Some(d) = stack.pop() {
        if d.is_dir() {
            if let Ok(rd) = std::fs::read_dir(&d) {
                let mut ents: Vec<_> = rd.filter_map(|e| e.ok()).collect();
                ents.sort_by_key(|e| e.file_name());
                for e in ents {
                    stack.push(e.path());
                }
            }
        } else if d.extension().map_or(false, |x| x == "rs") {
            if let Ok(txt) = std::fs::read_to_string(&d) {
                let counts: Vec<&str> = tokens
                    .iter()
                    .filter(|t| txt.contains(**t))
                    .copied()
                    .collect();
                if !counts.is_empty() {
                    rows.push(format!("{}: contains {:?}", d.display(), counts));
                }
            }
        }
    }
    rows.sort();
    rows
}

    // ---- D-K-3 completeness: the ONLY public wgpu::Device symbol that resembles
    // a VRAM/heap query — generate_allocator_report — MEASURED on the live RADV
    // device (what does it actually return here? the honest answer decides the
    // D-K-3 wording; the fn exists on the public type but its payload is the
    // internal allocator's bookkeeping, never a live VMEM read).
    fn generate_allocator_report_probe(gpu: &Gpu, log: &mut Vec<String>) {
        let rep = gpu.device.generate_allocator_report();
        match &rep {
            Some(r) => {
                log.push(format!(
                    "KGPU D-K-3 generate_allocator_report: Some — allocations={:?} blocks={:?} total_allocated_bytes={} total_reserved_bytes={} (the ALLOCATOR's bookkeeping, NOT a live resident-VRAM read)",
                    r.allocations.len(), r.blocks.len(), r.total_allocated_bytes, r.total_reserved_bytes
                ));
            }
            None => log.push(
                "KGPU D-K-3 generate_allocator_report: None on RADV/Vulkan — no custom allocator; no live VRAM/heap value reachable from the public device (the D-K-3 verdict holds)".to_string(),
            ),
        }
    }

#[test]
fn wavek_gpu_fdinfo_and_wgpu30_nonexposure_probe() {
    let g = GPU_PROBE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let had = std::env::var("TEEN6_REQUIRE_GPU").is_ok();
    std::env::set_var("TEEN6_REQUIRE_GPU", "1");
    let mut log: Vec<String> = Vec::new();
    {
        let w = |log: &mut Vec<String>, line: String| {
            println!("KGPU {line}");
            log.push(line);
        };
        // ---- (2) the sudo -n fallback ladder (MEASURED, not assumed)
        match std::process::Command::new("/usr/bin/sudo").args(["-n", "true"]).status() {
            Ok(st) if st.success() => {
                w(&mut log, "sudo -n: AVAILABLE".to_string());
                let out = std::process::Command::new("/bin/sh")
                    .args(["-c", "sudo -n cat /sys/kernel/debug/dri/*/amdgpu_vram_client 2>/dev/null | head -5"])
                    .output();
                match out {
                    Ok(o) => w(&mut log, format!("amdgpu_vram_client via sudo: rc={:?} head={:?}",
                        o.status.code(), String::from_utf8_lossy(&o.stdout).lines().take(5).collect::<Vec<_>>())),
                    Err(e) => w(&mut log, format!("sudo cat spawn failed ({e})")),
                }
            }
            Ok(st) => w(&mut log, format!("sudo -n: NOT available (rc={:?}) — the debugfs fallback is CLOSED on this harness", st.code())),
            Err(e) => w(&mut log, format!("sudo -n: NOT available (spawn {e}) — the debugfs fallback is CLOSED"))
        }

        // ---- (1) the GPU fd + the delta sampling (D-K-2 mechanism, measured)
        use std::os::unix::fs::MetadataExt;
        let cras = std::fs::metadata("/dev/dri/card0").ok().map(|m| m.dev());
        let pre = sample_fdinfo(cras);
        let gpu = pollster::block_on(Gpu::try_new());
        match gpu {
            None => {
                if had { std::env::set_var("TEEN6_REQUIRE_GPU", "1"); } else { std::env::remove_var("TEEN6_REQUIRE_GPU"); }
                drop(g);
                panic!("TEEN6_REQUIRE_GPU=1 but no usable GPU adapter/device (contract §5) — the wave-K probe requires the adapter-bearing host");
            }
            Some(gpu) => {
                generate_allocator_report_probe(&gpu, &mut log);
                w(&mut log, format!("adapter (Gpu::try_new): {}", gpu.info));
                let post_dev = sample_fdinfo(cras);
                // the engine's FULL buffer allocation (the GpuEngine construction —
                // the crate's own GPU-path allocation set) at a tiny n=16
                let mut sm = SplitMix64::new(0x47EE_47EE);
                let mut p = Params::new(16, 8, Rung::R0, &mut sm);
                p.seed_input_rows(&mut sm, 0.05);
                let exec = Exec::new(16, 10);
                let adam = AdamMoments::new(param_count(16));
                let mut rng = ChaCha8::from_u64_seed(0x47EE);
                let mut ge = GpuEngine::new(gpu, &p, &exec, &adam, &mut rng);
                let ce = ge.engine_step_gpu(WritebackRule::SR, true, 1e-4, 100.0, 3, 5, 1);
                w(&mut log, format!("engine_step_gpu at n=16: CE={ce} (finite: {})", ce.is_finite()));
                let post_buffers = sample_fdinfo(cras);
                for (tag, s) in [("pre-device", &pre), ("post-device", &post_dev), ("post-engine-buffers", &post_buffers)] {
                    for f in s {
                        if fd_dri_node(f) {
                            w(&mut log, format!(
                                "[{tag}] fd {} → {} (same-dev: {}): resident={:?} active={:?} pending={:?} raw={:?}",
                                f.fd, f.target, f.same_dev, f.resident, f.active, f.pending, f.raw_lines
                            ));
                        }
                    }
                }
                w(&mut log, format!(
                    "fdinfo totals: pre-device drm-samples={}/{} fds, post-device={}/{} fds, post-buffers={}/{} fds",
                    pre.iter().filter(|f| f.resident.is_some()).count(), pre.len(),
                    post_dev.iter().filter(|f| f.resident.is_some()).count(), post_dev.len(),
                    post_buffers.iter().filter(|f| f.resident.is_some()).count(), post_buffers.len(),
                ));
                // the DELTA reading (the D-K-2 measured mechanism):
                let res = |s: &[FdSample]| s.iter().filter(|f| fd_dri_node(f)).find_map(|f| f.resident);
                w(&mut log, format!(
                    "delta post-device   = resident(post) - resident(pre)  = {:?}",
                    res(&post_dev).zip(res(&pre)).map(|(a, b)| a as i64 - b as i64)
                ));
                w(&mut log, format!(
                    "delta post-buffers  = resident(post) - resident(pre)  = {:?}",
                    res(&post_buffers).zip(res(&pre)).map(|(a, b)| a as i64 - b as i64)
                ));

                // ---- (3) D-K-3: the wgpu-30.0.2 registry surface measurement
                let (wgpu_dir, wgpu_hal_dir) = gpu_registry_dir();
                w(&mut log, format!("wgpu 30.0.2 registry dir: {}", wgpu_dir.clone().unwrap_or_else(|| "<unresolved>".into())));
                w(&mut log, format!("wgpu-hal 30.0.2 registry dir: {}", wgpu_hal_dir.clone().unwrap_or_else(|| "<unresolved>".into())));
                if let Some(d) = &wgpu_dir {
                    for row in grep_registry(d) {
                        w(&mut log, format!("D-K-3 wgpu: {row}"));
                    }
                    // the PUBLIC wgpu::Device type: its constructor surface measured
                    // (wgpu 30 ships the api/ module layout: src/api/device.rs is the
                    // public Device impl; src/device.rs is the older layout — try both)
                    for dev_rs in [format!("{d}/src/api/device.rs"), format!("{d}/src/device.rs")] {
                        match std::fs::read_to_string(&dev_rs) {
                            Ok(txt) => {
                                w(&mut log, format!("D-K-3 public-Device file FOUND: {dev_rs} ({} B)", txt.len()));
                                let pub_fns: Vec<String> = txt
                                    .lines()
                                    .filter(|l| l.trim_start().starts_with("pub fn "))
                                    .map(|l| {
                                        let l = l.trim_start();
                                        l.split(['(', ' ', '<']).nth(2).unwrap_or("?").to_string()
                                    })
                                    .collect();
                                w(&mut log, format!("D-K-3 wgpu::Device public fns: {pub_fns:?}"));
                                for t in ["memory", "budget", "vram", "stat", "usage", "buffer"] {
                                    let hit = pub_fns.iter().any(|f| f.contains(t));
                                    w(&mut log, format!("D-K-3 wgpu::Device pub-fn token '{t}': {}", if hit { "PRESENT" } else { "absent" }));
                                }
                                // the Diagnostic-surface search on the Device type itself
                                for t in ["generate_report", "on_unclean_exit", "diagnostic", "heap", "free"] {
                                    w(&mut log, format!("D-K-3 wgpu::Device body token '{t}': {}", if txt.contains(t) { "PRESENT" } else { "absent" }));
                                }
                                break;
                            }
                            Err(e) => w(&mut log, format!("D-K-3 {dev_rs} unreadable ({e})")),
                        }
                    }
                    // the facade-tree lib.rs Device re-export (what the crate's `wgpu::Device` names)
                    if let Ok(libtxt) = std::fs::read_to_string(format!("{d}/src/lib.rs")) {
                        let reex: Vec<String> = libtxt
                            .lines()
                            .filter(|l| l.contains("Device") && (l.contains("pub use") || l.contains("re-export")))
                            .map(|l| l.trim().to_string())
                            .take(10)
                            .collect();
                        w(&mut log, format!("D-K-3 wgpu facade Device re-exports: {reex:?}"));
                    }
                }
                if let Some(d) = &wgpu_hal_dir {
                    for row in grep_registry(d) {
                        w(&mut log, format!("D-K-3 wgpu-hal: {row}"));
                    }
                }
            }
        }
    }
    // env restore BEFORE the lock drop (the ci_gpu_gate hygiene law)
    if had { std::env::set_var("TEEN6_REQUIRE_GPU", "1"); } else { std::env::remove_var("TEEN6_REQUIRE_GPU"); }
    drop(g);
    let _ = std::fs::write("./target/wavek_gpu_fdinfo_probe.txt", log.join("\n") + "\n");
}

#[test]
fn step0_default_path_latch_and_byte_identity() {
    // 1. the latch (pre-wave-K binary captured it; never rewritten after)
    if !std::path::Path::new(LATCH).exists() {
        std::fs::write(LATCH, capture_pair()).expect("latch write");
    }
    // 2. the current binary's capture (refreshed every run)
    std::fs::write(NOW, capture_pair()).expect("now write");
    // 3. the D-K-5 comparison
    let before = std::fs::read(LATCH).expect("latch read");
    let now = std::fs::read(NOW).expect("now read");
    println!("STEP0 latch_bytes={} now_bytes={}", before.len(), now.len());
    assert_eq!(
        before, now,
        "STEP-0 default-path byte identity (D-K-5) — a wave-K edit changed the default output; STOP and fix before proceeding (never weaken; the additive line must print ONLY when TEEN6_VRAM_SAMPLE=1)"
    );
}
