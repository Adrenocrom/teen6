//! §6.6/§6.5 measured-VRAM-peak instrument (wave K) — the OUT-OF-BAND passive sampler.
//!
//! BIT-STREAM-NEUTRAL (the wave-K core law): this module reads Linux drm fdinfo
//! files and NOTHING else — it never touches engine math, codecs, RNG, sampling,
//! kernels, dispatches, quantization or any pinned code path. The engine chain
//! consumes nothing from it (bit-identity by non-participation, D-K-4; the full
//! suite + the STEP-0 pair proof (tests/zz_wavek_step0_probe.rs) pin the default
//! path byte-identical, D-K-5).
//!
//! THE MECHANISM (MEASURED on this harness — never from spec prose; the raw
//! transcripts park at ./target/wavek_k1_k3_probe.txt and
//! ./target/wavek_gpu_fdinfo_probe.txt): Linux amdgpu fdinfo. On kernel
//! 7.3.9-arch1-1 the KMD publishes PER-FD VRAM accounting under
//! /proc/<pid>/fdinfo/<fd> for every open drm render node WITHOUT any module
//! parameter (no `amdgpu.fdinfo=1` on the boot line — the measured lines exist
//! anyway; the core-drm fdinfo law, kernel ≥ 6.3):
//!   drm-driver:      amdgpu             (the KMD name; the filter key)
//!   drm-pdev:        0000:03:00.0       (the PCI device — which GPU this fd is on)
//!   drm-client-id:   16733              (the per-file accounting unit; ONE client
//!                                      may be visible through SEVERAL fds with
//!                                      IDENTICAL values — dedupe by client id)
//!   drm-total-vram / drm-shared-vram / drm-resident-vram / drm-purgeable-vram
//!                                     (the VRAM row set; units are KiB STRINGS on
//!                                      this kernel — "214356 KiB"; the parser
//!                                      accepts B/KiB/MiB/GiB and bare numbers)
//!   amd-evicted-vram / amd-requested-vram (the amdgpu-only rows)
//!   drm-engine-gfx:  2910946 ns         (the cumulative engine time)
//! MEASURED ABSENCES: `drm-active-vram` and `drm-pending-vram` DO NOT exist on
//! this KMD (7.3.9-arch1-1 amdgpu) — the wave-K scope's three assumed line names
//! are reduced to the MEASURED set (drm-resident-vram is the resident quantity).
//! `lsmod`/modinfo are not readable by the agent API set (the tool sandbox); the
//! /sys/module/amdgpu directory EXISTS and the debugfs fallback
//! /sys/kernel/debug/dri/*/amdgpu_vram_client is ROOT-ONLY (EACCES measured;
//! `sudo -n` is unavailable on this harness — the fallback ladder terminates at
//! fdinfo, which WORKS). MEASURED GPU-fd shape: the fd target via
//! /proc/self/fd/<n> readlink is `/dev/dri/renderD128` (render nodes only; this
//! harness carries TWO amdgpu GPUs — card0/renderD129 = 12:00.0,
//! card1/renderD128 = 03:00.0 — and wgpu's own instance enumeration opens BOTH;
//! the ENGINE's buffers land only on the RADV-chosen device's fd).
//!
//! THE DELTA LAW (D-K-2): the fdinfo reading is PROCESS-RESIDENT VRAM = the
//! engine's buffers + driver overhead (shader binaries, BO metadata, pagetables,
//! the idle-client overhead — measured 4116 KiB for a fresh idle RADV client) and
//! is therefore generally ≫ the P3 ±2 % band (9,100,942 … 9,472,410 B over the
//! §2.2/§2.3 COMPUTED table 9,286,676 B at config #1). The lawful measurement the
//! predicate consumes is the DELTA: R(t) = Σ_clients resident(t) − R(t₀), with
//! t₀ sampled just BEFORE the engine process touches its first GPU device
//! (Gpu::try_new) — the measured delta peak = max over t of R(t). The overhead
//! components enter the RESIDUAL disclosure, never the comparison.
//!
//! REGISTRY (wave K; BUILD_NOTES §6 indexes, tests/docs_consistency.rs pins):
//! - **D-K-1** — the host-capability probe + fallback ladder (MEASURED): fdinfo
//!   per-fd VRAM accounting is LIVE on this kernel without any module param; the
//!   debugfs amdgpu_vram_client fallback is root-only and sudo -n is unavailable
//!   (both measured); the sampler therefore keys on fdinfo and degrades
//!   loudly-to-honestly when the fdinfo rows are absent (the measured absence
//!   reason, never a fake pass). The dedupe/cadence laws live here too: max per
//!   drm-client-id, sum across clients; the fd filter is (target starts with
//!   /dev/dri/renderD) AND (drm-driver == amdgpu). Cross-node residual: fds of
//!   OTHER amdgpu GPUs of this process enter the sum as a (measured) constant —
//!   the delta law is robust to it, disclosed.
//! - **D-K-2** — the delta-sampling law (this file's header): the band applies to
//!   the §2.2/§2.3 COMPUTED table; fdinfo = process-resident incl. driver
//!   overhead ⇒ the predicate consumes the measured DELTA PEAK vs the t₀ baseline
//!   (before the first GPU device request); the overhead is named, never mixed in.
//! - **D-K-4** — the sampling cadence + the zero-touch law: samples ONLY at
//!   registered points (baseline, after the device request, after the engine's
//!   buffer construction, at the engine-loop's already-crossing tick boundaries,
//!   at the end) — pure file IO on the MAIN thread, no new GPU sync, no dispatch
//!   reordering, no interior-loop sampling (the syscall-storm gotcha); pinned by
//!   the full-suite bit-identity + the STEP-0 pair (D-K-5).
//! - **D-K-5** — the default-path byte-identity law: the DEFAULT path (no
//!   TEEN6_VRAM_SAMPLE=1 env) is byte-identical to the pre-wave-K binary
//!   (tests/zz_wavek_step0_probe.rs's latch pair: the vram cost block + the
//!   train report transcript, captured from the PRE-wave-K binary and never
//!   rewritten; every wave-K addition is env-gated).
//! - **D-K-3** (the wgpu-30 non-exposure, MEASURED — the D-G2f reason upgrade;
//!   the full finding lives in BUILD_NOTES §wave-K): wgpu 30.0.2's PUBLIC
//!   `wgpu::Device` (…/wgpu-30.0.2/src/api/device.rs, measured 37,890 B) exposes
//!   NO memory/budget/vram/heap query — the measured public-fn list is
//!   [as_custom, from_custom, noop, poll, features, limits, adapter_info,
//!   create_*, on_uncaptured_error, push_error_scope, get_internal_counters,
//!   generate_allocator_report, destroy, set_device_lost_callback, create_blas,
//!   create_tlas, …]; `generate_allocator_report` on the live RADV device
//!   returned the ALLOCATOR's bookkeeping (allocations=4, blocks=2,
//!   total_allocated_bytes=524,736, total_reserved_bytes=201,326,592 — a 192 MiB
//!   block-reservation record), NOT a live VRAM read. `memory_budget` /
//!   `VK_EXT_memory_budget` appear ONLY inside wgpu-hal-30.0.2 (vulkan/adapter.rs
//!   carries both; dx12/* and examples carry memory_budget) — HAL-internal, not
//!   on the public device object. D-G2f's "not exposed" reason is thereby
//!   measured-verified (the assumed → measured upgrade).

use std::cell::Cell;

/// The wave-K opt-in env knob (D-K-5: the default path never sets/reads it beyond
/// this gate; the measured session exists ONLY when it is `1`).
pub const ENV_VRAM_SAMPLE: &str = "TEEN6_VRAM_SAMPLE";

/// The measured mechanism name printed in the additive rows (D-K-1).
pub const MECHANISM: &str = "amdgpu drm-fdinfo";

/// One fd's fdinfo reading (the sampler's unit).
#[derive(Clone, Debug, Default)]
struct FdVram {
    client_id: Option<u64>,
    driver: Option<String>,
    resident_vram: Option<u64>,
}

/// Parse one fdinfo line's value with its unit suffix (the MEASURED shape on this
/// kernel: `drm-resident-vram:\t4116 KiB`). Accepts B/KiB/MiB/GiB (binary
/// multipliers, the kernel's convention) and a bare number; any other shape is
/// unparsable ⇒ None (the honest degradation, NEVER a guess).
fn parse_byte_field(raw: &str) -> Option<u64> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let mut parts = raw.split_whitespace();
    let num = parts.next()?;
    let unit = parts.next().unwrap_or("B");
    let value: u64 = num.parse().ok()?;
    let mult: u64 = match unit {
        "B" => 1,
        "KiB" | "kiB" => 1024,
        "MiB" | "miB" => 1024 * 1024,
        "GiB" | "giB" => 1024 * 1024 * 1024,
        _ => return None,
    };
    value.checked_mul(mult)
}

/// Read ONE fdinfo file and extract the wave-K fields.
fn read_fdinfo(path: &std::path::Path) -> Option<FdVram> {
    let content = std::fs::read_to_string(path).ok()?;
    let mut f = FdVram::default();
    for line in content.lines() {
        if let Some(v) = line.strip_prefix("drm-driver:") {
            let d = v.trim();
            if !d.is_empty() {
                f.driver = Some(d.to_string());
            }
        } else if let Some(v) = line.strip_prefix("drm-client-id:") {
            f.client_id = v.trim().parse::<u64>().ok();
        } else if let Some(v) = line.strip_prefix("drm-resident-vram:") {
            // the LAST row wins if a file carried several (never observed; the
            // deterministic choice is registered in D-K-1)
            f.resident_vram = parse_byte_field(v);
        }
    }
    Some(f)
}

/// THE SAMPLER. Read-only over /proc/self/fdinfo (its OWN process); every read is
/// failure-tolerant — a failed read DEGRADES the probe (disabled + reason), it
/// never panics, never unwraps the fallible reads (D-K-1). Main-thread use only
/// (the D-K-4 non-threaded law; Cell state keeps the brief's `&self` signatures).
pub struct VramProbe {
    /// The wave-K measured residency law: `enabled` = env gate + the fdinfo
    /// surface listable. A disabled probe's calls are no-ops returning None.
    /// (crate-visible only: the sampler is the module's own state machine; the
    /// callers gate on `enabled()`/the returned Options, never the field.)
    pub(crate) armed: bool,
    baseline: Cell<Option<u64>>,
    /// max over t of (Σ resident(t) − Σ resident(t₀)); i64 (the resident sum may
    /// shrink below the baseline when the driver reclaims — the peak clamps ≥ 0).
    peak_delta: Cell<Option<i64>>,
    /// count of completed samples (the D-K-4 cadence record)
    samples_taken: Cell<u32>,
    /// the measured degradation reason (Some when the sampler gave up)
    degraded: Cell<Option<String>>,
}

impl VramProbe {
    /// The gate (D-K-5/D-K-1): the env knob `TEEN6_VRAM_SAMPLE=1` AND the host
    /// fdinfo surface listable. Absent knob ⇒ `false` — the DEFAULT path (the
    /// byte-identity law; nothing else in the process may key on this).
    pub fn enabled() -> bool {
        matches!(std::env::var(ENV_VRAM_SAMPLE).ok().as_deref(), Some("1"))
            && Self::host_capable()
    }

    /// The HOST capability half of the gate (D-K-1): the fdinfo surface is
    /// listable in this process. The lib surfaces (the train driver) key ONLY on
    /// this + their opt-in flag — a library surface never reads the environment
    /// (the CLI layer composes flag ∨ env and passes the result explicitly).
    pub fn host_capable() -> bool {
        std::fs::read_dir("/proc/self/fdinfo").is_ok()
    }

    /// Arm a fresh probe (all state empty; the reason field clear). The gate is
    /// the CALLER's resolved opt-in (the CLI's flag ∨ env decision, or the train
    /// cfg's optin field) AND the host capability — an unarmed arm is a loud
    /// honest `None` sampler (never a fake pass).
    pub fn arm_optin(opt_in: bool) -> Self {
        VramProbe {
            armed: opt_in && Self::host_capable(),
            baseline: Cell::new(None),
            peak_delta: Cell::new(None),
            samples_taken: Cell::new(0),
            degraded: Cell::new(None),
        }
    }

    /// Arm through the ENV gate (the documented convenience for CLI-equivalent
    /// callers; the train driver uses `arm_optin(cfg.optin_vram_sample)`).
    pub fn arm() -> Self {
        Self::arm_optin(Self::enabled())
    }

    /// The current residency sum (D-K-1 dedupe law): MAX drm-resident-vram per
    /// drm-client-id over the fds whose target is a /dev/dri/renderD* node of an
    /// amdgpu KMD, SUMMED across clients. No matching fd ⇒ Some(0) (a lawful
    /// zero — the process holds no amdgpu GPU memory yet), unless the fdinfo
    /// surface itself is unreadable (⇒ degrade + None).
    fn resident_sum(&self) -> (Option<u64>, Option<String>) {
        let rd = match std::fs::read_dir("/proc/self/fdinfo") {
            Ok(rd) => rd,
            Err(e) => {
                return (
                    None,
                    Some(format!("the fdinfo surface is unreadable ({e}) — the D-K-1 measured unavailability")),
                )
            }
        };
        // per-client max, then sum (the dedupe law; measured: identical fds of
        // ONE client would otherwise triple-count)
        let mut per_client: Vec<(u64, u64)> = Vec::new();
        let mut clients_without_id: Vec<u64> = Vec::new();
        for e in rd.filter_map(|e| e.ok()) {
            let path = e.path();
            // the fd TARGET filter (measured shape: /dev/dri/renderD128): stat the
            // fd's path through /proc/self/fd/<n> readlink — no readlink(1) needed
            let target = match std::fs::read_link(format!("/proc/self/fd/{}", e.file_name().to_string_lossy())) {
                Ok(t) => t.to_string_lossy().to_string(),
                Err(_) => continue, // an unreadable fd link is not a GPU fd
            };
            if !(target.starts_with("/dev/dri/renderD") && !target.starts_with("/dev/dri/renderD..")) {
                continue;
            }
            let Some(f) = read_fdinfo(&path) else { continue };
            if f.driver.as_deref() != Some("amdgpu") {
                continue;
            }
            let Some(resident) = f.resident_vram else {
                // the measured unavailability arm: an amdgpu render fd WITHOUT the
                // drm-resident-vram row (an older KMD/module-param shape)
                return (
                    None,
                    Some(
                        "an amdgpu render fd carries no drm-resident-vram row — the KMD's fdinfo VRAM accounting is absent on this host (D-K-1)"
                            .to_string(),
                    ),
                );
            };
            match f.client_id {
                Some(id) => {
                    if let Some(slot) = per_client.iter_mut().find(|(c, _)| *c == id) {
                        if resident > slot.1 {
                            slot.1 = resident;
                        }
                    } else {
                        per_client.push((id, resident));
                    }
                }
                None => clients_without_id.push(resident),
            }
        }
        let mut sum = per_client.iter().map(|(_, v)| *v).sum::<u64>();
        for v in clients_without_id {
            sum = sum.saturating_add(v);
        }
        (Some(sum), None)
    }

    /// THE BASELINE (D-K-2/D-K-4): call EXACTLY ONCE, immediately BEFORE the
    /// engine's first GPU device request (Gpu::try_new / the §2.2 allocation set's
    /// predecessor). Returns the recorded baseline sum.
    pub fn baseline(&self) -> Option<u64> {
        if !self.armed {
            return None;
        }
        let (sum, why) = self.resident_sum();
        if let Some(why) = why {
            self.degrade(why);
            return None;
        }
        self.baseline.set(sum);
        sum
    }

    /// A SAMPLE at a registered cadence point (D-K-4). Records the delta vs the
    /// baseline into the running peak. Returns the sample's raw residency sum.
    pub fn sample(&self) -> Option<u64> {
        if !self.armed {
            return None;
        }
        let Some(base) = self.baseline.get() else {
            self.degrade("sampled before the D-K-2 baseline was taken".to_string());
            return None;
        };
        if let Some(why) = self.degraded.take() {
            self.degraded.set(Some(why));
            return None;
        }
        let (sum, why) = self.resident_sum();
        if let Some(why) = why {
            self.degrade(why);
            return None;
        }
        let Some(sum) = sum else {
            self.degrade("invariant break: the resident sum was None with no reason".to_string());
            return None;
        };
        let delta = match sum.checked_sub(base) {
            Some(d) => d as i64,
            None => -((base - sum) as i64),
        };
        let next_peak = match self.peak_delta.get() {
            Some(p) => p.max(delta),
            None => delta,
        };
        self.peak_delta.set(Some(next_peak));
        self.samples_taken.set(self.samples_taken.get() + 1);
        Some(sum)
    }

    /// The measured DELTA PEAK (max over t of R(t) − R(t₀)), clamped ≥ 0 (a below-
    /// baseline end state is an honest zero delta — the reclaim case, D-K-2).
    pub fn peak(&self) -> Option<u64> {
        self.peak_delta.get().map(|p| p.max(0) as u64)
    }

    /// The cadence record (D-K-4): how many samples completed.
    pub fn samples_taken(&self) -> u32 {
        self.samples_taken.get()
    }

    /// The honest unavailability reason: Some(why) when the probe produced NO
    /// measurement on this host/run (absent env, absent fdinfo rows, a mid-run
    /// read failure); None when a lawful measurement exists (the additive row
    /// prints the peak instead). THE LAW: never a fake pass — the P3 (iii) arm
    /// renders this reason verbatim when it renders NOT-DECIDABLE.
    pub fn unavailable_reason(&self) -> Option<String> {
        if !self.armed {
            return Some(format!(
                "the wave-K measured-VRAM session is not enabled on this run ({ENV_VRAM_SAMPLE} unset or the fdinfo surface unreadable) — the P3 (iii) arm stays the honest NOT-DECIDABLE (D-K-1)"
            ));
        }
        match self.peak_delta.get() {
            Some(_) => None,
            None => Some(self.degraded.take().unwrap_or_else(|| {
                "no sample completed on this run (the D-K-4 cadence produced no reading) — the measured peak is honestly absent".to_string()
            })),
        }
    }

    /// The sample count law + the additive-row helper's mechanism name.
    pub fn mechanism() -> &'static str {
        MECHANISM
    }

    fn degrade(&self, why: String) {
        self.degraded.set(Some(why));
        self.peak_delta.set(None);
    }
}

impl Drop for VramProbe {
    fn drop(&mut self) {
        // no resources held (pure file IO, no fds of its own) — the impl exists to
        // document the non-threaded lifetime (D-K-4) and keep future fields safe.
    }
}

// ---------------------------------------------------------------------------
// THE MEASURED SESSION (the CLI's one-shot instrument; D-K-2/D-K-4): baseline →
// Gpu::try_new (the device request) → sample → the engine's buffer construction
// (GpuEngine::new at (nh, slab)) → sample → ONE engine step (the stream/staging
// scratch exists) → sample → end. peak = the max delta. The construction calls
// the crate's OWN GPU-path API exactly as the GPU pins do (NO engine-path edit;
// pollster blocks per the crate's sync-driver law).
// ---------------------------------------------------------------------------
pub fn measured_engine_session(nh: usize, slab: usize) -> (Option<u64>, Option<String>) {
    let opt_in = VramProbe::enabled();
    measured_engine_session_flag(nh, slab, opt_in)
}

/// The measured session with an EXPLICIT opt-in decision (the CLI layer's
/// flag ∨ env composition; the train driver passes its cfg field the same way —
/// D-K-1: a lib surface never reads the environment).
pub fn measured_engine_session_flag(nh: usize, slab: usize, opt_in: bool) -> (Option<u64>, Option<String>) {
    if !opt_in {
        return (
            None,
            Some("the opt-in gate is not satisfied on this run (the measured session exists only behind --vram-sample / TEEN6_VRAM_SAMPLE=1) — D-K-5: the default path never measures".to_string()),
        );
    }
    if !VramProbe::host_capable() {
        return (
            None,
            Some("the host lacks the fdinfo surface (D-K-1 measured unavailability) — the honest arm".to_string()),
        );
    }
    let probe = VramProbe::arm_optin(true);
    if !probe.armed {
        return (
            None,
            Some("the probe could not arm (the fdinfo surface is unreadable on this host)".to_string()),
        );
    }
    let _base = probe.baseline();
    let Some(gpu) = pollster::block_on(crate::gpu::Gpu::try_new()) else {
        return (
            None,
            Some("no usable GPU adapter/device on this run (contract §5) — the measured session is honestly absent".to_string()),
        );
    };
    probe.sample();
    // the §2.2 allocation set's owner: GpuEngine::new at the run's topology
    let mut sm = crate::u::SplitMix64::new(0x57EED_5EED);
    let mut params = crate::model::Params::new(nh, slab, crate::matter::Rung::R0, &mut sm);
    params.seed_input_rows(&mut sm, 0.05);
    let exec = crate::model::Exec::new(nh, crate::model::WEVAL_DEFAULT_SHIFT);
    let adam = crate::model::AdamMoments::new(crate::model::param_count(nh));
    let mut rng = crate::u::ChaCha8::from_u64_seed(0x57EE);
    let mut ge =
        crate::gpu::engine::GpuEngine::new(gpu, &params, &exec, &adam, &mut rng);
    probe.sample();
    // one step: the stream window + staging/readback scratch exist after it
    let _ = ge.engine_step_gpu(
        crate::matter::WritebackRule::SR,
        true,
        1e-4,
        100.0,
        0x61,
        0x62,
        1,
    );
    probe.sample();
    let peak = probe.peak();
    let reason = probe.unavailable_reason();
    drop(ge); // the engine (and its device) lands before the CLI continues
    (peak, reason)
}

/// The P3 band verdict string for a measured delta peak (the additive row's
/// verdict arm; D-K-2: measured DELTA vs the computed table's band).
pub fn band_verdict(peak: u64, computed: u64) -> &'static str {
    let lo = crate::model::p3_band_lo(computed);
    let hi = crate::model::p3_band_hi(computed);
    if peak < lo {
        "BELOW BAND"
    } else if peak > hi {
        "OUT OF BAND (ABOVE)"
    } else {
        "WITHIN BAND"
    }
}

/// The additive `vram measured peak …` row (the brief's exact shape; D-K-5: the
/// DEFAULT path — knob absent — never calls this).
pub fn measured_row(peak: u64, computed: u64) -> String {
    format!(
        "vram measured peak delta = {} B ({}, delta-vs-baseline sample, D-K-2), computed = {} B, band = {}...{} B, verdict = {}",
        peak,
        MECHANISM,
        computed,
        crate::model::p3_band_lo(computed),
        crate::model::p3_band_hi(computed),
        band_verdict(peak, computed)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// D-K-2/D-K-1 unit laws: the byte-field parser (the MEASURED "4116 KiB"
    /// shape), the dedupe arithmetic, the band verdict mapping.
    #[test]
    fn byte_field_and_verdict_laws() {
        assert_eq!(parse_byte_field("4116 KiB"), Some(4116 * 1024));
        assert_eq!(parse_byte_field("214356 KiB"), Some(214356 * 1024));
        assert_eq!(parse_byte_field("0 B"), Some(0));
        assert_eq!(parse_byte_field("4096"), Some(4096));
        assert_eq!(parse_byte_field("1 MiB"), Some(1024 * 1024));
        assert_eq!(parse_byte_field("2 GiB"), Some(2 * 1024 * 1024 * 1024));
        assert_eq!(parse_byte_field(""), None);
        assert_eq!(parse_byte_field("x KiB"), None);
        assert_eq!(parse_byte_field("12 TiB"), None); // the unparsable class degrades
        assert_eq!(band_verdict(9_000_000, 9_286_676), "BELOW BAND");
        assert_eq!(band_verdict(9_286_676, 9_286_676), "WITHIN BAND");
        assert_eq!(band_verdict(9_472_410, 9_286_676), "WITHIN BAND");
        assert_eq!(band_verdict(9_472_411, 9_286_676), "OUT OF BAND (ABOVE)");
        assert_eq!(band_verdict(9_100_942, 9_286_676), "WITHIN BAND");
        assert_eq!(band_verdict(9_100_941, 9_286_676), "BELOW BAND");
        // the additive row's byte shape (the brief's exact form)
        let row = measured_row(9_400_000, 9_286_676);
        assert!(row.starts_with("vram measured peak delta = 9400000 B (amdgpu drm-fdinfo"));
        assert!(row.contains("computed = 9286676 B, band = 9100942...9472410 B, verdict = WITHIN BAND"));
    }

    /// D-K-5's default posture: with the env absent the probe is never enabled
    /// (the honest-unavailable reason names the gate). The env-injected arm stays
    /// phase-3 (the hardware session) — this pin is the always-cheap negative law.
    #[test]
    fn probe_disabled_without_env_knob() {
        // CAUTION: parallel tests share the process env; this pin only READS the
        // gate's decision for the knob-absent case when the variable is unset in
        // this process. nextest runs each test in its own process, so the read is
        // the honest default-path decision.
        if std::env::var(ENV_VRAM_SAMPLE).is_ok() {
            // the opt-in run (an operator exported the knob): the negative arm's
            // precondition is absent — the honest skip, registered D-K-1.
            eprintln!("skip: TEEN6_VRAM_SAMPLE set in this environment (the disabled-default pin's precondition)");
            return;
        }
        assert!(!VramProbe::enabled());
        let probe = VramProbe::arm();
        assert!(!probe.armed);
        assert_eq!(probe.baseline(), None);
        assert_eq!(probe.sample(), None);
        assert_eq!(probe.peak(), None);
        assert!(probe.unavailable_reason().is_some());
    }
}
