//! The wave-L TEMP measurement probe target (0 tests — retired to a comment stub
//! per the wave-G1 tests/g1_baseline_capture.rs precedent; no delete tool exists).
//!
//! What this probe produced (the ONE honest [temp]-instrumented pass, then fully
//! reverted before delivery — the instrument was: [temp]-marked atomic ns cells
//! inside EnginePipelines::dispatch, EnginePipelinesDyn::dispatch_dyn,
//! GpuEngine::replay_deferred_rows / engine_step_deferred (the bind_with_g13 arm)
//! and gpu::train::train_stream_gpu_on (the host-prep arm), plus this probe):
//!   profile = the crate's dev profile (candidly labeled; the [temp] adds Instant
//!   reads per call — an inherent +overhead-vs-production caveat, disclosed);
//!   geometry = n=512/slab=64, R0 matter, fp32 state, 200 steps, gpu_batch 16
//!   (batched) and 1 (deferred); each arm's four buckets read after a reset.
//!   Parked transcript: target/waveL_dispatch_probe.txt (quoted verbatim into
//!   BUILD_NOTES §Wave-L). Verdict: the per-dispatch HOST encoding is noise
//!   (~0.03 % of the wall; the HashMap.get alone ~0.01 %), the boundary
//!   readback's poll-drain IS the wall (~97 %, device-side execution), the
//!   deferred route's per-step bind_with_g13 is ~0.18 %, batched host prep
//!   ~0.04 %. The wave-K README/BUILD_NOTES "wall is per-dispatch HOST
//!   encoding" premise is corrected by this decomposition (D-L-4).
//! (The probe body was removed after the measurement landed; the [temp] src
//! edits were reverted first and `grep TEMP-INSTRUMENT` stays clean.)
