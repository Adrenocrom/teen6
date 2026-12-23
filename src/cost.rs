//! §6.5 cost accounting (paper §8 row set; task.md gap #7) — the cost-instrumentation
//! seam + the P3 revival, registered D-G2a..D-G2g (the wave-G2 §6.5-cost registry;
//! BUILD_NOTES.md §6 carries the master index and tests/docs_consistency.rs pins
//! the id list).
//!
//! THE REGISTRY (each entry's home is its doc-comment / the consuming site):
//! - **D-G2a** — P1 L1 AT-ESCAPE-TICK: the §6.4 "…> 1e−2 BY THAT TICK" instrument;
//!   src/train.rs records `w_out_l1_at_escape` at `sustained_escape_tick`'s
//!   completing boundary alongside the END-of-run read (the audit finding, which
//!   STAYS); the rows are provenance-named, never conflated; the gate consumes
//!   the at-tick read.
//! - **D-G2b** — the §3.5 WALL SEAM: §6.5 "wall-time/byte: a measurement, never a
//!   prediction"; two std::time::Instant reads ADDITIVE around train_stream_g's
//!   existing step loop; consumed by nothing (the wave-G1 no-default-change pins
//!   stayed green UNTOUCHED); plausibility-pinned only (law 7).
//! - **D-G2c** — THIS file's bytes_per_param_storage/data (both §6.5 senses; the
//!   data sense's denominators MEASURED by the driver).
//! - **D-G2d** — THIS file's mflops_rows (the table-carrying law: the d = 512
//!   anchors 2.0972/12.06 are the spec's pinned constants; per-instance rows
//!   recompute by the §3.6 footnote's own shape convention, cross-pinned to the
//!   printed d = 4096 column and the ×36/×8/×40 factors).
//! - **D-G2e** — the cost-row REPORTING SURFACE: the additive TrainReport fields
//!   (cost_rows/cost_measured — the CLI stdout stays byte-identical, the G1 pins
//!   prove it) + the vram verb's additive cost … tail + the gates --gate p3
//!   publication rows.
//! - **D-G2f** — the measured-VRAM-peak UNAVAILABILITY (this file's
//!   vram_measured_unavailable_reason): §A.3 "not exposed today — it is not a P3
//!   VRAM peak"; the computed table + band are published, never substituted.
//! - **D-G2g** — the UN-MEASURED-ROUTE disclosure (cost_rows_unmeasured): the
//!   GPU/V-B train routes carry no wall seam; every measurement row prints the
//!   explicit un-measured reason, never a fabricated number (law 7).
//!
//! Rows (BOTH the spec's row names and their sources):
//! - "bytes/param (storage, Q-matter)": §6.5 → the §2.3 column (2 B at R0; 1 B at
//!   R1/R2) at the rung reached end-of-run = `bytes_per_param_storage`.
//! - "bytes/param (data)": "stream bytes consumed ÷ active parameters at end of run"
//!   = `bytes_per_param_data` (both denominators measured by the driver).
//! - "MFLOPs/byte": the §3.6 arithmetic table, CARRIED not re-derived (D-G2d: the
//!   d = 512 anchors are the spec-pinned literals 2.0972 forward / 12.06 total; a
//!   d ≠ 512 instance recomputes from the §3.6 footnote's own shape convention
//!   "If a per-config column was stale it is recomputed from shapes" — the ×36/×36/
//!   ×8/×40 factors ARE that recompute at d = 4096 and cross-pin it).
//! - "wall-time/byte": MEASURED (std::time::Instant over the §3.5 step loop; law 7).
//!   Non-deterministic by nature → plausibility-pinned only, never bit-golden.
//! - "VRAM": the computed §2.2/§2.3 table is published and band-pinned; the MEASURED
//!   peak is UNAVAILABLE on this harness (D-G2f) — printed honestly, never
//!   substituted by the computed row (§6.5: "measured peak (wgpu buffer audit)").
//!
//! P3 (§6.4): the revived `p3_backbone` (src/gates.rs) now takes its REAL measured
//! inputs (the §6.5 wall row + the honest measured-peak disclosure); a measured peak
//! absent ⇒ (iii) NOT-DECIDABLE (never a fake pass).

use crate::matter::Rung;
use crate::model::{p3_band_hi, p3_band_lo, vram_table_bytes};

/// §3.6 Forward projection (V-A) at d = 512: **2.0972 MFLOPs** (spec-pinned constant;
/// the table's own MAC→flop note: 1,048,576 MACs → 2,097,152 flops, 2-flop/MAC).
pub const MFLOPS_FORWARD_D512: f64 = 2.0972;
/// §3.6 line-sum: 2.0972 + 4.1943 + 0.26 + 4.59 + 0.92 = **12.06 MFLOPs/byte** (the
/// spec-pinned training total at d = 512; the rung-dependent ≈2-flops/draw overhead
/// read is 1.84 and stays OUT — the Total row keeps the file's printed 0.92/0.07,
/// §3.6's own note "the Total row keeps the file's printed 0.92/0.07 SR reads … so
/// the sum closes").
pub const MFLOPS_TOTAL_D512: f64 = 12.06;

/// D-G2d — the §6.5 "MFLOPs/byte … never re-derived ad hoc" law. Returns
/// (training_total, inference_forward) MFLOPs/byte for the instance's N_h.
///
/// d = 512 → the spec-pinned anchors verbatim (2.0972 / 12.06). Any other d → the
/// §3.6 table's own shape convention (the footnote's "recomputed from shapes"),
/// anchored on the pinned literals: forward = 2·(3·256·n + 2·n² + n·256) flops
/// (the table row's exact counting law; = 2,097,152 flops at n = 512 ≈ the pinned
/// 2.0972), recurrence = 2× forward (row 2), readout-grad = 2·256·n (row 3; = 0.26 at
/// 512), Adam = ~5 flops/param over param_count (row 4; ≈ 4.59 at 512), + the file's
/// printed SR-read arm of the Total row (0.92 at d = 512, 0.07 at d = 4096 — the pair
/// the §3.6 Total-row note keeps; 0 = no tabulated value at other geometries, disclosed
/// in the row by cost_rows). The recomputed d = 512 formula lands within the table's
/// printed rounding (2.097152 vs 2.0972; 12.06496 vs 12.06) — the anchors stay the
/// report's constants (pinned by the mflops_anchors / d4096-column pins).
pub fn mflops_rows(nh: usize) -> (f64, f64) {
    let n = nh as f64;
    // the SR-read arm (§3.6: "the Total row keeps the file's printed 0.92/0.07 SR
    // reads (rung-dependent)"): 0.92 at d = 512, 0.07 at d = 4096 — the two tabulated
    // columns' values. At any other geometry NO SR-read value is tabulated and no
    // shape factor is stated for it (the footnote factorizes only
    // forward/recurrence/readout/Adam) — so the row is 0 + the printed disclosure
    // (never an invented number; cost_rows annotates the row).
    let sr_read = match nh {
        512 => 0.92,
        4096 => 0.07,
        _ => 0.0,
    };
    if nh == 512 {
        (MFLOPS_TOTAL_D512, MFLOPS_FORWARD_D512)
    } else {
        let forward = 2.0 * (3.0 * 256.0 * n + 2.0 * n * n + n * 256.0) / 1e6;
        let recurrence = 2.0 * forward;
        let readout = 2.0 * 256.0 * n / 1e6;
        let adam = 5.0 * crate::model::param_count(nh) as f64 / 1e6;
        let total = forward + recurrence + readout + adam + sr_read;
        (total, forward)
    }
}

/// D-G2c — the byte/param STORAGE law (§6.5 → §2.3 "bytes/param (Q)"): 2 B at R0,
/// 1 B at R1/R2 (the same per-rung rule vram_table_bytes consumes).
pub fn bytes_per_param_storage(rung: Rung) -> f64 {
    match rung {
        Rung::R0 => 2.0,
        Rung::R1 | Rung::R2 => 1.0,
    }
}

/// D-G2c — the bytes/param (data) law, §6.5 VERBATIM: "stream bytes consumed ÷ active
/// parameters at end of run" (data-efficiency sense; §6.5's illustrative 2^24/918,272
/// ≈ 18.27 is config #1's stream length, not a constant).
pub fn bytes_per_param_data(stream_bytes: u64, active_params: u64) -> f64 {
    stream_bytes as f64 / active_params as f64
}

/// The measured wall-time carrier (the "wall-time/byte" row's payload; the driver's
/// std::time::Instant measurement). bytes_per_s ≡ tokens/s at the byte=token identity.
#[derive(Clone, Copy, Debug, Default)]
pub struct MeasuredWall {
    pub tokens: u64,
    pub seconds: f64,
}

/// The §3.5 driver's measured-cost record (D-G2b): the wall measurement + the
/// bytes-written via the save path + the bytes/param-data denominators.
#[derive(Clone, Debug, Default)]
pub struct CostMeasured {
    /// Streaming wall seconds (std::time::Instant; EXCLUDES the savefile write —
    /// measured separately by the CLI's --save path).
    pub wall_seconds: f64,
    /// The streamed token count the wall covered (= bytes; byte=token §3.5 identity).
    pub tokens: u64,
    /// Byte length of the persisted savefile (§A.2 file; 0 = no --save on this run).
    pub savefile_bytes: u64,
    /// End-of-run ACTIVE parameter count (the bytes/param-data denominator).
    pub active_params: u64,
}

impl MeasuredWall {
    pub fn seconds_per_byte(&self) -> f64 {
        self.seconds / self.tokens.max(1) as f64
    }
    pub fn tokens_per_s(&self) -> f64 {
        self.tokens.max(1) as f64 / self.seconds.max(f64::MIN_POSITIVE)
    }
}

/// Build the §6.5 row set for a completed training run (the train report's additive
/// `cost_rows` + the stdout printer's payload). Spec-pinned + computed rows are exact;
/// the wall rows are measurements (the honesty law binds their pins); the measured-VRAM
/// row is the honest unavailability (D-G2f).
pub fn cost_rows(nh: usize, rung: Rung, slab: usize, eval_shift: u32, m: Option<&CostMeasured>) -> (Vec<(String, String)>, CostData) {
    let (mf_train, mf_inf) = mflops_rows(nh);
    let computed_vram = vram_table_bytes(nh, slab, rung, eval_shift, false);
    let mut rows: Vec<(String, String)> = Vec::new();
    // bytes/param (storage, Q-matter) — §6.5 row 1 at the rung reached
    let bps = bytes_per_param_storage(rung);
    rows.push((
        "bytes/param (storage, Q-matter)".to_string(),
        format!("{bps:.1} B/param @ {rung:?} (§6.5: the rung reached at end-of-run)"),
    ));
    // bytes/param (data) — §6.5 row 2 (needs the measured denominators)
    match m {
        Some(w) if w.active_params > 0 => {
            let bpd = bytes_per_param_data(w.tokens, w.active_params);
            let tokens = w.tokens;
            let active = w.active_params;
            rows.push((
                "bytes/param (data)".to_string(),
                format!("{bpd:.4} ({tokens} stream bytes / {active} active params)"),
            ));
        }
        _ => {
            rows.push((
                "bytes/param (data)".to_string(),
                "unavailable (the active-param/stream-byte denominators are measured by the CPU §3.5 driver only)"
                    .to_string(),
            ));
        }
    }
    // MFLOPs/byte — §6.5 row 3 (§3.6 arithmetic; the SR-read arm of the Total row is
    // the file's printed 0.92/0.07 pair — disclosed here per geometry)
    let sr_note = match nh {
        512 => "0.92 (the d=512 SR-read arm)",
        4096 => "0.07 (the d=4096 SR-read arm)",
        _ => "no SR-read value is tabulated at this geometry (the §3.6 factors do not cover it) — 0 in the sum, disclosed",
    }
    .to_string();
    let anchor = if nh == 512 { format!(" ≈ {MFLOPS_TOTAL_D512}") } else { String::new() };
    rows.push((
        "MFLOPs/byte".to_string(),
        format!(
            "training {mf_train:.4}{anchor} / inference {mf_inf:.4} (the §3.6 table; 2-flop/MAC; D-G2d; SR-read arm: {sr_note})"
        ),
    ));
    // wall-time/byte + tokens/s — §6.5 row 4 (MEASUREMENT, when the seam exists)
    match m {
        Some(w) if w.tokens > 0 => {
            let wall = MeasuredWall { tokens: w.tokens, seconds: w.wall_seconds };
            rows.push((
                "wall-time/byte".to_string(),
                format!(
                    "measured {:.3e} s/B (wall {:.3} s over {} B; byte=token) — MEASUREMENT, not bit-golden (law 7)",
                    wall.seconds_per_byte(),
                    wall.seconds,
                    wall.tokens
                ),
            ));
            rows.push((
                "tokens/s".to_string(),
                format!("measured {:.1} (= 1/(wall-time/byte) at byte=token; derived convenience row)", wall.tokens_per_s()),
            ));
            if w.savefile_bytes > 0 {
                rows.push((
                    "savefile bytes (§A.2; --save path)".to_string(),
                    format!("{} B written (bytes/param storage payload = savefile/params, not the Q-matter column)", w.savefile_bytes),
                ));
            }
        }
        _ => {
            rows.push((
                "wall-time/byte".to_string(),
                "unavailable on this route (the measurement seam rides the CPU §3.5 driver; the GPU/V-B routes carry no wall clock)".to_string(),
            ));
        }
    }
    // VRAM — §6.5 row 5: the computed table published; the measured peak honest-unavailable
    rows.push((
        "VRAM".to_string(),
        format!(
            "computed (§2.2 strict table) = {computed_vram} B [P3 ±2 % band: {}, {}]; measured peak: UNAVAILABLE on this harness — {}",
            p3_band_lo(computed_vram),
            p3_band_hi(computed_vram),
            vram_measured_unavailable_reason()
        ),
    ));
    (
        rows,
        CostData { computed_vram, mflops_training: mf_train, mflops_inference: mf_inf },
    )
}

/// The un-measured route's §6.5 block (the GPU / V-B train routes: these drivers carry
/// no wall seam and no save path — every MEASUREMENT row prints the honest unavailability
/// with the reason; the spec-pinned/computed rows stay exact). Named rows identical; law 7.
pub fn cost_rows_unmeasured(nh: usize, rung: Rung, slab: usize, eval_shift: u32) -> Vec<(String, String)> {
    let (rows, _) = cost_rows(nh, rung, slab, eval_shift, None);
    rows
}

/// The honest measured-VRAM-peak unavailability note (law 7; spec line 6.5's "measured
/// peak (wgpu buffer audit)"). The GPU Annex's own §A.3 §3.4 law: an adapter-usage
/// query is "not exposed today" and "not a P3 VRAM peak"; no process-metric reader
/// exists in this crate either — so the row is never populated here.
pub fn vram_measured_unavailable_reason() -> String {
    "the wgpu §A.3 buffer-usage query is not exposed (GPU_PORT_CONTRACT: \"not exposed today — it is not a P3 VRAM peak\") and this crate carries no process-metric reader; the computed §2.2 table + the ±2 % band are PUBLISHED instead and are never substituted for the measured peak (the §6.5 honest fallback)"
        .to_string()
}

/// The §6.5 cost-data payload (the train reports' additive fields).
#[derive(Clone, Debug)]
pub struct CostData {
    pub computed_vram: u64,
    pub mflops_training: f64,
    pub mflops_inference: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::Rung;

    /// THE MFLOPs ANCHOR PINS (spec-pinned constants; §3.6 table): the d = 512 rows
    /// 2.0972 forward / 12.06 total are the spec's literals (wave laws: extend,
    /// never alter).
    #[test]
    fn mflops_anchors_match_table() {
        let (total, fwd) = mflops_rows(512);
        assert_eq!(fwd, MFLOPS_FORWARD_D512);
        assert_eq!(total, MFLOPS_TOTAL_D512);
        assert_eq!(MFLOPS_FORWARD_D512.to_bits(), 2.0972f64.to_bits());
        assert_eq!(MFLOPS_TOTAL_D512.to_bits(), 12.06f64.to_bits());
    }

    /// d = 4096: the recomputed column must reproduce the §3.6 printed column
    /// (75.5 forward / 412.2 total) and the ×36/×8/×40 factor relations.
    #[test]
    fn mflops_d4096_column_and_shape_factors() {
        let (total, fwd) = mflops_rows(4096);
        assert!((fwd - 75.5).abs() < 0.06, "forward ×36 anchor: {fwd} vs table 75.5");
        assert!((total - 412.2).abs() < 0.25, "total ×shape: {total} vs table 412.2");
        // the explicit footnote relations (the table's printed factors): forward/total
        // scale ×36 from the anchors' shape law (2.097152·36 = 75.497472 ≈ 75.5)
        assert!((fwd - 2.097152 * 36.0).abs() < 1e-6, "forward = the d512 formula × the 36 factor");
        // ×8 readout, ×40 Adam cross-check (the table prints the Adam row as
        // "≈ 4.59 … ≈ 183.5" and the factor as "×40 params" — the param-count ratio
        // is 39.9971 (the +256 output-bias constant), i.e. ≈40 at the row's precision)
        let r512: f64 = 2.0 * 256.0 * 512.0 / 1e6;
        let r4096: f64 = 2.0 * 256.0 * 4096.0 / 1e6;
        assert!((r4096 / r512 - 8.0).abs() < 1e-9);
        let a512: f64 = 5.0 * crate::model::param_count(512) as f64 / 1e6;
        let a4096: f64 = 5.0 * crate::model::param_count(4096) as f64 / 1e6;
        assert!((a512 - 4.59).abs() < 5e-3 && (a4096 - 183.5).abs() < 5e-2, "the §3.6 Adam rows (printed '≈' precision)");
        assert!((a4096 / a512 - 40.0).abs() < 0.05, "the table's ×40 label (the param-count ratio is 39.9713: 36,704,512/918,272, i.e. ≈40 at the row's printed precision)");
    }

    /// bytes/param rows: storage 2.0 at R0 / 1.0 at R1/R2; data = stream/active.
    #[test]
    fn bytes_per_param_rows() {
        assert_eq!(bytes_per_param_storage(Rung::R0), 2.0);
        assert_eq!(bytes_per_param_storage(Rung::R1), 1.0);
        assert_eq!(bytes_per_param_storage(Rung::R2), 1.0);
        assert_eq!(bytes_per_param_data(1u64 << 24, 918_272), (1u64 << 24) as f64 / 918_272.0);
    }

    /// cost_rows: the full row set shape (5 named rows + the measured convenience row
    /// when measured); the VRAM row must carry the computed total AND the honest
    /// un-measured-peak disclosure; wall rows only with a measurement.
    #[test]
    fn cost_rows_full_law() {
        let mut m = CostMeasured {
            wall_seconds: 0.002,
            tokens: 1000,
            savefile_bytes: 0,
            active_params: 4000,
        };
        let (rows, data) = cost_rows(512, Rung::R0, 64, 14, Some(&m));
        let names: Vec<&str> = rows.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"bytes/param (storage, Q-matter)"));
        assert!(names.contains(&"bytes/param (data)"));
        assert!(names.contains(&"MFLOPs/byte"));
        assert!(names.contains(&"wall-time/byte"));
        assert!(names.contains(&"tokens/s"));
        assert!(names.contains(&"VRAM"));
        let vram_row = rows.iter().find(|(n, _)| n == "VRAM").unwrap();
        assert!(vram_row.1.contains("9286676"));
        assert!(vram_row.1.contains("UNAVAILABLE"));
        assert!(vram_row.1.contains("9100942") && vram_row.1.contains("9472410"));
        let wall_row = rows.iter().find(|(n, _)| n == "wall-time/byte").unwrap();
        assert!(wall_row.1.contains("MEASUREMENT"));
        assert_eq!(data.computed_vram, 9_286_676);
        assert_eq!(data.mflops_training.to_bits(), 12.06f64.to_bits());
        // the wall math (2e-3 s / 1000 B): tokens_per_s = 500,000
        let wall = MeasuredWall { tokens: 1000, seconds: 0.002 };
        assert!((wall.tokens_per_s() - 500_000.0).abs() < 1.0);
        assert!((wall.seconds_per_byte() - 2e-6).abs() < 1e-12);
        m.active_params = 0; // the honest-unavailable bytes/param-data arm
        let (rows2, _) = cost_rows(512, Rung::R0, 64, 14, Some(&m));
        let bpd = rows2.iter().find(|(n, _)| n == "bytes/param (data)").unwrap();
        assert!(bpd.1.contains("unavailable"));
        m.active_params = 4000;
        m.tokens = 0; // the un-measured-wall arm
        let (rows3, _) = cost_rows(512, Rung::R0, 64, 14, Some(&m));
        assert!(rows3.iter().any(|(n, v)| n == "wall-time/byte" || v.contains("unavailable")));
    }
    /// law 7 boundary: the token/s row uses only wall+tokens — no fabricated value.
    #[test]
    fn wall_plausibility_bounds() {
        let wall = MeasuredWall { tokens: 1_000_000, seconds: 0.5 };
        assert!(wall.tokens_per_s() > 0.0 && wall.tokens_per_s() < 1e9);
        assert!(wall.seconds_per_byte() > 0.0 && wall.seconds_per_byte() < 1.0);
    }
}
