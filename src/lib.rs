//! teen6 — TEEN-UTF8 v6.0 (quantised online byte-stream learner), CPU reference backend.
//!
//! Implements `spec_v_6_0.md` §3 V-A spine (minGRU-style gated recurrence, one-step-truncated
//! core gradient + Adam + SR writeback), §4 matter ladder (R0 = FP16 + SR default; state
//! rungs §4.4), §5 dissonance-gated growth, §6 eval/generation/damage/gates, Annex A CLI +
//! TEENV600 savefile. Vocab is 256 bytes everywhere (spec law: no tokenizer).
//! GPU port (Phase A1): `gpu` module wiring appended (wgpu 30, see gpu/mod.rs).

#![recursion_limit = "512"]

pub mod u;
pub mod matter;
/// §6.5 cost accounting (paper §8 row set): the cost rows (bytes/param storage + data
/// senses, MFLOPs/byte, wall-time/byte) + the P3 cost predicates (wave G2).
pub mod cost;
pub mod gpu;
pub mod state_matter;
pub mod model;
pub mod engine;
pub mod train;
pub mod r_gate;
/// §4.7 weight-matter ladder driver (wave H1): the gated mid-run upgrades R0→R1→R2 on
/// the CPU V-A route + the §4.4 state-gate weight-stability coupling. Its D-VH registry
/// carries the wave's interpretations (BUILD_NOTES §6 indexes the ids).
pub mod ladder;
/// §5.4 age-differentiated matter maturity (wave H2): the `--young-matter` per-unit
/// rung dispatch on the CPU V-A route (units with age_act < A_young held one rung
/// finer than the global rung — THE §4.1-registered exception). Its D-VY registry
/// carries the wave's interpretations (BUILD_NOTES §6 indexes the ids).
pub mod young;
pub mod gen;
pub mod eval;
pub mod damage;
pub mod gates;
pub mod savefile;
pub mod vbytes;
pub mod vb;
pub mod annexc;
pub mod calib;
pub mod cli;
/// §6.4/§6.5 measured-VRAM-peak instrument (wave K): the OUT-OF-BAND passive fdinfo
/// sampler + the D-K registry (BUILD_NOTES §6 indexes the ids).
pub mod vram_probe;
/// §6.4 P5 research harness (wave I): the mitosis-growth vs fixed-size comparison
/// (`p5-compare`) — the D-VY-12 registered residual, BUILT. Its D-P5 registry carries
/// the wave's interpretations (BUILD_NOTES §6 indexes the ids).
pub mod p5;