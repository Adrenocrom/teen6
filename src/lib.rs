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
pub mod state_matter;
pub mod model;
pub mod engine;
pub mod train;
pub mod r_gate;
pub mod gen;
pub mod eval;
pub mod damage;
pub mod gates;
pub mod savefile;
pub mod vbytes;
pub mod vb;
pub mod annexc;
pub mod cli;
// GPU port module wiring (§0): pack + K_rng now, K1-K10 in later phases.
pub mod gpu;