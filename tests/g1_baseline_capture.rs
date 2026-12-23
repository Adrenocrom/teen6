//! The wave-G1/wave-I STEP-0 baseline-capture probe target (0 tests — a placeholder
//! target pattern, README §9-disclosed). The captured artifacts this probe produced:
//!   wave G1: target/g1_baseline/{train_stdout,train_stderr,gen_hex,lib_bits}.txt —
//!     the pre-wave-G1 references now hard-coded in tests/cli_knobs.rs.
//!   wave I: target/step0_calibrate_golden.txt — the PRE-wave-I binary's calibrate
//!     goldens (the `--config first` AND the DEFAULT invocations on the 68 KiB
//!     SplitMix64(0xF00D) fixture: BOTH stdout FNV-1a 4044715167, byte-identical —
//!     the D-D11 STEP-0 equality gold), and target/step0_calibrate_golden_4k.txt —
//!     the post-change binary's 4-KiB lawful-minimum #1 walks (both invocations FNV
//!     3666332434, byte-identical, WITH the leading additive D-D11 echo line); both
//!     transcribed into tests/calib_cli.rs (the wave-I D-D11 gold pins). The probe
//!     bodies were reverted after the pins landed (the wave-G1 precedent); the
//!     transcripts park here for provenance.
