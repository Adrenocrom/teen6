//! (Deleted in spirit — the big-scale diagnostics are complete, 2026-12-27:
//! (1) the section-table discriminator pinned the +20 as STALE CONSTANTS (every
//! section of a real n=64 savefile::save matched the model element-for-element);
//! (2) the device-health probes mapped the radv/amdgpu CS-chain kill line between
//! n=3072 and n=3584 on this stack (3584/4096 die at --max-tokens 1; VRAM free),
//! which anchored the added ladder rungs 3072/2560 in tests/big_scale.rs;
//! (3) the measurement probe captured the frontier-arm numbers. This file must stay
//! EMPTY so no stale probe can ever affect future runs.)
