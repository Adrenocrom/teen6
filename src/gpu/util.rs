use crate::config::{ADAM_B1, ADAM_B2};

pub fn ensure_stream_window(draw_start: u64, want: u64) {
    if draw_start
        .checked_add(want)
        .map_or(true, |sum| sum >= (1u64 << 32))
    {
        panic!(
            "teen6 GPU stream ceiling (§A.3/A1 device-window law): the ChaCha8 window \
             draw_start {draw_start} + want {want} crosses u32 device addressability \
             (2^32). The spec draw-stream cannot lawfully continue on the GPU at this \
             position (a ~9·10^5 draws/step at n=512 ⇒ ~4.7k tokens max). Remedy: run \
             this budget on the CPU backend (`--backend cpu`), or split the run with \
             savefile checkpoints (§A.2) before the ceiling. (The silent WGSL u32 wrap \
             this replaces would have corrupted draws.)"
        );
    }
}

#[doc(hidden)]
pub fn adam_bias_corrections(step_index: u64) -> (f32, f32) {
    let bc_step = step_index.min(i32::MAX as u64) as i32;
    (1.0 - ADAM_B1.powi(bc_step), 1.0 - ADAM_B2.powi(bc_step))
}

pub fn update_count(n_tokens: u64, chunk: u64) -> u64 {
    n_tokens.div_ceil(chunk.max(1))
}

pub fn stream_reseat(key: [u32; 8], true_draws: u64, cap: u64) -> Option<([u32; 8], u64)> {
    if true_draws
        .checked_add(cap)
        .map_or(true, |sum| sum >= (1u64 << 32))
    {
        Some((crate::u::restart_fresh(key), 0))
    } else {
        None
    }
}
