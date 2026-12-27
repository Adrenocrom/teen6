// K_rng — ChaCha8 8-round core draw-window kernel (GPU_PORT_CONTRACT §2; Phase A1).
//
// BIT-EXACTNESS CONTRACT with the CPU reference (src/u.rs ChaCha8::refill):
//   state: "expand 32-byte k" constants at st[0..3], key at st[4..11] (8 words),
//          64-bit LE block counter at st[12]/st[13], st[14] = st[15] = 0;
//   4 double rounds = 4 x {4 column + 4 diagonal quarter rounds}; quarter round is
//          plain u32 wrapping add / rotate / xor (no clamping, no fma);
//   output word i = w[i] + st[i] (wrapping), serialized LE into buf[4i..4i+4].
// Draw d of the stream = word d % 16 of block d / 16 — blocks are independent, so the
// window [draw_start, draw_start + count) is ONE invocation per 16-word block: each
// invocation re-derives its own block from (key, draw_start/16 + gid.x) and writes the
// words of that block whose draw indices fall inside the window.
//
// WGSL u32-only arithmetic: the uniform carries the LOW u32 of the 64-bit draw counter
// (draw_start_u32); the 64-bit counter's HIGH u32 is asserted 0 by the host (windows
// < 2^32 draws), so block_index = draw_start_u32/16 + gid.x fits u32 and st[13] = 0
// always. (The 64-bit counter structure stays exercised through st[13]=0.)
//
// Buffers:
//   @group(0) @binding(0) key:  8 key words as two vec4<u32> (16-byte-aligned slots)
//   @group(0) @binding(1) out:  the u32 draw window, count words long
//   @group(0) @binding(2) uni:  u32[4] = draw_start (low u32; host asserts window < 2^32),
//                               count, w2 = SLICE-SPAN workgroups-per-slice (S_rng — the
//                               driver's device-derived min(M, ceil(nblocks/16)); each
//                               chunk-pass covers w2·16 blocks), pad (retired 0)
struct KeyBuf {
    k: array<vec4<u32>, 2>,
}

struct UniBuf {
    draw_start: u32,
    count: u32,
    w2: u32,
    w3: u32,
}

@group(0) @binding(0) var<storage, read> key: KeyBuf;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<uniform> uni: UniBuf;

const C0: u32 = 0x61707865u; // "expa"
const C1: u32 = 0x3320646eu; // "nd 3"
const C2: u32 = 0x79622d32u; // "2-by"
const C3: u32 = 0x6b206574u; // "te k"

// WGSL: shift-composed rotate (exact for n in 1..32).
fn rot_u32(x: u32, n: u32) -> u32 {
    let a: u32 = x << n;
    let b: u32 = x >> (32u - n);
    return a | b;
}

fn quarter(w: ptr<function, array<u32, 16>>, a: u32, b: u32, c: u32, d: u32) {
    w[a] = w[a] + w[b];
    w[d] = w[d] ^ w[a];
    w[d] = rot_u32(w[d], 16u);
    w[c] = w[c] + w[d];
    w[b] = w[b] ^ w[c];
    w[b] = rot_u32(w[b], 12u);
    w[a] = w[a] + w[b];
    w[d] = w[d] ^ w[a];
    w[d] = rot_u32(w[d], 8u);
    w[c] = w[c] + w[d];
    w[b] = w[b] ^ w[c];
    w[b] = rot_u32(w[b], 7u);
}

fn double_rounds(w: ptr<function, array<u32, 16>>) {
    for (var r: u32 = 0u; r < 4u; r++) {
        quarter(w, 0u, 4u, 8u, 12u);
        quarter(w, 1u, 5u, 9u, 13u);
        quarter(w, 2u, 6u, 10u, 14u);
        quarter(w, 3u, 7u, 11u, 15u);
        quarter(w, 0u, 5u, 10u, 15u);
        quarter(w, 1u, 6u, 11u, 12u);
        quarter(w, 2u, 7u, 8u, 13u);
        quarter(w, 3u, 4u, 9u, 14u);
    }
}

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let draw_start: u32 = uni.draw_start;
    let win_end: u32 = draw_start + uni.count; // host asserts draw_start+count < 2^32
    if (uni.count == 0u) { return; } // no in-window draw (defensive; host sends >= 1)
    // M.1(b) THE WRAP-SAFE EXIT: the old test multiplied block_index by 16 in u32,
    // which wraps for blocks >= 2^28 — in the top band of the u32 cycle wrapped
    // lanes passed the "past the window" test and wrote far-future ChaCha blocks
    // into rngd. Compare BLOCK INDICES instead: last_block is the last block with
    // any in-window draw, block_index grows monotonically across chunk-passes, so
    // `>` is the exact loop exit (the same comparison shape k_rng_folded uses).
    let last_block: u32 = (draw_start + uni.count - 1u) / 16u;
    // SLICE-SPAN LAW: the dispatcher launches exactly uni.w2 workgroups (S_rng ≤ the
    // device's max_compute_workgroups_per_dimension, NEVER n-bound); each chunk-pass
    // covers w2·16 blocks. first_block is the same base for every pass, so the block
    // derivation (key, block_index) is pass-invariant — bit-identical to the one-shot
    // shape whenever S_rng·16 ≥ nblocks (S_rng = ceil(nblocks/16) at every reviewed n).
    let span_blocks: u32 = uni.w2 * 16u;
    var chunk: u32 = 0u;
    loop {
        let block_index: u32 = draw_start / 16u + chunk * span_blocks + gid.x;
        if (block_index > last_block) {
            return; // monotone in chunk: past the last in-window block — the loop exit
        }
        let my_first_draw: u32 = block_index * 16u; // < 2^32: block_index <= last_block

    var st: array<u32, 16>;
    st[0] = C0;
    st[1] = C1;
    st[2] = C2;
    st[3] = C3;
    st[4] = key.k[0].x;
    st[5] = key.k[0].y;
    st[6] = key.k[0].z;
    st[7] = key.k[0].w;
    st[8] = key.k[1].x;
    st[9] = key.k[1].y;
    st[10] = key.k[1].z;
    st[11] = key.k[1].w;
    st[12] = block_index; // low word of the 64-bit block counter
    st[13] = 0u; // high word: always 0 for windows within the first 2^32 draws
    st[14] = 0u;
    st[15] = 0u;

    var w: array<u32, 16>;
    for (var i: u32 = 0u; i < 16u; i++) {
        w[i] = st[i];
    }
    double_rounds(&w);

    // output word i = w[i] + st[i]; write only words whose draw index is in-window
    for (var i: u32 = 0u; i < 16u; i++) {
        let draw_index: u32 = my_first_draw + i;
        if (draw_index >= draw_start && draw_index < win_end) {
            let slot: u32 = draw_index - draw_start;
            out_buf[slot] = w[i] + st[i];
        }
    }
        chunk = chunk + 1u;
    }
}
