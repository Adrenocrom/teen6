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
    let last_block: u32 = (draw_start + uni.count - 1u) / 16u;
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

    let lo: u32 = max(my_first_draw, draw_start);
    let hi: u32 = min(my_first_draw + 15u, win_end - 1u) + 1u;
    for (var draw_index: u32 = lo; draw_index < hi; draw_index = draw_index + 1u) {
        let i: u32 = draw_index - my_first_draw;
        let slot: u32 = draw_index - draw_start;
        out_buf[slot] = w[i] + st[i];
    }
        chunk = chunk + 1u;
    }
}
