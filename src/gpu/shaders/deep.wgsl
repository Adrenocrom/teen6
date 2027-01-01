struct Uni {
    n: u32,
    layers: u32,
    chunk: u32,
    param_count: u32,
    state_rung: u32,
    softcap: u32,
    gamma: u32,
    eps: u32,
    bc1: u32,
    bc2: u32,
    eta_core: u32,
    eta_out: u32,
    off_stream: u32,
    off_normed: u32,
    off_final_normed: u32,
    off_d_final: u32,
    off_d_stream: u32,
    off_d_normed: u32,
    off_d_s: u32,
    off_d_ga: u32,
    off_d_cell: u32,
    off_d_hprev: u32,
    off_a_in: u32,
    off_a_normed: u32,
    off_a_cand: u32,
    off_a_gate: u32,
    off_a_cell: u32,
    off_a_hprev: u32,
    off_a_inv: u32,
    off_a_final_normed: u32,
    off_a_final_inv: u32,
    off_a_resid: u32,
    off_logits: u32,
    off_resid: u32,
    off_p: u32,
    off_ce: u32,
    hq_stride: u32,
    rng_state_base: u32,
    step_words: u32,
    desc_words: u32,
    one_m_b1: u32,
    one_m_b2: u32,
    adam_nblocks: u32,
    ssd_p: u32,       // 43: d_state p (0 off the ssd spine)
    ssd_sw: u32,      // 44: per-layer state words (n on 26/27, p·n on 28)
    ssd_slots: u32,   // 45: layer_tensors stride (6 on 26/27, 8 on 28)
    ssd_off_m: u32,   // 46: G Gram matrix base (c², shared cross-head Gram)
    ssd_off_g: u32,   // 47: A_t head-0 prefix staging (c)
    ssd_off_aa: u32,  // 48: a_t per-head cache (c·layers·p)
    ssd_off_a: u32,   // 49: B_t cache (c·layers·p)
    ssd_off_b: u32,   // 50: C_t cache (c·layers·p)
    ssd_off_c: u32,   // 51: X_t cache (c·layers·n)
    ssd_off_x: u32,   // 52: dD accumulator (layers·n)
    ssd_off_dd: u32,  // 53: bwd scratch (p·n + n + 3p + 2)
    ssd_off_scr: u32, // 54: S trajectory (c·layers·p·n)
    ssd_off_s: u32,   // 55: dY stash (c·layers·n) (S-4)
    ssd_off_dy: u32,  // 56: rdb staging (c·layers·p)
    ssd_off_rdb: u32, // 57: rdc staging (c·layers·p)
    ssd_off_rdc: u32, // 58: rdp da-staging (c·layers·p)
    ssd_off_rdp: u32, // 59: dza dz-staging (c·layers·p)
    ssd_off_dza: u32, // 60: ds-traj (c·layers·p·n)
    ssd_off_ds: u32,  // 61: rdx per-t dx staging (c·layers·n)
    ssd_off_rdx: u32, // 62: per-t (dz, ssum) pairs (2·c·layers)
    ssd_off_dzss: u32, // 63: per-t dnormed staging (c·layers·n)
    ssd_off_dnm: u32, // 64: per-t d_in staging (c·layers·n)
    ssd_off_din: u32, // 65: per-t d_in staging (c·layers·n)
    ssd_off_dxc: u32, // 66: item-2 x̃ staging (c·layers·n) — the conv OUTPUT
    //   per (t,l,j). Written by k_ssd_conv right after k_scan_norm; consumed
    //   by k_ssd_proj_bc / k_ssd_proj_x / k_ssd_proj_a, the four weight-grad
    //   accumulators (gwbc, dwa, proj_x, gnorm) and k_ssd_grad_wconv. On the
    //   ssd spine the x-consumers route through the conv (x̃), never the raw
    //   normed cache. The raw normed x cache (acts off_a_normed) stays the
    //   conv INPUT (item-2 ring/grad law); downstream X-consumers of ssd_x_at
    //   are untouched.
    cur_chunk_base: u32, // 67: GLOBAL first-token index T₀ of the current
    //   chunk (k_ssd_conv ring reads + k_ssd_ring_commit roll + weight-grad
    //   pairing key all index with it); 0 when the engine has not armed it.
}

@group(0) @binding(0)  var<storage, read_write> codes: array<u32>;
@group(0) @binding(1)  var<storage, read_write> alpha: array<atomic<u32>>;
@group(0) @binding(2)  var<storage, read_write> w: array<f32>;
@group(0) @binding(3)  var<storage, read_write> g: array<f32>;
@group(0) @binding(4)  var<storage, read_write> m_all: array<f32>;
@group(0) @binding(5)  var<storage, read_write> v_all: array<f32>;
@group(0) @binding(6)  var<storage, read_write> h_state: array<f32>;
@group(0) @binding(7)  var<storage, read_write> d_hstate: array<f32>;
@group(0) @binding(8)  var<storage, read_write> scratch: array<f32>;
@group(0) @binding(9)  var<storage, read_write> dacts: array<f32>;
@group(0) @binding(10) var<storage, read_write> acts: array<f32>;
@group(0) @binding(11) var<storage, read_write> acts2: array<f32>;
@group(0) @binding(12) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(13) var<storage, read_write> rngd: array<u32>;
@group(0) @binding(14) var<storage, read_write> draw_cursor: array<atomic<u32>>;
@group(0) @binding(15) var<storage, read_write> desc: array<u32>;
@group(0) @binding(16) var<storage, read_write> row_map: array<u32>;
@group(0) @binding(17) var<storage, read_write> layer_tensors: array<u32>;
@group(0) @binding(18) var<storage, read_write> misc: array<u32>;
@group(0) @binding(19) var<storage, read_write> cur: array<u32>;
@group(0) @binding(20) var<storage, read_write> step_info: array<u32>;
@group(0) @binding(21) var<storage, read_write> hq: array<atomic<u32>>;
@group(0) @binding(22) var<storage, read_write> param_lr: array<u32>;
@group(0) @binding(23) var<storage, read_write> q8_m: array<u32>;
@group(0) @binding(24) var<storage, read_write> q8_v: array<u32>;
@group(0) @binding(25) var<storage, read_write> scan_src: array<f32>;
@group(0) @binding(26) var<storage, read_write> scan_dst: array<f32>;
@group(0) @binding(27) var<storage, read_write> aux: array<f32>;
@group(0) @binding(28) var<storage, read_write> ssd_ws: array<f32>;
@group(0) @binding(29) var<uniform> uni: Uni;
const VOCAB: u32 = 256u;
fn lid(gid: vec3<u32>) -> u32 {
    return gid.x + gid.y * 4194240u;
}
const D_CODE_OFF: u32 = 0u;
const D_ALPHA_OFF: u32 = 1u;
const D_SCRATCH_OFF: u32 = 2u;
const D_ROWS: u32 = 3u;
const D_COLS: u32 = 4u;
const D_SLAB: u32 = 5u;
const D_NSLAB: u32 = 6u;
const D_RUNG: u32 = 7u;
const D_ROW_WORDS: u32 = 8u;
const D_LR_OUT: u32 = 9u;

fn du(tid: u32, field: u32) -> u32 {
    return desc[tid * uni.desc_words + field];
}

fn cur_t() -> u32 { return cur[11]; }
fn cur_layer() -> u32 { return cur[1]; }
fn cur_xt() -> u32 { return cur[2]; }
fn cur_xt1() -> u32 { return cur[3]; }

fn act_off(t: u32, l: u32, i: u32) -> u32 {
    return t * uni.layers * uni.n + l * uni.n + i;
}

fn d_stream_at(l: u32, i: u32) -> u32 { return uni.off_d_stream + l * uni.n + i; }

fn layer_tid(l: u32, k: u32) -> u32 { return layer_tensors[l * uni.ssd_slots + k]; }

fn ssd_b_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_b + (t * uni.layers + l) * uni.ssd_p + i;
}
fn ssd_c_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_c + (t * uni.layers + l) * uni.ssd_p + i;
}
fn ssd_x_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_x + (t * uni.layers + l) * uni.n + j;
}
fn ssd_a_at(t: u32, l: u32, i: u32) -> u32 {
    // per-head a_t cache: ssd_a_at(t,l,i) = ssd_off_a + (t·L + l)·p + i
    return uni.ssd_off_a + (t * uni.layers + l) * uni.ssd_p + i;
}

fn ssd_s_at(k: u32, l: u32, i: u32, j: u32) -> u32 {
    return uni.ssd_off_s + ((k - 1u) * uni.layers + l) * uni.ssd_p * uni.n + i * uni.n + j;
}
fn ssd_scr_dx() -> u32 { return uni.ssd_off_scr + uni.ssd_p * uni.n; }
fn ssd_scr_db() -> u32 { return ssd_scr_dx() + uni.n; }
fn ssd_scr_dc() -> u32 { return ssd_scr_db() + uni.ssd_p; }
fn ssd_scr_dap() -> u32 { return ssd_scr_dc() + uni.ssd_p; }
fn ssd_scr_da() -> u32 { return ssd_scr_dap() + uni.ssd_p; }
fn ssd_dy_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_dy + (t * uni.layers + l) * uni.n + j;
}

fn ssd_row_dx_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_rdx + (t * uni.layers + l) * uni.n + j;
}

fn ssd_ds_at(t: u32, l: u32, i: u32, j: u32) -> u32 {
    return uni.ssd_off_ds + (t * uni.layers + l) * uni.ssd_p * uni.n + i * uni.n + j;
}

fn ssd_dz_at(t: u32, l: u32, idx: u32) -> u32 {
    return uni.ssd_off_dzss + 2u * (t * uni.layers + l) + idx;
}

fn ssd_dnormed_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_dnm + (t * uni.layers + l) * uni.n + j;
}

fn ssd_din_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_din + (t * uni.layers + l) * uni.n + j;
}

fn ssd_xc_dxt_at(t: u32, l: u32, j: u32) -> u32 {
    // item-2 dX̃ staging region (dxc): during the FORWARD walk k_ssd_conv
    // stages the conv output x̃ here; during the BACKWARD walk
    // k_ssd_bwd_dx re-uses the same region for dX̃ (the contributor
    // staging) — each wave fully consumes its predecessor's contents, so
    // one region serves both per (t, l). k_ssd_grad_wconv reads it before
    // the next layer's forward re-stages x̃ into it.
    return uni.ssd_off_dxc + (t * uni.layers + l) * uni.n + j;
}

// LAW (item-2 conv, GPU lane). The x-consumers (B/C/X projections + per-head
// gate) read the conv output x̃ staged at ssd_off_dxc, never the raw normed
// cache: the raw x = rmsnorm(u) IS the conv input (ring law). Semantics:
//   • GLOBAL token ring: the per-layer state row is [S (p·n), ring (3·n)];
//     ring before the chunk = (x_{T0-3}, x_{T0-2}, x_{T0-1}) normed x's
//     (global token indexing, zeros below global token 0).
//   • RING READ: for chunk start T0, in-chunk token t, tap-step r the conv
//     input is x_tilde[t][j]'s source at global token T0+t-r:
//       source = (t ≥ r) ? x_normed[t-r] : (T0+t-r < 0 → 0.0; else
//                                        old_ring[t-r+3]).
//     x_normed is the cached chunk-wide rmsnorm at acts[off_a_normed].
//   • CHUNK ROLL (per-chunk, chunk length T ≥ 1): new slot k (k=0 oldest..2
//     newest) = (k+T < 3) ? old_ring[k+T] : x_normed[T-3+k]. IDENTICAL to
//     per-token rolling for every T (1, 2, 3, …) — k_ssd_ring_commit.
//   • BACKWARD (chunk-truncated BPTT): the engine zeroes d_hstate EVERY step
//     and k_ssd_bwd_ds_traj's initial carry is therefore 0 — NO future dX̃
//     carry exists. k_ssd_bwd_conv is purely within-chunk:
//     dx_normed[t][j] = Σ_{r=0..3} w_conv[j][r]·dX̃[t+r][j] for t+r < T
//     (beyond-chunk dX̃ rows = 0), and k_ssd_grad_wconv accumulates
//     g_wconv[j][r] += dX̃[t][j]·x[t-r][j] over IN-CHUNK (t, t-r) pairs only
//     (the (t, t-r) pair with t-r < T0 belongs to the PREVIOUS chunk's
//     backward, which runs in the existing chunk walk's order — each pair is
//     counted exactly once globally, no cross-chunk weight-grad carry).
//   • TAPS: w_conv is slot 8 (n×4, ALWAYS R0 fp16 — identity codes [1,0,0,0]
//     are exact in fp16, i8/trit rungs are not; same always-R0 rule as w_out),
//     read dequantized from the w staging `layer_tid(l, 8)`. The conv is
//     DRAW-FREE: taps are seeded only by their pack/unpack codes (zero
//     seed-stream draws), and k_state_wb quantizes the ring rows out of
//     rng_state_base slots that already existed (per-USER-word draw law
//     unchanged; the total word cap grew by the +3·n words).
fn ssd_xc_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_dxc + (t * uni.layers + l) * uni.n + j;
}

// Ring helpers (item 2). The host state row is [S (p·n), ring (3·n)]; on the
// GPU the S region of h_state/d_hstate is indexed by the helper below (ring
// region = slots [p·n .. p·n+3·n) of the same row).
fn ssd_h_row_stride() -> u32 {
    return uni.ssd_p * uni.n + 3u * uni.n;
}

fn ssd_h_at(l: u32, i: u32, j: u32) -> u32 {
    return l * ssd_h_row_stride() + i * uni.n + j;
}

fn ssd_ring_at(l: u32, k: u32, j: u32) -> u32 {
    // k = 0 oldest .. 2 newest; ring region starts at p·n
    return l * ssd_h_row_stride() + uni.ssd_p * uni.n + k * uni.n + j;
}




fn ssd_row_db_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_rdb + (t * uni.layers + l) * uni.ssd_p + i;
}
fn ssd_row_dc_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_rdc + (t * uni.layers + l) * uni.ssd_p + i;
}
fn ssd_row_dap_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_rdp + (t * uni.layers + l) * uni.ssd_p + i;
}
fn ssd_row_dza_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_dza + (t * uni.layers + l) * uni.ssd_p + i;
}

fn row_len_bytes(rung: u32, cols: u32) -> u32 {
    if rung == 0u { return 2u * cols; }
    if rung == 1u { return cols; }
    return (cols + 3u) / 4u;
}

fn code_at(tid: u32, r: u32, byteidx: u32) -> u32 {
    let row_word0 = du(tid, D_CODE_OFF) + r * du(tid, D_ROW_WORDS);
    return word_byte(codes[row_word0 + byteidx / 4u], byteidx & 3u);
}

fn code_alpha(tid: u32, r: u32, s: u32) -> u32 {
    let bytepos = du(tid, D_ALPHA_OFF) + r * du(tid, D_NSLAB) + s;
    return word_byte(atomicLoad(&alpha[bytepos / 4u]), bytepos & 3u);
}

fn dequant_one(tid: u32, r: u32, j: u32) -> f32 {
    let rung = du(tid, D_RUNG);
    if rung == 0u {
        let b0 = code_at(tid, r, 2u * j);
        let b1 = code_at(tid, r, 2u * j + 1u);
        return bitcast<f32>(f16_to_f32_bits(b0 | (b1 << 8u)));
    }
    let s = j / du(tid, D_SLAB);
    let a = bitcast<f32>(e4m3_decode_byte(code_alpha(tid, r, s)));
    if rung == 1u {
        let c = code_at(tid, r, j);
        return a * f32(f32_from_i8(c));
    }
    let byte = code_at(tid, r, j >> 2u);
    let t = trit_from_code((byte >> ((j & 3u) * 2u)) & 3u);
    if t == 0 { return 0.0; }
    return a * f32(t);
}

fn f32_from_i8(b: u32) -> i32 {
    if (b & 0x80u) != 0u { return i32(b) - 256; }
    return i32(b);
}

fn trit_from_code(c: u32) -> i32 {
    if c == 0u { return -1; }
    if c == 1u { return 0; }
    return 1;
}

fn draws_f16(w_bits: u32) -> bool {
    let abits = w_bits & 0x7FFFFFFFu;
    if abits == 0u { return false; }
    if abits > 0x7F800000u { return false; }
    if abits == 0x7F800000u { return false; }
    let biased = i32((w_bits >> 23) & 0xFFu);
    return (biased - 127) <= 15;
}

fn store_code_f16(tid: u32, r: u32, j: u32, code: u32) {
    let row_word0 = du(tid, D_CODE_OFF) + r * du(tid, D_ROW_WORDS);
    let byteidx = 2u * j;
    let base = row_word0 + byteidx / 4u;
    let word = codes[base];
    var nw: u32 = word;
    if (byteidx & 3u) != 2u {
        nw = (word & 0xFFFF0000u) | code;
    } else {
        nw = (word & 0xFFFFu) | (code << 16u);
    }
    codes[base] = nw;
}

fn set_code_i8_trit(tid: u32, r: u32, j: u32, c: i32) {
    let rung = du(tid, D_RUNG);
    let row_word0 = du(tid, D_CODE_OFF) + r * du(tid, D_ROW_WORDS);
    if rung == 2u {
        let byteidx = j >> 2u;
        let nib = (j & 3u) * 2u;
        let w = codes[row_word0 + byteidx / 4u];
        let lane = byteidx & 3u;
        let byte = word_byte(w, lane);
        var tcode: u32 = 1u;
        if c < 0 { tcode = 0u; }
        if c > 0 { tcode = 2u; }
        let nb = (byte & ~(3u << nib)) | (tcode << nib);
        codes[row_word0 + byteidx / 4u] = (w & ~(0xFFu << (lane * 8u))) | (nb << (lane * 8u));
        return;
    }
    let byteidx = j;
    let w = codes[row_word0 + byteidx / 4u];
    let lane = byteidx & 3u;
    let nb = u32(c) & 0xFFu;
    codes[row_word0 + byteidx / 4u] = (w & ~(0xFFu << (lane * 8u))) | (nb << (lane * 8u));
}

fn store_alpha_byte(tid: u32, r: u32, s: u32, b: u32) {
    let idx = du(tid, D_ALPHA_OFF) + r * du(tid, D_NSLAB) + s;
    let widx = idx / 4u;
    let shift = (idx & 3u) * 8u;
    atomicAnd(&alpha[widx], ~(0xFFu << shift));
    atomicOr(&alpha[widx], b << shift);
}

@compute @workgroup_size(1)
fn k_init_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[0] = 0u;
    cur[10] = 0u;
    cur[11] = 0u;
}

@compute @workgroup_size(1)
fn k_init_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[0] = uni.chunk - 1u;
    cur[10] = uni.layers - 1u;
    cur[11] = uni.chunk - 1u;
}

@compute @workgroup_size(1)
fn k_set_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    let t = cur[0];
    let base = t * uni.step_words;
    for (var i: u32 = 0u; i < 8u; i++) {
        cur[2u + i] = step_info[base + i];
    }
    cur[10] = 0u;
    cur[11] = t;
    cur[0] = t + 1u;
}

@compute @workgroup_size(1)
fn k_set_step_back(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    let t = cur[0];
    let base = t * uni.step_words;
    for (var i: u32 = 0u; i < 8u; i++) {
        cur[2u + i] = step_info[base + i];
    }
    cur[10] = uni.layers - 1u;
    cur[11] = t;
    cur[0] = t - 1u;
}

@compute @workgroup_size(1)
fn k_set_layer_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[1] = cur[10];
    cur[10] = cur[10] + 1u;
}

@compute @workgroup_size(1)
fn k_set_layer_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[1] = cur[10];
    cur[10] = cur[10] - 1u;
}

@compute @workgroup_size(64)
fn k_zero(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i < uni.param_count {
        g[i] = 0.0;
    }
    if i < uni.layers * uni.ssd_sw {
        d_hstate[i] = 0.0;
    }
    if uni.ssd_p != 0u {
        if i < uni.layers * uni.n {
            ssd_ws[uni.ssd_off_dd + i] = 0.0;
        }
    }
    if i == 0u {
        atomicStore(&draw_cursor[0], 0u);
    }
}

var<workgroup> ss_red: array<f32, 64>;
var<workgroup> red_inv: f32;

@compute @workgroup_size(64)
fn k_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = lid(gid);
    let total_rows = arrayLength(&row_map) / 2u;
    if row >= total_rows { return; }
    let tid = row_map[2u * row];
    let r = row_map[2u * row + 1u];
    let cols = du(tid, D_COLS);
    let base = du(tid, D_SCRATCH_OFF) + r * cols;
    for (var j: u32 = 0u; j < cols; j++) {
        w[base + j] = dequant_one(tid, r, j);
    }
}

@compute @workgroup_size(64)
fn k_embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let tid = misc[0];
    let base = du(tid, D_SCRATCH_OFF);
    let v = w[base + i * VOCAB + cur_xt()];
    scratch[uni.off_stream + i] = v;
    acts[uni.off_a_in + act_off(cur_t(), 0u, i)] = v;
}

@compute @workgroup_size(64)
fn k_rmsnorm_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= 64u { return; } // ahead of every barrier: uniform
    let l = cur_layer();
    let t = cur_t();
    var acc: f32 = 0.0;
    var i: u32 = lane;
    loop {
        if i >= uni.n { break; }
        let x = scratch[uni.off_stream + i];
        acc = acc + x * x;
        i = i + 64u;
    }
    ss_red[lane] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            ss_red[lane] = ss_red[lane] + ss_red[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lane == 0u {
        let inv = 1.0 / sqrt(ss_red[0] / f32(uni.n) + bitcast<f32>(uni.eps));
        acts2[uni.off_a_inv + t * uni.layers + l] = inv;
        red_inv = inv;
    }
    workgroupBarrier();
    let ng = layer_tid(l, 5u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    let inv = red_inv;
    i = lane;
    loop {
        if i >= uni.n { break; }
        let gv = w[ng_base + i];
        let nv = scratch[uni.off_stream + i] * inv * gv;
        scratch[uni.off_normed + i] = nv;
        acts[uni.off_a_normed + act_off(t, l, i)] = nv;
        acts[uni.off_a_in + act_off(t, l, i)] = scratch[uni.off_stream + i];
        acts[uni.off_a_hprev + act_off(t, l, i)] = h_state[l * uni.n + i];
        i = i + 64u;
    }
}

@compute @workgroup_size(64)
fn k_cell_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    let in_c = layer_tid(l, 0u);
    let in_g = layer_tid(l, 1u);
    let rec_c = layer_tid(l, 2u);
    let rec_g = layer_tid(l, 3u);
    let bt = layer_tid(l, 4u);
    let b = w[du(bt, D_SCRATCH_OFF) + i];
    var s: f32 = b;
    var ga: f32 = b;
    let ic = du(in_c, D_SCRATCH_OFF);
    let ig = du(in_g, D_SCRATCH_OFF);
    let rc = du(rec_c, D_SCRATCH_OFF);
    let rg = du(rec_g, D_SCRATCH_OFF);
    for (var j: u32 = 0u; j < uni.n; j++) {
        let nv = scratch[uni.off_normed + j];
        s = s + w[ic + i * uni.n + j] * nv;
        ga = ga + w[ig + i * uni.n + j] * nv;
    }
    for (var j: u32 = 0u; j < uni.n; j++) {
        let hv = acts[uni.off_a_hprev + act_off(t, l, j)];
        s = s + w[rc + i * uni.n + j] * hv;
        ga = ga + w[rg + i * uni.n + j] * hv;
    }
    let cand = parity_tanh_one(bitcast<f32>(uni.gamma) * s);
    let gate = sigmoid_one(ga);
    let hp = acts[uni.off_a_hprev + act_off(t, l, i)];
    let cell = (1.0 - gate) * hp + gate * cand;
    h_state[l * uni.n + i] = cell;
    scratch[uni.off_stream + i] = scratch[uni.off_stream + i] + cell;
    acts[uni.off_a_cand + act_off(t, l, i)] = cand;
    acts[uni.off_a_gate + act_off(t, l, i)] = gate;
    acts[uni.off_a_cell + act_off(t, l, i)] = cell;
    acts[uni.off_a_hprev + act_off(t, l, i)] = hp;
}

@compute @workgroup_size(64)
fn k_final_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= 64u { return; }
    let t = cur_t();
    var acc: f32 = 0.0;
    var i: u32 = lane;
    loop {
        if i >= uni.n { break; }
        let x = scratch[uni.off_stream + i];
        acc = acc + x * x;
        i = i + 64u;
    }
    ss_red[lane] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            ss_red[lane] = ss_red[lane] + ss_red[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lane == 0u {
        let inv = 1.0 / sqrt(ss_red[0] / f32(uni.n) + bitcast<f32>(uni.eps));
        acts2[uni.off_a_final_inv + t] = inv;
        red_inv = inv;
    }
    workgroupBarrier();
    let ng = misc[1];
    let ng_base = du(ng, D_SCRATCH_OFF);
    let inv = red_inv;
    i = lane;
    loop {
        if i >= uni.n { break; }
        let nv = scratch[uni.off_stream + i] * inv * w[ng_base + i];
        scratch[uni.off_final_normed + i] = nv;
        acts2[uni.off_a_final_normed + t * uni.n + i] = nv;
        i = i + 64u;
    }
}

@compute @workgroup_size(64)
fn k_logits(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = lid(gid);
    if k >= VOCAB { return; }
    let wo = misc[2];
    let bo = misc[3];
    var s: f32 = w[du(bo, D_SCRATCH_OFF) + k];
    let base = du(wo, D_SCRATCH_OFF) + k * uni.n;
    for (var j: u32 = 0u; j < uni.n; j++) {
        s = s + w[base + j] * scratch[uni.off_final_normed + j];
    }
    if uni.softcap == 1u {
        s = parity_tanh_one(s / 30.0) * 30.0;
    }
    out_buf[uni.off_logits + k] = s;
}

@compute @workgroup_size(64)
fn k_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= 64u { return; }
    let t = cur_t();
    var mx: f32 = out_buf[uni.off_logits];
    var k: u32 = max(lane, 1u);
    loop {
        if k >= VOCAB { break; }
        mx = max(mx, out_buf[uni.off_logits + k]);
        k = k + 64u;
    }
    ss_red[lane] = mx;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            ss_red[lane] = max(ss_red[lane], ss_red[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lane == 0u { red_inv = ss_red[0]; }
    workgroupBarrier();
    mx = red_inv;
    var z: f32 = 0.0;
    k = lane;
    loop {
        if k >= VOCAB { break; }
        let e = exp(out_buf[uni.off_logits + k] - mx);
        out_buf[uni.off_p + k] = e;
        z = z + e;
        k = k + 64u;
    }
    ss_red[lane] = z;
    workgroupBarrier();
    stride = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            ss_red[lane] = ss_red[lane] + ss_red[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    z = ss_red[0];
    let y = cur_xt1();
    k = lane;
    loop {
        if k >= VOCAB { break; }
        let pk = out_buf[uni.off_p + k] / z;
        out_buf[uni.off_p + k] = pk;
        var jac: f32 = 1.0;
        if uni.softcap == 1u {
            let zz = out_buf[uni.off_logits + k] / 30.0;
            jac = 1.0 - zz * zz;
        }
        var yv: f32 = 0.0;
        if k == y { yv = 1.0; }
        let r = (pk - yv) * jac;
        out_buf[uni.off_resid + k] = r;
        acts2[uni.off_a_resid + t * VOCAB + k] = r;
        if k == y {
            red_inv = -log(max(pk, 1.17549435e-38));
        }
        k = k + 64u;
    }
    workgroupBarrier();
    if lane == 0u {
        out_buf[uni.off_ce + t] = red_inv;
    }
}

@compute @workgroup_size(64)
fn k_load_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = lid(gid);
    let t = cur_t();
    if k < VOCAB {
        out_buf[uni.off_resid + k] = acts2[uni.off_a_resid + t * VOCAB + k];
    }
    if k < uni.n {
        scratch[uni.off_final_normed + k] = acts2[uni.off_a_final_normed + t * uni.n + k];
    }
}

@compute @workgroup_size(64)
fn k_bwd_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = lid(gid);
    let wo = misc[2];
    let bo = misc[3];
    let wo_base = du(wo, D_SCRATCH_OFF);
    if k < VOCAB {
        let r = out_buf[uni.off_resid + k];
        g[du(bo, D_SCRATCH_OFF) + k] = g[du(bo, D_SCRATCH_OFF) + k] + r;
        for (var j: u32 = 0u; j < uni.n; j++) {
            g[wo_base + k * uni.n + j] = g[wo_base + k * uni.n + j]
                + r * scratch[uni.off_final_normed + j];
        }
    }
    if k < uni.n {
        var d: f32 = 0.0;
        for (var kk: u32 = 0u; kk < VOCAB; kk++) {
            d = d + w[wo_base + kk * uni.n + k] * out_buf[uni.off_resid + kk];
        }
        scratch[uni.off_d_final + k] = d;
    }
}

@compute @workgroup_size(64)
fn k_bwd_final_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= 64u { return; }
    let t = cur_t();
    let l = uni.layers - 1u;
    let inv = acts2[uni.off_a_final_inv + t];
    let ng = misc[1];
    let ng_base = du(ng, D_SCRATCH_OFF);
    var acc: f32 = 0.0;
    var j: u32 = lane;
    loop {
        if j >= uni.n { break; }
        let x = acts[uni.off_a_in + act_off(t, l, j)] + acts[uni.off_a_cell + act_off(t, l, j)];
        acc = acc + scratch[uni.off_d_final + j] * x * w[ng_base + j];
        j = j + 64u;
    }
    ss_red[lane] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            ss_red[lane] = ss_red[lane] + ss_red[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lane == 0u { red_inv = ss_red[0]; }
    workgroupBarrier();
    let ssum = red_inv;
    let inv3 = inv * inv * inv;
    j = lane;
    loop {
        if j >= uni.n { break; }
        let x = acts[uni.off_a_in + act_off(t, l, j)] + acts[uni.off_a_cell + act_off(t, l, j)];
        let dx = inv * w[ng_base + j] * scratch[uni.off_d_final + j]
            - inv3 * x / f32(uni.n) * ssum;
        dacts[d_stream_at(l, j)] = dx;
        g[ng_base + j] = g[ng_base + j] + scratch[uni.off_d_final + j] * x * inv;
        j = j + 64u;
    }
}

@compute @workgroup_size(64)
fn k_bwd_cell(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    let cand = acts[uni.off_a_cand + act_off(t, l, i)];
    let gate = acts[uni.off_a_gate + act_off(t, l, i)];
    let hp = acts[uni.off_a_hprev + act_off(t, l, i)];
    let dc = dacts[d_stream_at(l, i)] + d_hstate[l * uni.n + i];
    let d_cand = dc * gate;
    let d_gate = dc * (cand - hp);
    let d_hp = dc * (1.0 - gate);
    let d_s = d_cand * bitcast<f32>(uni.gamma) * (1.0 - cand * cand);
    let d_ga = d_gate * gate * (1.0 - gate);
    dacts[uni.off_d_s + i] = d_s;
    dacts[uni.off_d_ga + i] = d_ga;
    dacts[uni.off_d_cell + i] = dc;
    dacts[uni.off_d_hprev + i] = d_hp;
}

@compute @workgroup_size(64)
fn k_bwd_grads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    let in_c = layer_tid(l, 0u);
    let in_g = layer_tid(l, 1u);
    let rec_c = layer_tid(l, 2u);
    let rec_g = layer_tid(l, 3u);
    let bt = layer_tid(l, 4u);
    let d_s = dacts[uni.off_d_s + i];
    let d_ga = dacts[uni.off_d_ga + i];
    let ic = du(in_c, D_SCRATCH_OFF);
    let ig = du(in_g, D_SCRATCH_OFF);
    let rc = du(rec_c, D_SCRATCH_OFF);
    let rg = du(rec_g, D_SCRATCH_OFF);
    for (var j: u32 = 0u; j < uni.n; j++) {
        let nv = acts[uni.off_a_normed + act_off(t, l, j)];
        let hp = acts[uni.off_a_hprev + act_off(t, l, j)];
        g[ic + i * uni.n + j] = g[ic + i * uni.n + j] + d_s * nv;
        g[ig + i * uni.n + j] = g[ig + i * uni.n + j] + d_ga * nv;
        g[rc + i * uni.n + j] = g[rc + i * uni.n + j] + d_s * hp;
        g[rg + i * uni.n + j] = g[rg + i * uni.n + j] + d_ga * hp;
    }
    g[du(bt, D_SCRATCH_OFF) + i] = g[du(bt, D_SCRATCH_OFF) + i] + d_s + d_ga;
}

@compute @workgroup_size(64)
fn k_bwd_dnorm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur_layer();
    let in_c = layer_tid(l, 0u);
    let in_g = layer_tid(l, 1u);
    let ic = du(in_c, D_SCRATCH_OFF);
    let ig = du(in_g, D_SCRATCH_OFF);
    var d: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.n; i++) {
        d = d + w[ic + i * uni.n + j] * dacts[uni.off_d_s + i];
        d = d + w[ig + i * uni.n + j] * dacts[uni.off_d_ga + i];
    }
    dacts[uni.off_d_normed + j] = d;
}

@compute @workgroup_size(64)
fn k_bwd_hstate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur_layer();
    let rec_c = layer_tid(l, 2u);
    let rec_g = layer_tid(l, 3u);
    let rc = du(rec_c, D_SCRATCH_OFF);
    let rg = du(rec_g, D_SCRATCH_OFF);
    var d: f32 = dacts[uni.off_d_hprev + j];
    for (var i: u32 = 0u; i < uni.n; i++) {
        d = d + w[rc + i * uni.n + j] * dacts[uni.off_d_s + i];
        d = d + w[rg + i * uni.n + j] * dacts[uni.off_d_ga + i];
    }
    d_hstate[l * uni.n + j] = d;
}

@compute @workgroup_size(64)
fn k_bwd_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= 64u { return; }
    let l = cur_layer();
    let t = cur_t();
    let inv = acts2[uni.off_a_inv + t * uni.layers + l];
    let ng = layer_tid(l, 5u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    var acc: f32 = 0.0;
    var j: u32 = lane;
    loop {
        if j >= uni.n { break; }
        let x = acts[uni.off_a_in + act_off(t, l, j)];
        acc = acc + dacts[uni.off_d_normed + j] * x * w[ng_base + j];
        j = j + 64u;
    }
    ss_red[lane] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            ss_red[lane] = ss_red[lane] + ss_red[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lane == 0u { red_inv = ss_red[0]; }
    workgroupBarrier();
    let ssum = red_inv;
    let inv3 = inv * inv * inv;
    j = lane;
    loop {
        if j >= uni.n { break; }
        let x = acts[uni.off_a_in + act_off(t, l, j)];
        let dx = inv * w[ng_base + j] * dacts[uni.off_d_normed + j]
            - inv3 * x / f32(uni.n) * ssum;
        let dy = select(dacts[d_stream_at(l, j)], ssd_ws[ssd_dy_at(t, l, j)], uni.ssd_p != 0u);
        let d_in = dx + dy;
        g[ng_base + j] = g[ng_base + j] + dacts[uni.off_d_normed + j] * x * inv;
        if l == 0u {
            let emb = misc[0];
            let ebase = du(emb, D_SCRATCH_OFF) + j * VOCAB + cur_xt();
            g[ebase] = g[ebase] + d_in;
        } else {
            dacts[d_stream_at(l - 1u, j)] = d_in;
        }
        j = j + 64u;
    }
}

@compute @workgroup_size(64)
fn k_adam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.param_count { return; }
    let bc1 = bitcast<f32>(uni.bc1);
    let bc2 = bitcast<f32>(uni.bc2);
    let lr = select(bitcast<f32>(uni.eta_core), bitcast<f32>(uni.eta_out), param_lr[i] == 1u);
    let grad = g[i] / f32(uni.chunk);
    let mm = 0.9 * m_all[i] + bitcast<f32>(uni.one_m_b1) * grad;
    let vv = 0.999 * v_all[i] + bitcast<f32>(uni.one_m_b2) * grad * grad;
    m_all[i] = mm;
    v_all[i] = vv;
    let mh = mm / bc1;
    let vh = vv / bc2;
    w[i] = w[i] - lr * mh / (sqrt(vh) + 1e-8);
}

@compute @workgroup_size(64)
fn k_adam_q8(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
) {
    let block = wgid.x + wgid.y * 65535u;
    if block >= uni.adam_nblocks { return; }
    let lane = lid3.x;
    let i = block * 64u + lane;
    let lane_active = i < uni.param_count;
    let nb = uni.adam_nblocks;

    let sm_old = bitcast<f32>(q8_m[block]);
    let sv_old = bitcast<f32>(q8_v[block]);
    let m_word = q8_m[nb + block * 16u + lane / 4u];
    let v_word = q8_v[nb + block * 16u + lane / 4u];
    let m_byte = (m_word >> ((lane & 3u) * 8u)) & 0xFFu;
    let v_byte = (v_word >> ((lane & 3u) * 8u)) & 0xFFu;
    var m_old = 0.0;
    var v_old = 0.0;
    if sm_old != 0.0 {
        m_old = f32(f32_from_i8(m_byte)) * sm_old;
    }
    if sv_old != 0.0 {
        v_old = f32(v_byte) * sv_old;
    }

    let bc1 = bitcast<f32>(uni.bc1);
    let bc2 = bitcast<f32>(uni.bc2);
    var mm = 0.0;
    var vv = 0.0;
    if lane_active {
        let grad = g[i] / f32(uni.chunk);
        mm = 0.9 * m_old + bitcast<f32>(uni.one_m_b1) * grad;
        vv = 0.999 * v_old + bitcast<f32>(uni.one_m_b2) * grad * grad;
    }

    red_m[lane] = abs(mm);
    red_v[lane] = vv;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            red_m[lane] = max(red_m[lane], red_m[lane + stride]);
            red_v[lane] = max(red_v[lane], red_v[lane + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lane == 0u {
        let sm = q8_scale_of(red_m[0], 127.0);
        let sv = q8_scale_of(red_v[0], 255.0);
        q8_scale_m = sm;
        q8_scale_v = sv;
        q8_m[block] = bitcast<u32>(sm);
        q8_v[block] = bitcast<u32>(sv);
    }
    workgroupBarrier();

    let sm = q8_scale_m;
    let sv = q8_scale_v;
    var cm: i32 = 0;
    var cv: i32 = 0;
    if lane_active && sm != 0.0 && q8_finite(mm) {
        let qm = mm / sm;
        if q8_finite(qm) {
            let u = q8_sr_uniform(rngd[i], Q8_DOMAIN_M);
            cm = q8_sr_code(qm, u, -127, 127);
        }
    }
    if lane_active && sv != 0.0 && q8_finite(vv) {
        let qv = vv / sv;
        if q8_finite(qv) {
            let u = q8_sr_uniform(rngd[i], Q8_DOMAIN_V);
            cv = q8_sr_code(qv, u, 0, 255);
            if cv == 0 && vv > 0.0 {
                cv = 1;
            }
        }
    }
    stage_m[lane] = u32(cm) & 0xFFu;
    stage_v[lane] = u32(cv);
    workgroupBarrier();
    if lane < 16u {
        let base = lane * 4u;
        let mw = stage_m[base]
            | (stage_m[base + 1u] << 8u)
            | (stage_m[base + 2u] << 16u)
            | (stage_m[base + 3u] << 24u);
        let vw = stage_v[base]
            | (stage_v[base + 1u] << 8u)
            | (stage_v[base + 2u] << 16u)
            | (stage_v[base + 3u] << 24u);
        q8_m[nb + block * 16u + lane] = mw;
        q8_v[nb + block * 16u + lane] = vw;
    }

    if lane_active {
        let m_hat = f32(cm) * sm;
        let v_hat = f32(cv) * sv;
        let mh = m_hat / bc1;
        let vh = v_hat / bc2;
        if v_hat > 0.0 {
            let lr = select(bitcast<f32>(uni.eta_core), bitcast<f32>(uni.eta_out), param_lr[i] == 1u);
            w[i] = w[i] - lr * mh / (sqrt(vh) + 1e-8);
        }
    }
}

var<workgroup> red_m: array<f32, 64>;
var<workgroup> red_v: array<f32, 64>;
var<workgroup> q8_scale_m: f32;
var<workgroup> q8_scale_v: f32;
var<workgroup> stage_m: array<u32, 64>;
var<workgroup> stage_v: array<u32, 64>;

const Q8_DOMAIN_M: u32 = 0x4D3C2B1Au;
const Q8_DOMAIN_V: u32 = 0xA1B2C3D4u;

fn q8_mix32(x: u32, domain: u32) -> u32 {
    var h = x ^ domain;
    h = h * 0x9E3779B1u;
    h = h ^ (h >> 16u);
    h = h * 0x85EBCA6Bu;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE35u;
    h = h ^ (h >> 16u);
    return h;
}

fn q8_sr_uniform(x: u32, domain: u32) -> f32 {
    return f32(q8_mix32(x, domain) >> 8u) * 5.960464477539063e-08;
}

fn q8_scale_of(maxv: f32, divisor: f32) -> f32 {
    if !(maxv > 0.0) || !q8_finite(maxv) {
        return 0.0;
    }
    return maxv / divisor;
}

fn q8_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

fn q8_sr_code(q: f32, u: f32, lo: i32, hi: i32) -> i32 {
    let nn = floor(q);
    var frac = q - nn;
    if frac < 0.0 { frac = 0.0; }
    if frac > 0.9999999 { frac = 0.9999999; }
    var c = i32(nn);
    if u < frac { c = c + 1; }
    return clamp(c, lo, hi);
}

@compute @workgroup_size(64)
fn k_writeback(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = lid(gid);
    let total_rows = arrayLength(&row_map) / 2u;
    if row >= total_rows { return; }
    let tid = row_map[2u * row];
    let r = row_map[2u * row + 1u];
    let cols = du(tid, D_COLS);
    let rung = du(tid, D_RUNG);
    let base = du(tid, D_SCRATCH_OFF) + r * cols;
    if rung == 0u {
        var cnt: u32 = 0u;
        for (var j: u32 = 0u; j < cols; j++) {
            let wv = w[base + j];
            let bits = bitcast<u32>(wv);
            let draw = rngd[base + j];
            if draws_f16(bits) {
                cnt = cnt + 1u;
            }
            let code = sr_decompose_f32(bits, draw) & 0xFFFFu;
            store_code_f16(tid, r, j, code);
        }
        atomicAdd(&draw_cursor[0], cnt);
        return;
    }
    if rung == 1u {
        let nslab = du(tid, D_NSLAB);
        let slab = du(tid, D_SLAB);
        var cnt: u32 = 0u;
        for (var s: u32 = 0u; s < nslab; s++) {
            let lo = s * slab;
            let hi = min(lo + slab, cols);
            var mx: f32 = 0.0;
            for (var j = lo; j < hi; j++) {
                mx = max(mx, abs(w[base + j]));
            }
            let a_enc = e4m3_encode_byte(bitcast<u32>(mx / 127.0));
            store_alpha_byte(tid, r, s, a_enc);
            let af = bitcast<f32>(e4m3_decode_byte(a_enc));
            if af == 0.0 {
                for (var j = lo; j < hi; j++) {
                    set_code_i8_trit(tid, r, j, 0i);
                }
            } else {
                for (var j = lo; j < hi; j++) {
                    let wv = w[base + j];
                    let q = wv / af;
                    let nn = floor(q);
                    var frac = q - nn;
                    if frac < 0.0 { frac = 0.0; }
                    if frac > 0.9999999 { frac = 0.9999999; }
                    let draw = rngd[base + j];
                    cnt = cnt + 1u;
                    var up: i32 = 0;
                    if f32(draw >> 8) * 5.960464477539063e-08 < frac { up = 1; }
                    var cc = i32(nn) + up;
                    if cc > 127 { cc = 127; }
                    if cc < -127 { cc = -127; }
                    set_code_i8_trit(tid, r, j, cc);
                }
            }
        }
        atomicAdd(&draw_cursor[0], cnt);
        return;
    }
    let nslab = du(tid, D_NSLAB);
    let slab = du(tid, D_SLAB);
    for (var s: u32 = 0u; s < nslab; s++) {
        let lo = s * slab;
        let hi = min(lo + slab, cols);
        var sum: f32 = 0.0;
        var comp: f32 = 0.0;
        for (var j = lo; j < hi; j++) {
            let ax = abs(w[base + j]);
            let y = ax - comp;
            let tt = sum + y;
            comp = (tt - sum) - y;
            sum = tt;
        }
        let delta = 0.75 * (sum / f32(hi - lo));
        var a_sum: f32 = 0.0;
        var a_comp: f32 = 0.0;
        var a_cnt: u32 = 0u;
        for (var j = lo; j < hi; j++) {
            let wj = w[base + j];
            var t: i32 = 0;
            if abs(wj) > delta {
                if wj < 0.0 { t = -1; } else { t = 1; }
            }
            if t != 0 {
                let y = abs(wj) - a_comp;
                let tt2 = a_sum + y;
                a_comp = (tt2 - a_sum) - y;
                a_sum = tt2;
                a_cnt = a_cnt + 1u;
            }
            set_code_i8_trit(tid, r, j, t);
        }
        var a_enc: u32 = 0u;
        if a_cnt != 0u {
            a_enc = e4m3_encode_byte(bitcast<u32>(a_sum / f32(a_cnt)));
        }
        store_alpha_byte(tid, r, s, a_enc);
    }
}

@compute @workgroup_size(64)
fn k_state_wb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = lid(gid);
    if l >= uni.layers { return; }
    if uni.state_rung == 0u { return; }
    let sw = uni.ssd_sw;
    let base_state = uni.rng_state_base + l * sw;
    var cnt: u32 = 0u;
    if uni.state_rung == 1u {
        for (var i: u32 = 0u; i < sw; i++) {
            let v = h_state[l * sw + i];
            let bits = bitcast<u32>(v);
            let draw = rngd[base_state + i];
            if draws_f16(bits) {
                cnt = cnt + 1u;
            }
            let code = sr_decompose_f32(bits, draw) & 0xFFFFu;
            let byteoff = l * uni.hq_stride + 2u * i;
            let widx = byteoff / 4u;
            let shift = (byteoff & 2u) * 8u;
            atomicAnd(&hq[widx], ~(0xFFFFu << shift));
            atomicOr(&hq[widx], code << shift);
        }
        atomicAdd(&draw_cursor[0], cnt);
        return;
    }
    let ns = (sw + 63u) / 64u;
    for (var s: u32 = 0u; s < ns; s++) {
        let lo = s * 64u;
        let hi = min(lo + 64u, sw);
        var mx: f32 = 0.0;
        for (var k = lo; k < hi; k++) {
            mx = max(mx, abs(h_state[l * sw + k]));
        }
        var a_enc = e4m3_encode_byte(bitcast<u32>(mx / 127.0));
        if a_enc == 0u && mx > 0.0 {
            a_enc = 1u;
        }
        let af = bitcast<f32>(e4m3_decode_byte(a_enc));
        let ab = l * uni.hq_stride + sw + s;
        let awidx = ab / 4u;
        let ash = (ab & 3u) * 8u;
        atomicAnd(&hq[awidx], ~(0xFFu << ash));
        atomicOr(&hq[awidx], a_enc << ash);
        for (var k = lo; k < hi; k++) {
            var c: i32 = 0;
            if af != 0.0 {
                let v = h_state[l * sw + k];
                let q = v / af;
                let nn = floor(q);
                var frac = q - nn;
                if frac < 0.0 { frac = 0.0; }
                if frac > 0.9999999 { frac = 0.9999999; }
                let draw = rngd[base_state + k];
                cnt = cnt + 1u;
                var up: i32 = 0;
                if f32(draw >> 8) * 5.960464477539063e-08 < frac { up = 1; }
                c = i32(nn) + up;
                if c > 127 { c = 127; }
                if c < -127 { c = -127; }
            }
            let cb = l * uni.hq_stride + k;
            let cwidx = cb / 4u;
            let csh = (cb & 3u) * 8u;
            atomicAnd(&hq[cwidx], ~(0xFFu << csh));
            atomicOr(&hq[cwidx], (u32(c) & 0xFFu) << csh);
        }
    }
    atomicAdd(&draw_cursor[0], cnt);
}

fn scan_ds_dq(r: f32, cand: f32, gate: f32, hp: f32) -> vec2<f32> {
    let dc = r * gate;
    let dg = r * (cand - hp);
    let ds = dc * bitcast<f32>(uni.gamma) * (1.0 - cand * cand);
    let dq = dg * gate * (1.0 - gate);
    return vec2<f32>(ds, dq);
}

fn cache_ds_dq_at(t: u32, j: u32) -> u32 {
    return 2u * uni.chunk * uni.n + 2u * (t * uni.n + j);
}

@compute @workgroup_size(64)
fn k_scan_ds_dq_cache(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[1];
    let k = uni.chunk - 1u - t;
    let r = scan_src[2u * (k * uni.n + i) + 1u];
    let cand = acts[uni.off_a_cand + act_off(t, l, i)];
    let gate = acts[uni.off_a_gate + act_off(t, l, i)];
    let hp = acts[uni.off_a_hprev + act_off(t, l, i)];
    let dsdq = scan_ds_dq(r, cand, gate, hp);
    let base = cache_ds_dq_at(t, i);
    scan_src[base] = dsdq.x;
    scan_src[base + 1u] = dsdq.y;
}

@compute @workgroup_size(64)
fn k_scan_embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let x_t = step_info[t * uni.step_words];
    let emb = misc[0];
    let base = du(emb, D_SCRATCH_OFF);
    acts[uni.off_a_in + act_off(t, 0u, i)] = w[base + i * VOCAB + x_t];
    if lane == 0u {
        cur[10] = 0u;
    }
}

@compute @workgroup_size(64)
fn k_scan_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let l = cur[10];
    var ss: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = acts[uni.off_a_in + act_off(t, l, i)];
        ss = ss + x * x;
    }
    let inv = 1.0 / sqrt(ss / f32(uni.n) + bitcast<f32>(uni.eps));
    acts2[uni.off_a_inv + t * uni.layers + l] = inv;
    // norm_g slot: 5 on the stride-6 spines (26/27), 6 on ssd's stride-8 map
    // (ssd slot 4 is the b_ssd_a bias tensor)
    let ng = layer_tid(l, select(5u, 6u, uni.ssd_p != 0u));
    let ng_base = du(ng, D_SCRATCH_OFF);
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = acts[uni.off_a_in + act_off(t, l, i)];
        acts[uni.off_a_normed + act_off(t, l, i)] = x * inv * w[ng_base + i];
    }
    // LAW (item-2 conv staging). On the ssd spine exactly one lane (the
    // (t=0, i=0) lane) records the CURRENT in-chunk token index in cur[4]
    // AFTER this whole kernel — the layer's conv kernel (k_ssd_conv) runs
    // next in the same dispatch stream and reads cur[4] as its chunk start
    // T₀. The lane's write is ordered before the NEXT dispatch's reads;
    // within this dispatch every lane only READS cur (uniform registers).
    if uni.ssd_p != 0u && t == 0u {
        cur[4] = uni.cur_chunk_base;
    }
}

@compute @workgroup_size(64)
fn k_scan_coeffs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[10];
    let in_c = layer_tid(l, 0u);
    let in_g = layer_tid(l, 1u);
    let bt = layer_tid(l, 4u);
    let b = w[du(bt, D_SCRATCH_OFF) + i];
    var s: f32 = b;
    var q: f32 = b;
    let ic = du(in_c, D_SCRATCH_OFF);
    let ig = du(in_g, D_SCRATCH_OFF);
    for (var j: u32 = 0u; j < uni.n; j++) {
        let nv = acts[uni.off_a_normed + act_off(t, l, j)];
        s = s + w[ic + i * uni.n + j] * nv;
        q = q + w[ig + i * uni.n + j] * nv;
    }
    let cand = parity_tanh_one(bitcast<f32>(uni.gamma) * s);
    let gate = sigmoid_one(q);
    acts[uni.off_a_cand + act_off(t, l, i)] = cand;
    acts[uni.off_a_gate + act_off(t, l, i)] = gate;
    let idx = 2u * (t * uni.n + i);
    scan_src[idx] = 1.0 - gate;
    scan_src[idx + 1u] = gate * cand;
    if lane == 0u {
        cur[14] = 1u;
        cur[1] = cur[10];
    }
}

@compute @workgroup_size(1)
fn k_scan_set_d(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[15] = cur[14];
    cur[14] = cur[14] * 2u;
}

@compute @workgroup_size(64)
fn k_scan_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let d = cur[15];
    let idx = 2u * (t * uni.n + i);
    let a = scan_src[idx];
    let b = scan_src[idx + 1u];
    if t >= d {
        let pidx = 2u * ((t - d) * uni.n + i);
        let ap = scan_src[pidx];
        let bp = scan_src[pidx + 1u];
        scan_dst[idx] = a * ap;
        scan_dst[idx + 1u] = a * bp + b;
    } else {
        scan_dst[idx] = a;
        scan_dst[idx + 1u] = b;
    }
}

@compute @workgroup_size(64)
fn k_scan_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[1];
    let idx = 2u * (t * uni.n + i);
    let a = scan_src[idx];
    let b = scan_src[idx + 1u];
    let h_init = h_state[l * uni.n + i];
    let h = a * h_init + b;
    var hp: f32 = h_init;
    if t > 0u {
        let pidx = 2u * ((t - 1u) * uni.n + i);
        hp = scan_src[pidx] * h_init + scan_src[pidx + 1u];
    }
    acts[uni.off_a_cell + act_off(t, l, i)] = h;
    acts[uni.off_a_hprev + act_off(t, l, i)] = hp;
    let x = acts[uni.off_a_in + act_off(t, l, i)];
    let y = x + h;
    aux[t * uni.n + i] = y;
    if l + 1u < uni.layers {
        acts[uni.off_a_in + act_off(t, l + 1u, i)] = y;
    }
    if lane == 0u {
        cur[10] = cur[1] + 1u;
    }
}

@compute @workgroup_size(64)
fn k_scan_commit_state(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.layers * uni.n { return; }
    let l = lane / uni.n;
    let i = lane % uni.n;
    h_state[l * uni.n + i] = acts[uni.off_a_cell + act_off(uni.chunk - 1u, l, i)];
}

@compute @workgroup_size(64)
fn k_scan_final_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    var ss: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = aux[t * uni.n + i];
        ss = ss + x * x;
    }
    let inv = 1.0 / sqrt(ss / f32(uni.n) + bitcast<f32>(uni.eps));
    acts2[uni.off_a_final_inv + t] = inv;
    let ng = misc[1];
    let ng_base = du(ng, D_SCRATCH_OFF);
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = aux[t * uni.n + i];
        acts2[uni.off_a_final_normed + t * uni.n + i] = x * inv * w[ng_base + i];
    }
}

@compute @workgroup_size(64)
fn k_scan_logits(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * VOCAB { return; }
    let t = lane / VOCAB;
    let k = lane % VOCAB;
    let wo = misc[2];
    let bo = misc[3];
    var s: f32 = w[du(bo, D_SCRATCH_OFF) + k];
    let base = du(wo, D_SCRATCH_OFF) + k * uni.n;
    for (var j: u32 = 0u; j < uni.n; j++) {
        s = s + w[base + j] * acts2[uni.off_a_final_normed + t * uni.n + j];
    }
    if uni.softcap == 1u {
        s = parity_tanh_one(s / 30.0) * 30.0;
    }
    aux[uni.chunk * uni.n + t * VOCAB + k] = s;
}

@compute @workgroup_size(64)
fn k_scan_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let base = uni.chunk * uni.n + t * VOCAB;
    var mx: f32 = aux[base];
    for (var k: u32 = 1u; k < VOCAB; k++) {
        mx = max(mx, aux[base + k]);
    }
    var z: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
        z = z + exp(aux[base + k] - mx);
    }
    let y = step_info[t * uni.step_words + 1u];
    var ce: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
        let pk = exp(aux[base + k] - mx) / z;
        var jac: f32 = 1.0;
        if uni.softcap == 1u {
            let zz = aux[base + k] / 30.0;
            jac = 1.0 - zz * zz;
        }
        var yv: f32 = 0.0;
        if k == y { yv = 1.0; }
        let r = (pk - yv) * jac;
        acts2[uni.off_a_resid + t * VOCAB + k] = r;
        if k == y {
            ce = -log(max(pk, 1.17549435e-38));
        }
    }
    out_buf[uni.off_ce + t] = ce;
}

@compute @workgroup_size(64)
fn k_scan_bwd_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let wo = misc[2];
    let wo_base = du(wo, D_SCRATCH_OFF);
    var d: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
        d = d + w[wo_base + k * uni.n + i] * acts2[uni.off_a_resid + t * VOCAB + k];
    }
    scan_src[2u * (t * uni.n + i)] = d;
    if lane == 0u {
        cur[10] = uni.layers - 1u;
    }
}

@compute @workgroup_size(64)
fn k_scan_bwd_final_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let inv = acts2[uni.off_a_final_inv + t];
    let ng = misc[1];
    let ng_base = du(ng, D_SCRATCH_OFF);
    var ssum: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        let x = aux[t * uni.n + j];
        let dz = scan_src[2u * (t * uni.n + j)];
        ssum = ssum + dz * x * w[ng_base + j];
    }
    let inv3 = inv * inv * inv;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = aux[t * uni.n + i];
        let dz = scan_src[2u * (t * uni.n + i)];
        let d_y = inv * w[ng_base + i] * dz - inv3 * x / f32(uni.n) * ssum;
        aux[t * uni.n + i] = d_y;
    }
}

@compute @workgroup_size(64)
fn k_scan_grad_out_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let l = uni.layers - 1u;
    let ng = misc[1];
    let ng_base = du(ng, D_SCRATCH_OFF);
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        let x = acts[uni.off_a_in + act_off(t, l, i)] + acts[uni.off_a_cell + act_off(t, l, i)];
        let inv = acts2[uni.off_a_final_inv + t];
        let dz = scan_src[2u * (t * uni.n + i)];
        acc = acc + dz * x * inv;
    }
    g[ng_base + i] = g[ng_base + i] + acc;
}

@compute @workgroup_size(64)
fn k_scan_grad_wout(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= VOCAB * uni.n { return; }
    let k = lane / uni.n;
    let i = lane % uni.n;
    let wo = misc[2];
    let base = du(wo, D_SCRATCH_OFF) + k * uni.n + i;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        acc = acc + acts2[uni.off_a_resid + t * VOCAB + k]
            * acts2[uni.off_a_final_normed + t * uni.n + i];
    }
    g[base] = g[base] + acc;
}

@compute @workgroup_size(64)
fn k_scan_grad_bout(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = lid(gid);
    if k >= VOCAB { return; }
    let bo = misc[3];
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        acc = acc + acts2[uni.off_a_resid + t * VOCAB + k];
    }
    g[du(bo, D_SCRATCH_OFF) + k] = g[du(bo, D_SCRATCH_OFF) + k] + acc;
}

@compute @workgroup_size(64)
fn k_scan_bwd_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[10];
    let k = uni.chunk - 1u - t;
    var c: f32 = 1.0;
    if k != 0u {
        c = 1.0 - acts[uni.off_a_gate + act_off(t + 1u, l, i)];
    }
    let d = aux[t * uni.n + i];
    let idx = 2u * (k * uni.n + i);
    scan_src[idx] = c;
    scan_src[idx + 1u] = d;
    if lane == 0u {
        cur[14] = 1u;
        cur[1] = cur[10];
    }
}

@compute @workgroup_size(64)
fn k_scan_bwd_dnorm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[1];
    let r = scan_src[2u * ((uni.chunk - 1u - t) * uni.n + i) + 1u];
    let in_c = layer_tid(l, 0u);
    let in_g = layer_tid(l, 1u);
    let ic = du(in_c, D_SCRATCH_OFF);
    let ig = du(in_g, D_SCRATCH_OFF);
    var du_i: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        let ds_j = scan_src[cache_ds_dq_at(t, j)];
        let dq_j = scan_src[cache_ds_dq_at(t, j) + 1u];
        du_i = du_i + w[ic + j * uni.n + i] * ds_j + w[ig + j * uni.n + i] * dq_j;
    }
    scan_dst[2u * (t * uni.n + i)] = du_i;
    if t == 0u {
        let gate = acts[uni.off_a_gate + act_off(t, l, i)];
        d_hstate[l * uni.n + i] = r * (1.0 - gate);
    }
}

@compute @workgroup_size(64)
fn k_scan_bwd_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let l = cur[1];
    let inv = acts2[uni.off_a_inv + t * uni.layers + l];
    let ng = layer_tid(l, 5u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    var ssum: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        let x = acts[uni.off_a_in + act_off(t, l, j)];
        let du_j = scan_dst[2u * (t * uni.n + j)];
        ssum = ssum + du_j * x * w[ng_base + j];
    }
    let inv3 = inv * inv * inv;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = acts[uni.off_a_in + act_off(t, l, i)];
        let du_i = scan_dst[2u * (t * uni.n + i)];
        let dx = inv * w[ng_base + i] * du_i - inv3 * x / f32(uni.n) * ssum;
        aux[t * uni.n + i] = aux[t * uni.n + i] + dx;
    }
}

@compute @workgroup_size(64)
fn k_scan_grads(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.n * uni.n { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[1];
    let in_c = layer_tid(l, 0u);
    let in_g = layer_tid(l, 1u);
    let ic = du(in_c, D_SCRATCH_OFF);
    let ig = du(in_g, D_SCRATCH_OFF);
    var acc_c: f32 = 0.0;
    var acc_g: f32 = 0.0;
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        let ds_i = scan_src[cache_ds_dq_at(t, i)];
        let dq_i = scan_src[cache_ds_dq_at(t, i) + 1u];
        let nv = acts[uni.off_a_normed + act_off(t, l, j)];
        acc_c = acc_c + ds_i * nv;
        acc_g = acc_g + dq_i * nv;
    }
    g[ic + i * uni.n + j] = g[ic + i * uni.n + j] + acc_c;
    g[ig + i * uni.n + j] = g[ig + i * uni.n + j] + acc_g;
}

@compute @workgroup_size(64)
fn k_scan_grad_bias(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let l = cur[1];
    let bt = layer_tid(l, 4u);
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        let ds_i = scan_src[cache_ds_dq_at(t, i)];
        let dq_i = scan_src[cache_ds_dq_at(t, i) + 1u];
        acc = acc + ds_i + dq_i;
    }
    g[du(bt, D_SCRATCH_OFF) + i] = g[du(bt, D_SCRATCH_OFF) + i] + acc;
}

@compute @workgroup_size(64)
fn k_scan_grad_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let l = cur[1];
    let ng = layer_tid(l, 5u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        let du_i = scan_dst[2u * (t * uni.n + i)];
        let x = acts[uni.off_a_in + act_off(t, l, i)];
        let inv = acts2[uni.off_a_inv + t * uni.layers + l];
        acc = acc + du_i * x * inv;
    }
    g[ng_base + i] = g[ng_base + i] + acc;
    if i == 0u {
        cur[10] = cur[1] - 1u;
    }
}

@compute @workgroup_size(64)
fn k_scan_grad_embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.n { return; }
    let emb = misc[0];
    let base = du(emb, D_SCRATCH_OFF);
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        let x_t = step_info[t * uni.step_words];
        g[base + i * VOCAB + x_t] = g[base + i * VOCAB + x_t] + aux[t * uni.n + i];
    }
}


@compute @workgroup_size(64)
fn k_ssd_proj_bc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.ssd_p { return; }
    let t = lane / uni.ssd_p;
    let i = lane % uni.ssd_p;
    let l = cur[10];
    let tb = layer_tid(l, 0u);
    let tc = layer_tid(l, 1u);
    let bb = du(tb, D_SCRATCH_OFF) + i * uni.n;
    let bc = du(tc, D_SCRATCH_OFF) + i * uni.n;
    var sb: f32 = 0.0;
    var sc: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        // item-2: B/C project the conv output x̃ (identity-init: x̃ ≡ x, same
        // numbers as the pre-conv spine); the raw normed cache stays the
        // conv INPUT (ring law), never a projection input.
        let xv = ssd_ws[ssd_xc_at(t, l, j)];
        sb = sb + w[bb + j] * xv;
        sc = sc + w[bc + j] * xv;
    }
    ssd_ws[ssd_b_at(t, l, i)] = sb;
    ssd_ws[ssd_c_at(t, l, i)] = sc;
}

@compute @workgroup_size(64)
fn k_ssd_proj_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let tx = layer_tid(l, 2u);
    // b sits at slot 5 on the per-head map (slot 4 is the b_ssd_a bias)
    let bt = layer_tid(l, 5u);
    var s: f32 = w[du(bt, D_SCRATCH_OFF) + j];
    let bx = du(tx, D_SCRATCH_OFF) + j * uni.n;
    for (var k: u32 = 0u; k < uni.n; k++) {
        // item-2: X projects the conv output x̃ + slot-5 bias (unchanged).
        s = s + w[bx + k] * ssd_ws[ssd_xc_at(t, l, k)];
    }
    ssd_ws[ssd_x_at(t, l, j)] = s;
}

@compute @workgroup_size(64)
fn k_ssd_proj_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Per-head gate, memo item 1 + item 2 routing. One lane per (t, head i):
    //   logit_i = dot(w_ssd_a_row_i, x̃_t) + b_ssd_a[i]
    //   a_{t,l,i} = sigmoid(logit_i)  → ssd_ws[ssd_a_at(t,l,i)]
    // The gate consumes the conv output x̃ (identity-init: ≡ x). b_ssd_a is
    // slot 4 (1·p R0 codes): read from the w staging dequantized
    // by k_decode from the SAME codes the host wire carries — single source
    // of truth, no separate bias buffer.
    // The shared A_t prefix product (k_ssd_scan_*) stays the SCALAR head-0
    // product (out_buf A_t is only read by k_ssd_y's carry term, which reads
    // h_state at head 0 explicitly).
    let lane = lid(gid);
    if lane >= uni.chunk * uni.ssd_p { return; }
    let t = lane / uni.ssd_p;
    let i = lane % uni.ssd_p;
    let l = cur[10];
    let ta = layer_tid(l, 3u);
    let tba = layer_tid(l, 4u);
    let ba = du(ta, D_SCRATCH_OFF) + i * uni.n;
    let bbase = du(tba, D_SCRATCH_OFF) + i;
    var s: f32 = w[bbase];
    for (var k: u32 = 0u; k < uni.n; k++) {
        s = s + w[ba + k] * ssd_ws[ssd_xc_at(t, l, k)];
    }
    ssd_ws[ssd_a_at(t, l, i)] = sigmoid_one(s);
}

// fp16 bits → f32, identical to the R0 dequant arm of dequant_one (and to the
// host codec f16_to_f32): exponent/mantissa bit surgery, no table.
fn u_bit_as_f32(h: u32) -> f32 {
    return bitcast<f32>(f16_to_f32_bits(h));
}

@compute @workgroup_size(64)
fn k_ssd_scan_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    // LAW (head-0 A_t). The scalar A_t prefix product over a_{t,l,0} stays the
    // shared-scan pair: it feeds ONLY k_ssd_y's carry term (the h_state row-0
    // read). M, G and the per-head products are computed independently from
    // the per-head a_t cache; this kernel does not touch the workspace.
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let l = cur[10];
    scan_src[2u * t] = ssd_ws[ssd_a_at(t, l, 0u)];
    scan_src[2u * t + 1u] = 0.0;
    if t == 0u {
        cur[14] = 1u;
    }
}

@compute @workgroup_size(64)
fn k_ssd_scan_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let d = cur[15];
    let idx = 2u * t;
    let a = scan_src[idx];
    let b = scan_src[idx + 1u];
    if t >= d {
        let pidx = 2u * (t - d);
        let ap = scan_src[pidx];
        let bp = scan_src[pidx + 1u];
        scan_dst[idx] = a * ap;
        scan_dst[idx + 1u] = a * bp + b;
    } else {
        scan_dst[idx] = a;
        scan_dst[idx + 1u] = b;
    }
}

@compute @workgroup_size(64)
fn k_ssd_scan_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    ssd_ws[uni.ssd_off_aa + t] = scan_src[2u * t];
}

@compute @workgroup_size(64)
fn k_ssd_g(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.chunk { return; }
    let t = lane / uni.chunk;
    let s = lane % uni.chunk;
    if s > t { return; }
    let l = cur[10];
    var d: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        d = d + ssd_ws[ssd_c_at(t, l, i)] * ssd_ws[ssd_b_at(s, l, i)];
    }
    ssd_ws[uni.ssd_off_g + t * uni.chunk + s] = d;
}

@compute @workgroup_size(64)
fn k_ssd_state_traj(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    // item-2 state row law: the S region of the [S, ring] row — stride is
    // p·n + 3·n, not p·n.
    var s: f32 = h_state[ssd_h_at(l, i, j)];
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        s = ssd_ws[ssd_a_at(t, l, i)] * s
            + ssd_ws[ssd_b_at(t, l, i)] * ssd_ws[ssd_x_at(t, l, j)];
        ssd_ws[ssd_s_at(t + 1u, l, i, j)] = s;
    }
}

@compute @workgroup_size(64)
fn k_ssd_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Per-head output, memo item 1 (the y sum over i is per-head today too):
    //   y_t[j] = Σ_i C_{t,i}·(A_{t,i}·S₀[i,j]
    //             + Σ_{s≤t} M[t,s,i]·G[t,s]·X_{s,j}) + D[j]·X_{t,j}
    //   with A_{t,i} = Π_{r=0..t} a_{r,i} (the shared-scan convention: the
    //   scalar-gate spine's A_t includes a_0, so the carry term for head 0
    //   matches it bit-exactly) and M[t,s,i] = Π_{r=s+1..t} a_{r,i}.
    // LAW (recompute-per-head, zero M staging): each (t,l,j) lane rebuilds the
    // per-head running product by MULTIPLICATION ONLY, walking s DESCENDING
    // and using-then-multiplying (prod=1 at s=t: M[t,t,i]=1; after the loop
    // prod = A_{t,i}) — the exact running products, never an A/A ratio
    // (a→0.0 stays finite); G[t,s] stays the SHARED cross-head Gram. This
    // removes the C²·p M staging (forbidden workspace growth) at the price
    // of a per-head inner product walk: O(c²·p) ALU, O(1) extra workspace.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    var y: f32 = 0.0;
    let gbase = uni.ssd_off_g + t * uni.chunk;
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        var prod: f32 = 1.0;
        var inner: f32 = 0.0;
        for (var sv = t + 1u; sv > 0u; sv = sv - 1u) {
            // use-then-multiply: at sv = t+1 prod = M[t,t,i] = 1 (empty
            // product), then prod *= a_{sv-1,i} = a_{s,i} per step; after the
            // final (s = 0) step prod = A_{t,i} = Π_{r=0..t} a_{r,i}.
            let s = sv - 1u;
            inner = inner
                + prod
                    * ssd_ws[gbase + s]
                    * ssd_ws[ssd_x_at(s, l, j)];
            prod = prod * ssd_ws[ssd_a_at(s, l, i)];
        }
        // prod is now A_{t,i}: the carry term (per head) — the scalar-gate
        // spine's A_t·(C·S₀) carry is exactly this at head 0.
        // item-2: h_state's S region is the [S, ring] row — stride p·n + 3·n.
        y = y + ssd_ws[ssd_c_at(t, l, i)]
            * (prod * h_state[ssd_h_at(l, i, j)] + inner);
    }
    let ds = layer_tid(l, 7u);
    y = y + w[du(ds, D_SCRATCH_OFF) + j] * ssd_ws[ssd_x_at(t, l, j)];
    let up = acts[uni.off_a_in + act_off(t, l, j)] + y;
    acts[uni.off_a_cell + act_off(t, l, j)] = y;
    if l + 1u < uni.layers {
        acts[uni.off_a_in + act_off(t, l + 1u, j)] = up;
    } else {
        aux[t * uni.n + j] = up;
    }
}

@compute @workgroup_size(1)
fn k_ssd_layer_next(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[10] = cur[10] + 1u;
}

@compute @workgroup_size(64)
fn k_ssd_commit_layer(@builtin(global_invocation_id) gid: vec3<u32>) {
    // item-2: h_state's S region is the [S, ring] row — stride p·n + 3·n
    // (the ring region below is rolled by k_ssd_ring_commit, which runs
    // right after this dispatch); the ring content comes from this chunk's
    // committed tokens via the k+T<3 roll formula.
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    h_state[ssd_h_at(l, i, j)] = ssd_ws[ssd_s_at(uni.chunk, l, i, j)];
}


@compute @workgroup_size(64)
fn k_ssd_seed_dy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    ssd_ws[ssd_dy_at(t, uni.layers - 1u, j)] = aux[t * uni.n + j];
}

@compute @workgroup_size(64)
fn k_ssd_stash_dy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    ssd_ws[ssd_dy_at(t, l - 1u, j)] = dacts[d_stream_at(l - 1u, j)];
}

@compute @workgroup_size(1)
fn k_ssd_bwd_layer_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[10] = uni.layers - 1u;
}

@compute @workgroup_size(1)
fn k_ssd_bwd_t_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    let t = uni.chunk - 1u;
    let base = t * uni.step_words;
    for (var i: u32 = 0u; i < 8u; i++) {
        cur[2u + i] = step_info[base + i];
    }
    cur[11] = t;
    cur[0] = t;
    cur[1] = cur[10];
}

@compute @workgroup_size(1)
fn k_ssd_bwd_t_next(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    let t = cur[11] - 1u;
    let base = t * uni.step_words;
    for (var i: u32 = 0u; i < 8u; i++) {
        cur[2u + i] = step_info[base + i];
    }
    cur[11] = t;
    cur[0] = t;
}

@compute @workgroup_size(1)
fn k_ssd_layer_bwd_next(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[10] = cur[10] - 1u;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_ds_traj(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let cv_base = uni.ssd_off_c + l * uni.ssd_p + i;
    // item-2 state row law: d_hstate rows are [dS (p·n), — ] — the dS
    // region of the new stride (ring region exists on h_state only; the
    // truncated-BPTT initial carry is 0 by the k_zero law).
    var carry: f32 = d_hstate[ssd_h_at(l, i, j)];
    var dD: f32 = ssd_ws[uni.ssd_off_dd + l * uni.n + j];
    var t = uni.chunk;
    loop {
        if t == 0u { break; }
        t = t - 1u;
        let cv = ssd_ws[cv_base + t * uni.layers * uni.ssd_p];
        let dy = ssd_ws[ssd_dy_at(t, l, j)];
        let ds = carry + cv * dy;
        ssd_ws[ssd_ds_at(t, l, i, j)] = ds;
        carry = ssd_ws[ssd_a_at(t, l, i)] * ds;
        dD = dD + dy * ssd_ws[ssd_x_at(t, l, j)];
    }
    d_hstate[ssd_h_at(l, i, j)] = carry;
    ssd_ws[uni.ssd_off_dd + l * uni.n + j] = dD;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_rowsums(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.ssd_p { return; }
    let t = lane / uni.ssd_p;
    let i = lane % uni.ssd_p;
    let l = cur[10];
    let pn = uni.ssd_p * uni.n;
    var da_row: f32 = 0.0;
    var db: f32 = 0.0;
    var dc: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        let ds = ssd_ws[ssd_ds_at(t, l, i, j)];
        let dy = select(dacts[d_stream_at(l, j)], ssd_ws[ssd_dy_at(t, l, j)], uni.ssd_p != 0u);
        var s_prev: f32 = h_state[ssd_h_at(l, i, j)];
        if t > 0u {
            s_prev = ssd_ws[ssd_s_at(t, l, i, j)];
        }
        da_row = da_row + ds * s_prev;
        db = db + ds * ssd_ws[ssd_x_at(t, l, j)];
        dc = dc + ssd_ws[ssd_s_at(t + 1u, l, i, j)] * dy;
    }
    ssd_ws[ssd_row_db_at(t, l, i)] = db;
    ssd_ws[ssd_row_dc_at(t, l, i)] = dc;
    ssd_ws[ssd_row_dap_at(t, l, i)] = da_row;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_dval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let dy = select(dacts[d_stream_at(l, j)], ssd_ws[ssd_dy_at(t, l, j)], uni.ssd_p != 0u);
    let ds_tid = layer_tid(l, 7u);
    var dx: f32 = dy * w[du(ds_tid, D_SCRATCH_OFF) + j];
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        dx = dx + ssd_ws[ssd_ds_at(t, l, i, j)] * ssd_ws[ssd_b_at(t, l, i)];
    }
    ssd_ws[ssd_row_dx_at(t, l, j)] = dx;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_proj_bc(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Per-head gate backward (memo item 1): one lane per (t, head i) turns the
    // rowsum (already staged per head by k_ssd_bwd_rowsums into rdp, with the
    // t=0 h_state correction) into the gate partial
    //   dz_{t,l,i} = ssum_{t,l,i} · a_{t,l,i}·(1−a_{t,l,i})
    // staged for k_ssd_grad_dwa (dW_a). No dzss/u-slot staging survives from
    // the scalar-gate spine.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.ssd_p { return; }
    let t = lane / uni.ssd_p;
    let i = lane % uni.ssd_p;
    let l = cur[10];
    let da = ssd_ws[ssd_row_dap_at(t, l, i)];
    let a = ssd_ws[ssd_a_at(t, l, i)];
    ssd_ws[ssd_row_dza_at(t, l, i)] = da * a * (1.0 - a);
}

@compute @workgroup_size(64)
fn k_ssd_grad_dwa(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Aggregates the per-head dz partials into dW_a. One lane per (head i,
    // x-col k) walks t descending — per lane there is one accumulation and NO
    // reassociation. The a-row w read is safe: this kernel is dispatched
    // AFTER k_ssd_bwd_gwbc (which rewrites every g[·b/·c] word but never the
    // a-rows) — the driver's ssd dispatch order is the pin.
    let lane = lid(gid);
    if lane >= uni.ssd_p * uni.n { return; }
    let i = lane / uni.n;
    let k = lane % uni.n;
    let l = cur[10];
    let ta = layer_tid(l, 3u);
    let ba = du(ta, D_SCRATCH_OFF) + i * uni.n;
    var acc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        // item-2: dW_a's input factor is the conv output x̃ (the gate's
        // input tensor), not the raw normed cache.
        acc = acc + ssd_ws[ssd_row_dza_at(t2, l, i)]
            * ssd_ws[ssd_xc_at(t2, l, k)];
    }
    g[ba + k] = acc;
}

@compute @workgroup_size(64)
fn k_ssd_grad_dba(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Aggregates per-head dz partials into d_b_ssd_a (the slot-4 bias
    // gradient): dbias_i = Σ_t dz_{t,l,i}, accumulated over the chunk in the
    // SAME descending-t order as k_ssd_grad_dwa (single per-lane accumulation,
    // no reassociation). Slot-4 rows live in g; NO x factor and no w read —
    // the gate bias gradient has no weight-column path (never feeds d_in).
    let lane = lid(gid);
    if lane >= uni.ssd_p { return; }
    let i = lane;
    let l = cur[10];
    let tba = layer_tid(l, 4u);
    let bbase = du(tba, D_SCRATCH_OFF) + i;
    var acc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        acc = acc + ssd_ws[ssd_row_dza_at(t2, l, i)];
    }
    g[bbase] = acc;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_gwbc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.ssd_p * uni.n { return; }
    let i = lane / uni.n;
    let k = lane % uni.n;
    let l = cur[10];
    let tb = layer_tid(l, 0u);
    let tc = layer_tid(l, 1u);
    let bb = du(tb, D_SCRATCH_OFF) + i * uni.n;
    let bc = du(tc, D_SCRATCH_OFF) + i * uni.n;
    var accb: f32 = 0.0;
    var accc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        let dbv = ssd_ws[ssd_row_db_at(t2, l, i)];
        let dcv = ssd_ws[ssd_row_dc_at(t2, l, i)];
        // item-2: the B/C projections consumed the conv output x̃, so their
        // weight grads carry the x̃ factor (identity-init: same numbers).
        let xv = ssd_ws[ssd_xc_at(t2, l, k)];
        accb = accb + dbv * xv;
        accc = accc + dcv * xv;
    }
    g[bb + k] = accb;
    g[bc + k] = accc;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_proj_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let lanes = uni.n * uni.n + uni.n;
    if lane >= lanes { return; }
    let l = cur[10];
    let tx = layer_tid(l, 2u);
    // b sits at slot 5 on the per-head map (slot 4 is the b_ssd_a bias)
    let bt = layer_tid(l, 5u);
    if lane < uni.n * uni.n {
        let r = lane / uni.n;
        let c = lane % uni.n;
        let bx = du(tx, D_SCRATCH_OFF) + r * uni.n + c;
        var acc: f32 = 0.0;
        var t2: u32 = uni.chunk;
        loop {
            if t2 == 0u { break; }
            t2 = t2 - 1u;
            // item-2: dW_x's input factor is the conv output x̃.
            let dxv = ssd_ws[ssd_row_dx_at(t2, l, r)];
            acc = acc + dxv * ssd_ws[ssd_xc_at(t2, l, c)];
        }
        g[bx] = acc;
        return;
    }
    let j = lane - uni.n * uni.n;
    let bb = du(bt, D_SCRATCH_OFF) + j;
    var acc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        acc = acc + ssd_ws[ssd_row_dx_at(t2, l, j)];
    }
    g[bb] = acc;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_dx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let cn = uni.chunk * uni.n;
    let l = cur[10];
    if lane < cn {
        let t = lane / uni.n;
        let k = lane % uni.n;
        let tx = layer_tid(l, 2u);
        let tb = layer_tid(l, 0u);
        let tc = layer_tid(l, 1u);
        let ta = layer_tid(l, 3u);
        let bxx = du(tx, D_SCRATCH_OFF);
        let bbb = du(tb, D_SCRATCH_OFF);
        let bcc = du(tc, D_SCRATCH_OFF);
        var d: f32 = 0.0;
        for (var j: u32 = 0u; j < uni.n; j++) {
            d = d + w[bxx + j * uni.n + k] * ssd_ws[ssd_row_dx_at(t, l, j)];
        }
        for (var i: u32 = 0u; i < uni.ssd_p; i++) {
            d = d + w[bbb + i * uni.n + k] * ssd_ws[ssd_row_db_at(t, l, i)];
            d = d + w[bcc + i * uni.n + k] * ssd_ws[ssd_row_dc_at(t, l, i)];
        }
        // item-2 RETARGET: this staging IS the dX̃ region (dxc) — the conv
        // backward k_ssd_bwd_conv consumes it (next dispatch) and re-stages
        // the conv input grad (dx_normed) into dnm for the norm consumers
        // (k_ssd_bwd_norm / k_ssd_bwd_gnorm). d_in gets NO gate term here:
        // the per-head gate backward lives in
        // its own kernels (k_ssd_bwd_proj_bc → k_ssd_grad_dwa / k_ssd_grad_dba;
        // d_b_ssd_a has no x-path into d_in). The eval-logit dz staging of the
        // scalar-gate spine is gone.
        ssd_ws[ssd_xc_dxt_at(t, l, k)] = d;
        return;
    }
    let k = lane - cn;
    if k >= uni.n { return; }
    // This arm is RETIRED on the per-head spine (it was the scalar dW_a
    // accumulation at head 0). dW_a now lives in k_ssd_grad_dwa (per head);
    // the g[a-rows] it writes land after gwbc and stay untouched here. The
    // lanes keep their dispatch budget (no-op work).
}

@compute @workgroup_size(64)
fn k_ssd_bwd_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x / 64u;
    let lane = gid.x % 64u;
    if t >= uni.chunk { return; }
    let l = cur[10];
    let inv = acts2[uni.off_a_inv + t * uni.layers + l];
    // norm_g moved to slot 6 on the stride-8 per-head map
    let ng = layer_tid(l, 6u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    var acc: f32 = 0.0;
    var j: u32 = lane;
    loop {
        if j >= uni.n { break; }
        let x = acts[uni.off_a_in + act_off(t, l, j)];
        acc = acc + ssd_ws[ssd_dnormed_at(t, l, j)] * x * w[ng_base + j];
        j = j + 64u;
    }
    ss_red[lane] = acc;
    workgroupBarrier();
    var stride: u32 = 32u;
    loop {
        if stride == 0u { break; }
        if lane < stride {
            ss_red[lane] = ss_red[lane] + ss_red[lane + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lane == 0u { red_inv = ss_red[0]; }
    workgroupBarrier();
    let ssum = red_inv;
    let inv3 = inv * inv * inv;
    j = lane;
    loop {
        if j >= uni.n { break; }
        let x = acts[uni.off_a_in + act_off(t, l, j)];
        let dn = ssd_ws[ssd_dnormed_at(t, l, j)];
        let dx = inv * w[ng_base + j] * dn - inv3 * x / f32(uni.n) * ssum;
        let dy = select(dacts[d_stream_at(l, j)], ssd_ws[ssd_dy_at(t, l, j)], uni.ssd_p != 0u);
        ssd_ws[ssd_din_at(t, l, j)] = dx + dy;
        j = j + 64u;
    }
}

@compute @workgroup_size(64)
fn k_ssd_bwd_gnorm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= 2u * uni.n { return; }
    let l = cur[10];
    if lane < uni.n {
        let j = lane;
        // norm_g moved to slot 6 on the stride-8 per-head map
        let ng = layer_tid(l, 6u);
        let ng_base = du(ng, D_SCRATCH_OFF) + j;
        var acc: f32 = 0.0;
        var t2: u32 = uni.chunk;
        loop {
            if t2 == 0u { break; }
            t2 = t2 - 1u;
            // item-2: dnm holds the conv-backward dx_normed (pre-norm ds)
            // after k_ssd_bwd_conv; the RAW x norm-grad factor x = a_in is
            // UNCHANGED (rmsnorm is un-touched by item 2).
            let x = acts[uni.off_a_in + act_off(t2, l, j)];
            acc = acc + ssd_ws[ssd_dnormed_at(t2, l, j)] * x
                * acts2[uni.off_a_inv + t2 * uni.layers + l];
        }
        g[ng_base] = acc;
        return;
    }
    let j = lane - uni.n;
    if l > 0u {
        var t2: u32 = uni.chunk;
        loop {
            if t2 == 0u { break; }
            t2 = t2 - 1u;
            ssd_ws[ssd_dy_at(t2, l - 1u, j)] = ssd_ws[ssd_din_at(t2, l, j)];
        }
        return;
    }
    let emb = misc[0];
    let base = du(emb, D_SCRATCH_OFF) + j * VOCAB;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        let xt = step_info[t2 * uni.step_words];
        g[base + xt] =
            g[base + xt] + ssd_ws[ssd_din_at(t2, 0u, j)];
    }
}

@compute @workgroup_size(64)
fn k_ssd_grad_dskip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur[10];
    let ds = layer_tid(l, 7u);
    g[du(ds, D_SCRATCH_OFF) + j] =
        g[du(ds, D_SCRATCH_OFF) + j] + ssd_ws[uni.ssd_off_dd + l * uni.n + j];
}

// ===================== item-2 conv kernels (wave B) ========================

@compute @workgroup_size(64)
fn k_ssd_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    // item-2 causal depthwise k=4 conv on the normed x (see the LAW comment
    // block above the ring helpers). One lane per (t, j). Dispatched per
    // layer right after k_scan_norm (which synced cur[4] = T₀ from uni[67]
    // on the ssd spine), BEFORE every projection/gate.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let T0 = cur[4];
    // taps: slot 8 (n×4, ALWAYS R0) — k_decode staged every row_map row,
    // including the conv slot, into the w staging.
    let tc = layer_tid(l, 8u);
    let cbase = du(tc, D_SCRATCH_OFF) + j * 4u;
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < 4u; r++) {
        // WGSL select(f, t, cond) picks t when cond is true: here cond is
        // (t >= r) — the t-branch is the IN-CHUNK acts read, the f-branch is
        // the cross-chunk ring read (with the below-global-0 zero rule).
        let src = select(
            // cond FALSE (t < r): cross-chunk ring read; global g = T0+t-r,
            // below global 0 → 0.0 (ring is zero there by construction)
            select(
                ssd_ws[ssd_ring_at(l, t - r + 3u, j)],
                0.0,
                T0 + t < r,
            ),
            // cond TRUE (t >= r): in-chunk x_normed[t-r]
            acts[uni.off_a_normed + act_off(t - r, l, j)],
            t >= r,
        );
        acc = acc + w[cbase + r] * src;
    }
    ssd_ws[ssd_xc_dxt_at(t, l, j)] = acc;
}

@compute @workgroup_size(3u * 64u)
fn k_ssd_ring_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    // item-2 ring roll (after k_ssd_commit_layer wrote S at the chunk end):
    //   new slot k (k = 0 oldest .. 2 newest) =
    //     (k + T < 3) ? old_ring[k+T] : x_normed[T-3+k]
    // for chunk length T ≥ 1 — IDENTICAL to per-token rolling (token t
    // rolls (r0,r1,r2) ← (r1,r2,x_t); composing T of those gives the
    // formula above). Below-global-0 zeros are automatic: h_state's ring
    // starts all-zero at construction and only ever appends real x's.
    let lane = lid(gid);
    if lane >= 3u * uni.n { return; }
    let k = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let T = uni.chunk;
    var nv: f32;
    if k + T < 3u {
        nv = h_state[ssd_ring_at(l, k + T, j)];
    } else {
        // x_normed[(T-3+k)] is in-chunk: T-3+k < T always
        nv = acts[uni.off_a_normed + act_off(T - 3u + k, l, j)];
    }
    h_state[ssd_ring_at(l, k, j)] = nv;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    // item-2 conv INPUT grad, purely within-chunk (chunk-truncated BPTT —
    // the engine zeroes d_hstate every step and ds_traj's initial carry is
    // 0, so NO future dX̃ carry exists; beyond-chunk dX̃ rows = 0):
    //   dx_normed[t][j] = Σ_{r=0..3} w_conv[j][r]·dX̃[t+r][j],  t+r < T
    // Reads the dX̃ staging (dxc — see ssd_xc_dxt_at) written by
    // k_ssd_bwd_dx and re-stages the pre-norm ds region (dnm) for
    // k_ssd_bwd_norm / k_ssd_bwd_gnorm.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let tc = layer_tid(l, 8u);
    let cbase = du(tc, D_SCRATCH_OFF) + j * 4u;
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < 4u; r++) {
        if t + r < uni.chunk {
            acc = acc + w[cbase + r] * ssd_ws[ssd_xc_dxt_at(t + r, l, j)];
        }
    }
    ssd_ws[ssd_dnormed_at(t, l, j)] = acc;
}
@compute @workgroup_size(64)
fn k_ssd_grad_wconv(@builtin(global_invocation_id) gid: vec3<u32>) {
    // item-2 conv WEIGHT grad accumulator (per-lane descending-t walk, same
    // style as k_ssd_grad_dwa / k_ssd_bwd_gwbc):
    //   g_wconv[j][r] = Σ_{t in-chunk} dX̃[t][j]·x_{t-r}[j]
    // IN-CHUNK pairs only: the (t, t-r) pair with t-r < T0 belongs to the
    // previous chunk's backward (which runs in whatever order the existing
    // chunk walk runs) — each pair is counted exactly once globally, and NO
    // cross-chunk carry is needed for weight grads.
    let lane = lid(gid);
    if lane >= 4u * uni.n { return; }
    let j = lane / 4u;
    let r = lane % 4u;
    let l = cur[10];
    let T0 = cur[4];
    let tc = layer_tid(l, 8u);
    let cbase = du(tc, D_SCRATCH_OFF) + j * 4u;
    var acc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        if t2 >= r {
            acc = acc + ssd_ws[ssd_xc_dxt_at(t2, l, j)]
                * acts[uni.off_a_normed + act_off(t2 - r, l, j)];
        }
        // t2 < r: source is t2 - r < 0 (BEFORE the chunk start) → belongs
        // to the PREVIOUS chunk's backward; not accumulated here.
    }
    g[cbase + r] = acc;
}

// ------------------------ end of deep.wgsl (wave B) ------------------------
