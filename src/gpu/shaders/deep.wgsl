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
    // Mamba-2/SSD scalar budget (law 10): the reserved words at indices
    // 43..64. Twelve are ssd-offset/scalar words (43, 46..56, live only on
    // the ssd spine); u[44] (per-layer state words) and u[45] (the
    // layer_tensors stride) are written on EVERY spine and read
    // unconditionally (k_zero, layer_tid); the in-struct tail pads 57..60
    // and the host's trailing uniform words 61..64 stay reserved. Growing
    // past this budget means bumping UNI_WORDS and the uniform
    // min_binding_size together.
    ssd_p: u32,       // 43: d_state p (0 off the ssd spine)
    ssd_sw: u32,      // 44: per-layer state words (n on 26/27, p·n on 28)
    ssd_slots: u32,   // 45: layer_tensors stride (6 on 26/27, 7 on 28)
    ssd_off_m: u32,   // 46: M matrix base, chunk·chunk words
    ssd_off_g: u32,   // 47: G Gram matrix base, chunk·chunk words
    ssd_off_aa: u32,  // 48: A_t prefix-product base, chunk words
    ssd_off_a: u32,   // 49: a_t cache base, chunk·layers words
    ssd_off_b: u32,   // 50: B_t cache base, chunk·layers·p words
    ssd_off_c: u32,   // 51: C_t cache base, chunk·layers·p words
    ssd_off_x: u32,   // 52: X_t cache base, chunk·layers·n words
    ssd_off_dd: u32,  // 53: dD accumulator base, layers·n words
    ssd_off_scr: u32, // 54: backward scratch base, p·n + n + 3p + 2 words
    ssd_off_s: u32,   // 55: S trajectory base, chunk·layers·p·n words
    ssd_off_dy: u32,  // 56: dY stash base, chunk·layers·n words (S-4)
    pad17: u32,
    pad18: u32,
    pad19: u32,
    pad20: u32,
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

// Per-block tensor slot map (must agree with deep_pack::DeepLayout):
//   recurrent: [0]=w_in_c [1]=w_in_g [2]=w_rec_c [3]=w_rec_g [4]=b [5]=norm_g
//   scan:      [0]=w_in_c [1]=w_in_g                          [4]=b [5]=norm_g
//   ssd:       [0]=w_ssd_b [1]=w_ssd_c [2]=w_ssd_x [3]=w_ssd_a [4]=b [5]=norm_g [6]=d_skip
// The stride is 6 on the minGRU spines and 7 on the ssd spine (d_skip).
fn layer_tid(l: u32, k: u32) -> u32 { return layer_tensors[l * uni.ssd_slots + k]; }

// -------------------------------------------------------------- ssd caches
// Per-(t,layer) ssd activation caches. The pre-gate keeps every product
// below 2^32, so u32 offsets are lawful.
fn ssd_b_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_b + (t * uni.layers + l) * uni.ssd_p + i;
}
fn ssd_c_at(t: u32, l: u32, i: u32) -> u32 {
    return uni.ssd_off_c + (t * uni.layers + l) * uni.ssd_p + i;
}
fn ssd_x_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_x + (t * uni.layers + l) * uni.n + j;
}
fn ssd_a_at(t: u32, l: u32) -> u32 {
    return uni.ssd_off_a + t * uni.layers + l;
}
// S trajectory slot k (k = 1..chunk) = the state after step k-1. Slot 0 (the
// carried-in S_0) is h_state[l], which k_ssd_commit_layer only overwrites
// AFTER the layer's reverse walk — so the trajectory needs exactly
// chunk·layers·p·n words.
fn ssd_s_at(k: u32, l: u32, i: u32, j: u32) -> u32 {
    return uni.ssd_off_s + ((k - 1u) * uni.layers + l) * uni.ssd_p * uni.n + i * uni.n + j;
}
// Backward scratch sub-bases (one packed region, p·n + n + 3p + 2 words).
fn ssd_scr_dx() -> u32 { return uni.ssd_off_scr + uni.ssd_p * uni.n; }
fn ssd_scr_db() -> u32 { return ssd_scr_dx() + uni.n; }
fn ssd_scr_dc() -> u32 { return ssd_scr_db() + uni.ssd_p; }
fn ssd_scr_dap() -> u32 { return ssd_scr_dc() + uni.ssd_p; }
fn ssd_scr_da() -> u32 { return ssd_scr_dap() + uni.ssd_p; }

// Per-(t,layer) dY stash (S-4): the ssd reverse walk needs dY_t separately
// for every t, but the shared dacts carrier has one n-vector per layer slot.
// The head seed writes slot (t, L-1) and k_ssd_stash_dy copies each k_bwd_norm
// input-gradient write into slot (t, l-1); the walk reads only this stash.
// All reads are gated on uni.ssd_p != 0, so the minGRU spines are untouched.
fn ssd_dy_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.ssd_off_dy + (t * uni.layers + l) * uni.n + j;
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
    // ssd_sw is n on the minGRU spines and p·n on the ssd spine: this is the
    // per-chunk zeroing of the carried recurrent-state gradient AND (on the
    // ssd spine) of the dD accumulator.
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

// Workgroup-shared scratch for the widened single-row kernels
// (k_rmsnorm_fwd / k_final_norm / softmax / bwd_final_norm / bwd_norm):
// one row reduction per dispatch, one 64-lane workgroup. Tree reductions
// mirror k_adam_q8's red_m/red_v pattern; red_inv relays lane 0's published
// inv to every lane (recurrent spine only: the scan head's k_scan_norm is
// untouched and the scan/ln(2) band holds — see k_scan_norm above).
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

// Widened to a 64-lane workgroup (pre-round-5: single-lane serial, the
// launch-latency bottleneck at every (t, l)): phase 1 is a strided/shared
// x² sum with the k_adam_q8-style tree reduce (max-only reductions keep
// values; the + partials here are reordered associativity-wise — lawful,
// see the k_softmax header note; the reduction is deterministic per shape
// so resume byte-identity holds), phase 2 is the same
// strided per-element store loop — identical per-element expressions, no
// RNG change (the ssd spine's k_bwd_norm input-gradient math is untouched).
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
    // Tree reduce: strides stay uniform over all 64 lanes, so every lane
    // reaches each barrier (`if lane < stride` guards only the update).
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

// Widened to 64 lanes like k_rmsnorm_fwd (same shared reduction, same
// expressions; the scan head's k_scan_final_norm keeps its own serial loop).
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

// Widened to 64 lanes (the pre-round-5 softmax was single-lane over VOCAB
// = 256, three serial passes): (a) strided max → tree max, (b) strided
// e-stores + local z sum → tree sum, (c) strided pk/jac/resid/a_resid with
// the lane whose current k == y writing the CE word. exp/log/max/clamp on
// each k are per-k pure functions and max is order-insensitive, so mx is
// bit-identical to the serial walk; the + sums (the z total and the strided
// lane partials) are REORDERED associativity-wise, which is lawful here —
// the recurrent-spine intermediates carry no host-parity pin, and the
// reduction stays deterministic for a fixed shape, so gpu_resume_identity's
// byte-identity law still bounds both halves of the resume pair identically
// (and the ssd spine's k_scan_softmax keeps its own serial walks).
@compute @workgroup_size(64)
fn k_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= 64u { return; }
    let t = cur_t();
    // (a) strided max over the logits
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
    // (b) strided exp-stores + local z sum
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
    // No second red_inv publish here: the tree's trailing barrier already
    // made ss_red[0] (the total z) visible to every lane, and reading it
    // DIRECTLY keeps the (c) CE write into red_inv race-free — a red_inv
    // read here and the (c) red_inv write would otherwise be two
    // unsynchronized same-word accesses between the same pair of barriers.
    z = ss_red[0];
    // (c) strided pk/jac/resid; the lane whose current k == y writes the CE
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
    // (c)'s stores are in flight when the loop ends; a barrier publishes
    // red_inv (written by at most one lane, k == y hits exactly one lane's
    // first iteration) and orders (c) before the lane-0 CE read.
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

// Widened to 64 lanes like k_rmsnorm_fwd: strided ssum sum → tree reduce →
// strided per-i dx/dacts/g stores with the identical expressions (the
// recurrent head's backward; no scan/ln(2) pin on this recurrent-only order).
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

// Widened to 64 lanes like k_rmsnorm_fwd: strided ssum sum → tree reduce →
// strided per-i d_in writes with the identical expressions, including the
// l==0 embedding-grad write, the l!=0 dacts write and the ssd select() line
// EXACTLY as before (this kernel is also dispatched by the ssd spine's
// reverse walk; semantics unchanged, just widened).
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
        // The incoming block-output gradient dY: on the ssd spine it is the
        // per-(t,l) stash entry (S-4); on the recurrent spine the shared
        // dacts slot, written by k_bwd_final_norm (k_scan_bwd_* never calls
        // this kernel). WGSL select evaluates BOTH operands — the dacts read
        // also executes on the ssd path, but its (stale, cross-t) value is
        // discarded; ssd_p selects the TAKEN side, so any edit that flips
        // the carrier order must re-route both spines, not just one.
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
        // draw_cursor batching (round-5): the SR draw consumption itself is
        // word-for-word unchanged (one rngd[base+j] word per element, the
        // draws_f16 predicate identical); only the cursor bump is batched —
        // cnt accumulates exactly where the per-element atomicAdd fired, and
        // the single per-row add lands the same total (integer add is
        // order-insensitive; the pre-round-5 law held one atomic per SR'd
        // element on the single hot word draw_cursor[0]).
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
                // alpha floored to 0: no dequantize path, no draw consumed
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
    // Rung-2 tail (trit rows consume NO rng draws — the alpha is the
    // deterministic Kahan mean of the nonzero magnitudes; the pre-round-5
    // kernel had no cursor bump on this rung and this rewrite keeps it
    // that way, so cnt would always be 0 here and is simply not kept).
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

// State writeback: quantizes the per-layer recurrent state into the hq code
// buffer with stochastic rounding. The per-layer state word count is
// uni.ssd_sw — n on the minGRU spines, p·n on the ssd spine — and hq_stride
// is the per-layer quantized-payload byte stride.
@compute @workgroup_size(64)
fn k_state_wb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let l = lid(gid);
    if l >= uni.layers { return; }
    if uni.state_rung == 0u { return; }
    let sw = uni.ssd_sw;
    let base_state = uni.rng_state_base + l * sw;
    // draw_cursor batching (round-5): cnt accumulates exactly where the
    // per-element atomicAdd fired; the single per-layer add at the end of
    // the lane's work lands the same total (integer add is order-insensitive).
    // No barriers here, so the early rung/layers returns stay lawful.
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

// Bit-exactness note (round-5, law 4): the (ds, dq) cache below stores the
// values the three legacy readers recomputed — k_scan_bwd_dnorm per (lane,
// j), k_scan_grads and k_scan_grad_bias per (lane, t) — from scan_ds_dq
// called with the SAME arguments (r = scan_src[2·(k·n+i)+1] with
// k = chunk-1-t, and cand/gate/hp from the emitted a_cand/a_gate/a_hprev
// acts). f32 is deterministic, so every cached word equals the value the
// recomputation produced; the downstream f32 sums are unchanged and
// bit-exactness holds (pinned by the bwd-order tests and gpu_scan_smoke).
// The cache lives in the grown ping-pong buffers' upper half, word offset
// 2·chunk·n .. 4·chunk·n, of whichever scan buffer is bound at binding 25:
// every ping-pong chain access (k_scan_coeffs/step/emit, k_scan_bwd_init,
// k_ssd_scan_init/step/emit) indexes index = 2·(t·n+i) < 2·chunk·n, so the
// two regions never collide, and uni carries no scan-buffer-size field (the
// addressing is absolute).
fn cache_ds_dq_at(t: u32, j: u32) -> u32 {
    return 2u * uni.chunk * uni.n + 2u * (t * uni.n + j);
}

// One lane per (t, i): computes the layer's (ds, dq) pair once and stages it
// into the cache half of the scan_src buffer (binding 25, current bg).
// Dispatched with the same bg_cur as k_scan_bwd_dnorm, immediately after the
// reversed scan-step chain and before dnorm (see step_chunk_scan).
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
    let ng = layer_tid(l, 5u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = acts[uni.off_a_in + act_off(t, l, i)];
        acts[uni.off_a_normed + act_off(t, l, i)] = x * inv * w[ng_base + i];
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
    // The seed read survives only for the t==0 boundary carry below
    // (d_hstate = r · (1 − gate_0)); the ds/dq chain reads went to the cache.
    let r = scan_src[2u * ((uni.chunk - 1u - t) * uni.n + i) + 1u];
    let in_c = layer_tid(l, 0u);
    let in_g = layer_tid(l, 1u);
    let ic = du(in_c, D_SCRATCH_OFF);
    let ig = du(in_g, D_SCRATCH_OFF);
    var du_i: f32 = 0.0;
    // Round-5: the per-j (ds, dq) pairs come from the k_scan_ds_dq_cache
    // staging (the values this loop recomputed per (lane, j) before — ~2·c²·n
    // redundant f32 chains removed; the cache is the same-expression product,
    // so every cached word is bit-identical to what the recompute produced).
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
    // Round-5: (ds, dq) for the lane's i come from the k_scan_ds_dq_cache
    // staging (the t-loop recomputed exactly these per (i, j) lane before —
    // ~2·n³ scan_ds_dq chain evaluations removed; same expression ⇒ the same
    // f32 words, so acc_c/acc_g keep their bit-exact per-t order, law 4).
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
    // Round-5: (ds, dq) for the lane's i from the k_scan_ds_dq_cache staging
    // (same-expression product; the per-t recompute is gone, the exact f32
    // accumulation order stays).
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

// ==================================================================== ssd
//
// The SSD/Mamba-2 spine (savefile section 28). Per layer, single head:
//   x_t = RMSNorm(u_t)·norm_g          (the shared pre-norm)
//   B_t = W_b·x_t ∈ R^p, C_t = W_c·x_t ∈ R^p
//   X_t = W_x·x_t + b ∈ R^n, a_t = sigmoid(w_a·x_t) ∈ (0,1)
//   S_{t+1} = a_t·S_t + B_t ⊗ X_t       (S ∈ R^{p×n}, row-major S[i·n+j])
//   y_t = S_{t+1}^T·C_t + D ⊙ X_t
//   u'_t = u_t + y_t
// The forward is chunk-parallel through the section-27 seam:
//   A_t = Π_{r≤t} a_r                   (prefix-scan coefficient pairs)
//   M[t,s] = Π_{r=s+1..t} a_r, M[t,t]=1 (EXACT running products per row —
//                                       NEVER A_t/A_s division: a_r can
//                                       underflow to exactly 0.0)
//   G[t,s] = dot(C_t, B_s)
//   y_t = A_t·(S_0^T·C_t) + Σ_{s≤t} M[t,s]·G[t,s]·X_s + D⊙X_t
//   S_next = A_{C-1}·S_0 + Σ_s M[C-1,s]·(B_s ⊗ X_s)
// The backward is the deep law's reverse walk t = C-1..0 with the
// recurrent-state gradient carried in d_hstate (p·n words per layer).

// B_t = W_b·x_t and C_t = W_c·x_t for every (t, i) of the current layer.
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
        let xv = acts[uni.off_a_normed + act_off(t, l, j)];
        sb = sb + w[bb + j] * xv;
        sc = sc + w[bc + j] * xv;
    }
    ssd_ws[ssd_b_at(t, l, i)] = sb;
    ssd_ws[ssd_c_at(t, l, i)] = sc;
}

// X_t = W_x·x_t + b (b = the value bias, slot 4).
@compute @workgroup_size(64)
fn k_ssd_proj_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let tx = layer_tid(l, 2u);
    let bt = layer_tid(l, 4u);
    var s: f32 = w[du(bt, D_SCRATCH_OFF) + j];
    let bx = du(tx, D_SCRATCH_OFF) + j * uni.n;
    for (var k: u32 = 0u; k < uni.n; k++) {
        s = s + w[bx + k] * acts[uni.off_a_normed + act_off(t, l, k)];
    }
    ssd_ws[ssd_x_at(t, l, j)] = s;
}

// a_t = sigmoid(w_a·x_t) — the STABLE sigmoid; no parity-tanh in the ssd
// spine.
@compute @workgroup_size(64)
fn k_ssd_proj_a(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let l = cur[10];
    let ta = layer_tid(l, 3u);
    let ba = du(ta, D_SCRATCH_OFF);
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < uni.n; k++) {
        s = s + w[ba + k] * acts[uni.off_a_normed + act_off(t, l, k)];
    }
    ssd_ws[ssd_a_at(t, l)] = sigmoid_one(s);
}

// Seed the A-scan coefficient pairs (a_t, 0): the section-27 compose law
// (a,b)∘(a',b') = (a·a', a·b'+b) with b = 0 computes exact prefix products.
@compute @workgroup_size(64)
fn k_ssd_scan_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let l = cur[10];
    scan_src[2u * t] = ssd_ws[ssd_a_at(t, l)];
    scan_src[2u * t + 1u] = 0.0;
    if t == 0u {
        cur[14] = 1u;
    }
}

// One doubling step of the A-scan (one coefficient pair per t).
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

// A_t = the scanned prefix product, staged into the per-layer A cache.
@compute @workgroup_size(64)
fn k_ssd_scan_emit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    ssd_ws[uni.ssd_off_aa + t] = scan_src[2u * t];
}

// M[t,s] = Π_{r=s+1..t} a_r, M[t,t] = 1 — EXACT running products per row
// (M[t,s-1] = M[t,s]·a_s). NEVER A_t/A_s division: a_r can underflow to
// exactly 0.0, which makes the ratio NaN while the product is finite.
@compute @workgroup_size(64)
fn k_ssd_m(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = lid(gid);
    if t >= uni.chunk { return; }
    let l = cur[10];
    let base = uni.ssd_off_m + t * uni.chunk;
    ssd_ws[base + t] = 1.0;
    var m: f32 = 1.0;
    for (var s = t; s > 0u; s = s - 1u) {
        m = m * ssd_ws[ssd_a_at(s, l)];
        ssd_ws[base + s - 1u] = m;
    }
}

// G[t,s] = dot(C_t, B_s) for s ≤ t (the C×C Gram matrix). One lane per
// (t, s) pair on the square chunk² lane map (upper-triangle lanes exit
// immediately): each active lane runs exactly one p-word dot, so the
// per-lane critical path drops from ~(c+1)·p/2 serial FMAs (the pre-round-4
// per-row walk) to exactly p. The dot keeps its sequential ascending-i
// association and operand order — every G value stays bit-identical to the
// pre-b2 kernel (resume identity and the host parity band re-pin nothing).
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

// The full S trajectory (slot k = the state after step k-1, k = 1..chunk).
// Slot 0 (the carried-in S_0) is h_state[l], which k_ssd_commit_layer only
// overwrites after the layer's reverse walk. One lane per (i,j) walks the
// recurrence sequentially — the exact per-step form, so the trajectory
// matches the host ssd_block_step op for op.
@compute @workgroup_size(64)
fn k_ssd_state_traj(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    var s: f32 = h_state[l * pn + i * uni.n + j];
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        s = ssd_ws[ssd_a_at(t, l)] * s
            + ssd_ws[ssd_b_at(t, l, i)] * ssd_ws[ssd_x_at(t, l, j)];
        ssd_ws[ssd_s_at(t + 1u, l, i, j)] = s;
    }
}

// y_t = A_t·(S_0^T·C_t) + Σ_{s≤t} M[t,s]·G[t,s]·X_s + D⊙X_t, and the
// residual hand-off u'_t = u_t + y_t (the next layer's input, or the final
// norm's input on the last layer).
@compute @workgroup_size(64)
fn k_ssd_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let pn = uni.ssd_p * uni.n;
    var carry: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        carry = carry + ssd_ws[ssd_c_at(t, l, i)] * h_state[l * pn + i * uni.n + j];
    }
    var y: f32 = ssd_ws[uni.ssd_off_aa + t] * carry;
    let mbase = uni.ssd_off_m + t * uni.chunk;
    let gbase = uni.ssd_off_g + t * uni.chunk;
    for (var s: u32 = 0u; s <= t; s++) {
        y = y + ssd_ws[mbase + s] * ssd_ws[gbase + s] * ssd_ws[ssd_x_at(s, l, j)];
    }
    let ds = layer_tid(l, 6u);
    y = y + w[du(ds, D_SCRATCH_OFF) + j] * ssd_ws[ssd_x_at(t, l, j)];
    let up = acts[uni.off_a_in + act_off(t, l, j)] + y;
    acts[uni.off_a_cell + act_off(t, l, j)] = y;
    if l + 1u < uni.layers {
        acts[uni.off_a_in + act_off(t, l + 1u, j)] = up;
    } else {
        aux[t * uni.n + j] = up;
    }
}

// Advance the forward layer cursor (the ssd forward is layer-major).
@compute @workgroup_size(1)
fn k_ssd_layer_next(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[10] = cur[10] + 1u;
}

// Commit: S_next = the FINAL slot of the per-(t,l) S trajectory — the
// sequential recurrence's end state that k_ssd_state_traj staged in
// ssd_ws[ssd_s_at(c, l, ·, ·)]. The pre-round-4 commit recomputed the chunk
// form A_{c-1}·S₀ + Σ M[c-1,s]·B⊗X from the SHARED single-chunk A/M staging
// after the whole forward loop — by then the staging held the LAST layer's
// decay factors, so every layer l < L-1 committed with another layer's A/M
// row (L=2: layer 0 off by ~1.7%; only layer L-1 was right; S-14). The
// trajectory slot is per-(t,l), rewritten per chunk before the walk, and the
// walk reads slot k (k < c) plus h_state at t == 0 — never the final slot —
// so the copy is exact, O(pn) instead of O(pn·c), and association-exact
// with the host sequential form (ssd_block_step). Dispatched AFTER the
// layer's reverse walk so h_state[l] still holds S_0 for it.
@compute @workgroup_size(64)
fn k_ssd_commit_layer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[1];
    h_state[l * pn + i * uni.n + j] = ssd_ws[ssd_s_at(uni.chunk, l, i, j)];
}

// ---------------------------------------------------------- ssd backward

// Seed dY_t for the last layer from the final-norm backward (aux holds the
// d_y values after k_scan_bwd_final_norm) — written into the per-(t,layer)
// dY stash, one slot per t (the shared dacts slot would race across t, S-4).
@compute @workgroup_size(64)
fn k_ssd_seed_dy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    ssd_ws[ssd_dy_at(t, uni.layers - 1u, j)] = aux[t * uni.n + j];
}

// Stash the input gradient k_bwd_norm just wrote for layer l-1 into the dY
// stash slot (t, l-1) (lanes = n; dispatched once per (t, l-1) walk step).
// On the ssd spine this is the incoming dY of layer l-1's reverse walk.
@compute @workgroup_size(64)
fn k_ssd_stash_dy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    ssd_ws[ssd_dy_at(t, l - 1u, j)] = dacts[d_stream_at(l - 1u, j)];
}

// Reset the reverse-walk layer cursor.
@compute @workgroup_size(1)
fn k_ssd_bwd_layer_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[10] = uni.layers - 1u;
}

// Reset the reverse-walk t cursor and load its step_info (k_bwd_norm needs
// cur_xt for the embedding gradient at l == 0). As the FIRST dispatch of
// every layer iteration this is where the layer walk re-arms the layer
// cursor (cur[1] = cur[10]) — the walk kernels read cur[1], and nothing
// between t_init calls would otherwise set it (S-5).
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

// Step the reverse-walk t cursor down by one (dispatched between iterations
// only, so cur[11] ≥ 1 always holds here).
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

// Advance the backward layer cursor after a layer's reverse walk + commit
// (cur[10] -= 1; the next layer's k_ssd_bwd_t_init re-arms cur[1] from it,
// S-5). k_set_layer_bwd is NOT dispatched on the ssd path.
@compute @workgroup_size(1)
fn k_ssd_layer_bwd_next(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[10] = cur[10] - 1u;
}

// Reverse-walk step 1 (lanes = p): dS_{t+1} = dS_carry + C_t ⊗ dY_t, then
// dS_carry ← a_t·dS_{t+1}; plus the da_t row partials, dB_t and dC_t:
//   dC_t[i] = Σ_j S_{t+1}[i,j]·dY_t[j]
//   da_t    = Σ_{i,j} dS_{t+1}[i,j]·S_t[i,j]   (row partials here)
//   dB_t[i] = Σ_j dS_{t+1}[i,j]·X_t[j]
@compute @workgroup_size(64)
fn k_ssd_bwd_dstate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.ssd_p { return; }
    let l = cur_layer();
    let t = cur_t();
    let pn = uni.ssd_p * uni.n;
    let ds_base = uni.ssd_off_scr + i * uni.n;
    let cv = ssd_ws[ssd_c_at(t, l, i)];
    let av = ssd_ws[ssd_a_at(t, l)];
    var da_row: f32 = 0.0;
    var db: f32 = 0.0;
    var dc: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        // WGSL select evaluates both operands: the dacts read also executes
        // on the ssd path but its stale value is discarded (see k_bwd_norm).
        let dy = select(dacts[d_stream_at(l, j)], ssd_ws[ssd_dy_at(t, l, j)], uni.ssd_p != 0u);
        let ds = d_hstate[l * pn + i * uni.n + j] + cv * dy;
        ssd_ws[ds_base + j] = ds;
        var s_prev: f32 = h_state[l * pn + i * uni.n + j];
        if t > 0u {
            s_prev = ssd_ws[ssd_s_at(t, l, i, j)];
        }
        da_row = da_row + ds * s_prev;
        db = db + ds * ssd_ws[ssd_x_at(t, l, j)];
        dc = dc + ssd_ws[ssd_s_at(t + 1u, l, i, j)] * dy;
        d_hstate[l * pn + i * uni.n + j] = av * ds;
    }
    ssd_ws[ssd_scr_dap() + i] = da_row;
    ssd_ws[ssd_scr_db() + i] = db;
    ssd_ws[ssd_scr_dc() + i] = dc;
}

// Reverse-walk step 2 (lanes = n): dX_t[j] = dY_t[j]·D[j] +
// Σ_i dS_{t+1}[i,j]·B_t[i], and the dD accumulation dD[j] += dY_t[j]·X_t[j].
@compute @workgroup_size(64)
fn k_ssd_bwd_dval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    // The dacts side of the select evaluates-but-discards on the ssd path
    // (see k_bwd_norm's note on the two-carrier select).
    let dy = select(dacts[d_stream_at(l, j)], ssd_ws[ssd_dy_at(t, l, j)], uni.ssd_p != 0u);
    let ds_tid = layer_tid(l, 6u);
    var dx: f32 = dy * w[du(ds_tid, D_SCRATCH_OFF) + j];
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        dx = dx + ssd_ws[uni.ssd_off_scr + i * uni.n + j] * ssd_ws[ssd_b_at(t, l, i)];
    }
    ssd_ws[ssd_scr_dx() + j] = dx;
    ssd_ws[uni.ssd_off_dd + l * uni.n + j] =
        ssd_ws[uni.ssd_off_dd + l * uni.n + j] + dy * ssd_ws[ssd_x_at(t, l, j)];
}

// Reverse-walk step 3 (lanes = p): dW_b[i,k] += dB_t[i]·x_t[k] and
// dW_c[i,k] += dC_t[i]·x_t[k]; lane 0 also reduces da_t and folds the
// sigmoid derivative dz_t = da_t·a_t·(1-a_t).
@compute @workgroup_size(64)
fn k_ssd_bwd_proj_bc(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = lid(gid);
    if i >= uni.ssd_p { return; }
    let l = cur_layer();
    let t = cur_t();
    let tb = layer_tid(l, 0u);
    let tc = layer_tid(l, 1u);
    let bb = du(tb, D_SCRATCH_OFF) + i * uni.n;
    let bc = du(tc, D_SCRATCH_OFF) + i * uni.n;
    let dbv = ssd_ws[ssd_scr_db() + i];
    let dcv = ssd_ws[ssd_scr_dc() + i];
    for (var k: u32 = 0u; k < uni.n; k++) {
        let xv = acts[uni.off_a_normed + act_off(t, l, k)];
        g[bb + k] = g[bb + k] + dbv * xv;
        g[bc + k] = g[bc + k] + dcv * xv;
    }
    if i == 0u {
        var da: f32 = 0.0;
        for (var r: u32 = 0u; r < uni.ssd_p; r++) {
            da = da + ssd_ws[ssd_scr_dap() + r];
        }
        let a = ssd_ws[ssd_a_at(t, l)];
        ssd_ws[ssd_scr_da()] = da;
        ssd_ws[ssd_scr_da() + 1u] = da * a * (1.0 - a);
    }
}

// Reverse-walk step 4 (lanes = n): dW_x[j,k] += dX_t[j]·x_t[k] and
// db[j] += dX_t[j] (the value bias).
@compute @workgroup_size(64)
fn k_ssd_bwd_proj_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    let tx = layer_tid(l, 2u);
    let bt = layer_tid(l, 4u);
    let bx = du(tx, D_SCRATCH_OFF) + j * uni.n;
    let dxv = ssd_ws[ssd_scr_dx() + j];
    for (var k: u32 = 0u; k < uni.n; k++) {
        g[bx + k] = g[bx + k] + dxv * acts[uni.off_a_normed + act_off(t, l, k)];
    }
    g[du(bt, D_SCRATCH_OFF) + j] = g[du(bt, D_SCRATCH_OFF) + j] + dxv;
}

// Reverse-walk step 5 (lanes = n): the norm-path input gradient
//   dx_t[k] = Σ_j W_x[j,k]·dX_t[j] + Σ_i W_b[i,k]·dB_t[i]
//           + Σ_i W_c[i,k]·dC_t[i] + w_a[k]·dz_t
// plus dW_a[k] += dz_t·x_t[k]. The result lands in dacts[off_d_normed] for
// the shared k_bwd_norm.
@compute @workgroup_size(64)
fn k_ssd_bwd_dx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = lid(gid);
    if k >= uni.n { return; }
    let l = cur_layer();
    let t = cur_t();
    let tx = layer_tid(l, 2u);
    let tb = layer_tid(l, 0u);
    let tc = layer_tid(l, 1u);
    let ta = layer_tid(l, 3u);
    let bxx = du(tx, D_SCRATCH_OFF);
    let bbb = du(tb, D_SCRATCH_OFF);
    let bcc = du(tc, D_SCRATCH_OFF);
    var d: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        d = d + w[bxx + j * uni.n + k] * ssd_ws[ssd_scr_dx() + j];
    }
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        d = d + w[bbb + i * uni.n + k] * ssd_ws[ssd_scr_db() + i];
        d = d + w[bcc + i * uni.n + k] * ssd_ws[ssd_scr_dc() + i];
    }
    let dz = ssd_ws[ssd_scr_da() + 1u];
    d = d + w[du(ta, D_SCRATCH_OFF) + k] * dz;
    g[du(ta, D_SCRATCH_OFF) + k] =
        g[du(ta, D_SCRATCH_OFF) + k] + dz * acts[uni.off_a_normed + act_off(t, l, k)];
    dacts[uni.off_d_normed + k] = d;
}

// After the layer's reverse walk: fold the accumulated dD into the d_skip
// gradient (lanes = n).
@compute @workgroup_size(64)
fn k_ssd_grad_dskip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.n { return; }
    let l = cur_layer();
    let ds = layer_tid(l, 6u);
    g[du(ds, D_SCRATCH_OFF) + j] =
        g[du(ds, D_SCRATCH_OFF) + j] + ssd_ws[uni.ssd_off_dd + l * uni.n + j];
}
