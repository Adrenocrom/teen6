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
    ssd_off_rdb: u32, // 57: G3 db staging base, chunk·layers·p words
    ssd_off_rdc: u32, // 58: G3 dc staging base, chunk·layers·p words
    ssd_off_rdp: u32, // 59: G3 dap staging base, chunk·layers·p words
    ssd_off_ds: u32,  // 60: G3 ds-traj base, chunk·layers·p·n words
    ssd_off_rdx: u32, // 61: G3 per-t dx staging base, chunk·layers·n words
    ssd_off_dzss: u32, // 62: G3 per-t (dz, ssum) pairs base, 2·chunk·layers words
    ssd_off_dnm: u32, // 63: G3 per-t dnormed staging base, chunk·layers·n words
    ssd_off_din: u32, // 64: G3 per-t d_in staging base, chunk·layers·n words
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
fn ssd_a_at(t: u32, l: u32) -> u32 {
    return uni.ssd_off_a + t * uni.layers + l;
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
    // G3: per-t staged dS values (the elementwise-in-(i,j) recurrence
    // outputs); same layout as the S trajectory but slots 0..chunk-1. The
    // S-trajectory carry slot (chunk) is NEVER touched by backward.
    return uni.ssd_off_ds + (t * uni.layers + l) * uni.ssd_p * uni.n + i * uni.n + j;
}

fn ssd_dz_at(t: u32, l: u32, idx: u32) -> u32 {
    // G3: staged per-t (dz, norm-ssum) pairs — 2 words per (t,l).
    return uni.ssd_off_dzss + 2u * (t * uni.layers + l) + idx;
}

fn ssd_dnormed_at(t: u32, l: u32, j: u32) -> u32 {
    // G3: staged per-t dnormed (the k_ssd_bwd_dx output, read by the
    // chunk-parallel k_bwd_norm work-alike).
    return uni.ssd_off_dnm + (t * uni.layers + l) * uni.n + j;
}

fn ssd_din_at(t: u32, l: u32, j: u32) -> u32 {
    // G3: staged per-t d_in (the k_bwd_norm work-alike output; the
    // cross-layer dy carrier) — read/written by that kernel's walk lanes.
    return uni.ssd_off_din + (t * uni.layers + l) * uni.n + j;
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
        let xv = acts[uni.off_a_normed + act_off(t, l, j)];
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
    let bt = layer_tid(l, 4u);
    var s: f32 = w[du(bt, D_SCRATCH_OFF) + j];
    let bx = du(tx, D_SCRATCH_OFF) + j * uni.n;
    for (var k: u32 = 0u; k < uni.n; k++) {
        s = s + w[bx + k] * acts[uni.off_a_normed + act_off(t, l, k)];
    }
    ssd_ws[ssd_x_at(t, l, j)] = s;
}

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
    var s: f32 = h_state[l * pn + i * uni.n + j];
    for (var t: u32 = 0u; t < uni.chunk; t++) {
        s = ssd_ws[ssd_a_at(t, l)] * s
            + ssd_ws[ssd_b_at(t, l, i)] * ssd_ws[ssd_x_at(t, l, j)];
        ssd_ws[ssd_s_at(t + 1u, l, i, j)] = s;
    }
}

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

@compute @workgroup_size(1)
fn k_ssd_layer_next(@builtin(global_invocation_id) gid: vec3<u32>) {
    if lid(gid) != 0u { return; }
    cur[10] = cur[10] + 1u;
}

@compute @workgroup_size(64)
fn k_ssd_commit_layer(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    // G3: the serial backward per-t cursor (cur[1] = cur[10] set by
    // k_ssd_bwd_t_init) is gone; commit reads cur[10] (the backward layer
    // cursor) directly. Same value, same chunk math (state carry slot c of
    // the S trajectory is preserved, as before).
    let l = cur[10];
    h_state[l * pn + i * uni.n + j] = ssd_ws[ssd_s_at(uni.chunk, l, i, j)];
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
    // G3 hatch (bit-exactness law (1)): the serial state-gradient recurrence
    // dS_t = dS_{t+1} + C_t ⊙ dY_t (then d_hstate ← a_t⊙dS_t) is a LINEAR
    // recurrence per (i,j) lane over DESCENDING t. One launch per layer walks
    // t = chunk-1 → 0 in registers, reproducing the serial per-t kernel's
    // exact fp32 nesting, op order and d_hstate start value (K_zero's 0.0):
    //   lane lane(i,j): ds = carry + cv(t)·dy  → stage → ds *= a_t (a_t cache
    //   untouched) → next iteration. All inputs (dy stash, C_t cache, a_t
    //   cache, S trajectory incl. the never-written slot 0 → h_state) are
    //   forward-pass values, identical reads at every t — the walk sees
    //   exactly the serial values in exactly the serial order.
    // The dD cross-t SUM (Σ_t dy·X_t, descending-t, in-place per word, from
    // the K_zero zero) is a cross-t accumulator: per-lane walk reading the
    // PRE-chunk word then replaying the serial chain is association-identical.
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let cv_base = uni.ssd_off_c + l * uni.ssd_p + i;
    var carry: f32 = d_hstate[l * pn + i * uni.n + j];
    var dD: f32 = ssd_ws[uni.ssd_off_dd + l * uni.n + j];
    var t = uni.chunk;
    loop {
        if t == 0u { break; }
        t = t - 1u;
        let cv = ssd_ws[cv_base + t * uni.layers * uni.ssd_p];
        let dy = ssd_ws[ssd_dy_at(t, l, j)];
        let ds = carry + cv * dy;
        ssd_ws[ssd_ds_at(t, l, i, j)] = ds;
        carry = ssd_ws[ssd_a_at(t, l)] * ds;
        dD = dD + dy * ssd_ws[ssd_x_at(t, l, j)];
    }
    // G3: the serial walk's final d_hstate slot value is the carry register
    // at t=0 for EVERY (i,j) lane — rewritten here (same value, one write).
    d_hstate[l * pn + i * uni.n + j] = carry;
    ssd_ws[uni.ssd_off_dd + l * uni.n + j] = dD;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_rowsums(@builtin(global_invocation_id) gid: vec3<u32>) {
    // G3: the three per-(t,i) row sums (dap, db, dc) of the serial dstate
    // kernel are pure intra-t sums over j — outputs are functions of lane-
    // local data at (t, l, i) plus read-only forward-pass staging — so they
    // are trivially chunk-parallel (bit-exactness law (3c)): identical op
    // order per (t,i), summed over j bottom-up as in the serial kernel.
    // dS reads use the G3 ds-traj; the S trajectory (and its carry slot) is
    // read-only here. dY: stash slots (l>0) are pre-written by the layer's
    // grad-norm walk; the L-1 layer reads dacts[d_stream(l-1)] directly, as
    // the serial kernel's `select` did.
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
        var s_prev: f32 = h_state[l * pn + i * uni.n + j];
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
    // G3: pure per-(t,j) elementwise stage (bit-exactness law (3c)). The
    // dD cross-t sum moved into the ds-traj walk (association-identical);
    // dx is staged per t (row-dx) for the g-chain kernels.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let dy = select(dacts[d_stream_at(l, j)], ssd_ws[ssd_dy_at(t, l, j)], uni.ssd_p != 0u);
    let ds_tid = layer_tid(l, 6u);
    var dx: f32 = dy * w[du(ds_tid, D_SCRATCH_OFF) + j];
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        dx = dx + ssd_ws[ssd_ds_at(t, l, i, j)] * ssd_ws[ssd_b_at(t, l, i)];
    }
    ssd_ws[ssd_row_dx_at(t, l, j)] = dx;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_proj_bc(@builtin(global_invocation_id) gid: vec3<u32>) {
    // G3: chunk-parallel dz staging — the serial proj_bc `i == 0u` block per
    // t (the law-checked p-lane dap sum, r ASCENDING 0..p, exactly the
    // serial association; the p-lane lanes are now per (t,i) but the inner
    // sum is UNCHANGED) — law (3c): outputs are functions of lane-local
    // data at (t, l). The Wb/Wc g-word chains live in k_ssd_bwd_proj_x.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.ssd_p { return; }
    let t = lane / uni.ssd_p;
    let i = lane % uni.ssd_p;
    let l = cur[10];
    if i != 0u { return; }
    var da: f32 = 0.0;
    for (var r: u32 = 0u; r < uni.ssd_p; r++) {
        da = da + ssd_ws[ssd_row_dap_at(t, l, r)];
    }
    let a = ssd_ws[ssd_a_at(t, l)];
    ssd_ws[ssd_dz_at(t, l, 0u)] = da * a * (1.0 - a);
    ssd_ws[ssd_dz_at(t, l, 1u)] = da;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_gwbc(@builtin(global_invocation_id) gid: vec3<u32>) {
    // G3: one lane per in-use g-word (row i < p, col k of Wb and of Wc),
    // each walking the FULL descending-t chain for its word (association-
    // identical to the serial per-t adds — law (2); starts at the pre-chunk
    // g value, which is k_zero's 0.0).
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
        let xv = acts[uni.off_a_normed + act_off(t2, l, k)];
        accb = accb + dbv * xv;
        accc = accc + dcv * xv;
    }
    g[bb + k] = accb;
    g[bc + k] = accc;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_proj_x(@builtin(global_invocation_id) gid: vec3<u32>) {
    // G3: one lane per in-use g-word, each walking its own DESCENDING-t
    // chain (association-identical to the serial per-t adds — law (2)):
    //   (a) lanes [0, n²): word (r, c) — g[Wx_row_r + c]: the serial per-t
    //       row-r walk adds row_dx[t,r]·normed[t,c], r fixed per row, c
    //       = 0..n-1; the word's chain is the descending-t replay of its own
    //       terms (one add per t, serial t-order).
    //   (b) lanes [n², n²+n): the bias words g[b_bias + j].
    let lane = lid(gid);
    let lanes = uni.n * uni.n + uni.n;
    if lane >= lanes { return; }
    let l = cur[10];
    let tx = layer_tid(l, 2u);
    let bt = layer_tid(l, 4u);
    if lane < uni.n * uni.n {
        let r = lane / uni.n;
        let c = lane % uni.n;
        let bx = du(tx, D_SCRATCH_OFF) + r * uni.n + c;
        var acc: f32 = 0.0;
        var t2: u32 = uni.chunk;
        loop {
            if t2 == 0u { break; }
            t2 = t2 - 1u;
            let dxv = ssd_ws[ssd_row_dx_at(t2, l, r)];
            acc = acc + dxv * acts[uni.off_a_normed + act_off(t2, l, c)];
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
    // G3, two lane families (no barrier needed — disjoint targets):
    //  (a) lanes [0, c·n): per-(t,k) dnormed staging — the serial
    //      k_ssd_bwd_dx body VERBATIM per (t,k) (dxv/dbv/dcv/dz now read from
    //      the G3 stagings; intra-t sums keep the serial j/i order), a pure
    //      function of staged per-t values (law (3c)).
    //  (b) lanes [c·n, c·n + n): the W_a g-word chains — descending-t
    //      replay on the pre-chunk g word (k_zero 0.0), one add per t in
    //      serial t-order (association identical to the serial per-t adds).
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
        let dz = ssd_ws[ssd_dz_at(t, l, 0u)];
        d = d + w[du(ta, D_SCRATCH_OFF) + k] * dz;
        ssd_ws[ssd_dnormed_at(t, l, k)] = d;
        return;
    }
    let k = lane - cn;
    if k >= uni.n { return; }
    let ba = du(layer_tid(l, 3u), D_SCRATCH_OFF) + k;
    var acc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        let dz = ssd_ws[ssd_dz_at(t2, l, 0u)];
        acc = acc + dz * acts[uni.off_a_normed + act_off(t2, l, k)];
    }
    g[ba] = acc;
}

@compute @workgroup_size(64)
fn k_ssd_bwd_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    // G3: the serial k_bwd_norm's per-t body (SS tree + the dx/d_in math),
    // one 64-lane workgroup per t (the tree replication is geometry-
    // identical: lane-strided acc over j, stride-32..1 tree). dnormed reads
    // the G3 per-t staging (k_ssd_bwd_dx family (a)); d_in + the
    // (elementwise) ng-grad input terms are staged for the word-chain
    // kernel k_ssd_bwd_gnorm. NO cross-t sum lives here (the serial's
    // per-t ng/embed adds are cross-t per-word sums → they are the gnorm
    // chains; the l>0 dacts write was an ASSIGNMENT — last write t=0 —
    // not a sum; the serial dacts[l-1] slot was dead on the ssd spine,
    // so no dacts write happens at all; see the dy_stash law in
    // k_ssd_bwd_gnorm).
    let t = gid.x / 64u;
    let lane = gid.x % 64u;
    if t >= uni.chunk { return; }
    let l = cur[10];
    let inv = acts2[uni.off_a_inv + t * uni.layers + l];
    let ng = layer_tid(l, 5u);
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
    // G3: one lane per g-word family (association-identical to the serial
    // per-t adds — law (2); the serial's per-t `g += term` walks had, per
    // word, exactly c terms in descending-t order on the k_zero 0.0 start):
    //   (a) lanes [0, n): the w_norm_g words g[ng_base + j] — terms
    //       dnormed[t,j]·x[t,j]·inv[t].
    //   (b) lanes [n, 2n) at l > 0: the dY stash copies dy[t,l-1,j] =
    //       d_in[t,l,j] (elementwise per (t,j) — the serial k_ssd_stash_dy
    //       read of the just-written dacts slot, staged here; one lane per
    //       (t,j) is law (3c)).
    //   (c) lanes [n, 2n) at l == 0: the embedding g-word chains — for row
    //       j, the serial walked g[emb + j·VOC + x_t] += d_in_t with x_t =
    //       step_info[t]·; repeated x_t words accumulate their terms in the
    //       same descending-t order inside one lane's chain (each lane's
    //       word set is disjoint: j·VOC offset).
    // Family (b)/(c) are mutually exclusive per layer (same lanes).
    let lane = lid(gid);
    if lane >= 2u * uni.n { return; }
    let l = cur[10];
    if lane < uni.n {
        let j = lane;
        let ng = layer_tid(l, 5u);
        let ng_base = du(ng, D_SCRATCH_OFF) + j;
        var acc: f32 = 0.0;
        var t2: u32 = uni.chunk;
        loop {
            if t2 == 0u { break; }
            t2 = t2 - 1u;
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
    // G3: the serial backward per-t cursor (cur[1], set by k_ssd_bwd_t_init)
    // is gone; cur[10] (the backward layer cursor) holds the same current
    // layer index at this point in the chunk build.
    let l = cur[10];
    let ds = layer_tid(l, 6u);
    g[du(ds, D_SCRATCH_OFF) + j] =
        g[du(ds, D_SCRATCH_OFF) + j] + ssd_ws[uni.ssd_off_dd + l * uni.n + j];
}
