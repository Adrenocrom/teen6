// deep.wgsl — the deep pre-RMSNorm residual minGRU stack (more_depth.md).
//
// Concatenated AFTER codec_lib.wgsl. One module, descriptor-driven tensors:
// every parameter tensor (embedding, per-block matrices/bias/norm, final norm,
// output head/bias) has a 16-word descriptor in `desc`; `row_map` maps a global
// row lane to (tensor, row). The same kernels serve every rung, which is what
// makes the mixed-rung law (embedding/head/norms R0, middle R1) a layout
// property rather than a separate code path.
//
// Training is chunked BPTT: `chunk` bytes are forwarded with activations saved
// per (t, layer), then backpropagated in reverse with the recurrent-state
// gradient carried across the chunk, then ONE Adam update + SR writeback runs.
// chunk == 1 is the online limit.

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
    off_cand: u32,
    off_gate: u32,
    off_cell: u32,
    off_hprev: u32,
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
    state_words: u32,
    hq_stride: u32,
    rng_state_base: u32,
    step_words: u32,
    desc_words: u32,
    one_m_b1: u32,
    one_m_b2: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
    pad4: u32,
    pad5: u32,
    pad6: u32,
    pad7: u32,
    pad8: u32,
    pad9: u32,
    pad10: u32,
    pad11: u32,
    pad12: u32,
    pad13: u32,
    pad14: u32,
    pad15: u32,
    pad16: u32,
    pad17: u32,
    pad18: u32,
}

@group(0) @binding(0)  var<storage, read_write> codes: array<u32>;
@group(0) @binding(1)  var<storage, read_write> alpha: array<u32>;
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
@group(0) @binding(21) var<storage, read_write> hq: array<u32>;
@group(0) @binding(22) var<storage, read_write> param_lr: array<u32>;
@group(0) @binding(23) var<uniform> uni: Uni;

const VOCAB: u32 = 256u;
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

fn layer_tid(l: u32, k: u32) -> u32 { return layer_tensors[l * 6u + k]; }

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
    return word_byte(alpha[bytepos / 4u], bytepos & 3u);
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
    let w = alpha[idx / 4u];
    let lane = idx & 3u;
    alpha[idx / 4u] = (w & ~(0xFFu << (lane * 8u))) | (b << (lane * 8u));
}

// ---------------------------------------------------------------------------
// Step/layer cursors. One submit runs the whole chunk; these tiny kernels
// advance the (t, layer) counters so no per-dispatch host uniform writes are
// needed.
// ---------------------------------------------------------------------------
@compute @workgroup_size(1)
fn k_init_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    cur[0] = 0u;
    cur[10] = 0u;
    cur[11] = 0u;
}

@compute @workgroup_size(1)
fn k_init_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    cur[0] = uni.chunk - 1u;
    cur[10] = uni.layers - 1u;
    cur[11] = uni.chunk - 1u;
}

@compute @workgroup_size(1)
fn k_set_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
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
    if gid.x != 0u { return; }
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
    if gid.x != 0u { return; }
    cur[1] = cur[10];
    cur[10] = cur[10] + 1u;
}

@compute @workgroup_size(1)
fn k_set_layer_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    cur[1] = cur[10];
    cur[10] = cur[10] - 1u;
}

// ---------------------------------------------------------------------------
// Zeroing + decode.
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn k_zero(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i < uni.param_count {
        g[i] = 0.0;
    }
    if i < uni.layers * uni.n {
        d_hstate[i] = 0.0;
    }
    if i == 0u {
        atomicStore(&draw_cursor[0], 0u);
    }
}

@compute @workgroup_size(64)
fn k_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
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

// ---------------------------------------------------------------------------
// Forward.
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn k_embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= uni.n { return; }
    let tid = misc[0];
    let base = du(tid, D_SCRATCH_OFF);
    let v = w[base + i * VOCAB + cur_xt()];
    scratch[uni.off_stream + i] = v;
    acts[uni.off_a_in + act_off(cur_t(), 0u, i)] = v;
}

@compute @workgroup_size(1)
fn k_rmsnorm_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let l = cur_layer();
    let t = cur_t();
    var ss: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = scratch[uni.off_stream + i];
        ss = ss + x * x;
    }
    let inv = 1.0 / sqrt(ss / f32(uni.n) + bitcast<f32>(uni.eps));
    acts2[uni.off_a_inv + t * uni.layers + l] = inv;
    let ng = layer_tid(l, 5u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    for (var i: u32 = 0u; i < uni.n; i++) {
        let gv = w[ng_base + i];
        let nv = scratch[uni.off_stream + i] * inv * gv;
        scratch[uni.off_normed + i] = nv;
        acts[uni.off_a_normed + act_off(t, l, i)] = nv;
        acts[uni.off_a_in + act_off(t, l, i)] = scratch[uni.off_stream + i];
    }
}

@compute @workgroup_size(64)
fn k_cell_fwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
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
        let hv = h_state[l * uni.n + j];
        s = s + w[rc + i * uni.n + j] * hv;
        ga = ga + w[rg + i * uni.n + j] * hv;
    }
    let cand = parity_tanh_one(bitcast<f32>(uni.gamma) * s);
    let gate = sigmoid_one(ga);
    let hp = h_state[l * uni.n + i];
    let cell = (1.0 - gate) * hp + gate * cand;
    h_state[l * uni.n + i] = cell;
    scratch[uni.off_stream + i] = scratch[uni.off_stream + i] + cell;
    acts[uni.off_a_cand + act_off(t, l, i)] = cand;
    acts[uni.off_a_gate + act_off(t, l, i)] = gate;
    acts[uni.off_a_cell + act_off(t, l, i)] = cell;
    acts[uni.off_a_hprev + act_off(t, l, i)] = hp;
}

@compute @workgroup_size(1)
fn k_final_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let t = cur_t();
    var ss: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = scratch[uni.off_stream + i];
        ss = ss + x * x;
    }
    let inv = 1.0 / sqrt(ss / f32(uni.n) + bitcast<f32>(uni.eps));
    acts2[uni.off_a_final_inv + t] = inv;
    let ng = misc[1];
    let ng_base = du(ng, D_SCRATCH_OFF);
    for (var i: u32 = 0u; i < uni.n; i++) {
        let nv = scratch[uni.off_stream + i] * inv * w[ng_base + i];
        scratch[uni.off_final_normed + i] = nv;
        acts2[uni.off_a_final_normed + t * uni.n + i] = nv;
    }
}

@compute @workgroup_size(64)
fn k_logits(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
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

@compute @workgroup_size(1)
fn k_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let t = cur_t();
    var mx: f32 = out_buf[uni.off_logits];
    for (var k: u32 = 1u; k < VOCAB; k++) {
        mx = max(mx, out_buf[uni.off_logits + k]);
    }
    var z: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
        let e = exp(out_buf[uni.off_logits + k] - mx);
        out_buf[uni.off_p + k] = e;
        z = z + e;
    }
    let y = cur_xt1();
    var ce: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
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
            ce = -log(max(pk, 1.17549435e-38));
        }
    }
    out_buf[uni.off_ce + t] = ce;
}

// ---------------------------------------------------------------------------
// Backward.
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn k_load_bwd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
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
    let k = gid.x;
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

@compute @workgroup_size(1)
fn k_bwd_final_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let t = cur_t();
    let l = uni.layers - 1u;
    let inv = acts2[uni.off_a_final_inv + t];
    let ng = misc[1];
    let ng_base = du(ng, D_SCRATCH_OFF);
    var ssum: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        let x = acts[uni.off_a_in + act_off(t, l, j)] + acts[uni.off_a_cell + act_off(t, l, j)];
        ssum = ssum + scratch[uni.off_d_final + j] * x * w[ng_base + j];
    }
    let inv3 = inv * inv * inv;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = acts[uni.off_a_in + act_off(t, l, i)] + acts[uni.off_a_cell + act_off(t, l, i)];
        let dx = inv * w[ng_base + i] * scratch[uni.off_d_final + i]
            - inv3 * x / f32(uni.n) * ssum;
        dacts[d_stream_at(l, i)] = dx;
        g[ng_base + i] = g[ng_base + i] + scratch[uni.off_d_final + i] * x * inv;
    }
}

@compute @workgroup_size(64)
fn k_bwd_cell(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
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
    let i = gid.x;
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
    let j = gid.x;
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
    let j = gid.x;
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

@compute @workgroup_size(1)
fn k_bwd_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let l = cur_layer();
    let t = cur_t();
    let inv = acts2[uni.off_a_inv + t * uni.layers + l];
    let ng = layer_tid(l, 5u);
    let ng_base = du(ng, D_SCRATCH_OFF);
    var ssum: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        let x = acts[uni.off_a_in + act_off(t, l, j)];
        ssum = ssum + dacts[uni.off_d_normed + j] * x * w[ng_base + j];
    }
    let inv3 = inv * inv * inv;
    for (var i: u32 = 0u; i < uni.n; i++) {
        let x = acts[uni.off_a_in + act_off(t, l, i)];
        let dx = inv * w[ng_base + i] * dacts[uni.off_d_normed + i]
            - inv3 * x / f32(uni.n) * ssum;
        let d_in = dx + dacts[d_stream_at(l, i)];
        g[ng_base + i] = g[ng_base + i] + dacts[uni.off_d_normed + i] * x * inv;
        if l == 0u {
            let emb = misc[0];
            let ebase = du(emb, D_SCRATCH_OFF) + i * VOCAB + cur_xt();
            g[ebase] = g[ebase] + d_in;
        } else {
            dacts[d_stream_at(l - 1u, i)] = d_in;
        }
    }
}

// ---------------------------------------------------------------------------
// Adam + writeback.
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn k_adam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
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
fn k_writeback(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let total_rows = arrayLength(&row_map) / 2u;
    if row >= total_rows { return; }
    let tid = row_map[2u * row];
    let r = row_map[2u * row + 1u];
    let cols = du(tid, D_COLS);
    let rung = du(tid, D_RUNG);
    let base = du(tid, D_SCRATCH_OFF) + r * cols;
    if rung == 0u {
        for (var j: u32 = 0u; j < cols; j++) {
            let wv = w[base + j];
            let bits = bitcast<u32>(wv);
            let draw = rngd[base + j];
            if draws_f16(bits) {
                atomicAdd(&draw_cursor[0], 1u);
            }
            let code = sr_decompose_f32(bits, draw) & 0xFFFFu;
            store_code_f16(tid, r, j, code);
        }
        return;
    }
    if rung == 1u {
        let nslab = du(tid, D_NSLAB);
        let slab = du(tid, D_SLAB);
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
                    atomicAdd(&draw_cursor[0], 1u);
                    var up: i32 = 0;
                    if f32(draw >> 8) * 5.960464477539063e-08 < frac { up = 1; }
                    var cc = i32(nn) + up;
                    if cc > 127 { cc = 127; }
                    if cc < -127 { cc = -127; }
                    set_code_i8_trit(tid, r, j, cc);
                }
            }
        }
        return;
    }
    // R2: deterministic ternary (D-twn), zero draws.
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
    let l = gid.x;
    if l >= uni.layers { return; }
    if uni.state_rung == 0u { return; }
    let n = uni.n;
    let base_state = uni.rng_state_base + l * n;
    if uni.state_rung == 1u {
        for (var i: u32 = 0u; i < n; i++) {
            let v = h_state[l * n + i];
            let bits = bitcast<u32>(v);
            let draw = rngd[base_state + i];
            if draws_f16(bits) {
                atomicAdd(&draw_cursor[0], 1u);
            }
            let code = sr_decompose_f32(bits, draw) & 0xFFFFu;
            let byteoff = l * uni.hq_stride + 2u * i;
            let widx = byteoff / 4u;
            let word = hq[widx];
            if ((byteoff / 2u) & 1u) == 0u {
                hq[widx] = (word & 0xFFFF0000u) | code;
            } else {
                hq[widx] = (word & 0xFFFFu) | (code << 16u);
            }
        }
        return;
    }
    // int8 state: per-64 slab e4m3 alpha + SR codes, alpha tail after codes.
    let ns = (n + 63u) / 64u;
    for (var s: u32 = 0u; s < ns; s++) {
        let lo = s * 64u;
        let hi = min(lo + 64u, n);
        var mx: f32 = 0.0;
        for (var k = lo; k < hi; k++) {
            mx = max(mx, abs(h_state[l * n + k]));
        }
        var a_enc = e4m3_encode_byte(bitcast<u32>(mx / 127.0));
        if a_enc == 0u && mx > 0.0 {
            a_enc = 1u;
        }
        let af = bitcast<f32>(e4m3_decode_byte(a_enc));
        let ab = l * uni.hq_stride + n + s;
        let aw = hq[ab / 4u];
        let ash = (ab & 3u) * 8u;
        hq[ab / 4u] = (aw & ~(0xFFu << ash)) | (a_enc << ash);
        for (var k = lo; k < hi; k++) {
            var c: i32 = 0;
            if af != 0.0 {
                let v = h_state[l * n + k];
                let q = v / af;
                let nn = floor(q);
                var frac = q - nn;
                if frac < 0.0 { frac = 0.0; }
                if frac > 0.9999999 { frac = 0.9999999; }
                let draw = rngd[base_state + k];
                atomicAdd(&draw_cursor[0], 1u);
                var up: i32 = 0;
                if f32(draw >> 8) * 5.960464477539063e-08 < frac { up = 1; }
                c = i32(nn) + up;
                if c > 127 { c = 127; }
                if c < -127 { c = -127; }
            }
            let cb = l * uni.hq_stride + k;
            let cw = hq[cb / 4u];
            let csh = (cb & 3u) * 8u;
            hq[cb / 4u] = (cw & ~(0xFFu << csh)) | ((u32(c) & 0xFFu) << csh);
        }
    }
}