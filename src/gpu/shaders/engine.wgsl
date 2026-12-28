
struct Uni {
    n: u32,          // N_h
    slab: u32,       // weight slab
    nslab_w: u32,    // ceil(256/slab)
    nslab_n: u32,    // ceil(n/slab)
    rung: u32,       // weight rung 0/1/2 (R0/R1/R2)
    state_rung: u32, // 0 fp32 / 1 fp16SR / 2 int8SR
    mode: u32,       // RESERVED (0) — per-dispatch roles are dedicated entry points
    softcap: u32,    // 0/1
    x_t: u32,
    x_t1: u32,
    gamma: u32,      // bitcast f32 GAMMA_CAND (2/3)
    eta_core: u32,   // bits
    eta_out: u32,    // bits (eta_core * eta_out_factor)
    bc1: u32,        // bits, HOST powi 1 - 0.9^t
    bc2: u32,        // bits, HOST powi 1 - 0.999^t
    k0_load: u32,    // K0: 0 copy h_buf, 1 dequant h_q (exec.load_state law mirror)
    w_hv: u32,       // codes word bases (§1 layout)
    w_ina: u32,
    w_hh: u32,
    w_hha: u32,
    w_out: u32,
    w_b: u32,
    w_bout: u32,
    a_hv: u32,       // alpha BYTE bases (packed 4 B/word LE)
    a_ina: u32,
    a_hh: u32,
    a_hha: u32,
    a_out: u32,
    a_state: u32,    // int8 STATE alpha region byte base
    rows_wb: u32,    // 4n + 258 (pref slots)
    n_out: u32,      // 256n + 256
    n_core: u32,     // 2·256n + 2n² + n
    o1: u32,         // core spans (engine::core_offsets)
    o2: u32,
    o3: u32,
    o4: u32,
    d_wb_slot: u32,  // RESERVED (0)
    p0: u32, p1: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32,
    p8: u32, p9: u32, p10: u32, p11: u32, p12: u32, p13: u32, p14: u32, p15: u32,
    p16: u32, p17: u32, p18: u32, p19: u32, p20: u32, p21: u32, p22: u32, p23: u32,
    p24: u32, p25: u32, p26: u32,
}

@group(0) @binding(0)  var<storage, read_write> codes:  array<u32>;  // ALL Q-codes (§1)
@group(0) @binding(1)  var<storage, read_write> alpha:  array<u32>;  // all alpha bytes + state region
@group(0) @binding(2)  var<storage, read_write> f_hv:   array<f32>;
@group(0) @binding(3)  var<storage, read_write> f_ina:  array<f32>;
@group(0) @binding(4)  var<storage, read_write> f_hh:   array<f32>;
@group(0) @binding(5)  var<storage, read_write> f_hha:  array<f32>;
@group(0) @binding(6)  var<storage, read_write> f_out:  array<f32>;
@group(0) @binding(7)  var<storage, read_write> f_b:    array<f32>;
@group(0) @binding(8)  var<storage, read_write> f_bout: array<f32>;
@group(0) @binding(9)  var<storage, read_write> m_all:  array<f32>;  // Adam m [readout, core] (CPU layout)
@group(0) @binding(10) var<storage, read_write> v_all:  array<f32>;  // Adam v
@group(0) @binding(11) var<storage, read_write> h_buf:  array<f32>;  // fp32 h authority
@group(0) @binding(12) var<storage, read_write> h_prev: array<f32>;  // dequanted this step (K0)
@group(0) @binding(13) var<storage, read_write> h_next: array<f32>;  // h_new scratch
@group(0) @binding(14) var<storage, read_write> cand:   array<f32>;
@group(0) @binding(15) var<storage, read_write> gate:   array<f32>;
@group(0) @binding(16) var<storage, read_write> grads:  array<f32>;  // [0,n_out) readout | [n_out, n_out+n_core) core spans
@group(0) @binding(17) var<storage, read_write> delta:  array<f32>;
@group(0) @binding(18) var<storage, read_write> gc:     array<f32>;
@group(0) @binding(19) var<storage, read_write> gg:     array<f32>;
@group(0) @binding(20) var<storage, read_write> dact:   array<f32>;
@group(0) @binding(21) var<storage, read_write> dgate:  array<f32>;
@group(0) @binding(22) var<storage, read_write> dout:   array<f32>;  // 256 (M-13 all registers)
@group(0) @binding(23) var<storage, read_write> z_log:  array<f32>;  // 256 post-cap logits
@group(0) @binding(24) var<storage, read_write> resid:  array<f32>;  // 256 jacobian-weighted
@group(0) @binding(25) var<storage, read_write> mbuf:   array<f32>;  // [0] mx, [1] zsum
@group(0) @binding(26) var<storage, read_write> rb:     array<u32>;  // readback: p bits[0..256], chg copy [256..263], estate [263], wb total [264], state draws [265], F4 R1/R2 actuals [266..270]; G-T13 ADDITIVE [271] = the device stream cursor (the rb layout law header note)
@group(0) @binding(27) var<storage, read_write> rngd:   array<u32>;  // K_rng window scratch
@group(0) @binding(28) var<storage, read_write> pref:   array<u32>;  // per-row law draw start (4n + 258 slots, law order)
@group(0) @binding(29) var<storage, read_write> hqw:    array<u32>;  // h_q word-packed state stream
@group(0) @binding(30) var<storage, read_write> chg:    array<atomic<u32>>;  // 7 family changed-BYTE counters [0..7] + 4 F4 R1/R2 actual-consumed totals [8..12] (12 words)
@group(0) @binding(31) var<storage, read_write> mfreq:  array<atomic<i32>>;  // 256 (i32, CPU law)
@group(0) @binding(32) var<uniform> uni: Uni;
@group(0) @binding(33) var<storage, read_write> blog:   array<u32>;


fn fam_rung(fi: u32) -> u32 {
    if fi < 4u { return uni.rung; }
    return 0u;
}

const VOCAB: u32 = 256u;

fn row_len_bytes(rung: u32, cols: u32) -> u32 {
    if rung == 0u { return 2u * cols; }
    if rung == 1u { return cols; }
    return (cols + 3u) / 4u;
}

fn row_words(rung: u32, cols: u32) -> u32 {
    let rl = row_len_bytes(rung, cols);
    return (rl + (rl & 1u)) / 2u;
}

fn col_count(fi: u32) -> u32 {
    if fi <= 1u { return VOCAB; }
    if fi == 2u || fi == 3u { return uni.n; }
    if fi == 4u { return uni.n; }
    if fi == 5u { return uni.n; }
    return VOCAB;
}


fn nslab_of(fi: u32) -> u32 {
    if fi == 0u || fi == 1u { return uni.nslab_w; }
    return uni.nslab_n;
}

fn uni_base(fi: u32) -> u32 {
    if fi == 0u { return uni.w_hv; }
    if fi == 1u { return uni.w_ina; }
    if fi == 2u { return uni.w_hh; }
    if fi == 3u { return uni.w_hha; }
    if fi == 4u { return uni.w_out; }
    if fi == 5u { return uni.w_b; }
    return uni.w_bout;
}

fn fam_alpha_base(fi: u32) -> u32 {
    if fi == 0u { return uni.a_hv; }
    if fi == 1u { return uni.a_ina; }
    if fi == 2u { return uni.a_hh; }
    if fi == 3u { return uni.a_hha; }
    return uni.a_out;
}

fn code_at(fi: u32, r: u32, byteidx: u32) -> u32 {
    let rung = fam_rung(fi);
    let row_word0 = uni_base(fi) + r * row_words(rung, col_count(fi));
    let word = codes[row_word0 + byteidx / 4u];
    return word_byte(word, byteidx & 3u);
}

fn code_alpha(fi: u32, r: u32, s: u32) -> u32 {
    let bytepos = fam_alpha_base(fi) + (r * nslab_of(fi) + s);
    return word_byte(alpha[bytepos / 4u], bytepos & 3u);
}

fn dequant_one(fi: u32, r: u32, j: u32) -> f32 {
    let rung = fam_rung(fi);
    if rung == 0u {
        let b0 = code_at(fi, r, 2u * j);
        let b1 = code_at(fi, r, 2u * j + 1u);
        return bitcast<f32>(f16_to_f32_bits(b0 | (b1 << 8u)));
    }
    let s = j / uni.slab;
    let a = bitcast<f32>(e4m3_decode_byte(code_alpha(fi, r, s)));
    if rung == 1u {
        let c = code_at(fi, r, j);
        return a * f32(f32_from_i8(c));
    }
    let byte = code_at(fi, r, j >> 2u);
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

fn family_w(fi: u32, r: u32, j: u32) -> f32 {
    if fi == 0u { return f_hv[r * VOCAB + j]; }
    if fi == 1u { return f_ina[r * VOCAB + j]; }
    if fi == 2u { return f_hh[r * uni.n + j]; }
    if fi == 3u { return f_hha[r * uni.n + j]; }
    if fi == 4u { return f_out[r * uni.n + j]; }
    if fi == 5u { return f_b[j]; }
    return f_bout[j];
}

fn store_code_f16(fi: u32, r: u32, j: u32, code: u32) -> u32 {
    let rung = fam_rung(fi);
    let row_word0 = uni_base(fi) + r * row_words(rung, col_count(fi));
    let byteidx = 2u * j; // R0/bias families are ALWAYS fp16 (2 B per code)
    let word = codes[row_word0 + byteidx / 4u];
    let old = select(word & 0xFFFFu, word >> 16u, (byteidx & 3u) == 2u);
    var nw: u32 = word;
    if (byteidx & 3u) != 2u {
        nw = (word & 0xFFFF0000u) | code; // low half
    } else {
        nw = (word & 0xFFFFu) | (code << 16u); // high half
    }
    codes[row_word0 + byteidx / 4u] = nw;
    return select(0u, 1u, old != code);
}

fn store_code_f16_byte(fi: u32, r: u32, j: u32, code: u32) -> u32 {
    let rung = fam_rung(fi);
    let row_word0 = uni_base(fi) + r * row_words(rung, col_count(fi));
    let byteidx = 2u * j; // 2 B per fp16 code
    let base = row_word0 + byteidx / 4u;
    let old = select(codes[base] & 0xFFFFu, (codes[base] >> 16u), (byteidx & 3u) == 2u);
    var nw: u32 = codes[base];
    if (byteidx & 3u) != 2u {
        nw = (nw & 0xFFFF0000u) | code; // low half
    } else {
        nw = (nw & 0xFFFFu) | (code << 16u); // high half
    }
    codes[base] = nw;
    return count_byte_diffs(old, code);
}

fn count_byte_diffs(old: u32, neww: u32) -> u32 {
    return select(0u, 1u, word_byte(old, 0u) != word_byte(neww, 0u))
         + select(0u, 1u, word_byte(old, 1u) != word_byte(neww, 1u));
}

fn set_code_i8_trit(fi: u32, r: u32, j: u32, c: i32) -> u32 {
    let rung = fam_rung(fi);
    let cols = col_count(fi);
    let row_word0 = uni_base(fi) + r * row_words(rung, cols);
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
        return select(0u, 1u, byte != nb);
    }
    let byteidx = j;
    let w = codes[row_word0 + byteidx / 4u];
    let lane = byteidx & 3u;
    let byte = word_byte(w, lane);
    let nb = u32(c) & 0xFFu;
    codes[row_word0 + byteidx / 4u] = (w & ~(0xFFu << (lane * 8u))) | (nb << (lane * 8u));
    return select(0u, 1u, byte != nb);
}

fn store_alpha_byte(fi: u32, r: u32, s: u32, b: u32) -> u32 {
    let idx = fam_alpha_base(fi) + r * nslab_of(fi) + s;
    let w = alpha[idx / 4u];
    let lane = idx & 3u;
    let byte = word_byte(w, lane);
    alpha[idx / 4u] = (w & ~(0xFFu << (lane * 8u))) | (b << (lane * 8u));
    return select(0u, 1u, byte != b);
}

fn draws_f16(w_bits: u32) -> bool {
    let abits = w_bits & 0x7FFFFFFFu;
    if abits == 0u { return false; } // ±0
    if abits > 0x7F800000u { return false; } // NaN
    if abits == 0x7F800000u { return false; } // ±Inf
    let biased = i32((w_bits >> 23) & 0xFFu);
    return (biased - 127) <= 15; // |w| < 2^16 draws (k > 15 saturates pre-draw)
}

fn sr_word(w: f32, draw: u32) -> u32 {
    return sr_decompose_f32(bitcast<u32>(w), draw) & 0xFFFFu;
}

fn draw_or_zero(idx: u32) -> u32 {
    return rngd[idx];
}

fn pref_at(fi: u32, r: u32) -> u32 {
    return pref[pref_row(fi, r)];
}

fn set_pref_raw(fi: u32, r: u32, v: u32) {
    pref[pref_row(fi, r)] = v;
}

fn pref_row(fi: u32, r: u32) -> u32 {
    if fi == 0u { return 4u * r; }
    if fi == 1u { return 4u * r + 1u; }
    if fi == 2u { return 4u * r + 2u; }
    if fi == 3u { return 4u * r + 3u; }
    if fi == 4u { return 4u * uni.n + r; }
    if fi == 5u { return 4u * uni.n + VOCAB; }
    return 4u * uni.n + VOCAB + 1u;
}

fn state_nslab() -> u32 {
    return (uni.n + 63u) / 64u;
}

@compute @workgroup_size(1)
fn k0_h_load(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let n = uni.n;
    if uni.k0_load == 1u {
        for (var j: u32 = 0u; j < n; j++) {
            let w = hqw[j / 2u];
            var half: u32 = w & 0xFFFFu;
            if (j & 1u) == 1u { half = w >> 16u; }
            h_prev[j] = bitcast<f32>(f16_to_f32_bits(half));
        }
    } else {
        for (var j: u32 = 0u; j < n; j++) {
            h_prev[j] = h_buf[j];
        }
    }
}

@compute @workgroup_size(1)
fn k0_h_load_int8(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let n = uni.n;
    for (var j: u32 = 0u; j < n; j++) {
        let ab = uni.a_state + j / 64u;
        let af = bitcast<f32>(e4m3_decode_byte(word_byte(alpha[ab / 4u], ab & 3u)));
        let cb = word_byte(hqw[j / 4u], j & 3u);
        h_prev[j] = af * f32(f32_from_i8(cb));
    }
}

@compute @workgroup_size(1)
fn k1_decode_hv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    for (var j: u32 = 0u; j < VOCAB; j++) {
        f_hv[r * VOCAB + j] = dequant_one(0u, r, j);
    }
}

@compute @workgroup_size(1)
fn k1_decode_ina(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    for (var j: u32 = 0u; j < VOCAB; j++) {
        f_ina[r * VOCAB + j] = dequant_one(1u, r, j);
    }
}

@compute @workgroup_size(1)
fn k1_decode_hh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    for (var j: u32 = 0u; j < uni.n; j++) {
        f_hh[r * uni.n + j] = dequant_one(2u, r, j);
    }
}

@compute @workgroup_size(1)
fn k1_decode_hha(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    for (var j: u32 = 0u; j < uni.n; j++) {
        f_hha[r * uni.n + j] = dequant_one(3u, r, j);
    }
}

@compute @workgroup_size(1)
fn k1_decode_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= VOCAB { return; }
    for (var j: u32 = 0u; j < uni.n; j++) {
        f_out[r * uni.n + j] = dequant_one(4u, r, j);
    }
}

@compute @workgroup_size(1)
fn k1_decode_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    for (var j: u32 = 0u; j < uni.n; j++) {
        f_b[j] = dequant_one(5u, 0u, j);
    }
}

@compute @workgroup_size(1)
fn k1_decode_bout(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    for (var j: u32 = 0u; j < VOCAB; j++) {
        f_bout[j] = dequant_one(6u, 0u, j);
    }
}

@compute @workgroup_size(1)
fn k2_cand_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= uni.n { return; }
    let xt = uni.x_t;
    var s: f32 = f_b[i];
    var ga: f32 = f_b[i];
    s = s + f_hv[i * VOCAB + xt];
    ga = ga + f_ina[i * VOCAB + xt];
    for (var j: u32 = 0u; j < uni.n; j++) {
        s = s + f_hh[i * uni.n + j] * h_prev[j];
        ga = ga + f_hha[i * uni.n + j] * h_prev[j];
    }
    cand[i] = parity_tanh_one(bitcast<f32>(uni.gamma) * s);
    gate[i] = sigmoid_one(ga);
}

@compute @workgroup_size(64)
fn k4_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= uni.n { return; }
    let g = gate[i];
    let hn = (1.0 - g) * h_prev[i] + g * cand[i];
    h_next[i] = hn;
    dact[i] = 0.95 * dact[i] + abs(hn - h_prev[i]);
    dgate[i] = 0.95 * dgate[i] + 4.0 * g * (1.0 - g);
}

@compute @workgroup_size(64)
fn k4_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= uni.n { return; }
    h_buf[i] = h_next[i];
}

@compute @workgroup_size(1)
fn k5_a_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= VOCAB { return; }
    var s: f32 = f_bout[k];
    for (var j: u32 = 0u; j < uni.n; j++) {
        s = s + f_out[k * uni.n + j] * h_next[j];
    }
    if uni.softcap == 1u {
        s = parity_tanh_one(s / 30.0) * 30.0; // EXACT CPU order (z = tanh(s/30)·30)
    }
    z_log[k] = s;
}

@compute @workgroup_size(1)
fn k5_b_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    if uni.mode == 0u {
        var mx: f32 = z_log[0];
        for (var k: u32 = 1u; k < VOCAB; k++) {
            mx = max(mx, z_log[k]);
        }
        mbuf[0] = mx;
        return;
    }
    let mx = mbuf[0];
    var zsum: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
        let e = exp(z_log[k] - mx);
        rb[k] = bitcast<u32>(e); // stage e in rb (K5e normalizes in place)
        zsum = zsum + e;
    }
    mbuf[1] = zsum;
}

@compute @workgroup_size(1)
fn k5_b_zsum(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let mx = mbuf[0];
    var zsum: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
        let e = exp(z_log[k] - mx);
        rb[k] = bitcast<u32>(e); // stage e in rb (K5e normalizes in place)
        zsum = zsum + e;
    }
    mbuf[1] = zsum;
}

@compute @workgroup_size(64)
fn k5_e_p(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= VOCAB { return; }
    rb[k] = bitcast<u32>(bitcast<f32>(rb[k]) / mbuf[1]);
}

@compute @workgroup_size(64)
fn k5_c_resid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= VOCAB { return; }
    let p = bitcast<f32>(rb[k]);
    var y: f32 = 0.0;
    if k == uni.x_t1 { y = 1.0; }
    var jac: f32 = 1.0;
    if uni.softcap == 1u {
        jac = 1.0 - (z_log[k] / 30.0) * (z_log[k] / 30.0);
    }
    resid[k] = (p - y) * jac;
    dout[k] = 0.95 * dout[k] + abs(p - y);
}

@compute @workgroup_size(1)
fn k5_d_mfreq(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    atomicAdd(&mfreq[uni.x_t], 1i);
}
@compute @workgroup_size(1)
fn k6_delta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= uni.n { return; }
    var dsum: f32 = 0.0;
    for (var k: u32 = 0u; k < VOCAB; k++) {
        dsum = dsum + f_out[k * uni.n + i] * resid[k];
    }
    delta[i] = dsum;
}

@compute @workgroup_size(64)
fn k6_gc_gg_go(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k < uni.n {
        let r = k;
        gc[r] = delta[r] * gate[r] * (1.0 - cand[r] * cand[r]); // ∂h/∂h̃ path
        gg[r] = delta[r] * (cand[r] - h_prev[r]);                // ∂h/∂g path
        let no = uni.n_out;
        let xt = uni.x_t;
        for (var j: u32 = 0u; j < VOCAB; j++) {
            grads[no + r * VOCAB + j] = select(0.0, gc[r], j == xt); // hv row r
        }
        for (var j: u32 = 0u; j < uni.n; j++) {
            grads[no + uni.o1 + r * uni.n + j] = gc[r] * h_prev[j]; // hh row r
        }
        for (var j: u32 = 0u; j < VOCAB; j++) {
            grads[no + uni.o2 + r * VOCAB + j] = select(0.0, gg[r], j == xt); // ina row r
        }
        for (var j: u32 = 0u; j < uni.n; j++) {
            grads[no + uni.o3 + r * uni.n + j] = gg[r] * h_prev[j]; // hha row r
        }
        grads[no + uni.o4 + r] = gc[r] + gg[r]; // b slot r
    }
    if k < VOCAB {
        let rk = resid[k];
        for (var j: u32 = 0u; j < uni.n; j++) {
            grads[k * uni.n + j] = rk * h_next[j];
        }
        grads[VOCAB * uni.n + k] = rk;
    }
}
@compute @workgroup_size(64)
fn k7_adam_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let span_lanes: u32 = uni.p1 * 64u;
    var chunk: u32 = 0u;
    loop {
        let i = chunk * span_lanes + gid.x;
        if (i >= uni.n_out) { break; }
    let lr = bitcast<f32>(uni.eta_out);
    let bc1 = bitcast<f32>(uni.bc1);
    let bc2 = bitcast<f32>(uni.bc2);
    let one_m_b1 = bitcast<f32>(uni.p4);
    let one_m_b2 = bitcast<f32>(uni.p5);
    let g = grads[i];
    let mm = 0.9 * m_all[i] + one_m_b1 * g;
    let vv = 0.999 * v_all[i] + one_m_b2 * g * g;
    m_all[i] = mm;
    v_all[i] = vv;
    let mh = mm / bc1;
    let vh = vv / bc2;
    let dw = lr * mh / (sqrt(vh) + 1e-8); // CPU law: vh.sqrt() + 1e-8 (ε inside)
    if i < VOCAB * uni.n {
        f_out[i] = f_out[i] - dw;
    } else {
        f_bout[i - VOCAB * uni.n] = f_bout[i - VOCAB * uni.n] - dw;
    }
        chunk = chunk + 1u;
    }
}

@compute @workgroup_size(64)
fn k7_adam_core(@builtin(global_invocation_id) gid: vec3<u32>) {
    let span_lanes: u32 = uni.p1 * 64u;
    var chunk: u32 = 0u;
    loop {
        let i = chunk * span_lanes + gid.x;
        if (i >= uni.n_core) { break; }
    let lr = bitcast<f32>(uni.eta_core);
    let bc1 = bitcast<f32>(uni.bc1);
    let bc2 = bitcast<f32>(uni.bc2);
    let one_m_b1 = bitcast<f32>(uni.p4);
    let one_m_b2 = bitcast<f32>(uni.p5);
    let g = grads[uni.n_out + i];
    let slot = uni.n_out + i; // engine.rs AdamMoments layout: readout group FIRST
    let mm = 0.9 * m_all[slot] + one_m_b1 * g;
    let vv = 0.999 * v_all[slot] + one_m_b2 * g * g;
    m_all[slot] = mm;
    v_all[slot] = vv;
    let mh = mm / bc1;
    let vh = vv / bc2;
    let dw = lr * mh / (sqrt(vh) + 1e-8);
    if i < uni.o1 {
        f_hv[i] = f_hv[i] - dw;
    } else if i < uni.o2 {
        f_hh[i - uni.o1] = f_hh[i - uni.o1] - dw;
    } else if i < uni.o3 {
        f_ina[i - uni.o2] = f_ina[i - uni.o2] - dw;
    } else if i < uni.o4 {
        f_hha[i - uni.o3] = f_hha[i - uni.o3] - dw;
    } else {
        f_b[i - uni.o4] = f_b[i - uni.o4] - dw;
    }
        chunk = chunk + 1u;
    }
}

@compute @workgroup_size(64)
fn k7c_counts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot_total = 4u * uni.n + VOCAB + 2u;
    let slot = gid.x;
    if slot >= slot_total { return; }
    if slot < 4u * uni.n {
        let fi = slot % 4u;
        let r = slot / 4u;
        set_pref_raw(fi, r, pref_count(fi, r));
    } else if slot < 4u * uni.n + VOCAB {
        let r = slot - 4u * uni.n;
        set_pref_raw(4u, r, pref_count(4u, r));
    } else if slot == 4u * uni.n + VOCAB {
        set_pref_raw(5u, 0u, pref_count(5u, 0u));
    } else {
        set_pref_raw(6u, 0u, pref_count(6u, 0u));
    }
}

@compute @workgroup_size(1)
fn k7c_prefix(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let n = uni.n;
    var total: u32 = 0u;
    for (var r: u32 = 0u; r < n; r++) {
        for (var fi: u32 = 0u; fi < 4u; fi++) {
            let c = pref[4u * r + fi];
            pref[4u * r + fi] = total;
            total = total + c;
        }
    }
    for (var r: u32 = 0u; r < VOCAB; r++) {
        let c = pref[4u * n + r];
        pref[4u * n + r] = total;
        total = total + c;
    }
    let cb = pref[4u * n + VOCAB];
    pref[4u * n + VOCAB] = total;
    total = total + cb;
    let cbo = pref[4u * n + VOCAB + 1u];
    pref[4u * n + VOCAB + 1u] = total;
    total = total + cbo;
    rb[264] = total; // the fp16-law window total (the CPU's exact row-law draw total)
    rb[270] = total;
}

fn pref_count(fi: u32, r: u32) -> u32 {
    let rung = fam_rung(fi);
    let cols = col_count(fi);
    var cnt: u32 = 0u;
    if rung == 2u {
        return 0u; // D-twn: the §4.2 batch law governs — ZERO draws
    }
    if rung == 1u {
        for (var s: u32 = 0u; s < nslab_of(fi); s++) {
            var mx: f32 = 0.0;
            let lo = s * uni.slab;
            let hi = min(lo + uni.slab, cols);
            for (var j = lo; j < hi; j++) {
                mx = max(mx, abs(family_w(fi, r, j)));
            }
            let af = bitcast<f32>(e4m3_decode_byte(e4m3_encode_byte(bitcast<u32>(mx / 127.0))));
            if af != 0.0 {
                cnt = cnt + min(cols - lo, uni.slab);
            }
        }
        return cnt;
    }
    for (var j: u32 = 0u; j < cols; j++) {
        let w = family_w(fi, r, j);
        if draws_f16(bitcast<u32>(w)) {
            cnt = cnt + 1u;
        }
    }
    return cnt;
}
@compute @workgroup_size(1)
fn k8_wb_hv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    wb_row_f16(0u, r);
}

@compute @workgroup_size(1)
fn k8_wb_ina(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    wb_row_f16(1u, r);
}

@compute @workgroup_size(1)
fn k8_wb_hh(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    wb_row_f16(2u, r);
}

@compute @workgroup_size(1)
fn k8_wb_hha(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= uni.n { return; }
    wb_row_f16(3u, r);
}

@compute @workgroup_size(1)
fn k8_wb_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= VOCAB { return; }
    wb_row_f16(4u, r);
}

@compute @workgroup_size(1)
fn k8_wb_b(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    wb_row_f16(5u, 0u);
}

@compute @workgroup_size(1)
fn k8_wb_bout(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    wb_row_f16(6u, 0u);
}

fn wb_row_f16(fi: u32, r: u32) {
    let cols = col_count(fi);
    let base = pref_at(fi, r); // law draw start of this row
    var changed: u32 = 0u;
    var d: u32 = 0u; // row-local law draw index (exit-class scalars consume NOTHING)
    let bias = fi >= 5u; // b/b_out: the CPU's writeback_vec_f16 law counts CODES
    for (var j: u32 = 0u; j < cols; j++) {
        let w = family_w(fi, r, j);
        let draw = draw_or_zero(base + d);
        if draws_f16(bitcast<u32>(w)) {
            d = d + 1u; // fresh-value class law (u.rs sr_f16_code exit classes)
        }
        let code = sr_word(w, draw); // exit classes are draw-independent (G-T4)
        if bias {
            changed = changed + store_code_f16(fi, r, j, code);
        } else {
            changed = changed + store_code_f16_byte(fi, r, j, code); // F2: BYTES
        }
    }
    if changed != 0u {
        atomicAdd(&chg[fi], changed);
    }
}
@compute @workgroup_size(1)
fn k8_wb_hv_r1r2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    atomicStore(&chg[8], 0u); // F4: the family's actual-consumed total, per step
    for (var r: u32 = 0u; r < uni.n; r++) {
        wb_row_r1r2(0u, r);
    }
}

@compute @workgroup_size(1)
fn k8_wb_ina_r1r2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    atomicStore(&chg[9], 0u);
    for (var r: u32 = 0u; r < uni.n; r++) {
        wb_row_r1r2(1u, r);
    }
}

@compute @workgroup_size(1)
fn k8_wb_hh_r1r2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    atomicStore(&chg[10], 0u);
    for (var r: u32 = 0u; r < uni.n; r++) {
        wb_row_r1r2(2u, r);
    }
}

@compute @workgroup_size(1)
fn k8_wb_hha_r1r2(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    atomicStore(&chg[11], 0u);
    for (var r: u32 = 0u; r < uni.n; r++) {
        wb_row_r1r2(3u, r);
    }
}

fn uni_row_slot(fi: u32, r: u32) -> u32 {
    return pref_at(fi, r);
}

fn wb_row_r1r2(fi: u32, r: u32) {
    let cols = col_count(fi);
    let rung = fam_rung(fi);
    var changed: u32 = 0u;
    var consumed: u32 = 0u; // F4: the row's ACTUAL consumption (R1 value-blind law)
    if rung == 1u {
        let nslab = nslab_of(fi);
        let base = uni_row_slot(fi, r); // LAW-ORDER prefix slot (K7c, fresh-alpha law)
        var d: u32 = 0u; // row-local draw index (value-blind over CONSUMING scalars)
        for (var s: u32 = 0u; s < nslab; s++) {
            let lo = s * uni.slab;
            let hi = min(lo + uni.slab, cols);
            var mx: f32 = 0.0;
            for (var j = lo; j < hi; j++) {
                mx = max(mx, abs(family_w(fi, r, j)));
            }
            let a_enc = e4m3_encode_byte(bitcast<u32>(mx / 127.0));
            store_alpha_byte(fi, r, s, a_enc);
            let af = bitcast<f32>(e4m3_decode_byte(a_enc));
            if af == 0.0 {
                for (var j = lo; j < hi; j++) {
                    changed = changed + set_code_i8_trit(fi, r, j, 0i);
                }
            } else {
                for (var j = lo; j < hi; j++) {
                    let w = family_w(fi, r, j);
                    let q = w / af; // f32 quotient boundary (documented residual (ii))
                    let nn = floor(q);
                    var frac = q - nn;
                    if frac < 0.0 { frac = 0.0; }
                    if frac > 0.9999999 { frac = 0.9999999; } // 0.999_999_9 CPU clamp
                    let draw = draw_or_zero(base + d);
                    d = d + 1u;
                    var up: i32 = 0;
                    if f32(draw >> 8) * 5.960464477539063e-08 < frac { up = 1; }
                    var cc = i32(nn) + up;
                    if cc > 127 { cc = 127; }
                    if cc < -127 { cc = -127; }
                    changed = changed + set_code_i8_trit(fi, r, j, cc);
                }
            }
        }
        consumed = d; // the row's ACTUAL consumption (0 for an all-zero row)
    } else if rung == 2u {
        let nslab = nslab_of(fi);
        let rung_r2 = fam_rung(fi); // == 2u here
        let cols_row = col_count(fi);
        let row_word0 = uni_base(fi) + r * row_words(rung_r2, cols_row);
        var trits: array<u32, 256>; // per-slab scratch, consumed in-slab
        var have_byte = false;
        var cur_byte = 0u;
        var old_byte = 0u;
        for (var s: u32 = 0u; s < nslab; s++) {
            let lo = s * uni.slab;
            let hi = min(lo + uni.slab, cols);
            var sum: f32 = 0.0;
            var comp: f32 = 0.0; // Kahan compensation (contract §4: order-stable f32)
            for (var j = lo; j < hi; j++) {
                let ax = abs(family_w(fi, r, j));
                let y = ax - comp;
                let tt = sum + y;
                comp = (tt - sum) - y;
                sum = tt;
            }
            let delta = 0.75 * (sum / f32(hi - lo));
            var a_sum: f32 = 0.0;
            var a_comp: f32 = 0.0;
            var a_cnt: u32 = 0u;
            var tpos: u32 = 0u; // slab-local scalar index
            for (var j = lo; j < hi; j++) {
                let wj = family_w(fi, r, j);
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
                trits[tpos] = u32(t) + 2u; // encode (t ∈ {−1,0,1} → 1..3)
                tpos = tpos + 1u;
            }
            var a_enc: u32 = 0u;
            if a_cnt != 0u {
                a_enc = e4m3_encode_byte(bitcast<u32>(a_sum / f32(a_cnt)));
            }
            store_alpha_byte(fi, r, s, a_enc);
            for (var jj: u32 = 0u; jj < hi - lo; jj++) {
                let j = lo + jj;
                let bidx = j >> 2u;
                if !have_byte || bidx != cur_byte {
                    if have_byte {
                        let nb = word_byte(codes[row_word0 + cur_byte / 4u], cur_byte & 3u);
                        changed = changed + select(0u, 1u, old_byte != nb);
                    }
                    have_byte = true;
                    cur_byte = bidx;
                    old_byte = word_byte(codes[row_word0 + bidx / 4u], bidx & 3u);
                }
                let t: i32 = i32(trits[jj]) - 2;
                _ = set_code_i8_trit(fi, r, j, t); // phony assign (naga)
            }
        }
        if have_byte {
            let nb = word_byte(codes[row_word0 + cur_byte / 4u], cur_byte & 3u);
            changed = changed + select(0u, 1u, old_byte != nb);
        }
    }
    if consumed != 0u {
        atomicAdd(&chg[8u + fi], consumed); // F4: the family's actual-consumed total
    }
    if changed != 0u {
        atomicAdd(&chg[fi], changed);
    }
}

@compute @workgroup_size(1)
fn k9_state_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let n = uni.n;
    let base = rb[264]; // param window total (K7c prefix) — the state tail starts here
    var err2: f32 = 0.0;
    var norm2: f32 = 0.0;
    var used: u32 = 0u;
    for (var i: u32 = 0u; i < n; i++) {
        let v = h_buf[i];
        let draw = draw_or_zero(base + used);
        let code = sr_word(v, draw); // exit classes are draw-independent (G-T4)
        if draws_f16(bitcast<u32>(v)) {
            used = used + 1u;
        }
        let w = hqw[i / 2u];
        var nw: u32 = w;
        if (i & 1u) == 0u {
            nw = (w & 0xFFFF0000u) | code; // even j = low 16 bits, preserve high
        } else {
            nw = (w & 0xFFFFu) | (code << 16u);
        }
        hqw[i / 2u] = nw;
        let dv = bitcast<f32>(f16_to_f32_bits(code));
        err2 = err2 + (v - dv) * (v - dv);
        norm2 = norm2 + v * v;
    }
    var rel: f32 = 0.0;
    if norm2 > 0.0 {
        rel = sqrt(err2) / sqrt(norm2);
    }
    rb[263] = bitcast<u32>(rel);
    rb[265] = used;
}

@compute @workgroup_size(1)
fn k9_state_i8(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let n = uni.n;
    let ns = state_nslab();
    let base = rb[264];
    var used: u32 = 0u;
    var err2: f32 = 0.0;
    var norm2: f32 = 0.0;
    for (var s: u32 = 0u; s < ns; s++) {
        let lo = s * 64u;
        let hi = min(lo + 64u, n);
        var mx: f32 = 0.0;
        for (var k = lo; k < hi; k++) {
            mx = max(mx, abs(h_buf[k]));
        }
        var a_enc = e4m3_encode_byte(bitcast<u32>(mx / 127.0));
        if (a_enc == 0u && mx > 0.0) {
            a_enc = 1u;
        }
        let byteoff = uni.a_state + s;
        let aw = alpha[byteoff / 4u];
        let ash = (byteoff & 3u) * 8u;
        alpha[byteoff / 4u] = (aw & ~(0xFFu << ash)) | (a_enc << ash);
        let tw = hqw[(n + s) / 4u];
        let tsh = ((n + s) & 3u) * 8u;
        hqw[(n + s) / 4u] = (tw & ~(0xFFu << tsh)) | (a_enc << tsh);
        let af = bitcast<f32>(e4m3_decode_byte(a_enc));
        for (var k = lo; k < hi; k++) {
            var c: i32 = 0;
            var dv: f32 = 0.0;
            let v = h_buf[k];
            if af != 0.0 {
                let q = v / af;
                let nn = floor(q);
                var frac = q - nn;
                if frac < 0.0 { frac = 0.0; }
                if frac > 0.9999999 { frac = 0.9999999; }
                let draw = draw_or_zero(base + used);
                used = used + 1u;
                var up: i32 = 0;
                if f32(draw >> 8) * 5.960464477539063e-08 < frac { up = 1; }
                c = i32(nn) + up;
                if c > 127 { c = 127; }
                if c < -127 { c = -127; }
                dv = af * f32(c);
            }
            err2 = err2 + (v - dv) * (v - dv);
            norm2 = norm2 + v * v;
            let cw = hqw[k / 4u];
            let csh = (k & 3u) * 8u;
            hqw[k / 4u] = (cw & ~(0xFFu << csh)) | (((u32(c)) & 0xFFu) << csh);
        }
    }
    var rel: f32 = 0.0;
    if norm2 > 0.0 {
        rel = sqrt(err2) / sqrt(norm2);
    }
    rb[263] = bitcast<u32>(rel);
    rb[265] = used;
}

@compute @workgroup_size(1)
fn repair_f2_tail(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    rb[256] = atomicLoad(&chg[0]); // hv  (changed-code BYTES, K8)
    rb[257] = atomicLoad(&chg[1]); // ina
    rb[258] = atomicLoad(&chg[2]); // hh
    rb[259] = atomicLoad(&chg[3]); // hha
    rb[260] = atomicLoad(&chg[4]); // out
    rb[261] = atomicLoad(&chg[5]); // b
    rb[262] = atomicLoad(&chg[6]); // b_out
    var wc: u32 = 0u;
    wc = wc + atomicLoad(&chg[8]);
    wc = wc + atomicLoad(&chg[9]);
    wc = wc + atomicLoad(&chg[10]);
    wc = wc + atomicLoad(&chg[11]);
    rb[266] = atomicLoad(&chg[8]);
    rb[267] = atomicLoad(&chg[9]);
    rb[268] = atomicLoad(&chg[10]);
    rb[269] = atomicLoad(&chg[11]);
    rb[270] = rb[264] - wc;
}



@compute @workgroup_size(16)
fn k_rng_folded(@builtin(global_invocation_id) gid: vec3<u32>) {
    let draw_start: u32 = rb[271];
    let count: u32 = uni.p6;
    if count == 0u { return; }
    let win_end: u32 = draw_start + count; // host law: draw_start + count < 2^32
    let first_block: u32 = draw_start / 16u;
    let last_block: u32 = (draw_start + count - 1u) / 16u;
    let span_blocks: u32 = uni.p3 * 16u;
    var chunk: u32 = 0u;
    loop {
        let blk: u32 = first_block + chunk * span_blocks + gid.x;
        if blk > last_block { return; } // over-dispatch guard (lanes ≥ nblocks)

    var st: array<u32, 16>;
    st[0] = 0x61707865u; // "expa"
    st[1] = 0x3320646eu; // "nd 3"
    st[2] = 0x79622d32u; // "2-by"
    st[3] = 0x6b206574u; // "te k"
    var kb: u32 = 0u;
    while (kb < 8u) {
        st[4u + kb] = uni_word_at(kb); // key[0..8) from the additive Uni pads
        kb = kb + 1u;
    }
    st[12] = blk; // the 64-bit counter's LOW word (host law: window < 2^32)
    st[13] = 0u;
    st[14] = 0u;
    st[15] = 0u;
    var w: array<u32, 16>;
    var i: u32 = 0u;
    while (i < 16u) { w[i] = st[i]; i = i + 1u; }
    var r: u32 = 0u;
    while (r < 4u) {
        rng_qr(&w, 0u, 4u, 8u, 12u);
        rng_qr(&w, 1u, 5u, 9u, 13u);
        rng_qr(&w, 2u, 6u, 10u, 14u);
        rng_qr(&w, 3u, 7u, 11u, 15u);
        rng_qr(&w, 0u, 5u, 10u, 15u);
        rng_qr(&w, 1u, 6u, 11u, 12u);
        rng_qr(&w, 2u, 7u, 8u, 13u);
        rng_qr(&w, 3u, 4u, 9u, 14u);
        r = r + 1u;
    }
    var i2: u32 = 0u;
    while (i2 < 16u) {
        let draw_index: u32 = blk * 16u + i2;
        if (draw_index >= draw_start && draw_index < win_end) {
            rngd[draw_index - draw_start] = w[i2] + st[i2];
        }
        i2 = i2 + 1u;
    }
        chunk = chunk + 1u;
    }
}

fn rng_qr(w: ptr<function, array<u32, 16>>, a: u32, b: u32, c: u32, d: u32) {
    w[a] = w[a] + w[b];
    w[d] = w[d] ^ w[a];
    w[d] = rng_rot(w[d], 16u);
    w[c] = w[c] + w[d];
    w[b] = w[b] ^ w[c];
    w[b] = rng_rot(w[b], 12u);
    w[a] = w[a] + w[b];
    w[d] = w[d] ^ w[a];
    w[d] = rng_rot(w[d], 8u);
    w[c] = w[c] + w[d];
    w[b] = w[b] ^ w[c];
    w[b] = rng_rot(w[b], 7u);
}

fn rng_rot(x: u32, n: u32) -> u32 {
    let a: u32 = x << n;
    let b: u32 = x >> (32u - n);
    return a | b;
}

fn uni_word_at(k: u32) -> u32 {
    if k == 0u { return uni.p8; }
    if k == 1u { return uni.p9; }
    if k == 2u { return uni.p10; }
    if k == 3u { return uni.p11; }
    if k == 4u { return uni.p12; }
    if k == 5u { return uni.p13; }
    if k == 6u { return uni.p14; }
    return uni.p15;
}

@compute @workgroup_size(1)
fn k_zero(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    var i: u32 = 0u;
    while (i < 12u) {
        atomicStore(&chg[i], 0u);
        i = i + 1u;
    }
    var k: u32 = 256u;
    while (k < 271u) {
        rb[k] = 0u;
        k = k + 1u;
    }
}

@compute @workgroup_size(1)
fn k_cursor_log(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let row = uni.p16; // uni.p16 = the rung row (uni_words: U_P16; batched only)
    let rowbase = row * 272u;
    var i: u32 = 0u;
    while (i < 272u) {
        blog[rowbase + i] = rb[i];
        i = i + 1u;
    }
    rb[271] = rb[271] + rb[264] + rb[265];
}
