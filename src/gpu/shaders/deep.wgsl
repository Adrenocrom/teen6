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
    // === wave C (memo item 3, SWA hybrid layers) — uni words 68..86 live, 87
    // spare. The `swa_n`/`swa_window`/… scalars are the SWA geometry mirror
    // (h_q/h_kv/d derived host-side by model::swa_geom), the 13 `swa_off_*`
    // words index the SWA region of ssd_ws in the SAME (t·L + l) uniform
    // L-stride as the item-1 ssd chain (each region exists only when SWA is
    // on; off-SWA everything is 0). The stat pair (mx, z) rides the TAIL of
    // the rsum region (see swa_mx_at / swa_z_at).
    swa_n: u32,          // 68: hidden width n (same as uni.n; region stride law)
    swa_window: u32,     // 69: window W (0 when SWA is off)
    swa_hkv: u32,        // 70: h_kv (GQA key/value head count)
    swa_d: u32,          // 71: head dim d (model::swa_geom(n))
    swa_hq: u32,         // 72: h_q (query head count)
    swa_hqvd: u32,       // 73: h_kv·d (the hkvd row width of K/V/ØK tables)
    swa_off_shadow: u32, // 74: old-ring copy for the race-free roll (2·W·hkvd)
    swa_off_theta: u32,  // 75: θ ladder (d/2 words, uploaded host-side once)
    swa_off_k: u32,      // 76: staged K̂ table (c·L·hkvd)
    swa_off_v: u32,      // 77: staged V table (c·L·hkvd)
    swa_off_q: u32,      // 78: staged Q̂ (c·L·n)
    swa_off_a: u32,      // 79: A (attention context, c·L·n)
    swa_off_da: u32,     // 80: dA (c·L·n)
    swa_off_dq: u32,     // 81: dQ̂ then de-rotated dQ (c·L·n)
    swa_off_dk: u32,     // 82: dK̂ then de-rotated dK (c·L·hkvd)
    swa_off_dv: u32,     // 83: dV (c·L·hkvd)
    swa_off_p: u32,      // 84: p (softmax probs, c·L·h_q·W)
    swa_off_dsa: u32,    // 85: dsA (c·L·h_q·W)
    swa_off_rsum: u32,   // 86: rsum + (mx, z) stat pair in its tail (c·L·h_q)
    // === item-4 (memo4 law v4, wave 4) — uni words 87..90, the patch
    // scalars. Words 0..86 keep their semantics EXACTLY (a patch build is
    // never an SWA build and vice versa — L0 — but the swa WORDS stay
    // allocated/zeroed; nothing upstream shuffles the chain). `patch_ws` is
    // the patch region's base word INSIDE ssd_ws (the appended-after-swa
    // rule: on an off-swa build it is the ssd chain's end) and
    // `patch_ws_words` is the shared Rust helper's exact word count (ONE
    // helper feeds BOTH the engine allocation and the pregate).
    patch_every: u32, // 87: the patch period P (0 = patch off)
    patch_q: u32,     // 88: the patch-token width q = n/4 (build constant)
    patch_ws: u32,    // 89: patch region base word (inside ssd_ws)
    patch_ws_words: u32, // 90: the patch region's word count (the helper)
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
// item-4 (wave 4): the per-layer RATE table (one u32 word per layer, host
// constants written once at engine construction): byte layers carry uni.chunk,
// patched layers carry the patch rate G = chunk/P. Every per-t ssd kernel's
// token-index law reads `rate_of(l)` (12 read sites in the 10 pre-existing
// ssd kernels; patch-off builds store chunk everywhere → bit-identical
// dispatch math). The uniform moved to binding 30.
@group(0) @binding(29) var<storage, read_write> rates: array<u32>;
@group(0) @binding(30) var<uniform> uni: Uni;
const VOCAB: u32 = 256u;
fn lid(gid: vec3<u32>) -> u32 {
    return gid.x + gid.y * 4194240u;
}
// LAW (rate_of, L3): the layer's token rate is a BUILD constant (c and P are
// fixed per engine) — the driver must never write `rates` during a pass.
// rates[l] = layer l's token count for THIS build (uni.chunk on byte layers,
// the patch rate G on patched layers); rates[uni.layers] carries the FULL-tier
// patch rate G = chunk/P (the region-map constant, 0 on patch-off builds).
fn rate_of(l: u32) -> u32 {
    return rates[l];
}
fn patch_rate_full() -> u32 {
    return uni.chunk / uni.patch_every;
}
fn k_patch_gfull() -> u32 {
    return uni.chunk / uni.patch_every;
}
// ======== item-4 (patch) — slot-9..12 accessors + patch region helpers =====
// Slot map on a PATCHED layer (stride-13, L5): [9]=w_patch (n×q) [10]=D
// (n×2n) [11]=W_d (n×n) [12]=d_0 (1×n, R0 fp16 wire). `patch_d0_row` reads
// the 1·n d_0 row's fp16 codes through the R0 dequant arm (the host's
// crate::u::f16_to_f32 exactly).
fn patch_patch_tid(l: u32) -> u32 { return layer_tid(l, 9u); }
fn patch_d_tid(l: u32) -> u32 { return layer_tid(l, 10u); }
fn patch_wd_tid(l: u32) -> u32 { return layer_tid(l, 11u); }
fn patch_d0_tid(l: u32) -> u32 { return layer_tid(l, 12u); }
fn patch_w_patch_at(l: u32, i: u32, r: u32) -> u32 {
    let wp = patch_patch_tid(l);
    return du(wp, D_SCRATCH_OFF) + i * uni.patch_q + r;
}
fn patch_d_at(l: u32, i: u32, j: u32) -> u32 {
    let td = patch_d_tid(l);
    return du(td, D_SCRATCH_OFF) + i * 2u * uni.n + j;
}
fn patch_w_d_at(l: u32, i: u32, j: u32) -> u32 {
    let twd = patch_wd_tid(l);
    return du(twd, D_SCRATCH_OFF) + i * uni.n + j;
}
fn patch_d0_row(l: u32, j: u32) -> f32 {
    let t0 = patch_d0_tid(l);
    let cols = du(t0, D_COLS);
    return dequant_one(t0, 0u, min(j, cols - 1u));
}
// The per-byte GROUP map (the L1 walk-local group law over the CHUNK's byte
// counter, the GPU's pooling universe = the chunk walk): byte j sits at
// m_j = j / P + 1 with cnt_j = (j mod P) + 1; its SEAM-IN tier is
// s_j = j / P (the completed groups before byte j's group seal). Integer /
// and % by the build-constant P (uni[87] ≥ 1 on every dispatched build; the
// patch kernels are never dispatched on patch-off builds).
    // The per-byte GROUP map (the L1 walk-local group law over the CHUNK's byte
    // counter, the GPU's pooling universe = the chunk walk): byte j sits at
    // m_j = j / P + 1 with cnt_j = (j mod P) + 1; its SEAM-IN tier is
    // s_j = j / P (the completed groups before byte j's group seal). Integer /
    // and % by the build-constant P (uni[87] ≥ 1 on every dispatched build; the
    // patch kernels are never dispatched on patch-off builds).
fn patch_tier(j: u32) -> u32 { return j / uni.patch_every; }
fn patch_grp(j: u32) -> u32 { return j / uni.patch_every + 1u; }
fn patch_cnt(j: u32) -> u32 { return j % uni.patch_every + 1u; }
// The patch staging region (ssd_ws, APPENDED after the swa region). The
// helper's word count (uni[90]) and the base (uni[89]) are engine-build
// constants — the shared Rust helper `patch_ws_words` is the single source
// of truth (the helper's total covers the ladder + 5·c·n + 2·G·n; see
// deep_engine.rs). Region map (base = uni.patch_ws, the LAW V's map):
//   R0 = +0           skip copy of stream0 (c·n) — k_patch_skip; the
//                     seam-in/seam-out reads and the dU walk's s0 reads.
//   R1 = +c·n         D-input rows [2·c·n]: per byte j the 2n row at
//                     R1 + j·2n (FIRST half = block1, SECOND half = block2
//                     forward; dIn backward). BACKWARD: bwd_up overwrites
//                     the 2n row with the Dᵀ-dIn staging (the dD cells'
//                     read source).
//   R2 = +3·c·n       x̂ rows (c·n) — forward: the D-projection output;
//                     BACKWARD (the reuse law): dx̂.
//   R3 = +4·c·n       pooled seam-in rows u_in — k_patch_pool (G_full·n).
//   R4 = +(4·c+G)·n   seam dU patch-row grad rows (G_full·n).
// (item-4 v5: the accessors are BARE word offsets — the wave-4 helper fns
// ALREADY carried their region base, and several call sites added the
// base AGAIN (the R0 double-add; the R2/R3/R4 double-adds); the v5 call
// sites use the BARE fns everywhere.)
fn patch_r1_bare(a: u32) -> u32 { return uni.chunk * uni.n + a; }                     // 2·c·n
fn patch_r2_bare(a: u32) -> u32 { return 3u * uni.chunk * uni.n + a; }                // c·n
fn patch_r3_bare(a: u32) -> u32 {
    return 4u * uni.chunk * uni.n + a;                                                // G·n
}
fn patch_r4_bare(a: u32) -> u32 {
    let gfull = patch_rate_full();
    return (4u * uni.chunk + gfull) * uni.n + a;                                      // G·n
}
fn patch_r2_back(a: u32) -> u32 {
    // R5 (v5): the BACKWARD dIn staging (2·c·n, after the SPARE ladder
    // tier) — the fresh home of bwd_up's dIn words (the forward 2n in_f
    // rows in R1 stay INTACT for the seam-grad cells).
    return (5u * uni.chunk + 2u * patch_rate_full()) * uni.n + a;
}
// THE SPARE (the ladder tier, RIGHT after R4): the RECIPROCAL LADDER
// (entries cnt = 2..=P at word cnt − 2: every 1/P and 1/cnt factor is a
// precomputed u32-bit f32, bit-cast by the kernels' patch_lad; cnt = 1 is
// the EXACT-IDENTITY arm) — then the X-SAVE tier (the per-THIS-tier patch-
// rate x rows staged by k_patch_core, G·n) — then R5 (the BACKWARD dIn
// staging, 2·c·n; patch_r2_back). Total == the helper
// (5·c + 2·G + 2·c)·n = (7·c + 2·G)·n.
fn patch_lad(cnt: u32) -> f32 {
    // THE LADDER LAYOUT: entries cnt = 2..=P (the word cnt − 2); cnt = 1
    // is the EXACT-IDENTITY arm (1/1 = 1.0 exactly — the mirror's 1/cnt
    // multiply at cnt = 1 is the bitwise-equal sum × 1.0; the degenerate
    // P == 1 build's cnt ≡ 1 rides the same arm).
    if cnt <= 1u {
        return 1.0;
    }
    let base = uni.patch_ws + (4u * uni.chunk + patch_rate_full()) * uni.n;
    return bitcast<f32>(ssd_ws[base + cnt - 2u]);
}
fn patch_xs(a: u32) -> u32 {
    // the per-tier X-SAVE (the patch-rate x rows the t-arm stages; the
    // bwd_core's dW_patch reads them — the exact forward values, never a
    // (h − t) re-derivation). THE LADDER is first (P−1 words), the X-SAVE
    // rows follow (G·n), then R5 (the bwd/dIn staging — patch_r2_back).
    let base = uni.patch_ws + (4u * uni.chunk + patch_rate_full()) * uni.n;
    return base + uni.patch_every - 1u + a;
}
fn patch_b1(a: u32) -> u32 {
    // the SEAM-OUT block1 STAGING (G·n words): the LAST patched layer's
    // OUTPUT residual rows (u_out(m)) copied there by k_patch_stage_out
    // AFTER the last tier's chain — a SEALED source (the k_patch_up z-add
    // on the (t, L−1) rows can never clobber a byte's block1 read: the
    // gather reads this STAGING region, disjoint from the z-add's writes).
    // Layout: after the LADDER (P − 1) + the X-SAVE tier (G·n).
    let base = uni.patch_ws + (4u * uni.chunk + patch_rate_full()) * uni.n;
    return base + uni.patch_every - 1u + patch_rate_full() * uni.n + a;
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
// === wave C (SWA interleaving, memo item 3) changed the PER-LAYER offset only:
// layer l's base is now the mixed row law
//   row_base(l) = (l − l/N)·row_ssd + (l/N)·row_swa
// with row_ssd = p·n + 3·n (S + conv ring) and row_swa = 2·swa_window·swa_hkv·
// swa_d (K̂ ring + V ring). THE DIVISOR LAW (the swa-off fix): an OFF-swa
// build carries uni.swa_n = 0 (uni[68] = the interleave period swa_every) —
// dividing by it raw is WGSL undefined behavior and corrupted nothing on
// radv only by accident. n_eff = (swa_n == 0) ? layers+1 : swa_n; on swa-off
// builds l/(L+1) = 0 for every lawful l ≤ L, so base = l·row_ssd exactly (the
// pre-wave law; N = 1 would be WRONG — row_ssw ≠ 0 on the ssd spine, the
// (l−l)·row_ssd + l·row_swa form would corrupt every ssd row offset).
fn ssd_swa_layer_stride() -> u32 {
    // row_swa = 2·W·h_kv·d; on an OFF-swa build W == 0 → stride 0 (the zero
    // stride never multiplies a nonzero l/N coefficient, see n_eff above)
    return 2u * uni.swa_window * uni.swa_hkv * uni.swa_d;
}

fn ssd_h_row_base(l: u32) -> u32 {
    // (l − l/N)·row_ssd + (l/N)·row_swa  — one row law, mixed stack.
    // n_eff: the interleave period from the host (uni.swa_n == uni[68]),
    // forced to layers+1 when SWA is OFF (period div-by-zero UB).
    let n_eff = select(uni.swa_n, uni.layers + 1u, uni.swa_n == 0u);
    return (l - l / n_eff) * (uni.ssd_p * uni.n + 3u * uni.n)
        + (l / n_eff) * ssd_swa_layer_stride();
}

fn ssd_h_at(l: u32, i: u32, j: u32) -> u32 {
    return ssd_h_row_base(l) + i * uni.n + j;
}

fn ssd_ring_at(l: u32, k: u32, j: u32) -> u32 {
    // k = 0 oldest .. 2 newest; ring region starts at p·n
    return ssd_h_row_base(l) + uni.ssd_p * uni.n + k * uni.n + j;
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
    // Wave C (SWA): d_hstate is zeroed over the new TOTAL state universe
    // (uni.ssd_sw already carries Σ_l row(l) from the engine); the dD arm
    // stays ssd-spine-only (uni.ssd_p != 0, layers·n).
    let i = lid(gid);
    if i < uni.param_count {
        g[i] = 0.0;
    }
    if i < uni.ssd_sw {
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
    // Wave C (SWA interleave): the per-layer state-row length is exactly
    // row(l+1) − row(l) of the mixed row law (ssd_h_row_base — pure
    // arithmetic, safe to evaluate at l+1 ≤ L) and the layer's rng_state
    // word base is the SAME word offset; the uniform state_wire stride
    // keeps the hq wire base at l·uni.hq_stride (no per-layer wire lengths
    // on the wire).
    let l = lid(gid);
    if l >= uni.layers { return; }
    if uni.state_rung == 0u { return; }
    let sw = ssd_h_row_base(l + 1u) - ssd_h_row_base(l);
    let base_state = uni.rng_state_base + ssd_h_row_base(l);
    let hq_base = l * uni.hq_stride;
    var cnt: u32 = 0u;
    if uni.state_rung == 1u {
        for (var i: u32 = 0u; i < sw; i++) {
            let v = h_state[base_state - uni.rng_state_base + i];
            let bits = bitcast<u32>(v);
            let draw = rngd[base_state + i];
            if draws_f16(bits) {
                cnt = cnt + 1u;
            }
            let code = sr_decompose_f32(bits, draw) & 0xFFFFu;
            let byteoff = hq_base + 2u * i;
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
            mx = max(mx, abs(h_state[base_state - uni.rng_state_base + k]));
        }
        var a_enc = e4m3_encode_byte(bitcast<u32>(mx / 127.0));
        if a_enc == 0u && mx > 0.0 {
            a_enc = 1u;
        }
        let af = bitcast<f32>(e4m3_decode_byte(a_enc));
        let ab = hq_base + sw + s;
        let awidx = ab / 4u;
        let ash = (ab & 3u) * 8u;
        atomicAnd(&hq[awidx], ~(0xFFu << ash));
        atomicOr(&hq[awidx], a_enc << ash);
        for (var k = lo; k < hi; k++) {
            var c: i32 = 0;
            if af != 0.0 {
                let v = h_state[base_state - uni.rng_state_base + k];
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
            let cb = hq_base + k;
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
    // item-4 (wave 4): the prefix product spans the LAYER's rate (uni.chunk on
    // byte layers, the patch rate G on patched layers — one segment per
    // group completion; the token-count knob L3).
    let t = lid(gid);
    let rt = rate_of(cur[10]);
    if t >= rt { return; }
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
    let rt = rate_of(cur[10]);
    if t >= rt { return; }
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
    let l = cur[10];
    let rt = rate_of(l);
    if t >= rt { return; }
    // item-4 (wave 4 FIX): the A_t staging is a per-DISPATCH c-word scratch
    // (uni[48], the pre-wave law) — a tier's ≤ c prefix-product entries fit
    // the region in place (rt ≤ c always); the per-layer-slice base the
    // wave's first cut wrote COLLIDED with the a_t/B caches on mixed stacks
    // (the SWA mirror test's 2.9e-4 l0 state dev — the staging wrote past
    // the c-word scratch into the (t·L+l)-strided head caches).
    ssd_ws[uni.ssd_off_aa + t] = scan_src[2u * t];
}

@compute @workgroup_size(64)
fn k_ssd_g(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let l = cur[10];
    let rt = rate_of(l);
    if lane >= rt * rt { return; }
    let t = lane / rt;
    let s = lane % rt;
    if s > t { return; }
    var d: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.ssd_p; i++) {
        d = d + ssd_ws[ssd_c_at(t, l, i)] * ssd_ws[ssd_b_at(s, l, i)];
    }
    // item-4 (wave 4): informational region, written RATE-PAIRED
    // (t·rt + s; off-patch builds store the legacy t·chunk + s bits).
    ssd_ws[uni.ssd_off_g + t * rt + s] = d;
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
    // item-4 (wave 4): the recurrence advances over the LAYER's rate (one
    // segment per group completion at a patched layer; the k-1 chunk-slot
    // law keeps every layer's committed word bit-identical).
    var s: f32 = h_state[ssd_h_at(l, i, j)];
    let rt = rate_of(l);
    for (var t: u32 = 0u; t < rt; t++) {
        s = ssd_ws[ssd_a_at(t, l, i)] * s
            + ssd_ws[ssd_b_at(t, l, i)] * ssd_ws[ssd_x_at(t, l, j)];
        ssd_ws[ssd_s_at(t + 1u, l, i, j)] = s;
    }
}

@compute @workgroup_size(64)
fn k_ssd_y(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Per-head output, memo item 1 (the y sum over i is per-head today too):
    //   y_t[j] = Σ_i C_{t,i}·(A_{t,i}·S₀[i,j]
    //             + Σ_{s≤t} M[t,s,i]·B_{s,i}·X_{s,j}) + D[j]·X_{t,j}
    //   with A_{t,i} = Π_{r=0..t} a_{r,i} (the shared-scan convention: the
    //   scalar-gate spine's A_t includes a_0, so the carry term for head 0
    //   matches it bit-exactly) and M[t,s,i] = Π_{r=s+1..t} a_{r,i}.
    // LAW (recompute-per-head, zero M staging): each (t,l,j) lane rebuilds the
    // per-head running product by MULTIPLICATION ONLY, walking s DESCENDING
    // and using-then-multiplying (prod=1 at s=t: M[t,t,i]=1; after the loop
    // prod = A_{t,i}) — the exact running products, never an A/A ratio
    // (a→0.0 stays finite). This is the exact algebra of the host mirror
    // (eval::ssd_block_step re-derivation: y = Σ_i C_i·(a_i·S₀[i,j] +
    // B_i·X_j) with S₀ → (A_t·S₀ + Σ M·B⊗X)'s per-head form) — pinned by
    // deep_host::ssd_step_matches_independent_per_head_rederivation.
    // FIX (the S₀ᵀ-permutation bug the mixed-stack mirror test exposed):
    // the inner sum previously scaled X_{s,j} by the SHARED cross-head Gram
    // G[t,s] = Σ_i C_{t,i}·B_{s,i} (the scalar-gate-spine remnant, whose
    // heads all carried the same ΣC row) instead of the per-head key
    // B_{s,i} — with hetero per-head C rows that is a DIFFERENT inner
    // product (the per-head walk is Σ_i C_i B_{s,i} inside M's running
    // product; the shared-Gram form factors C_t out of every s term). The
    // per-head Gram Σ_i C_i·M[t,s,i]·B_{s,i} matches the per-head state
    // recurrence (k_ssd_state_traj is the same algebra stepwise) — the
    // shared Gram staging survives (k_ssd_g, u[47]) as an informational
    // region only.
    let lane = lid(gid);
    let l = cur[10];
    let rt = rate_of(l);
    if lane >= rt * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    var y: f32 = 0.0;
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
                    * ssd_ws[ssd_b_at(s, l, i)]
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
    // (the residual law UNCHANGED by item 4 on the ssd kernel: the up =
    // (t, l+1) law is byte-and-patch ALIKE — at a patched layer the tier's
    // residual (h+y) rides the up-row (t, l+1); the NEXT tier's core reads
    // it and adds its core t IN PLACE there (the two-pair law); the byte
    // decoder's (stream0+z)+y rides the same up-form — the wave-2 mirror's
    // byte-2 probe law verbatim.)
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
    // item-4 (wave 4, the commit-timing law): the commit reads the chunk-END
    // S of the LAYER's rate (t = rate_of(l) − 1 on a patched layer — the
    // segment that the backward's k-1 law then reads; off-patch this IS
    // k_ssd_s_at(chunk−1+1) = chunk, the pre-wave bits).
    let lane = lid(gid);
    let pn = uni.ssd_p * uni.n;
    if lane >= pn { return; }
    let i = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let rt = rate_of(l);
    h_state[ssd_h_at(l, i, j)] = ssd_ws[ssd_s_at(rt, l, i, j)];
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
    // item-4 (wave 4): the backward walk descends the LAYER's rate (the
    // k-1 chunk-slot law; off-patch rt == uni.chunk, the pre-wave bits).
    let rt = rate_of(l);
    var t = rt;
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
    let l = cur[10];
    let rt = rate_of(l);
    if lane >= rt * uni.ssd_p { return; }
    let t = lane / uni.ssd_p;
    let i = lane % uni.ssd_p;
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
    // item-4 (wave 4): the per-lane descending walk spans the LAYER's rate
    // (the k-1 chunk-slot law; off-patch rt == uni.chunk — pre-wave bits).
    var rt2: u32 = rate_of(l);
    var acc: f32 = 0.0;
    var t2: u32 = rt2;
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
    // item-4 (wave 4): the walk spans the LAYER's rate (the k-1 law).
    var acc: f32 = 0.0;
    var t2: u32 = rate_of(l);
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
    // item-4 (wave 4): the walk spans the LAYER's rate (the k-1 law).
    var t2: u32 = rate_of(l);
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
        var t2: u32 = rate_of(l);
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
    var t2: u32 = rate_of(l);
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
    let l = cur[10];
    // item-4 (wave 4, site 10): the per-(t, k) dX̃ walk runs at the LAYER's
    // rate (off-patch rt == uni.chunk — the pre-wave lane bits).
    let cn = rate_of(l) * uni.n;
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
    // item-4 (wave 4, site 11): the per-t rows this kernel walks run at the
    // LAYER's rate (the driver dispatches rate_of(cur[10])·64 lanes —
    // off-patch identical lane budgets).
    if t >= rate_of(cur[10]) { return; }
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
        // item-4 (v5, stale-din fix): the select input is the RAW dy row (the
        // ssd chain's dY stash) — NOT the ssd_din row, which still carries
        // LAST CHUNK's gradients at every backward pass (k_zero scrubs h_state
        // and the g[·] accumulator rows, never the per-(t,l) chain regions).
        // off-patch builds are unaffected (the ssd chain's own select law).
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
    // item-4 (wave 4, site 12): the three walks run at the NEXT-UP layer's
    // rate: the (pre-bwd_norm) dD walk descends rate_of(l) itself; the two
    // post-bwd_norm walks read k_ssd_din_at rows whose dispatch was
    // rate_of(l) wide (the per-t d_in staging is EMPTY beyond the layer's
    // rate — off-patch both are uni.chunk, the pre-wave bits).
    let rt_pre = rate_of(l);
    let rt_post = rate_of(l + 1u);
    if lane < uni.n {
        let j = lane;
        // norm_g moved to slot 6 on the stride-8 per-head map
        let ng = layer_tid(l, 6u);
        let ng_base = du(ng, D_SCRATCH_OFF) + j;
        var acc: f32 = 0.0;
        var t2: u32 = rt_pre;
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
        // item-4 (v5, THE UPPER COPY FIX): the copy law is per-KIND:
        //   previous layer BYTE — copy as ALWAYS (the pre-wave bits — the
        //   upper chain's source rows are that layer's up-rows verbatim).
        //   previous layer PATCHED (never dispatched on a patch-off build —
        //   rate_of(l−1) < uni.chunk ⟺ a pooled tier below) — the patch-tier
        //   D-MAP: the copied rows are d(dy_src) at patch rate and pick up
        //   the seam's pool-backward ×(1/P): d(dy_src(m)) = din(m) + R4(m)·
        //   (1/P) — gnorm reads R4 (bwd_core's d-x row staging; the bwd_core
        //   for layer l ran in the SAME run BEFORE this kernel — the engine's
        //   v5 order), so ONE copy kernel carries the pool gradient.
        var prev_ssd = uni.ssd_p != 0u;
        if prev_ssd {
            let rt_prev = rate_of(l - 1u);
            prev_ssd = prev_ssd && rt_prev < uni.chunk;
        }
        if prev_ssd {
            var t2: u32 = rt_post;
            loop {
                if t2 == 0u { break; }
                t2 = t2 - 1u;
                let pbase = uni.patch_ws
                    + (4u * uni.chunk + patch_rate_full()) * uni.n
                    + t2 * uni.n;
                ssd_ws[ssd_dy_at(t2, l - 1u, j)]
                    = ssd_ws[ssd_din_at(t2, l, j)]
                    + ssd_ws[pbase + j] * patch_lad(uni.patch_every);
            }
            return;
        }
        var t2: u32 = rt_post;
        loop {
            if t2 == 0u { break; }
            t2 = t2 - 1u;
            ssd_ws[ssd_dy_at(t2, l - 1u, j)] = ssd_ws[ssd_din_at(t2, l, j)];
        }
        return;
    }
    let emb = misc[0];
    let base = du(emb, D_SCRATCH_OFF) + j * VOCAB;
    var t2: u32 = rt_post;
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
    // item-4 (wave 4, L3.4): T is the LAYER's rate (the ring's chunk-local
    // law: the conv ring rolls the TIER's rows at a pooled layer — rate-paired
    // writes; off-patch T == uni.chunk, the pre-wave bits).
    let lane = lid(gid);
    if lane >= 3u * uni.n { return; }
    let k = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let T = rate_of(l);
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
    // item-4 (wave 4): at a POOLED layer the beyond-rate dX̃ rows read as 0
    // (their normed-x acts rows are byte-rate, never conv sources); the
    // walk bound climbs to the full c on byte layers.
    let top = rate_of(l + 1u);
    for (var r: u32 = 0u; r < 4u; r++) {
        if t + r < top {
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
    // item-4 (wave 4): the walk spans the LAYER's rate (beyond it the dX̃
    // rows are beyond-rate, the truncated-BPTT law).
    var t2: u32 = rate_of(l);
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

// ========================= item-3 SWA kernels (wave C) =====================
// Hybrid SWA layers interleaved into the ssd spine at the predicate position
// (model::deep_is_swa_layer): an SWA layer REPLACES the ssd block (no conv, no
// scan):  x = rmsnorm(u, norm_g_l)  →  Q̂ = R(g)·(W_q·x)   (block-diag W_q)
//         K̂ = R(g)·(W_k·x), V = W_v·x      (staged once per chunk; ring holds
//                                           PRE-ROTATED K̂ + plain V)
// pre(e,h) = ⟨Q̂_t[h], K̂[kvh(h)]⟩·SWA_SCALE over the unified causal window W:
//   key global g = T₀+t−W+1+e = T₀+u−W with u = e+t+1; u ≥ W → in-chunk key
//   s = u−W (the staged table), else ring slot u (slot u holds global
//   T₀−W+u); masked iff g < 0, i.e. u < W && T₀ < W−u (the short-circuit pad
//   law; staged-side entries are never masked since g ≥ T₀ ≥ 0). The
//   pre-fix predicate (T₀ < W) && (t+e+1 > T₀) was a DIFFERENT, wrong law
//   (it masked the newest real ring keys and kept below-global ghost reads
//   at every chunk with 0 < T₀ < W, and zeroed every in-chunk dK̂ pair).
// Softmax (max-subtract, ascending e, one division after the sum):
//   pass 1 mx ; pass 2 z += exp(pre−mx) and p staged ; then p = exp/z.
// A_h(t)[c] = Σ_e p·V[...] ;  y = W_o·A (full n×n) ;  u' = u + y.
// Seeded init (seed_tensor_fresh; the zero-init readout lock is fixed).
// Backward walks the SAME window indexes; ring keys are FROZEN constants
// (their K/V-side gradient is zeroed — chunk-truncated BPTT, swa-6); the ring
// commit runs at the END of the layer's BACKWARD after k_ssd_bwd_gnorm, via
// the race-free k_swa_ring_shadow → k_swa_ring_commit pair.

const SWA_SCALE: f32 = 0.125;

fn swa_k_at(t: u32, l: u32, r: u32) -> u32 {
    // staged K̂ row (hkvd = h_kv·d words per (t, l))
    return uni.swa_off_k + (t * uni.layers + l) * uni.swa_hqvd + r;
}
fn swa_v_at(t: u32, l: u32, r: u32) -> u32 {
    return uni.swa_off_v + (t * uni.layers + l) * uni.swa_hqvd + r;
}
fn swa_q_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.swa_off_q + (t * uni.layers + l) * uni.n + j;
}
fn swa_aout_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.swa_off_a + (t * uni.layers + l) * uni.n + j;
}
fn swa_da_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.swa_off_da + (t * uni.layers + l) * uni.n + j;
}
fn swa_dq_at(t: u32, l: u32, j: u32) -> u32 {
    return uni.swa_off_dq + (t * uni.layers + l) * uni.n + j;
}
fn swa_dk_at(t: u32, l: u32, r: u32) -> u32 {
    return uni.swa_off_dk + (t * uni.layers + l) * uni.swa_hqvd + r;
}
fn swa_dv_at(t: u32, l: u32, r: u32) -> u32 {
    return uni.swa_off_dv + (t * uni.layers + l) * uni.swa_hqvd + r;
}
fn swa_p_at(t: u32, l: u32, h: u32, e: u32) -> u32 {
    return uni.swa_off_p + ((t * uni.layers + l) * uni.swa_hq + h) * uni.swa_window + e;
}
fn swa_dsa_at(t: u32, l: u32, h: u32, e: u32) -> u32 {
    return uni.swa_off_dsa + ((t * uni.layers + l) * uni.swa_hq + h) * uni.swa_window + e;
}
fn swa_stats_at(t: u32, l: u32) -> u32 {
    return uni.swa_off_rsum + (t * uni.layers + l) * uni.swa_hq;
}
fn swa_mx_at(t: u32, l: u32, h: u32) -> u32 {
    // (mx, z) stat pair rides the TAIL of the rsum region:
    //   mx at (t·L + l)·h_q + h; z at the same + c·L·h_q.
    return swa_stats_at(t, l) + h;
}
fn swa_z_at(t: u32, l: u32, h: u32) -> u32 {
    return uni.swa_off_rsum + (uni.chunk * uni.layers + t * uni.layers + l) * uni.swa_hq + h;
}
fn swa_rsum_at(t: u32, l: u32, h: u32) -> u32 {
    return swa_stats_at(t, l) + h;
}
fn swa_rope_rot(v0: f32, v1: f32, a: f32) -> vec2<f32> {
    // standard RoPE pairing: (v0·cos − v1·sin, v0·sin + v1·cos); the angle is
    // ONE standalone f32 multiply (f32(pos)·θ) — bit-identical host/GPU, so
    // the sin/cos ulp band (host sin/cos vs WGSL sin()/cos()) is the only
    // divergence source, ≤ ~2 ulp relative (the 1e-6 mirror band).
    let c = cos(a);
    let s = sin(a);
    return vec2<f32>(v0 * c - v1 * s, v0 * s + v1 * c);
}
// The staged K/V lane index r maps to its GQA key head: kvh(r) = r / d.
fn swa_kv_head(r: u32) -> u32 {
    return r / uni.swa_d;
}

@compute @workgroup_size(64)
fn k_swa_proj_q(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·h_q·(d/2); lane (t, head, pair i): two d-dots from the head's
    // block-diagonal W_q rows c0 = head·d + i / c1 = c0 + d/2 against the
    // layer's staged normed x (acts off_a_normed), then the query-time RoPE
    // rotation (angle = f32(T₀ + t)·θ_i); writes the rotated 2-tuple.
    let lane = lid(gid);
    let pairs = uni.swa_hq * (uni.swa_d / 2u);
    if lane >= uni.chunk * pairs { return; }
    let t = lane / pairs;
    let rem = lane % pairs;
    let h = rem / (uni.swa_d / 2u);
    let i = rem % (uni.swa_d / 2u);
    let l = cur[10];
    let c0 = h * uni.swa_d + i;
    let c1 = c0 + uni.swa_d / 2u;
    let twq = layer_tid(l, 9u);
    // BLOCK-DIAG W_q LAW: the tensor is n rows × d cols (param count n·d),
    // one d-wide local matrix per QUERY head; row (h·d + local) multiplies
    // the head's d-slice of x. Row stride is d (uni.swa_d), NOT n — the
    // previous c0·uni.n base walked rows off the end at every h_q ≥ 2
    // geometry (and dotting j over 0..n read out of the row region).
    let bq0 = du(twq, D_SCRATCH_OFF) + c0 * uni.swa_d;
    let bq1 = du(twq, D_SCRATCH_OFF) + c1 * uni.swa_d;
    var d0: f32 = 0.0;
    var d1: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.swa_d; j++) {
        let xv = acts[uni.off_a_normed + act_off(t, l, h * uni.swa_d + j)];
        d0 = d0 + w[bq0 + j] * xv;
        d1 = d1 + w[bq1 + j] * xv;
    }
    let a = f32(uni.cur_chunk_base + t) * ssd_ws[uni.swa_off_theta + i];
    let rot = swa_rope_rot(d0, d1, a);
    ssd_ws[swa_q_at(t, l, c0)] = rot.x;
    ssd_ws[swa_q_at(t, l, c1)] = rot.y;
}

@compute @workgroup_size(64)
fn k_swa_proj_kv(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·h_kv·(d/2); lane (t, key-head g, pair i): two n-dots for the
    // W_k rows (rotated → K̂) and two n-dots for the W_v rows (plain → V).
    // Phased-at-staging law: the ring commit only copies, never rotates.
    let lane = lid(gid);
    let pairs = uni.swa_hkv * (uni.swa_d / 2u);
    if lane >= uni.chunk * pairs { return; }
    let t = lane / pairs;
    let rem = lane % pairs;
    let g = rem / (uni.swa_d / 2u);
    let i = rem % (uni.swa_d / 2u);
    let l = cur[10];
    let c0 = g * uni.swa_d + i;
    let c1 = c0 + uni.swa_d / 2u;
    let twk = layer_tid(l, 10u);
    let twv = layer_tid(l, 11u);
    let bk0 = du(twk, D_SCRATCH_OFF) + c0 * uni.n;
    let bk1 = du(twk, D_SCRATCH_OFF) + c1 * uni.n;
    let bv0 = du(twv, D_SCRATCH_OFF) + c0 * uni.n;
    let bv1 = du(twv, D_SCRATCH_OFF) + c1 * uni.n;
    var k0: f32 = 0.0;
    var k1: f32 = 0.0;
    var v0: f32 = 0.0;
    var v1: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        let xv = acts[uni.off_a_normed + act_off(t, l, j)];
        let w0 = w[bk0 + j];
        let w1 = w[bk1 + j];
        k0 = k0 + w0 * xv;
        k1 = k1 + w1 * xv;
        v0 = v0 + w[bv0 + j] * xv;
        v1 = v1 + w[bv1 + j] * xv;
    }
    let a = f32(uni.cur_chunk_base + t) * ssd_ws[uni.swa_off_theta + i];
    let rot = swa_rope_rot(k0, k1, a);
    ssd_ws[swa_k_at(t, l, c0)] = rot.x;
    ssd_ws[swa_k_at(t, l, c1)] = rot.y;
    ssd_ws[swa_v_at(t, l, c0)] = v0;
    ssd_ws[swa_v_at(t, l, c1)] = v1;
}

@compute @workgroup_size(64)
fn k_swa_softmax_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·h_q; lane (t, h): unified window walk e ∈ 0..W ascending →
    // pass 1 mx; pass 2 z += exp(pre−mx) and stage p (masked ⇒ p = 0, skip);
    // then p = exp(pre−mx)/z (ONE division after the sum) re-staged; the
    // (mx, z) stat pair rides the rsum tail (swa_mx_at / swa_z_at).
    let lane = lid(gid);
    if lane >= uni.chunk * uni.swa_hq { return; }
    let t = lane / uni.swa_hq;
    let h = lane % uni.swa_hq;
    let l = cur[10];
    let T0 = cur[4];
    let W = uni.swa_window;
    let kvh = h / (uni.swa_hq / uni.swa_hkv);
    var mx: f32 = -3.402823e38;
    for (var e: u32 = 0u; e < W; e++) {
        // PAD LAW (the mask fix): entry e's key global g = T₀+t−W+1+e is
        // below global 0 iff t+e+1 < W−T₀ (u32-safe short-circuit: the T₀
        // and W−(t+e+1) compares never fire on a poisoned value with 0 in
        // the false slot); masked ⇒ mx = max(mx, −3.402823e38) = identity.
        if t + e + 1u < W - T0 { continue; }
        var pre: f32 = 0.0;
        if e >= W - 1u - t {
            let s = t - W + 1u + e;
            let g = uni.swa_d;
            let base = kvh * g;
            for (var r: u32 = 0u; r < g; r++) {
                pre = pre + ssd_ws[swa_q_at(t, l, h * g + r)]
                    * ssd_ws[swa_k_at(s, l, base + r)];
            }
        } else {
            // ring read: slot k (u = t+e+1) holds global T₀−W+k; the K̂ ring
            // is the slot-major [k][hkvd] FIRST half of the swa row (K̂ half
            // then V half — no V-half offset here). GQA: the slot row is
            // hkvd wide, key head kvh at kvh·d (the k·d stride and the
            // missing kvh·d offset were latent h_kv ≥ 2 defects).
            let k = t + e + 1u;
            let krow = ssd_h_row_base(l) + k * uni.swa_hqvd + kvh * uni.swa_d;
            let g = uni.swa_d;
            for (var r: u32 = 0u; r < g; r++) {
                pre = pre + ssd_ws[swa_q_at(t, l, h * g + r)]
                    * h_state[krow + r];
            }
        }
        pre = pre * SWA_SCALE;
        mx = max(mx, pre);
    }
    var z: f32 = 0.0;
    for (var e: u32 = 0u; e < W; e++) {
        if t + e + 1u < W - T0 {
            ssd_ws[swa_p_at(t, l, h, e)] = 0.0;
            continue;
        }
        var pre: f32 = 0.0;
        if e >= W - 1u - t {
            let s = t - W + 1u + e;
            let g = uni.swa_d;
            let base = kvh * g;
            for (var r: u32 = 0u; r < g; r++) {
                pre = pre + ssd_ws[swa_q_at(t, l, h * g + r)]
                    * ssd_ws[swa_k_at(s, l, base + r)];
            }
        } else {
            // ring read: slot k (u = t+e+1) holds global T₀−W+k; the K̂ ring
            // is the slot-major [k][hkvd] FIRST half (no V-half offset), GQA
            // key-head offset kvh·d (see the pass-1 note).
            let k = t + e + 1u;
            let krow = ssd_h_row_base(l) + k * uni.swa_hqvd + kvh * uni.swa_d;
            let g = uni.swa_d;
            for (var r: u32 = 0u; r < g; r++) {
                pre = pre + ssd_ws[swa_q_at(t, l, h * g + r)]
                    * h_state[krow + r];
            }
        }
        pre = pre * SWA_SCALE;
        let pz = exp(pre - mx);
        z = z + pz;
        ssd_ws[swa_p_at(t, l, h, e)] = pz;
    }
    for (var e: u32 = 0u; e < W; e++) {
        if t + e + 1u < W - T0 { continue; }
        let pz = ssd_ws[swa_p_at(t, l, h, e)];
        ssd_ws[swa_p_at(t, l, h, e)] = pz / z;
    }
    ssd_ws[swa_mx_at(t, l, h)] = mx;
    ssd_ws[swa_z_at(t, l, h)] = z;
}

@compute @workgroup_size(64)
fn k_swa_attn(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·n; lane (t, r) over the FULL Q̂ layout: head h = r/d, channel
    // c = r%d. A_h(t)[c] = Σ_e p·V[...] — O(W)/lane reading the staged p and
    // V (no score recompute; association order ascending e).
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let r = lane % uni.n;
    let l = cur[10];
    let T0 = cur[4];
    let W = uni.swa_window;
    let h = r / uni.swa_d;
    let cc = r % uni.swa_d;
    let kvh = h / (uni.swa_hq / uni.swa_hkv);
    var acc: f32 = 0.0;
    for (var e: u32 = 0u; e < W; e++) {
        let pz = ssd_ws[swa_p_at(t, l, h, e)];
        if pz == 0.0 { continue; }
        if e >= W - 1u - t {
            let s = t - W + 1u + e;
            acc = acc + pz * ssd_ws[swa_v_at(s, l, kvh * uni.swa_d + cc)];
        } else {
            // V-ring read (the SECOND half of the row): slot k, key head
            // kvh at kvh·d, channel cc (the k·d stride and the dropped
            // kvh·d offset were the latent h_kv ≥ 2 defects).
            let k = t + e + 1u;
            let vrow = ssd_h_row_base(l)
                + uni.swa_window * uni.swa_hqvd + k * uni.swa_hqvd
                + kvh * uni.swa_d;
            acc = acc + pz * h_state[vrow + cc];
        }
    }
    ssd_ws[swa_aout_at(t, l, r)] = acc;
}

@compute @workgroup_size(64)
fn k_swa_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·n; lane (t, j): y[t][j] = Σ_i w_o[j][i]·A[t][i] (inner
    // ascending n, the k_logits idiom), then the k_ssd_y tail mirrored
    // exactly: acts[off_a_cell] = y, u' = u + y → acts[off_a_in(l+1)] or
    // aux[t·n+j] at the last layer. Then k_ssd_layer_next (dispatch law).
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let two = layer_tid(l, 12u);
    let bwo = du(two, D_SCRATCH_OFF) + j * uni.n;
    var y: f32 = 0.0;
    for (var i: u32 = 0u; i < uni.n; i++) {
        y = y + w[bwo + i] * ssd_ws[swa_aout_at(t, l, i)];
    }
    let up = acts[uni.off_a_in + act_off(t, l, j)] + y;
    acts[uni.off_a_cell + act_off(t, l, j)] = y;
    if l + 1u < uni.layers {
        acts[uni.off_a_in + act_off(t, l + 1u, j)] = up;
    } else {
        aux[t * uni.n + j] = up;
    }
}

@compute @workgroup_size(64)
fn k_swa_bwd_da(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·n; lane (t, r): dA[t][r] = Σ_j w_o[j][r]·dY[t][j] where
    // dY = the pre-existing ssd_dy stash (the seed path k_ssd_seed_dy /
    // k_ssd_bwd_gnorm is type-agnostic and feeds the dY region regardless of
    // the layer's kind).
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let r = lane % uni.n;
    let l = cur[10];
    let two = layer_tid(l, 12u);
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.n; j++) {
        acc = acc + w[du(two, D_SCRATCH_OFF) + j * uni.n + r] * ssd_ws[ssd_dy_at(t, l, j)];
    }
    ssd_ws[swa_da_at(t, l, r)] = acc;
}

@compute @workgroup_size(64)
fn k_swa_grad_wo(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes n·n; lane (j, i): g_w_o[j][i] = Σ_t dY[t][j]·A[t][i] descending-t
    // (assignment semantics, house law).
    let lane = lid(gid);
    if lane >= uni.n * uni.n { return; }
    let j = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[10];
    let two = layer_tid(l, 12u);
    let bwo = du(two, D_SCRATCH_OFF) + j * uni.n + i;
    var acc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        acc = acc + ssd_ws[ssd_dy_at(t2, l, j)] * ssd_ws[swa_aout_at(t2, l, i)];
    }
    g[bwo] = acc;
}

@compute @workgroup_size(64)
fn k_swa_dsA(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·h_q; lane (t, h): dsA(t, e, h) = ⟨dA_h(t), V[...]⟩ (ring V read
    // when e < W−1−t; masked ⇒ 0), ascending e.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.swa_hq { return; }
    let t = lane / uni.swa_hq;
    let h = lane % uni.swa_hq;
    let l = cur[10];
    let T0 = cur[4];
    let W = uni.swa_window;
    let kvh = h / (uni.swa_hq / uni.swa_hkv);
    for (var e: u32 = 0u; e < W; e++) {
        if t + e + 1u < W - T0 {
            ssd_ws[swa_dsa_at(t, l, h, e)] = 0.0;
            continue;
        }
        var acc: f32 = 0.0;
        if e >= W - 1u - t {
            let s = t - W + 1u + e;
            for (var cc: u32 = 0u; cc < uni.swa_d; cc++) {
                acc = acc + ssd_ws[swa_da_at(t, l, h * uni.swa_d + cc)]
                    * ssd_ws[swa_v_at(s, l, kvh * uni.swa_d + cc)];
            }
        } else {
            let k = t + e + 1u;
            let vrow = ssd_h_row_base(l)
                + uni.swa_window * uni.swa_hqvd + k * uni.swa_hqvd
                + kvh * uni.swa_d;
            for (var cc: u32 = 0u; cc < uni.swa_d; cc++) {
                acc = acc + ssd_ws[swa_da_at(t, l, h * uni.swa_d + cc)]
                    * h_state[vrow + cc];
            }
        }
        ssd_ws[swa_dsa_at(t, l, h, e)] = acc;
    }
}

@compute @workgroup_size(64)
fn k_swa_bwd_rsum(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·h_q; lane (t, h): rsum(t, h) = Σ_e p·dsA (both staged),
    // ascending e.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.swa_hq { return; }
    let t = lane / uni.swa_hq;
    let h = lane % uni.swa_hq;
    let l = cur[10];
    var acc: f32 = 0.0;
    for (var e: u32 = 0u; e < uni.swa_window; e++) {
        acc = acc + ssd_ws[swa_p_at(t, l, h, e)] * ssd_ws[swa_dsa_at(t, l, h, e)];
    }
    ssd_ws[swa_rsum_at(t, l, h)] = acc;
}

@compute @workgroup_size(64)
fn k_swa_bwd_dq(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·n; lane (t, r): dQ̂_t[r] = SWA_SCALE·Σ_e p·(dsA − rsum)·K̂[·]
    // (the staged stats read adjacent; masked p = 0 neutralizes ring
    // padding); ascending e.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let r = lane % uni.n;
    let l = cur[10];
    let T0 = cur[4];
    let W = uni.swa_window;
    let h = r / uni.swa_d;
    let kvh = h / (uni.swa_hq / uni.swa_hkv);
    // (mx, z) stats staged adjacent (wave C law) — the stats themselves are
    // not read here (the normalized p already carries them): the reads keep
    // the region alive for the mirror test.
    let _mx = ssd_ws[swa_mx_at(t, l, h)];
    let _z = ssd_ws[swa_z_at(t, l, h)];
    var acc: f32 = 0.0;
    for (var e: u32 = 0u; e < W; e++) {
        if t + e + 1u < W - T0 { continue; }
        let pz = ssd_ws[swa_p_at(t, l, h, e)];
        let gterm = ssd_ws[swa_dsa_at(t, l, h, e)] - ssd_ws[swa_rsum_at(t, l, h)];
        if e >= W - 1u - t {
            let s = t - W + 1u + e;
            let cc = r % uni.swa_d;
            acc = acc + pz * gterm * ssd_ws[swa_k_at(s, l, kvh * uni.swa_d + cc)];
        } else {
            // ring read: K̂-ring (FIRST half) slot k, key head kvh at
            // kvh·d, channel cc (the k·d stride/dropped-kvh offset were the
            // same latent GQA defect; see the softmax_stats note).
            let k = t + e + 1u;
            let cc = r % uni.swa_d;
            let krow = ssd_h_row_base(l) + k * uni.swa_hqvd + kvh * uni.swa_d;
            acc = acc + pz * gterm * h_state[krow + cc];
        }
    }
    ssd_ws[swa_dq_at(t, l, r)] = acc * SWA_SCALE;
}

@compute @workgroup_size(64)
fn k_swa_bwd_dq_derot(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·h_q·(d/2); lane (t, head, pair i): in-place dQ = rot(dQ̂,
    // −f32(T₀ + t)·θ_i) (partner pairs race-free: c0/c1 writes stay within
    // the 2-word window of this lane).
    let lane = lid(gid);
    let pairs = uni.swa_hq * (uni.swa_d / 2u);
    if lane >= uni.chunk * pairs { return; }
    let t = lane / pairs;
    let rem = lane % pairs;
    let h = rem / (uni.swa_d / 2u);
    let i = rem % (uni.swa_d / 2u);
    let l = cur[10];
    let c0 = h * uni.swa_d + i;
    let c1 = c0 + uni.swa_d / 2u;
    let a = -f32(uni.cur_chunk_base + t) * ssd_ws[uni.swa_off_theta + i];
    let v0 = ssd_ws[swa_dq_at(t, l, c0)];
    let v1 = ssd_ws[swa_dq_at(t, l, c1)];
    let rot = swa_rope_rot(v0, v1, a);
    ssd_ws[swa_dq_at(t, l, c0)] = rot.x;
    ssd_ws[swa_dq_at(t, l, c1)] = rot.y;
}

@compute @workgroup_size(64)
fn k_swa_bwd_dk(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Chunk-truncated BPTT (swa-6): ring keys (window entries with key_pos <
    // T₀) contribute on the QUERY side only, with the ring frozen as
    // constants; their K/V side belongs to no chunk's backward — truncated;
    // query-side terms are kept with frozen ring constants. This kernel
    // covers IN-CHUNK keys only (the lane map is (s, r) over the staged
    // table).
    // lanes c·hkvd; lane (s, r): dK̂_s[r] = SWA_SCALE·Σ_{t} Σ_{h∈grp(r)}
    // p·(dsA − rsum)·Q̂_t[h·d + r%d] over the window entries seeing s,
    // ASCENDING t (association law).
    let lane = lid(gid);
    if lane >= uni.chunk * uni.swa_hqvd { return; }
    let s = lane / uni.swa_hqvd;
    let r = lane % uni.swa_hqvd;
    let l = cur[10];
    let W = uni.swa_window;
    let hkv = uni.swa_hqvd / uni.swa_d;
    let kvh = r / uni.swa_d;
    let heads_per_kv = uni.swa_hq / hkv;
    let h0 = kvh * heads_per_kv;
    var acc: f32 = 0.0;
    // ascending t (association law): the window law maps key s to query t at
    // e = W−1−(t−s); pairs (t, s) with t ≥ s and e < W.
    var t2: u32 = s;
    loop {
        if t2 >= uni.chunk || t2 >= s + W { break; }
        for (var hh: u32 = 0u; hh < heads_per_kv; hh++) {
            let h = h0 + hh;
            let e = W - 1u - (t2 - s);
            if t2 + e + 1u < W - cur[4] { continue; }
            let pz = ssd_ws[swa_p_at(t2, l, h, e)];
            let gterm = ssd_ws[swa_dsa_at(t2, l, h, e)] - ssd_ws[swa_rsum_at(t2, l, h)];
            acc = acc + pz * gterm * ssd_ws[swa_q_at(t2, l, h * uni.swa_d + r % uni.swa_d)];
        }
        t2 = t2 + 1u;
    }
    ssd_ws[swa_dk_at(s, l, r)] = acc * SWA_SCALE;
}

@compute @workgroup_size(64)
fn k_swa_bwd_dk_derot(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·h_kv·(d/2); lane (s, key-head g, pair i): in-place inverse
    // rotation of dK̂ (angle = −f32(T₀ + s)·θ_i); per-lane pair writes.
    let lane = lid(gid);
    let pairs = uni.swa_hkv * (uni.swa_d / 2u);
    if lane >= uni.chunk * pairs { return; }
    let s = lane / pairs;
    let rem = lane % pairs;
    let g = rem / (uni.swa_d / 2u);
    let i = rem % (uni.swa_d / 2u);
    let l = cur[10];
    let c0 = g * uni.swa_d + i;
    let c1 = c0 + uni.swa_d / 2u;
    let a = -f32(uni.cur_chunk_base + s) * ssd_ws[uni.swa_off_theta + i];
    let v0 = ssd_ws[swa_dk_at(s, l, c0)];
    let v1 = ssd_ws[swa_dk_at(s, l, c1)];
    let rot = swa_rope_rot(v0, v1, a);
    ssd_ws[swa_dk_at(s, l, c0)] = rot.x;
    ssd_ws[swa_dk_at(s, l, c1)] = rot.y;
}

@compute @workgroup_size(64)
fn k_swa_bwd_dv(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Chunk-truncated BPTT (swa-6): ring-pair dV is TRUNCATED (zeroed by
    // construction — this kernel only covers in-chunk keys); query-side
    // terms are kept with the frozen ring constants.
    // lanes c·hkvd; lane (s, r): dV_s[r] = Σ_t p(t, s, grp(r))·
    // (Σ_{h∈grp(r)} dA_{t,h}[r%d]), ASCENDING t.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.swa_hqvd { return; }
    let s = lane / uni.swa_hqvd;
    let r = lane % uni.swa_hqvd;
    let l = cur[10];
    let W = uni.swa_window;
    let hkv = uni.swa_hqvd / uni.swa_d;
    let h0 = (r / uni.swa_d) * (uni.swa_hq / hkv);
    let heads_per_kv = uni.swa_hq / hkv;
    var acc: f32 = 0.0;
    var t2: u32 = s;
    loop {
        if t2 >= uni.chunk || t2 >= s + W { break; }
        var da_sum: f32 = 0.0;
        for (var hh: u32 = 0u; hh < heads_per_kv; hh++) {
            da_sum = da_sum + ssd_ws[swa_da_at(t2, l, (h0 + hh) * uni.swa_d + r % uni.swa_d)];
        }
        let e2 = W - 1u - (t2 - s);
        if t2 + e2 + 1u >= W - cur[4] { acc = acc + ssd_ws[swa_p_at(t2, l, h0, e2)] * da_sum; }
        t2 = t2 + 1u;
    }
    ssd_ws[swa_dv_at(s, l, r)] = acc;
}

@compute @workgroup_size(64)
fn k_swa_grad_wq(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes n·d; lane (row r of the block-diagonal W_q, channel cc inside
    // the row's d-wide block): g_wq[r·d + cc] = Σ_t dQ_t[r]·
    // x_t[head(r)·d + cc] descending-t (reads the DE-ROTATED dQ).
    let lane = lid(gid);
    if lane >= uni.n * uni.swa_d { return; }
    let r = lane / uni.swa_d;
    let cc = lane % uni.swa_d;
    let l = cur[10];
    let hq = r / uni.swa_d;
    let twq = layer_tid(l, 9u);
    let bq = du(twq, D_SCRATCH_OFF) + r * uni.swa_d + cc;
    var acc: f32 = 0.0;
    var t2: u32 = uni.chunk;
    loop {
        if t2 == 0u { break; }
        t2 = t2 - 1u;
        acc = acc + ssd_ws[swa_dq_at(t2, l, r)]
            * acts[uni.off_a_normed + act_off(t2, l, hq * uni.swa_d + cc)];
    }
    g[bq] = acc;
}

@compute @workgroup_size(64)
fn k_swa_grad_wk(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes hkvd·n; lane (r, j): g_wk[r][j] = Σ_{s∈[0,c)} dK_unrot[s][r]·
    // x_s[j] descending-s.
    let lane = lid(gid);
    if lane >= uni.swa_hqvd * uni.n { return; }
    let r = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let twk = layer_tid(l, 10u);
    let bk = du(twk, D_SCRATCH_OFF) + r * uni.n + j;
    var acc: f32 = 0.0;
    var s2: u32 = uni.chunk;
    loop {
        if s2 == 0u { break; }
        s2 = s2 - 1u;
        acc = acc + ssd_ws[swa_dk_at(s2, l, r)]
            * acts[uni.off_a_normed + act_off(s2, l, j)];
    }
    g[bk] = acc;
}

@compute @workgroup_size(64)
fn k_swa_grad_wv(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes hkvd·n; lane (r, j): g_wv[r][j] = Σ_{s∈[0,c)} dV[s][r]·x_s[j]
    // descending-s.
    let lane = lid(gid);
    if lane >= uni.swa_hqvd * uni.n { return; }
    let r = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let twv = layer_tid(l, 11u);
    let bv = du(twv, D_SCRATCH_OFF) + r * uni.n + j;
    var acc: f32 = 0.0;
    var s2: u32 = uni.chunk;
    loop {
        if s2 == 0u { break; }
        s2 = s2 - 1u;
        acc = acc + ssd_ws[swa_dv_at(s2, l, r)]
            * acts[uni.off_a_normed + act_off(s2, l, j)];
    }
    g[bv] = acc;
}

@compute @workgroup_size(64)
fn k_swa_bwd_dx(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes c·n; lane (t, j): dX_t[j] = (block-diag Qᵀ term, see below) +
    // Σ_r w_k[r][j]·dK[t][r] + Σ_r w_v[r][j]·dV[t][r]; K/Vᵀ rows run
    // across the whole hkvd (row stride n — both correct as-is). Stages into
    // the PRE-EXISTING dnm region
    // (ssd_dnormed_at) — zero new backward words (item-2 re-stage law
    // precedent); k_ssd_bwd_norm is then DISPATCHED UNCHANGED.
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let j = lane % uni.n;
    let l = cur[10];
    let twq = layer_tid(l, 9u);
    let hq = j / uni.swa_d;
    let lcc = j % uni.swa_d;
    var acc: f32 = 0.0;
    // BLOCK-DIAG TRANSPOSE law: dX[h·d + local] sums the head's full ROW
    // block (rows h·d .. h·d+d−1) at column local, each scaled by that row's
    // dQ̂: dX[j] = Σ_{c'∈0..d} S[h·d + c', local] · dQ̂[h·d + c'] — row index
    // = the loop var (c'), column = j's own local channel (a CONSTANT inside
    // the loop; the old code indexed dQ̂ by j itself, collapsing every term
    // to dQ̂[j] regardless of c', the constant-index defect).
    for (var c2: u32 = 0u; c2 < uni.swa_d; c2++) {
        acc = acc + w[du(twq, D_SCRATCH_OFF) + (hq * uni.swa_d + c2) * uni.swa_d + lcc]
            * ssd_ws[swa_dq_at(t, l, hq * uni.swa_d + c2)];
    }
    let twk = layer_tid(l, 10u);
    let twv = layer_tid(l, 11u);
    for (var r: u32 = 0u; r < uni.swa_hqvd; r++) {
        acc = acc + w[du(twk, D_SCRATCH_OFF) + r * uni.n + j]
            * ssd_ws[swa_dk_at(t, l, r)];
        acc = acc + w[du(twv, D_SCRATCH_OFF) + r * uni.n + j]
            * ssd_ws[swa_dv_at(t, l, r)];
    }
    ssd_ws[ssd_dnormed_at(t, l, j)] = acc;
}

@compute @workgroup_size(64)
fn k_swa_ring_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes 2·W·hkvd @ wg 64; pure copy of the OLD ring (K̂ half + V half)
    // from h_state into swa_off_shadow — race-free by construction (every
    // read is from h_state's ring region, every write to a disjoint shadow
    // region; dispatch boundaries separate it from the roll).
    let lane = lid(gid);
    if lane >= 2u * uni.swa_window * uni.swa_hqvd { return; }
    let l = cur[10];
    let base = ssd_h_row_base(l);
    ssd_ws[uni.swa_off_shadow + lane] = h_state[base + lane];
}

@compute @workgroup_size(64)
fn k_swa_ring_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lanes 2·W·hkvd @ wg 64; ROLL (conv-law transposed):
    //   new_slot_k = (k + T < W) ? shadow[k + T] : staged_row(k + T − W)
    // for K̂ (first W·hkvd words) and V (the following W·hkvd words) —
    // identical to per-token rolling for every T (ring invariant
    // slot k ↔ T₀' − W + k).
    // RACE-FREE PROOF (wave C): every read comes from the SHADOW copy
    // (written by the k_swa_ring_shadow dispatch immediately before — a
    // separate serialization point) or from a READ-ONLY ssd_ws staged row
    // (in-chunk K̂/V rows), so no lane of THIS dispatch writes a word
    // another lane of THIS dispatch reads — unlike the conv's
    // single-dispatch roll (k_ssd_ring_commit reads old_slot[k+T] that lane
    // k+T in the same dispatch overwrites: the T<3 race), this structure is
    // mandatory at every chunk length.
    let lane = lid(gid);
    let half = uni.swa_window * uni.swa_hqvd;
    if lane >= 2u * half { return; }
    let l = cur[10];
    let T = uni.chunk;
    let row_base = ssd_h_row_base(l);
    // THE ROLL LAW (final form, the conv transposition — see the report):
    // a committed slot u = slot_k + T (slot_k = the lane's within-half SLOT)
    // holds the OLD ring slot u (the shadow copy is slot-major, so the old
    // slot rides shadow[lane + T·hqvd]) while u < W, else the staged row
    // s = u − W (s ∈ [0,T) because u < W+T always). NO below-global arm: the
    // host roll copies old slots wholesale and the entry ring's below-global
    // zeros are the ENTRY's construction property — zeroing here would
    // diverge from the host on any entry that carries stale content
    // (mirror-measured: the pure-copy form matches ulp-exactly; the zero
    // arm produced the slots-{3,4,5} garbage bitmap).
    let slot_u = (lane % half) / uni.swa_hqvd + T;
    let r2 = lane % uni.swa_hqvd;
    if slot_u < uni.swa_window {
        h_state[row_base + lane] =
            ssd_ws[uni.swa_off_shadow + lane + T * uni.swa_hqvd];
    } else if lane < half {
        h_state[row_base + lane] =
            ssd_ws[swa_k_at(slot_u - uni.swa_window, l, r2)];
    } else {
        h_state[row_base + lane] =
            ssd_ws[swa_v_at(slot_u - uni.swa_window, l, r2)];
    }
}
// ====================== end of deep.wgsl (wave C, swa) =====================
// ------------------------ end of deep.wgsl (wave B) ------------------------
// =================== item-4 (patch) — wave-4 GPU kernels ===================
// The seven patch kernels (L7): the two seams (pool-in k_patch_pool /
// pool-out k_patch_up and their backward twins) + the per-tier core pair
// (k_patch_core / k_patch_core_h — the race-free two-pair law). The op
// order is the HOST MIRROR's (eval::deep_forward_patch_pos / the eval.rs
// law block, wave 2) VERBATIM, bit-for-bit; sums ascend byte/tier order
// exactly as the mirror's f32 accumulation; the seeded patch tensors ride
// slots 9..12.
// Reciprocal law: EVERY 1/P and 1/cnt factor is the HOST-UPLOADED ladder
// word (the SPARE region — see patch_lad), a precomputed u32-bit f32 —
// never a division, never an in-kernel 1.0/x lowering divergence.
// TIER PHASES: a patched tier s ∈ [0, G) runs core(t) → core_h → the
// 6-kernel ssd chain → the next core's dispatch sets the next rate
// (b_rates reads rate_of(cur[10])); the HOST lane budgets are the FULL
// tier constants while the kernels gate on rate_of(cur[10]).
@compute @workgroup_size(64)
fn k_patch_skip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    if lane >= uni.chunk * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    // (the stream0 law): the stem's output residual row = the stem k_ssd_y's
    // UP-WRITE (stream0 = embed + y0 = the layer-1 input rows) — NOT the
    // layer-0 off_a_cell rows (thos are the stem's own Y rows; the
    // residual-add law).
    // item-4 (v5, R0-base fix): patch_r0_lane ALREADY carries the c·n base
    // (uni.patch_ws + c·n) — the wave-4 code double-added the base: reads
    // and writes landed at patch_ws + c·n + c·n + t·n + i (R1/D-input
    // garbage). THE FIX: the R0 lanes are bare word offsets — patch_ws +
    // t·n + i.
    ssd_ws[uni.patch_ws + lane] = acts[uni.off_a_in + act_off(t, 1u, i)];
}

// --- k_patch_pool: G lanes (one lane per (m, n)) — the SEAM-IN pool ---------
// Host op (the mirror's step 3): u_in(m) = (Σ ascending byte j of tier s)
// stream0_j × (1.0 / P) — the f32 sum THEN the reciprocal MULTIPLY. At a
// group seal, u_in(m) is also the byte m·P−1's block2 (the mirror's
// "at a completion byte this is exactly the sealed u_in(m)" — the SAME
// (sum, ×recip(P)) pair, bitwise).
@compute @workgroup_size(64)
fn k_patch_pool(@builtin(global_invocation_id) gid: vec3<u32>) {
    // lane = m·n + j; m = 0..G−1 (the FULL-tier patch rows)
    let lane = lid(gid);
    let gfull = k_patch_gfull();
    if lane >= gfull * uni.n { return; }
    let m = lane / uni.n;
    let j = lane % uni.n;
    let p = uni.patch_every;
    // sum: ASCENDING byte order — byte t of tier s is byte (m·P + t)
    // (the mirror's u_in_sum accumulation order); the reciprocal is the
    // HOST-UPLOADED ladder entry (no division anywhere).
    // item-4 (v5, R0-base fix): patch_r0_lane already carries the c·n base —
    // the wave-4 call added (m·P + b)·n + j ON TOP of the lane fn's own
    // offset, landing in R1 (D-input garbage). THE FIX: bare byte word
    // (m·P + b)·n + j (the R0 lane map — the k_patch_skip convention).
    var s: f32 = 0.0;
    for (var b: u32 = 0u; b < p; b++) {
        s = s + ssd_ws[uni.patch_ws + (m * p + b) * uni.n + j];
    }
    let recip_p = patch_lad(p);
    // output: the R3 pooled rows; PLUS the SEAM-TWIN write into the tier-0
    // patch-rate act words (the L3 law's x-pointer: layer 1's patch-rate
    // residual stream IS the pooled rows — the off_a_in(m, 1) row words are
    // OVERWRITTEN from the stream0 copies (the stem's k_ssd_y up-write); the
    // stream0 copies live in R0 (the skip).
    // item-4 (v5, R3-base fix): same double-add class on the R3 write — the
    // bare offset (G·n base carried by the lane fn; bare = m·n + j).
    ssd_ws[patch_r3_bare(m * uni.n + j)] = s * recip_p;
    acts[uni.off_a_in + act_off(m, 1u, j)] = s * recip_p;
}

// --- k_patch_core: per patched layer (the T-ARM, G·n lanes) ---------------
// THE TWO-PAIR LAW (the h-write race's lawful split — see the engine's
// dispatch chain): the core's TWO arms are TWO dispatches —
//   (1) k_patch_core (the T-ARM): t = (W_patch·x)[i] over q cols, written to
//       the SPARE X-SAVE staging (per tier) — the x-reads (off_a_in(m, l))
//       are READ-ONLY in this dispatch (nothing writes them) → no
//       cross-lane write/read race; the bwd_core's dW_patch reads the
//       staged x rows (the exact forward inputs).
//   (2) k_patch_core_h (the H-ARM): h = off_a_in(m, l) + XSAVE(m)[i], written
//       in place at off_a_in(m, l) — the dispatch's ONLY writes are the
//       lane's own (m, i) slot → no race (the reads are of the lane's own
//       row word + XSAVE).
// THE X-POINTER (the residual-stream law): layer l's patch-rate INPUT rows
// (the pooled seam rows at l == 1; the previous tier's k_ssd_y up-rows at
// l ≥ 2) live at acts[off_a_in + act_off(m, l)] — the h-add goes IN PLACE
// at the SAME (m, l) row (the residual-add law: the add lands ON ITS OWN
// INPUT ROW — the byte-2 probe lesson; the next tier's k_ssd_y up-write
// advances the stream to (m, l+1)). The two-pair split keeps the race
// absent (the t-arm's x-reads run in a COMPLETE dispatch before the
// h-arm's own-lane in-place write).
@compute @workgroup_size(64)
fn k_patch_core(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let rt = rate_of(cur[10]);
    if lane >= rt * uni.n { return; }
    let m = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[10];
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < uni.patch_q; r++) {
        acc = acc + w[patch_w_patch_at(l, i, r)]
            * acts[uni.off_a_in + act_off(m, l, r)];
    }
    ssd_ws[patch_xs(m * uni.n + i)] = acc;
}

// --- k_patch_core_h: per patched layer (the H-ARM, G·n lanes) -------------
// h = off_a_in(m, l) + XSAVE(m)[i] (the L3 core residual FIRST — h is the
// ssd chain's input row); written IN PLACE to off_a_in(m, l). RACE-FREE
// (the only writes are the lane's own (m, i) word; the reads are the same
// word (the lane's own row) + XSAVE (read-only); the t-arm's x-reads ran
// in a separate serialized dispatch). Dispatched IMMEDIATELY after
// k_patch_core (the two-pair law).
@compute @workgroup_size(64)
fn k_patch_core_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let rt = rate_of(cur[10]);
    if lane >= rt * uni.n { return; }
    let m = lane / uni.n;
    let i = lane % uni.n;
    let l = cur[10];
    let x = acts[uni.off_a_in + act_off(m, l, i)];
    let t = ssd_ws[patch_xs(m * uni.n + i)];
    acts[uni.off_a_in + act_off(m, l, i)] = x + t;
}

// --- k_patch_up: c lanes — the SEAM-OUT (one fused lane per byte) ----------
// Host op order VERBATIM per byte j:
//   block1 = u_out(tier − 1) (the CAUSALITY law): the ZERO arm when
//             tier == 0 (u_0 ≡ 0, the L1 zero arm — never a stored row);
//             else the LAST PATCHED layer's OUTPUT residual row of the
//             PREVIOUS COMPLETE group — acts[off_a_in(t, L−1)] (the patched
//             chain's k_ssd_y up-write: the residual stream the seam reads;
//             the SAME row word this kernel then adds z to — the same-lane
//             read-then-write, race-free). NEVER the byte's own group's row
//             (the L1 v4 law).
//   block2 = R1's second half — the pooled-row copy (the seal-byte law:
//             at the seal byte this IS the sealed u_in(m) — the SAME
//             (sum, ×1/P) bits; the staging rows' R0 reads ride the bits).
//   x̂[i]   = d_0[i] + Σ_r D[i][r]·in[r]  (ascending r; R2 word stored),
//   z[i]   = Σ_r W_d[i][r]·x̂[r]        (ascending r),
//   d_in[j][i] = acts[off_a_in(j, L−1)] + z[i]  (the decoder's kept row +
//             the seam: the wave-2 mirror's "the residual add lands ON ITS
//             OWN INPUT ROW" — the y-add rides this row via the chain's own
//             residual add).
@compute @workgroup_size(64)
fn k_patch_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = lid(gid);
    if j >= uni.chunk { return; }
    let n = uni.n;
    let tier = patch_tier(j);
    let seam_l = uni.layers - 2u;
    // block1 (the CAUSALITY LAW, v4): u_out(tier − 1) from the B1 STAGING
    // (the k_patch_stage_out copy of the last patched layer's residual rows
    // — SEALED before the seam runs; the ZERO arm at tier 0).
    let in1 = uni.patch_ws + uni.chunk * n + j * 2u * n;
    for (var i = 0u; i < n; i++) {
        var b1: f32 = 0.0;
        if tier != 0u {
            b1 = ssd_ws[patch_b1((tier - 1u) * n + i)];
        }
        ssd_ws[in1 + i] = b1;
    }
    // block2 = u_curr(j) = the running prefix mean over the byte's OWN group
    // (bytes ≤ j ONLY): the EXACT pinned form (the ascending sum × the
    // reciprocal bit) — Σ_{b = 0..cnt−1} R0[(tier·P + b)·n + i] × (1/cnt).
    // (At the seal byte cnt == P this IS the pooled row — the SAME
    // (sum, ×1/P) bits, the mirror's "at a completion byte this is exactly
    // the sealed u_in(m)".)
    let in1b = in1 + n;
    let cnt = (j - tier * uni.patch_every) + 1u;
    let lad = patch_lad(cnt);
    for (var i = 0u; i < n; i++) {
        var s2: f32 = 0.0;
        for (var b: u32 = 0u; b < cnt; b++) {
            s2 = s2 + ssd_ws[uni.patch_ws + (tier * uni.patch_every + b) * n + i];
        }
        ssd_ws[in1b + i] = s2 * lad;
    }
    // x̂ = D·in + d_0 (the R0 fp16 d_0 read exactly; ascending r).
    for (var i: u32 = 0u; i < n; i++) {
        var xh: f32 = patch_d0_row(seam_l, i);
        for (var r: u32 = 0u; r < 2u * n; r++) {
            xh = xh + w[patch_d_at(seam_l, i, r)] * ssd_ws[in1 + r];
        }
        ssd_ws[patch_r2_bare(j * n + i)] = xh;
    }
    // z = W_d·x̂ (ascending r) + the SKIP: d_in = stream0_j (the R0 skip —
    // the decoder's (j, L−1) input rows are never pre-seated by another
    // kernel; the R0 copy IS the stream0 value the U-Net skip re-enters)
    // + z. WRITE the decoder's off_a_in row (the chain's input rows are
    // byte-rate — the u rows the chain's machinery consumes at the
    // decoder's k_scan_norm).
    for (var i: u32 = 0u; i < n; i++) {
        var zacc: f32 = 0.0;
        for (var r: u32 = 0u; r < n; r++) {
            zacc = zacc + w[patch_w_d_at(seam_l, i, r)]
                * ssd_ws[patch_r2_bare(j * n + r)];
        }
        let kept = ssd_ws[uni.patch_ws + j * n + i];
        acts[uni.off_a_in + act_off(j, uni.layers - 1u, i)] = kept + zacc;
    }
}

// --- k_patch_stage_out: G lanes — the u_out STAGING copy -------------------
// The last patched layer's OUTPUT residual rows (the k_ssd_y UP-ROWS at
// (t, L−1)) copied INTO the B1 staging (a SEALED source: the seam's byte
// rows (t, L−1) are later OVERWRITTEN by the z-add (the stream0+z values);
// the block1 gather must read the PRE-seam rows). Race-free by the
// dispatch boundary (the staging copy runs BEFORE the seam's z-adds).
@compute @workgroup_size(64)
fn k_patch_stage_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let gfull = k_patch_gfull();
    if lane >= gfull * uni.n { return; }
    let t = lane / uni.n;
    let i = lane % uni.n;
    ssd_ws[patch_b1(lane)] =
        acts[uni.off_a_in + act_off(t, uni.layers - 1u, i)];
}

// --- k_patch_bwd_up: c lanes — the SEAM-OUT BACKWARD -----------------------
// Host op order VERBATIM per byte j (the decoder chain's backward has
// produced the decoder's dY on its per-t input-row region ssd_din_at):
//   dz[i] = ssd_ws[ssd_din_at(j, L−1, i)]   (the decoder's dY = the
//             mirror's dz; the chain's dx term already rides it),
//   dx̂[i] = Σ_r W_d[r][i]·dz[r]             (W_d's TRANSPOSE, ascending r),
//             staged in R2 (overwriting the forward x̂ — the mirror's
//             [dx̂ → x̂] backward-reuse law; dW_d's x̂ reads ride the
//             SECOND-half [in words] staging in the kernel pairs).
//   dIn[r] = Σ_i D[i][r]·dx̂[i]             (D's TRANSPOSE, the 2n word),
//             staged in R1's SECOND half (dIn; the per-byte dD/dW_d/d_d0
//             grads ride the per-(i, r) lanes below — the k_swa_grad_wq
//             per-lane Σ_j pattern, byte j = this lane's byte).
// NOTE (the byte j lane's dW_d cell): one lane (j, i) adds its OWN byte's
// contribution; the final gradient needs the cell's Σ over ALL bytes —
// the k_swa_grad_wq pattern walks j INSIDE the lane. HERE the byte j lane
// stages per-byte cells (R1/R4 rows) — the per-(i, r) grad lanes walk
// Σ_j in k_patch_bwd_pool? NO — the (i, r)-cell lanes CANNOT walk Σ_j
// there (the bwd_pool kernel's lane map is c·n). LAW: the seam grads are
// written by PER-BYTE lanes into g DIRECTLY (one = per byte — the
// k_ssd_bwd_grads per-T pattern: k_decode's g rows are per-lane assigned,
// the grad-accumulator kernels walk Σ per (row, col) lane). The seam
// grads are Σ_j — so the (i, r) CELL lanes walk Σ_j in a SECOND seam
// kernel (k_patch_bwd_up's arm (b), the per-(i, r) pairs: k_patch_bwd_pool
// is the SEAM-IN fan + the (i, r) seam-grad arms). The engine dispatches
// k_patch_bwd_pool AFTER k_patch_bwd_up (the byte-lane staging of R1's
// dIn rows is COMPLETE when the (i, r) lanes read them).
@compute @workgroup_size(64)
fn k_patch_bwd_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    // PER-BYTE lane j: dz → dx̂ (R2) → dIn (R1 SECOND HALF 2n row) — the
    // dU stage the bwd_pool fan consumes. (The (i, r) cell-grad arms are
    // k_patch_bwd_pool's SECOND arm — see there.)
    let j = lid(gid);
    if j >= uni.chunk { return; }
    let n = uni.n;
    let seam_l = uni.layers - 2u;
    let l_dec = uni.layers - 1u;
    // dx̂ = W_dᵀ·dz (ascending r; overwriting the forward x̂ in R2).
    for (var i: u32 = 0u; i < n; i++) {
        var dxh_i: f32 = 0.0;
        for (var r: u32 = 0u; r < n; r++) {
            dxh_i = dxh_i + w[patch_w_d_at(seam_l, r, i)]
                * ssd_ws[ssd_din_at(j, l_dec, r)];
        }
        ssd_ws[patch_r2_bare(j * n + i)] = dxh_i;
    }
    // dIn = Dᵀ·dx̂ (the 2n word, ascending r) — item-4 (v5, the R5
    // REDIRECT): the fresh BACKWARD staging tier patch_r2_back (2·c·n) —
    // the forward 2n in_f rows in R1 stay INTACT (the seam-grad cells
    // and the fan arms read the FORWARD values; the wave-4 code
    // OVERWROTE them in R1 and derived block2 garbage in the dW_d cells).
    let in1 = uni.patch_ws + (5u * uni.chunk + 2u * patch_rate_full()) * uni.n
        + j * 2u * n;
    for (var r: u32 = 0u; r < 2u * n; r++) {
        var dacc: f32 = 0.0;
        for (var i: u32 = 0u; i < n; i++) {
            dacc = dacc + w[patch_d_at(seam_l, i, r)]
                * ssd_ws[patch_r2_bare(j * n + i)];
        }
        ssd_ws[in1 + r] = dacc;
    }
}

// --- k_patch_bwd_core: per patched layer — dW_patch + d-x rows -------------
// Host op order VERBATIM per patched layer l (the v5 SOURCE LAW: this kernel
// runs AFTER k_ssd_bwd_norm — the engine's v5 order — and its ds rows are
// the RAW ssd_dy rows (ssd_dy_at(m, l)) — bwd_norm's select INPUT: the d(h)
// rows WITHOUT the conv-dx term (the conv maps x̃, a DIFFERENT tensor; its
// dX̃ chain carries NO patch-core gradient — the wave-4 code read the
// ssd_din rows (dy + conv-dx = LAST-CHUNK STALE at dispatch time: bwd_norm
// runs after the old insertion point) — BOTH defects fixed here).
//   dW_patch[i][r] = Σ_m ds[m][i]·x_row(m)[r]   (n·q cell lanes walking
//             Σ_m ASCENDING — the k_swa_grad_wq per-lane walk pattern; the
//             x rows = the SPARE XSAVE rows of THIS tier (the exact
//             forward patch-rate inputs — the k_patch_core t-arm's staging;
//             no (h − t) re-derivation, no read of the overwritten offs)),
//   d_x(m)[i] = ds[m][i] + Σ_r W_patch[r][i]·ds[m][r]  (per (m, i) lanes;
//             the residual straight-through FIRST (the ds add), then the
//             transposed core (ascending r)) — staged into R4 (the d-U rows)
//             and routed to the NEXT tier's dy rows by k_ssd_bwd_gnorm's
//             copy-with-R4-add (the v5 R4 fan law: patch-rate d-u rows NEVER
//             re-pool mid-chain — the mirror law).
@compute @workgroup_size(64)
fn k_patch_bwd_core(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let rt = rate_of(cur[10]);
    let l = cur[10];
    // arm (a): lanes 0..n·q — the dW_patch cells.
    if lane < uni.n * uni.patch_q {
        let i = lane / uni.patch_q;
        let r = lane % uni.patch_q;
        let wp = patch_patch_tid(l);
        let bw = du(wp, D_SCRATCH_OFF) + i * uni.patch_q + r;
        var acc: f32 = 0.0;
        for (var m: u32 = 0u; m < rt; m++) {
            acc = acc + ssd_ws[ssd_dy_at(m, l, i)]
                * ssd_ws[patch_xs(m * uni.n + r)];
        }
        g[bw] = acc;
        return;
    }
    // arm (b): lanes n·q..n·q+G·n — the d-x rows (the straight-through +
    // transposed core; ascending r) — staged into R4 (the d-U rows: layer 1's
    // rows are the bwd_pool fan's read; the deeper tiers' rows are routed to
    // the next tier's dy stash by the gnorm copy's R4 add).
    let lane2 = lane - uni.n * uni.patch_q;
    if lane2 >= rt * uni.n { return; }
    let m = lane2 / uni.n;
    let i = lane2 % uni.n;
    var dxi: f32 = ssd_ws[ssd_dy_at(m, l, i)];
    for (var r: u32 = 0u; r < uni.patch_q; r++) {
        dxi = dxi + w[patch_w_patch_at(l, r, i)]
            * ssd_ws[ssd_dy_at(m, l, r)];
    }
    ssd_ws[patch_r4_bare(m * uni.n + i)] = dxi;
}

// --- k_patch_bwd_pool: the seam-in backward — c·n fan lanes + seam grads ---
// Host op order VERBATIM (the L4 seam-in backward), TWO ARM FAMILIES in one
// dispatch by the lane map:
//   lanes 0..c·n — THE FANS (per element (i, j)):
//     (a) tier arm (dU(u_in(t)) rows = R4 — layer 1's d-x rows):
//             += R4[(i/P)·n + j] · recip_P   (the ×(1.0/P) MULTIPLY, the
//             mirror's seam-in fan; ASCENDING member order within each
//             accumulator term — lane (i, j) is exactly ONE (row, element)
//             pair, no reassociation anywhere),
//     (b) decode arm: += R1_second[(2n−n+r)][j] · recip_cnt[(j mod P) + 1]
//             (the mirror's u_curr Jacobian, cnt = the prefix count),
//     and (c) the DUAL WRITE: the seed path ssd_ws[ssd_dy_at(i, 0, j)] =
//             acc (layer 0's backward chain reads EXACTLY this — the select
//             law; aux's copy is read (i) by k_ssd_seed_dy (dead rows —
//             harmless) and (ii) as the DECODER's seed (kept intact for
//             test-1b's R4 readback) — the mirror's d(stream0) rows have
//             NO other GPU reader (layer 0's conv x̃ rows are the conv's own
//             normed-x staging, NOT the stream0 rows)).
//   lanes c·n .. c·n+n² — the dW_d seam cells (i, r): Σ_j-over-bytes walk
//         (dz = ssd_din_at(j, L−1, i); x̂ = the FORWARD x̂ recomputed exactly:
//         d_0 + D·[block1 | reblock2], reblock2 = block1's (sum, ×1/P) bits
//         − s0[j] — all read-only regions at this point).
//   lanes c·n+n² .. c·n+3n² — the dD seam cells (i, r): Σ_j dx̂_F·in_f.
//   lanes c·n+3n² .. c·n+3n²+n — the d_d0 lanes (i): Σ_j dx̂_F[j][i].
@compute @workgroup_size(64)
fn k_patch_bwd_pool(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lane = lid(gid);
    let n = uni.n;
    let cn = uni.chunk * n;
    if lane < cn {
        let i = lane / n;
        let j = lane % n;
        let cnt = patch_cnt(i);
        var acc: f32 = 0.0;
        // item-4 (v5, R4-base fix): bare offset — the wave-4 code
        // double-added the R4 base (reads landed past R4).
        acc = acc + ssd_ws[patch_r4_bare((i / uni.patch_every) * n + j)]
            * patch_lad(uni.patch_every);
        // (b) THE U_CURR JACOBIAN (v5, the member-walk fix): d(u_curr(j))/d
        // s0(i) = (i in j's group AND i ≤ j) ? 1/cnt(j) : 0 — a walk over the
        // group's members ≤ j, NOT a diagonal. dIn's second half (the 2n
        // dIn stage, row j) carries the u_curr-row gradient of EVERY byte j'
        // ≥ i in the group; each accumulates with its own 1/cnt(j').
        var dacc: f32 = 0.0;
        for (var b: u32 = 0u; b < cnt; b++) {
            let i2 = (i / uni.patch_every) * uni.patch_every + b;
            dacc = dacc
                + ssd_ws[uni.patch_ws + uni.chunk * n + i2 * 2u * n + n + j]
                    * patch_lad(cnt - b);
        }
        acc = acc + dacc;
        // (c) the DUAL WRITE: layer 0's backward seed (the select reads
        // ssd_dy_at) + the decoder-seed aux row (the R4 readback source:
        // the mirror's d(stream0) rows carry BOTH the seam-in fan and the
        // seam-out decode arm).
        ssd_ws[ssd_dy_at(i, 0u, j)] = acc;
        aux[i * n + j] = acc;
        return;
    }
    let seam_l = uni.layers - 2u;
    let l_dec = uni.layers - 1u;
    // The seam cell grades: per cell (i, r) lanes walking the Σ_j byte
    // loop (the k_swa_grad_wq pattern; the forward rows are recomputed
    // EXACTLY in the host op order — the R0 skip (s0), the R1 first-half
    // block1, the re-derived block2).
    let lane2 = lane - cn;
    if lane2 < uni.n * uni.n {
        // dW_d[i][r] = Σ_j dz[j][i]·x̂_F[j][r]
        let i = lane2 / uni.n;
        let r = lane2 % uni.n;
        let twd = patch_wd_tid(seam_l);
        let bw = du(twd, D_SCRATCH_OFF) + i * n + r;
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < uni.chunk; j++) {
            let dz = ssd_ws[ssd_din_at(j, l_dec, i)];
            // x̂_F[j][r] = d_0[r] + Σ_r' D[r][r']·in_f[r'] (the exact
            // forward op order; in_f = [block1 | block2]).
            // item-4 (v5, FORWARD-VALUE STAGING fix): both blocks are READ
            // (bwd_up OVERWROTE dIn on top of the 2n stage in-place — the
            // wave-4 code derived block2 by an ALGEBRAIC REWRITE
            // (R1[j][n+r]·(1/P) − R0[j][r]), which equals full-mean − self,
            // NOT the prefix mean, and read the OVERWRITTEN stage anyway).
            // The bwd-up's dIn write is REDIRECTED to a fresh R2 tier
            // (patch_r2_back): the forward in_f rows STAY INTACT in R1 —
            // the exact forward values read directly.
            var xh: f32 = patch_d0_row(seam_l, r);
            for (var r2: u32 = 0u; r2 < 2u * n; r2++) {
                let inv = ssd_ws[uni.patch_ws + uni.chunk * n + j * 2u * n + r2];
                xh = xh + w[patch_d_at(seam_l, r, r2)] * inv;
            }
            acc = acc + dz * xh;
        }
        g[bw] = acc;
        return;
    }
    let lane3 = lane2 - uni.n * uni.n;
    if lane3 < 2u * uni.n * uni.n {
        // dD[r][r2] = Σ_j dx̂_F[j][r]·in_f[j][r2]  (dx̂_F = W_dᵀ·dz — the
        // v5 STAGED value: patch_r2_back's dx̂ rows — the R2 forward x̂ was
        // OVERWRITTEN at this point (bwd_up's reuse).
        let i = lane3 / (2u * n);
        let r2 = lane3 % (2u * n);
        let td = patch_d_tid(seam_l);
        let bd = du(td, D_SCRATCH_OFF) + i * 2u * n + r2;
        var acc: f32 = 0.0;
        for (var j: u32 = 0u; j < uni.chunk; j++) {
            var dxh: f32 = 0.0;
            for (var r: u32 = 0u; r < n; r++) {
                dxh = dxh + w[patch_w_d_at(seam_l, r, i)]
                    * ssd_ws[patch_r2_back(j * n + r)];
            }
            let inv = ssd_ws[uni.patch_ws + uni.chunk * n + j * 2u * n + r2];
            acc = acc + dxh * inv;
        }
        g[bd] = acc;
        return;
    }
    let i = lane3 - 2u * uni.n * uni.n;
    if i >= uni.n { return; }
    // d_d0[i] = Σ_j dx̂_F[j][i] (the v5 STAGED dx̂ — patch_r2_back)
    let td0 = patch_d0_tid(seam_l);
    let b0 = du(td0, D_SCRATCH_OFF) + i;
    var acc: f32 = 0.0;
    for (var j: u32 = 0u; j < uni.chunk; j++) {
        var dxh: f32 = 0.0;
        for (var r: u32 = 0u; r < n; r++) {
            dxh = dxh + w[patch_w_d_at(seam_l, r, i)]
                * ssd_ws[patch_r2_back(j * n + r)];
        }
        acc = acc + dxh;
    }
    g[b0] = acc;
}
// ================== item-4 (patch) — end of the wave-4 kernels =============
// --------------------------- end of deep.wgsl ------------------------------
