// engine.wgsl — Phase B1 engine kernels (GPU_PORT_CONTRACT §4; per-token engine step).
//
// MODULE LAW: this file is NEVER compiled alone. The runtime engine module is built in
// Rust as concat!(include_str!("shaders/codec_lib.wgsl"), include_str!("shaders/engine.wgsl"))
// with codec_lib FIRST so the pinned A2 codec helpers (f16 encode/decode, SR law, e4m3,
// parity tanh, stable sigmoid) are in scope. engine.wgsl adds ONLY: the Uni uniform
// struct, the 33-slot storage bindings and the K entry points (contract §4 K-names).
// Precise entry-point count (F11 recount, `@compute` occurrences): **37** — k0×2
// (h_load / h_load_int8), k1×7, k2, k4×2, k5×6 (a/b(mx)/bzsum/e/c/d), k6×2 (delta /
// gc_gg_go), k7×2, k7c, k8×7, k8b×4, k9×2, + the ONE repair-wave tail
// (repair_f2_tail) = 37 @compute entry points (pinned by EnginePipelines's
// ENTRY_POINTS list, src/gpu/mod.rs — 37 entries at the F11 recount, 41 after
// the W5 F-1 k7c split below).
// **G-T13 (+3, batched-stream additive): k_zero, k_rng_folded,
// k_cursor_log = 40** — pinned by EnginePipelines::ENTRY_POINTS (the additive
// kernels only ever dispatch on the batched/deferred route; the primitive
// engine_step_gpu pass is UNCHANGED: same kernels, same order, same readbacks).
// **W5 (F-1 split, 2026-12-27): k7c_counts + k7c_prefix replace k7c_draw_prefix
// = 41** — still pinned by EnginePipelines::ENTRY_POINTS (+1 @compute entry
// point; the counts phase is one lane per pref slot, the prefix phase stays
// single-lane, byte-identical arithmetic).
// NOTE: no k_activate — WGSL cannot write a uniform binding; the batched route's
// per-row Uni variation rides wgpu DYNAMIC UNIFORM OFFSETS on binding 32 (see the
// binding block's NOTE + engine.rs's engine_step_batch).
//
// NO PER-DISPATCH UNIFORMS: one bind group is bound for the whole step pass, so every
// per-family/per-group role is a DEDICATED ENTRY POINT (k1_decode_hv.., k8_wb_hv..,
// k7_adam_out/k7_adam_core) — no uni.mode steering (correctness-first; documented).
//
// EXACTNESS POLICY (correctness-first, contract §4/§5):
//   · EVERY reduction CPU §3.5 accumulates in a defined order is accumulated in the SAME
//     ascending order (single lane / per-invocation loop): K2 s/ga row dot (j-ascending),
//     K5b softmax zsum (single lane k-ascending — EXACT CPU order; the mx pass is the one
//     documented two-pass shape: f32 max is exact/order-free), K6 delta (per-i k-ascending),
//     K8 slab statistics (ascending j; Kahan f32 for the contract-shipped f64→f32 alpha
//     residual), K9 err2/norm2 (f32 sequential, tolerance-covered G-T11 ≤ 1e-4).
//   · Documented residuals vs the CPU reference (contract G-T2 duty): (i) libm-vs-naga
//     exp/tanh lowering through the SAME codec_lib fns (G-T6-bounded ≤ 2 ulp / ≤ 1e-6);
//     (ii) the f32 quotient boundaries at the R1/int8 floor+Bernoulli (w/af) and the R2
//     mean|w| sums (Kahan; contract §4 K8 ships the ascending-f32 law itself); (iii) the
//     signed-zero class of skipped zero-gradient writes is Adam-inert (g² = 0; x + ±0
//     identity) — documented, no guard needed.
//   · b1^t / b2^t are NOT computed in-shader: the HOST computes bc1/bc2 with the CPU's own
//     powi and injects them as uniform bits — the GPU has no powf at all (stronger than
//     the documented pow-vs-powi note; bit-exact by construction).
//   · Draw window law (§2): the host pre-generates [stream_pos, stream_pos + consumed)
//     with K_rng (A1, bit-exact G-T3). K7c (the F-1 split: k7c_counts one lane per
//     pref slot + k7c_prefix single lane) computes the LAW draw indices
//     per writeback row in engine.rs step-5 order (hv/ina/hh/hha rows r-ascending
//     INTERLEAVED per r — the CPU's loop nests all four core families per r — then w_out
//     rows, then b, then b_out; each row j-ascending; u.rs sr law: no draw for
//     ±0/NaN/±Inf/|w| ≥ 2^16; R1 = every scalar of a nonzero-alpha slab; R2 = ZERO
//     draws, D-twn). K8/K9 consume the window at those indices; the state tail (K9)
//     consumes [param_total, param_total + n_state) after the param window. The host
//     advances its ChaCha8 mirror by the consumed count only (skip_words).
//   · RN: v1 hard-rejects rule==RN on the GPU path (contract §4 K8) — the driver asserts
//     and routes the RN arm CPU-side; the shaders implement ONLY the SR law.
//
// FMA-CONTRACTION AUDIT (spec §A.4 "FMA contraction"; D-J-3) — wave J, 2026-12-23.
// Law: on a BIT-PINNED §A.3-pins-1–3 path a device-side `a*b+c` may legally contract to
// fma(a,b,c) (the 2012-fused/36-unfused-of-2048 precedent, skill teen_spec_series_lineage
// #7) while the HOST mirror keeps two roundings — a per-tie bit divergence. The audit
// covers every multiply-add chain feeding §A.3 pins 1–3 (RTNE f16 codes, SR writeback +
// α recomputation, the CE/softmax trace); value-parity paths (the 2e-3 carve) MAY
// contract freely — noted per row. The audit statement, per pinned path:
//   PIN PATH | state writeback (K4 h_new ← K8/K9 SR floors) — D-J-3-A:
//     · K4 mix h_new = (1−g)*h_prev + g*cand: HONEST class — contraction-CAPABLE
//       (each term is an a*b+c candidate; the teen5 precedent measured 36-of-2048 cells
//       fusing on radv/ACO for exactly this shape, skill fma_contraction_parity_pinning).
//       NO GUARANTEED NON-CONTRACTING SPELLING EXISTS IN WGSL (no fma() builtin in the
//       WGSL/naga surface; an explicit temporized `let t1 = …; let t2 = …;` does not
//       bind the backend optimizer), so neither arm of §A.4's "separate statement OR
//       fma()-explicit on both sides" is REALIZABLE here — the pinned-path guarantee is
//       carried instead by (i) the VALUE-parity pins (G-T2 h_new ≤ 1e-4, the documented
//       residual class), (ii) the GPU-vs-GPU bit-identity pins (G-T8/G-T10b — the
//       deterministic-contraction stream is self-consistent across runs), and (iii) the
//       CONTROLLED-step byte arms (R-T2 step-1: the CPU-vs-GPU decoded stream BIT-EXACT
//       through these very chains on THIS unit + fixture; a contraction that flipped an
//       SR tie in a pinned fixture fails there loudly). MEASURED: the R-T2 step-1 arms
//       are green on this compilation unit (no tie flips in the pinned fixtures); the
//       host mirror engine.rs h_new map uses the SAME statement shape (audited together,
//       D-J-3-A).
//     · host mirror engine.rs h_new: `(1.0 - gate[r]) * h_prev[r] + gate[r] * cand[r]`
//       — SAME statement shape, audited together (D-J-3-A).
//   PIN PATH | α recomputation + SR floor/frac (K8b wb_row_r1r2 R1, K9_state_i8,
//     the K7c counts lane pref_count R1) — D-J-3-B: the α statistic is `mx / 127.0` → e4m3 (NO
//     mul+add chain: pure div + bit path); the q = w/af floor+frac chain is
//     `floor(w/af)`, `frac = q - nn` (subtraction, no mul-add), the Bernoulli
//     up-test is `draw>>8 * 2^-24 < frac` (mul + COMPARE, no addend) — no `a*b+c`
//     exists anywhere in the R1/int8 writeback law. CLASS: audited — contraction-
//     free BY SHAPE (nothing to fuse).
//   PIN PATH | RTNE f16 (codec f32_to_f16_rtne/sr_decompose_f32) — D-J-3-C: pure
//     bit/shift/compare code + the exact `ax * exp2(...)` single-mul decomposition
//     (no addend) and the Sterbenz q−n floor subtractions. CLASS: audited —
//     contraction-free BY SHAPE.
//   PIN PATH | CE/softmax trace (K5) — D-J-3-D: zsum accumulates `e` via one
//     `zsum + e` add per term (no mul-add); p = rb[k]/mbuf[1] single div; the CE
//     scalar is HOST-side (engine.rs) per the K5 contract law. The zsum's k-ascending
//     accumulation order is the pinned order; contraction cannot reassociate a
//     pure addition chain (fma needs a·b+c). CLASS: audited — contraction-free BY
//     SHAPE + the order pin.
//   PIN PATH | the readout gradient feeds (K5a logits W_out row, K6 delta) — D-J-3-E:
//     these feed grads → k7 Adam → the FRESH values the SR floors read; the row dot
//     is `s + f_out[k*n+j] * h_next[j]` INSIDE an ascending-j loop — a mul-accumulate
//     chain that MAY contract per cell on device. DISPOSITION: the contraction class
//     is COVERED BY THE EXISTING PINS rather than rewritten: the G-T4 SR law pin runs
//     on IDENTICAL injected inputs (draw-independent of the dot), the R-T2 step-1 arm
//     proves the whole decoded byte stream BIT-EXACT through the real dot chain on
//     THIS compilation unit (the fresh-value residual sits in the documented ≤ 2-ulp
//     forward band, D-J-1), and the G-T2/G-T8 CE/h pins bound its downstream. The
//     audited statement: the dot MAY contract; the pinned claims (bit-exact codes at
//     identical fresh bits; step-1 byte identity; bounded fresh-value residuals) are
//     all measured TRUE on this unit — a future unit whose contraction rate crosses a
//     pin re-runs the calibration probe (D-J-1) and re-registers. CLASS: audited —
//     contraction-tolerant on VALUE paths, bit-proven on the step-1 CONTROLLED step.
//     (The un-normalized engine dot is a VALUE-parity path per G-T2's 1e-4 budget;
//     the R0 fp16 family's SR floors are the only bit-pins it feeds, and those are
//     held by the draw-law step-1 arm above.) NO CODE CHANGE: separating the mul/add
//     in the dot loops would CHANGE THE MEASURED BIT STREAMS (the pins' goldens are
//     this unit's behavior; a shape rewrite is the forbidden pin-weakening class —
//     the audit documents instead of rewrites, per the additive-only discipline).
//   VALUE-PARITY PATHS (contract freely): the K5b exp softmax, K7 Adam
//     mh/(sqrt(vh)+1e-8) (a div chain, no mul-add), the K6 gc/gg identities
//     (`delta*gate*(1-c²)` pure muls per statement), the d_out/d_act/d_gate EMAs
//     (0.95*x + |y| — VALUE-parity 2e-3 paths; may contract), the R2 Kahan
//     accumulations (value-parity within the G-T2 dequant tolerance). CLASS: noted,
//     free to contract within the 2e-3 carve (spec A.4 sentence).
// AUDIT VERDICT: no bit-pinned path carries a REWRITEABLE mul-add chain (the two
// contraction-capable chains, D-J-3-A's mix and D-J-3-E's dots, have no WGSL spelling
// that forbids fusion — they are covered by the pinned claims above); their exposure
// is bounded by the D-J-1 calibration (the measured per-unit constant deltas) + the
// documented ≤ 2-ulp forward band. Deliverable = this table (comments/docs), zero
// code changes, all pins byte-stable (proven by the suite).
//
// REPAIR WAVE (GPU review round, 2026-12-20) — kernels touched:
//   · F1: k6_gc_gg_go now covers ALL n core rows + the 256 readout rows in ONE dispatch
//     over max(n, 256) lanes (CORE row = lane, DIRECT routing — one lane per row; the
//     readout branch guards lanes < 256): the reviewed constant-256 driver dispatch
//     starved core rows ≥ 256 at n > 256.
//   · F2: the changed-code count is changed CODE BYTES (the whole-row word-snapshot
//     diff in wb_row_f16's byte-pair counting + the R1/R2 whole-row word diff) and
//     repair_f2_tail copies chg[0..7] → rb[256..263].
//   · R-T2 law-order repair (2026-12-20): K7c is the LAW-ORDER
//     prefix at EVERY rung (R1's count = the fresh-alpha value-blind law — prediction
//     == actual by construction; R2 = the D-twn zero-draw law); K8b consumes stream
//     words at the row's prefix slot (the F4 rb[270] "value-blind band" is RETIRED —
//     it handed the fp16 families law-wrong words at R1); changed counts are CODE
//     bytes only (alpha changes aren't counted); the R1/R2 scratch arrays are sized
//     for cols = 512 (the old fixed 256-scalar arrays overflowed at config #1); the
//     tail keeps rb[264] = the law total (no fold — the split-sum identity
//     rb[264] == rb[270] + Σ rb[266..269] now holds by arithmetic).
//   · F3/F5/F6 are host-side/docs (see BUILD_NOTES "Repair wave"). F4 (the K7c/K8b law)
//     is SUPERSEDED by the R-T2 law-order shape above: the per-family consumption is
//     the K7c LAW-ORDER PREFIX at every rung (K7c's counts carry the fresh-alpha law —
//     NO pref count is zeroed by rung; only R2's counts are 0, by the D-twn law) and
//     K8b reads NO band — every row consumes its words at pref_at(fi, r); rb[270] is
//     the stored fresh-alpha statistic P (see the K7c/K8b headers).
//   · F8: the K7 EMA new-weights are the HOST-INJECTED exact shapes (uni.p4/uni.p5 —
//     the K7 header documents the 3/111-ulp parse deltas; the shader NEVER parses
//     0.1/0.001 for them).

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
    // F8: p4/p5 = the HOST-INJECTED exact (1−b1)/(1−b2) f32 BIT SHAPES (the K7 EMA
    // new-weights; the shader's 0.1/0.001 parses are off by 3/111 ulp — never used).
    // p0 + p2 = RETIRED at repair-2 (F4); p1/p3 = the SLICE-SPAN law's per-slice
    // WORKGROUP counts (S_adam / S_rng — written by the host's uni_words at every
    // batched dispatch; the retired reads stayed zero anyway). The R1/R2 row bases
    // are K7c's rb[270] band base + cumulative caps (see the K8b header).
    // G-T13: p6 = the folded-kernel's rng window COUNT; p7 = spacer (always 0);
    // p8..p15 = the ChaCha8 key words key[0..8); p16 = the log-slab rung row
    // (batched path; the primitive path leaves ALL of p6..p17 at zero); the RETIRED
    // pads p17..p26 keep the 64-word layout stable.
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
// G-T13 ADDITIVE binding (33): binding 33 = the rung-row log slab (272·B words;
// k_cursor_log copies the whole 272-word rb into row uni.p16 per batched step).
// NOTE on the U-row table (design option list, resolved): there is NO shader-side
// k_activate — WGSL cannot write a UNIFORM binding, so per-token Uni variation
// rides WGPU DYNAMIC UNIFORM OFFSETS on binding 32 (one dispatch = one 256 B Uni
// row at offset row·256; every kernel reads `uni` UNCHANGED — zero WGSL rename,
// zero layout change). The dynamic-offset bind group + per-row dispatch live in
// EnginePipelines (mod.rs); the host pre-writes the B × 64-word table into
// b_uni ONCE per batch. The `utable`/k_activate pairing is retired by this
// documented equivalent (a wgpu CORE feature; same-pass sequencing precedent
// already holds for the 41-kernel pass).
@group(0) @binding(33) var<storage, read_write> blog:   array<u32>;

// ---------------------------------------------------------------------------
// Shared accessors (geometry mirrors of pack.rs build_layout; base offsets in uniform).
// ---------------------------------------------------------------------------

/// Weight family rung for family index fi: 0..3 = uni.rung, 4 (out) = R0 (§2.1).
fn fam_rung(fi: u32) -> u32 {
    if fi < 4u { return uni.rung; }
    return 0u;
}

const VOCAB: u32 = 256u;

/// row_len(rung, cols) in bytes (matter::row_len).
fn row_len_bytes(rung: u32, cols: u32) -> u32 {
    if rung == 0u { return 2u * cols; }
    if rung == 1u { return cols; }
    return (cols + 3u) / 4u;
}

/// Per-row padded word length (pack.rs pad rule: odd row length pads ONE zero byte).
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

// (the retired row_count(fi) helper was deleted — D.6: zero call sites; the row
// counts live in the kernel dispatch shapes / the wb_row loops on device.)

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

/// Code byte `byteidx` (0-based in the row's UNPADDED byte stream) of family fi row r.
/// Layout walk: per-row padded stream is (rl + (rl&1)) bytes; the pad byte sits at the
/// row's end and is never addressed (byteidx < rl).
fn code_at(fi: u32, r: u32, byteidx: u32) -> u32 {
    let rung = fam_rung(fi);
    let row_word0 = uni_base(fi) + r * row_words(rung, col_count(fi));
    let word = codes[row_word0 + byteidx / 4u];
    return word_byte(word, byteidx & 3u);
}

/// e4m3 alpha byte of family fi, row r, slab s. GLOBAL byte addressing: family alpha
/// blocks start at even byte offsets (pack pad rule) but not always at word multiples.
fn code_alpha(fi: u32, r: u32, s: u32) -> u32 {
    let bytepos = fam_alpha_base(fi) + (r * nslab_of(fi) + s);
    return word_byte(alpha[bytepos / 4u], bytepos & 3u);
}

/// Dequantize ONE element of family fi, row r, col j (§4.2 exact).
fn dequant_one(fi: u32, r: u32, j: u32) -> f32 {
    let rung = fam_rung(fi);
    if rung == 0u {
        let b0 = code_at(fi, r, 2u * j);
        let b1 = code_at(fi, r, 2u * j + 1u);
        // fp16 code = LE byte pair: code = b0 | b1 << 8 (2 B per code, §1 law)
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

/// Fresh fp32 value of family fi, row r, col j (post-K1 scratch / post-K7 adam).
fn family_w(fi: u32, r: u32, j: u32) -> f32 {
    if fi == 0u { return f_hv[r * VOCAB + j]; }
    if fi == 1u { return f_ina[r * VOCAB + j]; }
    if fi == 2u { return f_hh[r * uni.n + j]; }
    if fi == 3u { return f_hha[r * uni.n + j]; }
    if fi == 4u { return f_out[r * uni.n + j]; }
    if fi == 5u { return f_b[j]; }
    return f_bout[j];
}

/// Write the fp16 code into the codes buffer (pair-packed LE). Returns 0/1 changed.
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

/// F2 BYTE LAW (review major): the changed-code count is changed BYTES — the device
/// wb_row_f16 byte-diff arms and the host replay in src/gpu/engine.rs (the
/// rb[256..263] stats replayed via k_cursor_log's rb copy) carry the law together:
/// the host mirror lived only in the retired teen6-full tree (matter.rs's
/// changed_at/WTensor::writeback_row do not exist in this tree). An f16
/// code change flips 1 or 2 of its LE byte pair; this returns the byte count (0/1/2).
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

/// 2 LE byte lanes of a u32: count differing byte positions (fp16: 2 lanes per code).
fn count_byte_diffs(old: u32, neww: u32) -> u32 {
    return select(0u, 1u, word_byte(old, 0u) != word_byte(neww, 0u))
         + select(0u, 1u, word_byte(old, 1u) != word_byte(neww, 1u));
}

/// Write an i8 (or R2 trit) code byte at (fi, r, j). Returns 0/1 changed.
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

/// Write an alpha byte at (fi, r, s) into the packed alpha word buffer (4 B LE/word).
/// Returns 0/1 = whether the stored byte changed.
fn store_alpha_byte(fi: u32, r: u32, s: u32, b: u32) -> u32 {
    let idx = fam_alpha_base(fi) + r * nslab_of(fi) + s;
    let w = alpha[idx / 4u];
    let lane = idx & 3u;
    let byte = word_byte(w, lane);
    alpha[idx / 4u] = (w & ~(0xFFu << (lane * 8u))) | (b << (lane * 8u));
    return select(0u, 1u, byte != b);
}

/// The u.rs fp16 draw classes: ±0/NaN/±Inf/|w| ≥ 2^16 exit BEFORE next_f01 (no draw).
fn draws_f16(w_bits: u32) -> bool {
    let abits = w_bits & 0x7FFFFFFFu;
    if abits == 0u { return false; } // ±0
    if abits > 0x7F800000u { return false; } // NaN
    if abits == 0x7F800000u { return false; } // ±Inf
    let biased = i32((w_bits >> 23) & 0xFFu);
    return (biased - 127) <= 15; // |w| < 2^16 draws (k > 15 saturates pre-draw)
}

/// SR fp16 code of a fresh f32 (bit-level via codec_lib's proven law).
fn sr_word(w: f32, draw: u32) -> u32 {
    return sr_decompose_f32(bitcast<u32>(w), draw) & 0xFFFFu;
}

/// rngd draw at window index idx (the window covers every consumed index; exit-class
/// elements never address the window at the skipped slot — see K7c/K8 index math).
fn draw_or_zero(idx: u32) -> u32 {
    return rngd[idx];
}

/// Per-row law draw start (pref layout: 4n + 258 slots, law order — see K7c).
fn pref_at(fi: u32, r: u32) -> u32 {
    return pref[pref_row(fi, r)];
}

fn set_pref_raw(fi: u32, r: u32, v: u32) {
    pref[pref_row(fi, r)] = v;
}

/// Unrolled prefix row mapping (engine.rs step-5 law order).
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

// ---------------------------------------------------------------------------
// K0 h_load: state-rung dequant (when state_rung != 0) or copy (fp32). Single
// invocation. CPU law: engine.rs exec.load_state() BEFORE the recurrence.
// Host plan: dispatch k0_h_load when state_rung == 0 (copy) or == 1 (fp16 dequant);
// dispatch k0_h_load_int8 instead of k0_h_load when state_rung == 2.
// ---------------------------------------------------------------------------
@compute @workgroup_size(1)
fn k0_h_load(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let n = uni.n;
    if uni.k0_load == 1u {
        // fp16 LE pairs (pack law: h_q stream word-packed 2 B per word LE)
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

// K0b — the int8 state dequant arm (codes bytes + per-slab e4m3 alphas from the
// h_q stream tail; STATE_SLAB = 64, state_matter.rs).
@compute @workgroup_size(1)
fn k0_h_load_int8(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    let n = uni.n;
    for (var j: u32 = 0u; j < n; j++) {
        // C1 source fix: the alpha bytes live in the ALPHA WORD buffer's state region
        // (byte base uni.a_state + s, pack.rs law), NOT in the hqw stream tail —
        // pack_params writes scales only into the alpha buffer (pack law), so the
        // old hqw-tail read saw raw code bytes as alphas (garbage on the C1 stream).
        let ab = uni.a_state + j / 64u;
        let af = bitcast<f32>(e4m3_decode_byte(word_byte(alpha[ab / 4u], ab & 3u)));
        let cb = word_byte(hqw[j / 4u], j & 3u);
        h_prev[j] = af * f32(f32_from_i8(cb));
    }
}

// ---------------------------------------------------------------------------
// K1 decode: materialize the fp32 scratch of the 7 families from codes+alphas
// (exact §4.2 laws incl. the R2 trit decode "code 1 = 0 trit" and the R1/R2
// per-slab e4m3 alphas). One invocation per (family, row); the host dispatches
// dedicated lanes per family: n + n + n + n + 256 + 1 + 1.
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// K2 cand_gate: ONE invocation per row i; byte-column select = the onehot EXACTLY.
// s = b_i + W_hv[i][x_t] + Σ_j W_hh[i][j]·h_prev[j] (j-ascending, EXACT CPU order);
// ga = b_i + W_ina[i][x_t] + Σ_j W_hha[i][j]·h_prev[j]. THE SAME core bias b_i for
// both pre-activations (D-core-bias law).
// ---------------------------------------------------------------------------
@compute @workgroup_size(1)
fn k2_cand_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= uni.n { return; }
    let xt = uni.x_t;
    var s: f32 = f_b[i];
    var ga: f32 = f_b[i];
    // byte-column select (oh[x] == 1 only at x): s += W_hv[i][x_t] (the Σ_j oh loop)
    s = s + f_hv[i * VOCAB + xt];
    ga = ga + f_ina[i * VOCAB + xt];
    for (var j: u32 = 0u; j < uni.n; j++) {
        s = s + f_hh[i * uni.n + j] * h_prev[j];
        ga = ga + f_hha[i * uni.n + j] * h_prev[j];
    }
    cand[i] = parity_tanh_one(bitcast<f32>(uni.gamma) * s);
    gate[i] = sigmoid_one(ga);
}

// ---------------------------------------------------------------------------
// K4 mix + copy: h_new = (1-g)·h_prev + g·cand (h_next scratch; K2/K4 both read
// h_prev — no hazard); d_act/d_gate EMAs with the EXACT CPU expression order.
// k4_copy then publishes h_buf ← h_next (the h authority; K5/K6/K8 read h_next
// directly in this step anyway).
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// K5 readout. SHAPE (contract §4 K5 "two-pass readback pattern" + G-T2 doc duty):
// k5_a_rows: 256 invocations, logits_pre = b_out[k] + Σ_j W_out[k][j]·h_new[j]
//   (j-ascending), then z = parity_tanh(s/30)·30 EXACT order when softcap.
// k5_b_softmax (one documented TWO-PASS shape; mx pass is order-free-exact):
//   mode 0 = mx; mode 1 = zsum (single lane, k-ascending — EXACT CPU order) staging
//   e into rb; then k5_e_p normalizes p = e/zsum into rb[0..256] (the readback
//   CE is computed CPU-side per contract: "compute CE per-token on CPU from the
//   readback p (1×256)").
// k5_c_resid: resid[k] = (p[k] − y[k])·jac[k], jac = 1 − (z/30)² w/ the cap ON
//   (factor exactly 1 when off); dout EMA M-13 all 256; k5_d_mfreq++ (i32 atomic).
// ---------------------------------------------------------------------------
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
    // DEAD-ARM NOTE (D.6, comment-only): the uni.mode != 0 zsum arm below is unreachable
    // under the pinned U_MODE == 0 law (engine.rs writes 0 at the single u_mode bind
    // site — one b_uni uniform, no dynamic offsets, shared by every dispatch); kept for
    // dispatch-arg parity (the kernel is its own fallback if the mode pin ever moves).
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

// k5_b_zsum — the DEDICATED zsum pass (one bind group = one uniform for the whole
// batched pass, so the K5b "mode" split is two dedicated kernels: k5_b_softmax IS the
// mx pass (dispatched with any mode; the mx arm runs when mode == 0) and THIS kernel
// is the zsum pass (arm shared body; dispatched second). The host dispatches
// k5_b_softmax (mode 0 in the uniform) then k5_b_zsum.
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
    // M-13 d_out law, ALL 256 registers: d_out[b] ← γ·d_out[b] + |p[b] − y[b]|
    dout[k] = 0.95 * dout[k] + abs(p - y);
}

@compute @workgroup_size(1)
fn k5_d_mfreq(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    atomicAdd(&mfreq[uni.x_t], 1i);
}
//<!-- ANCHOR:K6 -->
// ---------------------------------------------------------------------------
// K6 grad_core.
// k6_delta: delta[i] = Σ_k W_out_f[k][i]·resid[k] — k-ascending per invocation (the
//   CPU's k-ascending accumulate; resid == resid⊙jac already).
// k6_gc_gg_go: gc/gg identities (∂h/∂h̃, ∂h/∂g — cand/gate only, no saved pre-acts)
//   + the go rows (fresh each step, CPU law):
//     go[k·n + j] = resid[k]·h_new[j] (j-ascending); go[256n + k] = resid[k].
// F1 ROW-COVERAGE LAW (review blocker, 2026-12-20): the kernel's branches are
// COMPLETE for their lane ranges — the core branch (k < uni.n) covers every core
// row 0..n−1 and the go branch (k < VOCAB) the 256 readout rows — PROVIDED the
// driver dispatches max(n, 256) lanes. The reviewed defect was the DRIVER's
// dispatch (a constant VOCAB=256 lane shape, src/gpu/engine.rs): at n = 512 the
// core rows 256..511 kept their STALE per-token gradients and k7_adam_core (full
// CORE_LEN lanes) consumed them — silent mis-training at the n=512 config-#1
// geometry (all B1/C1 pins ran at n ≤ 32 so nothing caught it; the pin is
// gpu/engine.rs repair_f1_core_grad_row_coverage_n305_two_steps). The kernel body
// is UNCHANGED shape (the C1 single-row-per-lane idiom; the F1 driver dispatches
// max(n, VOCAB) lanes — see engine.rs step 3).
// ---------------------------------------------------------------------------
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
        // C1 defect fix (the G-T10b bit-identity pin caught the race): the CORE
        // gradient spans are written BY THE SAME LANE that computed gc[r]/gg[r] —
        // the earlier C1 draft read gc[r] from a k>=n lane in the SAME dispatch,
        // which races the k<n lane's write (undefined WGSL ordering: no barrier
        // inside a compute pass) — warm-buffer vs zero-buffer states resolved the
        // race differently and broke G-T10b bit-identity. Single-lane row writes
        // are the B1 correctness-first idiom (K8's R1/R2 kernels do the same).
        gc[r] = delta[r] * gate[r] * (1.0 - cand[r] * cand[r]); // ∂h/∂h̃ path
        gg[r] = delta[r] * (cand[r] - h_prev[r]);                // ∂h/∂g path
        let no = uni.n_out;
        let xt = uni.x_t;
        // the core spans (engine.rs gc_all order; unconditional writes match the
        // CPU's fresh zeroed gc_all — the zero-skip arms leave slots at 0)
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
        // readout grads row k: rk·h_new[j] (j-ascending); bias-slot k = rk — fresh
        // each step (CPU law: go[k·n + j] = rk·h_new[j], go[256n + k] = rk)
        for (var j: u32 = 0u; j < uni.n; j++) {
            grads[k * uni.n + j] = rk * h_next[j];
        }
        grads[VOCAB * uni.n + k] = rk;
    }
}
//<!-- ANCHOR:K7 -->
// ---------------------------------------------------------------------------
// K7 Adam + K7c draw-prefix.
// k7_adam (EXACT CPU expression order; bc1/bc2 = uniform bits computed by the HOST
// powi — no shader powf at all, see the header note):
//   m = 0.9m + 0.1g; v = 0.999v + 0.001g²; mh = m/bc1; vh = v/bc2;
//   w −= lr · mh / (sqrt(vh) + 1e-8)   (ε INSIDE — CPU: vh.sqrt() + 1e-8)
// F8 (review minor, 2026-12-20): the m/v EMA new-weights are the HOST-INJECTED
// exact shapes (uni.p4 = the CPU-law computed (1.0f32−0.9f32) bits, uni.p5 = the
// computed (1.0f32−0.999f32) bits — engine.rs uni_words). The shader's own 0.1 /
// 0.001 literals are NOT used here: their nearest-f32 parses are OFF BY 3 ulp
// (0.1: 1036831949) and 111 ulp (0.001: 981668463) from the CPU's computed shapes
// (the exact reviewed defect). The F1
// repair pin (gpu/engine.rs repair_f1_core_grad_row_coverage_n305_two_steps)
// additionally asserts the host-injected Uni.p4/p5 bits EQUAL the CPU-law computed
// shapes — the kernels consume uni.p4/uni.p5, never a parsed literal.
// Two DEDICATED dispatches (one bind group):
//   k7_adam_out : i < n_out (readout group), lr = eta_out (eta_core·eta_out_factor),
//                 w updates F_out/F_bout, g = grads[i];
//   k7_adam_core: i < n_core (FULL CORE_LEN — the SLICE-SPAN chunk loop below makes
//                 the lane→scalar mapping n-unbounded; the reviewed constant-256
//                 shape starved core indices ≥ 256 whenever n > 240 — see the k6
//                 header comment), lr = eta_core,
//                 w spans core_offsets order
//                 hv [o0,o1), hh [o1,o2), ina [o2,o3), hha [o3,o4), b [o4, o4+n),
//                 g = grads[n_out + i]; m/v slots at [n_out + i].
//   (b (the core bias) is a core-group span per engine.rs — both gc and gg
//   contributions are already folded into the core grads' (o4..) span.)
// SLICE-SPAN LAW (large-n repair): the driver dispatches EXACTLY uni.p1 workgroups
// per k7 kernel (S_adam ≤ M = the device's max_compute_workgroups_per_dimension —
// never n-bound) and each lane walks span = p1·64 LANES per chunk-pass
// (`i = chunk·span + gid.x`), so full n_out/n_core coverage holds for ANY n. At the
// reviewed scales (n ≤ 1024) S_adam·64 ≥ max(n_out, n_core) ⇒ the first pass covers
// every lane and the loop exits after chunk 0 — the dispatch count, the lane→scalar
// mapping and every scalar update are BIT-IDENTICAL to the old one-shot shape
// (wgs = ceil(lanes/64) = lanes/64 = p1 exactly, since lanes = p1·64).
// k7c (F-1 SPLIT, W5 2026-12-27 — two dispatches, one lane shape change):
//   k7c_counts: ONE LANE PER PREF SLOT (4·n + 258 lanes, workgroup_size(64)) — the
//               per-row law draw COUNTER (pref_count) parallel per slot (bit-exact:
//               a slot's count depends only on its own row/family fresh values).
//   k7c_prefix: THE SINGLE LANE keeps the law-order inclusive prefix verbatim.
// Per-row LAW draw start across the writeback
// families in engine.rs step-5 ORDER (hv/ina/hh/hha rows r-ascending INTERLEAVED
// per r, then w_out rows, then b, then b_out) + the consumed-window total into
// rb[264]. R2 = 0 draws (D-twn); R1 = every scalar of a nonzero-alpha slab; R0/
// bias fp16 = the per-scalar u.rs class law over the FRESH Adam-updated value
// (±0/NaN/±Inf/|w| ≥ 2^16 consume nothing — G-T4-proven classes).
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn k7_adam_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    // SLICE-SPAN LAW: this lane covers i = chunk·(p1·64) + gid.x for chunk 0.. —
    // exactly p1 workgroups are dispatched, so the loop is full n_out coverage.
    let span_lanes: u32 = uni.p1 * 64u;
    var chunk: u32 = 0u;
    loop {
        let i = chunk * span_lanes + gid.x;
        if (i >= uni.n_out) { break; }
    let lr = bitcast<f32>(uni.eta_out);
    let bc1 = bitcast<f32>(uni.bc1);
    let bc2 = bitcast<f32>(uni.bc2);
    // F8 (review minor): the EMA new-weights are the EXACT (1−b1)/(1−b2) f32 shapes
    // injected by the HOST (uni.p4/uni.p5 — the CPU's computed literals, engine.rs
    // uni_words), not parsed shader literals (0.1's nearest-f32 parse differs from
    // (1.0−0.9)'s computed f32 by 3 ulp — the exact defect the review flagged).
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
    // SLICE-SPAN LAW: i = chunk·(p1·64) + gid.x across the chunk loop covers ALL of
    // n_core (the m/v slot uni.n_out + i is derived from each lane's own i — lawful
    // for any chunk; the F1 repair pin passes through the full-coverage guarantee).
    let span_lanes: u32 = uni.p1 * 64u;
    var chunk: u32 = 0u;
    loop {
        let i = chunk * span_lanes + gid.x;
        if (i >= uni.n_core) { break; }
    let lr = bitcast<f32>(uni.eta_core);
    let bc1 = bitcast<f32>(uni.bc1);
    let bc2 = bitcast<f32>(uni.bc2);
    // F8: the SAME injected (1−b1)/(1−b2) exact shapes as k7_adam_out.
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

// ---------------------------------------------------------------------------
// K7c: the law-order draw-slot prefix, SPLIT (F-1, W5 2026-12-27):
//   k7c_counts — the per-slot law draw COUNT (pref_count) as ONE LANE PER PREF SLOT
//                (4·n + 258 lanes, workgroup_size(64)); bit-exact because a slot's
//                count depends ONLY on that slot's own row/family fresh values
//                (pref_count reads family_w of (fi, r) + the row/slab geometry — NO
//                cross-row state), so the count phase is order-independent across
//                slots; the prefix lane runs strictly after (the step chain's
//                established cross-dispatch storage visibility — the same
//                k7-fresh-values → K7c dependency shape).
//   k7c_prefix — the INCLUSIVE PREFIX single lane: the old kernel's tail VERBATIM
//                (the pinned ascending law-order serialization, byte-identical).
// Same bytes, two dispatches instead of one; no draw-stream, no Uni, no K8 change.
// ---------------------------------------------------------------------------
@compute @workgroup_size(64)
fn k7c_counts(@builtin(global_invocation_id) gid: vec3<u32>) {
    // ONE lane per pref slot: lanes = 4·n + 258 (over-dispatch guarded). slot → (fi, r)
    // is the EXACT inverse of pref_row — LAW ORDER = engine.rs step 5 EXACTLY: for r
    // in 0..n { hv[r], ina[r], hh[r], hha[r] } (row-INTERLEAVED core families), then
    // w_out rows r-ascending, then b, then b_out.
    // R-T2 LAW-ORDER LAW (current; the pre-R-T2 "F4 repaired" paragraph was STALE —
    // its "pref counts are zeroed at rung != 0" claim died with the F4 band, and
    // "the four matrix families are NOT predicted here" was the F4-era state): EVERY
    // family IS predicted here, at the family's OWN rung. The counts carry the
    // FRESH-ALPHA law: each count is stored with the fresh statistic in the same
    // step — pref_count recomputes the row's post-Adam statistic (R0: the fp16
    // exit-class law over the FRESH values; R1: fresh e4m3(max|w|/127), the
    // value-blind law K8b re-runs verbatim, so prediction == actual by
    // construction). Only R2's counts are 0: pref_count ≡ 0 under the D-twn
    // zero-draw law (the §4.2 batch law; the K8b actuals chg[8..12] are written 0,
    // so rb[266..269] land ≡ 0 — pinned). No double-count: the prefix's count IS
    // the row's law consumption at every rung; the pre-R-T2 tail fold (rb[264] +=
    // Σ actuals) is RETIRED with the F4 band.
    // The R0/bias families stay exactly prefix-driven: their fp16 exit-class law is
    // value-stable over the FRESH Adam value on both sides (G-T4 classes).
    // rb[270] = the post-prefix fp16-law total (P) — RETAINED as the F4 split-sum
    // record (rb[264] == rb[270] + Σ rb[266..269], set by repair_f2_tail after the
    // R1/R2 actuals land); the K8b value-blind BAND that consumed it at R1 is
    // RETIRED (the R-T2 law-order repair) — K8b consumes the row's law words at
    // the row's LAW-ORDER prefix slot like every fp16 row.
    let slot_total = 4u * uni.n + VOCAB + 2u;
    let slot = gid.x;
    if slot >= slot_total { return; }
    if slot < 4u * uni.n {
        let fi = slot % 4u;
        let r = slot / 4u;
        // R-T2 LAW-ORDER REPAIR (2026-12-20): every family is
        // PREFIX-driven in LAW order — at R1 the count is the FRESH-alpha
        // value-blind law (pref_count recomputes e4m3(max|w|/127) from the row's
        // post-Adam values EXACTLY as wb_row_r1r2 does, so predicted == actual by
        // construction and K8b consumes the CPU's law words verbatim); at R2 the
        // D-twn ZERO-draw law (pref_count returns 0). The F4 value-blind BAND
        // (rb[270]-based) gave the fp16 families law-wrong words (the CPU consumes
        // matrices FIRST at [0..D_mat)) and predicted from the STORED alpha —
        // both desyncs are closed at the root: rb[264] IS the total and rb[270]
        // remains the fp16-law total P (the F4 split-sum identity rb[264] ==
        // rb[270] + Σ rb[266..269] is preserved — with prediction == actual, the
        // identity now holds by construction rather than by the tail's fold).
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
    // The count loops live in k7c_counts (one lane per slot, above); this kernel
    // keeps the SINGLE lane for the law-order inclusive prefix — the pinned
    // serialization. The statements below are the old kernel's tail VERBATIM.
    // inclusive prefix → per-row draw starting index; rb[264] = the consumed-window total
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
    // R-T2 SPLIT-RECORD LAW (current): rb[270] = the post-prefix fp16-law total (P) —
    // the STORED fresh-alpha statistic (the per-family actuals land at rb[266..269]
    // via repair_f2_tail, so rb[264] == rb[270] + Σ rb[266..269] holds EXACTLY at
    // every rung by arithmetic). The F4 "value-blind band" reading (rb[270] as a
    // window band base) is RETIRED: K8b does NOT consume rb[270] at all — its
    // band choice for every row is pref_at(fi, r) (the law-order K7c prefix slot,
    // literally `return pref_at(fi, r)`).
    rb[270] = total;
}

/// The per-row law draw COUNT (before the inclusive prefix): the u.rs classes over
/// the FRESH values at the family's rung. R2 = 0 draws (D-twn); R1 = every scalar
/// of a nonzero-alpha slab draws; R0/bias fp16 = the per-scalar class law over the
/// FRESH Adam-updated value (an exact-±0 fresh value consumes no draw on EITHER
/// side — class-stable, G-T4).
///
/// R-T2 LAW-ORDER REPAIR (2026-12-20): at R1 the count is over the FRESH per-slab
/// alpha recomputed from the row's post-Adam values (e4m3_encode_byte(max|w|/127),
/// the EXACT statistic the K8b pass stores) — never the stored (pre-K8) alpha the
/// old reading used (the tail's fold made prediction==actual only at all-zero-slab
/// fixtures; with a live alpha the stale reading desynced the window from the CPU
/// law, which decides on the RECOMPUTED alpha). Prediction == actual by
/// construction: both sides run the same fresh-statistic law.
fn pref_count(fi: u32, r: u32) -> u32 {
    let rung = fam_rung(fi);
    let cols = col_count(fi);
    var cnt: u32 = 0u;
    if rung == 2u {
        return 0u; // D-twn: the §4.2 batch law governs — ZERO draws
    }
    if rung == 1u {
        // every scalar of a nonzero-alpha slab draws (floor+Bernoulli, value-blind)
        // — the alpha here is the FRESH per-slab statistic (see the fn header)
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
    // fp16 families (R0 matrix rows + b/b_out): per-scalar exit classes
    for (var j: u32 = 0u; j < cols; j++) {
        let w = family_w(fi, r, j);
        if draws_f16(bitcast<u32>(w)) {
            cnt = cnt + 1u;
        }
    }
    return cnt;
}
//<!-- ANCHOR:K8 -->
// ---------------------------------------------------------------------------
// K8 writeback, SR ONLY (contract §4 K8 RN note: v1 GPU path hard-asserts rule==SR;
// the RN arm routes CPU-side in the driver). One invocation per row per dedicated
// kernel (the host plans lanes n + n + n + n + 256 + 1 + 1). SR draws consumed IN
// LAW ORDER from the rngd window at the row's pref index; integer atomicAdd
// changed-code counters per family into chg[fi] (7 u32).
//
// F2 BYTE LAW (review major, 2026-12-20): the CPU's engine.rs step-5 wb total mixes
// TWO counting laws per family — the 5 matrix families count changed CODE BYTES,
// writeback_vec_f16 (b/b_out) counts changed CODES (u16 equality). (Phantom-citation
// note, D.2: the WTensor::writeback_row / matter.rs changed_at host mirror lived
// only in the retired teen6-full tree; the law lives device-side + the
// rb[256..263] stats replayed in src/gpu/engine.rs via k_cursor_log's rb copy.)
// The GPU wb_row_f16 mirrors both exactly: BYTES via store_code_f16_byte for fi < 5,
// bare CODE equality for the biases.
// int8 (R1): 1 code byte per scalar. R2 trits: ONE byte holds 4 2-bit trits — the
// r2_changed_bytes post-diff counts changed bytes (D.2: the retired teen6-full
// scratch helper this names lives on only in the retired tree; no host fn of that
// name exists here — the post-diff is wb_row_r1r2's word diff). The device
// counters land in chg[0..7] and the tail kernel copies them into the readback
// slots rb[256..263] (repair_f2_tail), which the driver reads at every step end
// (wb_changes / stuck-frac / savefile [6]).
// ---------------------------------------------------------------------------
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

/// R0/bias families' per-row SR writeback (fp16 codes; one law draw per
/// non-exit scalar, j-ascending) + the changed-code atomic. THE CPU TOTAL LAW
/// (engine.rs step 5) is: matrix rows count changed CODE BYTES, the bias vectors
/// through writeback_vec_f16 count changed CODES (per u16) — the GPU mirrors
/// exactly both (F2: bytes for the matrix rows; bare code equality for b/b_out;
/// the writeback-row host mirror lived in the retired teen6-full tree — today the
/// law is carried device-side + the rb[256..263] replay in src/gpu/engine.rs).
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
//<!-- ANCHOR:K8B -->
// ---------------------------------------------------------------------------
// K8b (R1/R2 matrix families, SINGLE LANE, rows sequential): the §4.2 batch laws
// read the WHOLE row (per-slab max / mean|w|) and the slab law rewrites ascending —
// one invocation keeps the CPU's row-ascending + slab-ascending + j-ascending visit
// order EXACTLY (correctness-first; documented per contract §4 K8). The b/b_out bias
// families are fp16 (R0 law) at every weight rung — K8's dedicated bias kernels
// cover them (k8_wb_b / k8_wb_bout).
//
// CURRENT DRAW LAW (the R-T2 law-order repair, 2026-12-20 — the "F4 value-blind
// band" it names is RETIRED, kept here only to say how the desync was closed):
// the per-family consumption is K7c's LAW-ORDER PREFIX — pref_count recomputes
// each R1 slab's alpha from the FRESH post-Adam values (e4m3(max|w|/127), the
// exact statistic the K8b pass stores), so predicted == actual BY CONSTRUCTION,
// and K8b consumes the row's law words at pref_at(fi, r) — the SAME slot shape
// every R0/bias row uses (the F4 rb[270] value-blind band consumed the words at
// rb[270] + cumulative capacity; it handed the fp16 families law-wrong stream
// words, since the CPU's step-5 order consumes the core matrices FIRST — no
// window band is read today: the host over-generated window is consumed purely
// by the pref_at-indexed law words). Zero-slab transitions are
// prediction-consumed identically on both sides (a fresh all-zero slab consumes
// 0 — the A.3 pin-2 law). The per-family ACTUAL totals still land in
// chg[8+fi] (forensics + the non-vacuity pin): at R1 they MUST equal the K7c
// predictions (asserted by the split-sum/actuals pins in tests/scale.rs
// rung_arm), at R2 they are 0 (D-twn). The K9 state band base rb[264] IS the law
// total at every rung (the tail's rb[264] += fold is RETIRED — it would
// double-count now); the host skip_words(rb[264] + rb[265]) consumes the whole
// band. R2 consumes ZERO draws (D-twn). Pins: the zero→alive R1 draw-law
// transition (the σ=8/σ=0.05 two-regime arms + the exact step-1 totals in
// tests/scale.rs rung_arm) + the split-sum identity (rb[264] == rb[270] +
// Σ rb[266..269], the same rung_arm pins and the draw-accounting pins in
// tests/laws.rs).
// ---------------------------------------------------------------------------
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

/// RETAINED ALIAS of pref_at — uni_row_slot(…) ≡ pref_at(…) (identical body, both
/// return the law-order K7c prefix slot). Kept because wb_row_r1r2 calls it at its
/// 1 remaining call site; the doc law it names is CURRENT (no band exists today):
/// the R-T2 law-order repair closed the retired F4 "value-blind band" for good —
/// R1/R2 matrix rows consume their law words at the K7c prefix index pref_at(fi, r)
/// (the CPU's engine.rs step-5 stream order puts the four core families FIRST, so
/// their words live at the row's prefix slot, exactly like every R0/bias row). The
/// F4 band (rb[270] + cumulative capacity) gave the fp16 families law-wrong words
/// at R1 (the CPU never places w_out/b first) and predicted from the stored alpha;
/// both desyncs are closed at the root (K7c's prediction is now the fresh-alpha law
/// the K8b pass actualizes — see pref_count; rb[270] today is only the STORED
/// fresh-alpha statistic P, the split-sum record).
fn uni_row_slot(fi: u32, r: u32) -> u32 {
    return pref_at(fi, r);
}

fn wb_row_r1r2(fi: u32, r: u32) {
    let cols = col_count(fi);
    let rung = fam_rung(fi);
    var changed: u32 = 0u;
    var consumed: u32 = 0u; // F4: the row's ACTUAL consumption (R1 value-blind law)
    if rung == 1u {
        // R1: alpha = e4m3(max|w|/127) per slab (ascending-k f32), codes = floor(w/α)
        // + Bernoulli(frac) (CONSUMES the row's law draws at base + scalar idx, u.rs
        // law), clamped ±127. The CPU computes q = w/af in f64; at the pinned
        // tolerances the f32 quotient is the documented boundary (residual ii).
        // R-T2 BYTE-LAW/cfg-512 note: the changed-CODE count is the changed-BYTE law
        // over the row's CODE bytes (device diff here; host mirror retired with
        // teen6-full — see the store_code_f16_byte header) — snapshotted WORD-granular
        // (a cols=512 row is 512 B = 128 words ≤ the 256-word scratch; the old
        // per-scalar chg_mask: array<u32,256> indexed by ABSOLUTE j went out of
        // bounds at cols > 256).
        let nslab = nslab_of(fi);
        let rung_row = fam_rung(fi);
        let cols_row = col_count(fi);
        let row_word0 = uni_base(fi) + r * row_words(rung_row, cols_row);
        // (D.6: an unused `let rl = row_len_bytes(...)` here was deleted — the whole
        // row-word snapshot needs only row_words below.)
        let rw = min(row_words(rung_row, cols_row), 256u);
        var pre: array<u32, 256>; // whole-row WORD snapshot (code bytes only)
        for (var w: u32 = 0u; w < rw; w++) {
            pre[w] = codes[row_word0 + w];
        }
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
            // (alpha-byte changes are NOT part of the changed-CODE count: the
            // changed-BYTE law diffs the row's CODE stream only (the retired
            // teen6-full host mirror's law — see the store_code_f16_byte header) —
            // the R-T2 fix;
            // the STORED alpha still changes, this call is law-write only.)
            store_alpha_byte(fi, r, s, a_enc);
            let af = bitcast<f32>(e4m3_decode_byte(a_enc));
            if af == 0.0 {
                // all-zero slab → all codes 0 (A.3 pin-2 law), ZERO draws
                // (the F4 zero-slab-transition law: the consumption is the CPU's
                // `continue`; the windowed scalar indices are just skipped — d not
                // advanced — so the NEXT consuming scalar reads the NEXT law word,
                // exactly as the CPU's stream does).
                for (var j = lo; j < hi; j++) {
                    _ = set_code_i8_trit(fi, r, j, 0i); // phony assign (naga)
                }
            } else {
                for (var j = lo; j < hi; j++) {
                    let w = family_w(fi, r, j);
                    let q = w / af; // f32 quotient boundary (documented residual (ii))
                    let nn = floor(q);
                    var frac = q - nn;
                    if frac < 0.0 { frac = 0.0; }
                    if frac > 0.9999999 { frac = 0.9999999; } // 0.999_999_9 CPU clamp
                    // F4: the window is over-generated; d is the ROW-VALUE-BLIND
                    // scalar index (the CPU law consumes in scalar order), so slot
                    // base + d is the law word REGARDLESS of a zero-slab transition.
                    let draw = draw_or_zero(base + d);
                    d = d + 1u;
                    var up: i32 = 0;
                    if f32(draw >> 8) * 5.960464477539063e-08 < frac { up = 1; }
                    var cc = i32(nn) + up;
                    if cc > 127 { cc = 127; }
                    if cc < -127 { cc = -127; }
                    _ = set_code_i8_trit(fi, r, j, cc); // phony assign (naga)
                }
            }
        }
        consumed = d; // the row's ACTUAL consumption (0 for an all-zero row)
        // R-T2 byte law: POST-rewrite WORD diff vs the pre-rewrite snapshot (the
        // changed-BYTE law on the row's code BYTE stream — the device-side diff
        // whose host twin is the retired teen6-full mirror (engine.rs replays the
        // rb[256..263] stats); pack pads sit at row
        // ends and never change, so a word-diff over row_words counts only real
        // code/pad bytes — pads are written once at pack time and never here).
        var cnt1: u32 = 0u;
        for (var w: u32 = 0u; w < rw; w++) {
            let nw = codes[row_word0 + w];
            var xw = nw ^ pre[w];
            // count differing BYTES within the word (two at a time, exact)
            for (var by: u32 = 0u; by < 4u; by++) {
                cnt1 = cnt1 + select(0u, 1u, (xw & 0xFFu) != 0u);
                xw = xw >> 8u;
            }
        }
        changed = changed + cnt1;
    } else if rung == 2u {
        // R2 TWN batch law (D-twn): Δ = 0.75·mean|w| per slab; α = mean|w| over
        // nonzeros; ascending-j Kahan f32 accumulation (the contract-shipped law; the
        // f64-vs-f32 alpha residual is documented within the G-T2 dequant tolerance).
        // R-T2 LAW-ORDER + SLAB-SCRATCH repair (2026-12-20): (i) this rung consumes
        // ZERO draws (D-twn) — nothing touches the draw window; (ii) the scalar
        // scratch is per-SLAB (slab ≤ 256 scalars — the fixed array<u32, 256> indexed
        // by ABSOLUTE j went OUT-OF-BOUNDS at cols = 512, config #1) and is CONSUMED
        // inside the slab loop (the next slab overwrites it); (iii) the changed-CODE
        // byte diff snapshots the row's code bytes pre-rewrite, rewrites the codes
        // per-slab (set_code_i8_trit is a byte RMW that preserves the byte's other
        // trits — the CPU's set_trit law), then diffs the whole row post-rewrite
        // (the changed-BYTE law, whole-row — CODE bytes only,
        // so alpha-byte changes are NOT part of the count here either; the
        // teen6-full host mirror that carried this law is retired — see the
        // store_code_f16_byte header).
        let nslab = nslab_of(fi);
        let rung_r2 = fam_rung(fi); // == 2u here
        let cols_row = col_count(fi);
        let row_word0 = uni_base(fi) + r * row_words(rung_r2, cols_row);
        let rl = row_len_bytes(rung_r2, cols_row);
        // whole-row pre-rewrite snapshot (rl ≤ 256 B covers every cols ≤ 1024 row;
        // the GPU-tested geometry is cols ≤ 512 → rl ≤ 128)
        var pre: array<u32, 256>; // zero-initialized (naga var-default)
        for (var b: u32 = 0u; b < min(rl, 256u); b++) {
            pre[b] = word_byte(codes[row_word0 + b / 4u], b & 3u);
        }
        var trits: array<u32, 256>; // per-slab scratch, consumed in-slab
        // HOST GEOMETRY LAW (E.1): uni.slab ≤ 256 exists EXACTLY for this scratch —
        // the slab-local count min(uni.slab, cols − s·uni.slab) must never exceed the
        // fixed array<u32, 256> bound (cli.rs + device_pregate refuse slab > 256).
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
            // (alpha-byte changes are NOT part of the changed-CODE count — the
            // changed-BYTE law diffs the row's CODE stream only.)
            store_alpha_byte(fi, r, s, a_enc);
            // REWRITE this slab's scalar trit codes (the scratch's ONLY consumer)
            for (var jj: u32 = 0u; jj < hi - lo; jj++) {
                let t: i32 = i32(trits[jj]) - 2;
                _ = set_code_i8_trit(fi, r, lo + jj, t); // phony assign (naga)
            }
        }
        // (w_out stays R0 always — this fn is never called for fi == 4.)
        // POST-rewrite whole-row byte diff (the changed-BYTE law, device-side; the
        // host twin is the retired teen6-full mirror — engine.rs replays the rb stats)
        var cnt2: u32 = 0u;
        for (var b: u32 = 0u; b < min(rl, 256u); b++) {
            let nb = word_byte(codes[row_word0 + b / 4u], b & 3u);
            cnt2 = cnt2 + select(0u, 1u, nb != pre[b]);
        }
        changed = changed + cnt2; // F2: changed code BYTES
    }
    if consumed != 0u {
        atomicAdd(&chg[8u + fi], consumed); // F4: the family's actual-consumed total
    }
    if changed != 0u {
        atomicAdd(&chg[fi], changed);
    }
}

// ---------------------------------------------------------------------------
// F2 BYTE LAW — the changed-code count is changed CODE BYTES (the device-side
// wb_row_r1r2 / wb_row_f16 byte-diff arms + the host's rb[256..263] stats replay:
// src/gpu/engine.rs replays those slots from k_cursor_log's rb rows; the host
// mirror of this same law lived only in the retired teen6-full tree):
//   · R1 (the pass above): 1 code byte per scalar; each position contributes 0/1 and
//     the row's byte-changed count is the sum of the per-position markers (the CPU's
//     set_i8 merge visits each scalar exactly once, so the sum IS the byte count).
//   · R2: FOUR 2-bit trits share ONE code byte (the CPU's set_trit byte merge), so
//     the byte count is the count of DISTINCT byte positions whose stored trit
//     pattern differs — the R-T2 law-order repair replaced the old
//     scratch-array byte-diff with the whole-row PRE/post word snapshot inlined in
//     wb_row_r1r2 (the same law; the per-slab scratch is consumed inside the slab
//     loop, so the diff must be whole-row).
// ---------------------------------------------------------------------------
// (the retired R-T2-superceded helpers — changed_marker / byte_sum_mask /
// r2_changed_bytes — are removed. The changed-BYTE law now lives in
// wb_row_r1r2's whole-row word-snapshot diff, R1 and R2 alike.)
//<!-- ANCHOR:K9 -->
// ---------------------------------------------------------------------------
// K9 state (runs when state_rung != 0): h_q words per rung from h_buf (post-K4
// state = h_new) + e_state rel-err (f32 sequential reduces; tolerance-covered,
// contract G-T11 ≤ 1e-4 vs the CPU's f64 sequential). The e_state EMA (0.999) is
// maintained HOST-side (documented B1 decision: Exec EMAs are host-authority at
// boundaries; a single f32 multiply-add per step, no parallelism value on device).
//
// Draw law (state tail; consumed AFTER the whole param window): Fp16Sr consumes n
// draws (per-scalar exit classes); Int8Sr consumes n draws (floor+Bernoulli over
// nonzero-alpha slabs) + per-slab alphas e4m3(max|slab|/127). Draw index of state
// scalar i = param_total (rb[264]) + i — law order, h-ascending (state_matter.rs
// walks h in ascending j). K9's ACTUAL consumed count lands in rb[265] and is
// skip_words'd host-side (engine.rs "K9 already reports actual consumption" — the
// F4 precedent for the R1/R2 writeback kernels). Host plan: dispatch k9_state_f16
// (Fp16Sr) or k9_state_i8 (Int8Sr) only when state_rung != 0; skip both at fp32.
// ---------------------------------------------------------------------------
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
        // word-packed LE pair stream (2 B per code; odd total padded by layout)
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

// K9b int8 SR state writeback (single lane): per-slab alpha = e4m3(max|slab|/127)
// (the alpha buffer's state region AND the h_q stream tail — pack law both), codes
// = floor+Bernoulli (state tail draws), err2/norm2 reduces, consumed count rb[265].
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
        let a_enc = e4m3_encode_byte(bitcast<u32>(mx / 127.0));
        // alpha buffer state region (byte a_state + s, packed 4 B/word LE) —
        // C1 lane fix: a_state is a host-layout BYTE offset (pack.rs even-pad law,
        // word-aligned mod 4 by construction); the byte lane is byteoff & 3.
        let byteoff = uni.a_state + s;
        let aw = alpha[byteoff / 4u];
        let ash = (byteoff & 3u) * 8u;
        alpha[byteoff / 4u] = (aw & ~(0xFFu << ash)) | (a_enc << ash);
        // h_q stream tail byte n + s — C1 lane fix: same byte-lane law as the alpha
        // region (stream byte index (n + s) & 3 within its word).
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
            // C1 defect fix (the int8 pin caught it): the CPU's state_writeback
            // accumulates err2/norm2 for EVERY scalar (dv = 0 when af == 0 — an
            // underflowed e4m3 slab alpha zeroes the whole slab on BOTH sides and
            // rel MUST read 1.0, not 0). The old in-branch-only accounting reported
            // rel = 0.0 exactly there.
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

// ---------------------------------------------------------------------------
// repair-f2-tail (review F2, 2026-12-20): copy the 7 per-family changed-code BYTE
// counters (integer atomics chg[0..7]) into the readback region rb[256..263] AFTER
// the K8/K9 writeback pass — no other kernel writes rb[256..263], so the copy is
// the final author of those slots; the readback then carries live wb_changes per
// step (the F2 dead-slot fix: the ghost read carried the zero of step 0 forever).
// THE R-T2 SPLIT-SUM LAW (the pre-R-T2 header said the actuals "are folded INTO
// rb[264]" — WRONG today: the fold is retired; the body records the SPLIT —
// 264 = prediction + actuals, 270 = prediction): rb[264] keeps the K7c
// LAW-ORDER total P+A (pref_count == the K8b actuals by construction, and at R2
// the D-twn law makes both zero) and rb[270] = rb[264] − Σ(chg[8..12]) = the
// fp16-law statistic P alone; the per-family actuals stay at rb[266..269].
// Identity: rb[264] == rb[270] + Σ rb[266..269] holds EXACTLY at every rung
// (pinned by the split-sum/actuals pins in tests/scale.rs rung_arm). rb[264] is
// also the state-tail band base (rb[266..269] = the per-family actuals; rb[265] =
// the K9 state-tail count). Dispatched BEFORE the K9 state kernels (the driver's
// step: K8 → repair_f2_tail → K9) so the K9 state band base IS the total rb[264]
// — the CPU draw order (params' total, then the state tail).
// ---------------------------------------------------------------------------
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
    // R-T2 LAW-ORDER REPAIR (2026-12-20): rb[264] is now K7c's LAW-ORDER total at
    // EVERY rung (the K7c prefix predicts the R1 fresh-alpha value-blind counts
    // exactly — prediction == actual by construction; at R2 the D-twn law makes
    // both zero), so the F4 fold (rb[264] += Σ actuals) DOUBLE-COUNTED the matrix
    // draws. The fold is replaced by the SPLIT record: rb[264] keeps the law total
    // (K9's state band base; the host skip_words consumes rb[264] + rb[265]) and
    // rb[270] = rb[264] − Σ(chg[8..12]) recovers the fp16-law total P — the F4
    // split-sum identity rb[264] == rb[270] + Σ rb[266..269] is preserved EXACTLY
    // (the pre-repair band held it by the fold; the law-order shape holds it by
    // arithmetic). The per-family actuals stay at rb[266..269] (forensics +
    // non-vacuity pins; at R1 they equal the K7c predictions — pinned by the
    // split-sum/actuals pins in tests/scale.rs rung_arm + the draw-accounting
    // pins in tests/laws.rs).
    rb[266] = atomicLoad(&chg[8]);
    rb[267] = atomicLoad(&chg[9]);
    rb[268] = atomicLoad(&chg[10]);
    rb[269] = atomicLoad(&chg[11]);
    rb[270] = rb[264] - wc;
}
//<!-- ANCHOR:K9 -->

// ---------------------------------------------------------------------------
// ============================ G-T13 (batched stream) ===========================
// ADDITIVE section (the frozen G-T13 design; engine.wgsl header rb-layout law
// extends to rb[271] — see the k_cursor_log header). Nothing above this point
// changed: the (now 38) legacy entry points, their rb writes and the K7c/K8/K9/tail
// law order are UNTOUCHED (the primitive engine_step_gpu keeps its exact
// submission/readback semantics; every new kernel is additive).
//
// rb layout law extension (ADDITIVE slot, never read by legacy kernels):
//   rb[271] = the DEVICE-RESIDENT stream cursor — the host mirror's true_draws
//   equivalent. WRITTEN (re-seated) at every mirror-reseat seam (set_rng_mirror /
//   load_from_host / fresh GpuEngine::new init — the host queue.write_buffer's
//   the mirror's true_draws), advanced by k_cursor_log each step
//   (rb[271] += rb[264] + rb[265]); a RUNNING device register across the batch —
//   k_zero deliberately does NOT zero it (zeroing would rewind the device
//   stream). rb[271] is advanced ONLY under the host stream-window law
//   (engine.rs ensure_stream_window: draw_start + window < 2^32 is guaranteed
//   BEFORE any batch is dispatched — F3, 2026-12-20): the u32 add wrapping here
//   is UNREACHABLE by construction; if you ever relax the host law, this kernel
//   becomes a silent-corruption site (verifier F3, 2026-12-20). Legacy kernels
//   NEVER read slot 271.
// ---------------------------------------------------------------------------

/// G-T13 folded-RNG additive Uni slots (the RETIRED pads): the batched step's
/// rng window count + the ChaCha8 key words ride the EXISTING Uni layout in the
/// p6..p15 pad band (zero layout change; the primitive/legacy path leaves ZERO
/// there, and the folded kernel only runs on the batched/deferred route).
/// Uni.p6 = count, Uni.p8..p15 = key[0..8]. (p7 = a deliberate spacer: the
/// folded-kernel law keys off p6 != 0 being count > 0 — p7 stays 0 always.)
// (the retired G13_KEY0 const was deleted — D.6: zero users; the key-slot law is
// documented here and pinned by engine.rs's U_P8 = 45 = 37 + 8.)

// ---------------------------------------------------------------------------
// k_rng_folded (ADDITIVE — G-T13): the A1 K_rng kernel folded INTO the step's
// compute pass. BIT-EXACT with rng.wgsl main / CPU u::ChaCha8: the same constants,
// the same 4 double rounds of add/rotate/xor, the same output law w[i] + st[i] LE,
// the same per-block derivation. PARALLEL SHAPE = rng.wgsl's (the perf law — the
// window at n=512 spans ~49k blocks; a single-lane while-loop over them is a
// ~25 ms/step serial瓶颈 — the original compositional draft did exactly that and
// measured 6.4 tok/s at batch=8; ONE INVOCATION PER BLOCK via gid.x restores the
// RngPipeline's parallelism, still inside the step's pass):
//   draw_start from the DEVICE cursor rb[271] (the folded variant; the separate
//   RngPipeline host-draw_start dispatch stays for the primitive/legacy path),
//   count from uni.p6, key from uni.p8..p15; lane gid.x generates block
//   draw_start/16 + gid.x; dispatch lanes = the window's block count (the
//   driver's nblocks·16/cap law — same sizing as sync_rng_mirror's win).
// SLICE-SPAN LAW (large-n repair): the driver dispatches EXACTLY uni.p3
// workgroups (S_rng ≤ M, never n-bound) and each lane walks span_blocks =
// p3·16 BLOCKS per chunk-pass (`blk = first_block + chunk·span + gid.x`) — the
// window's block count is UNBOUNDED. At the reviewed scales S_rng·16 ≥ nblocks
// ⇒ pass 0 covers every block and the monotone early-return exits after pass 0.
// Dispatched AFTER k_zero (count/pad zeroing) and with workgroup_size(16) lanes
// (rng.wgsl's exact shape).
// ---------------------------------------------------------------------------
@compute @workgroup_size(16)
fn k_rng_folded(@builtin(global_invocation_id) gid: vec3<u32>) {
    let draw_start: u32 = rb[271];
    let count: u32 = uni.p6;
    if count == 0u { return; }
    let win_end: u32 = draw_start + count; // host law: draw_start + count < 2^32
    let first_block: u32 = draw_start / 16u;
    let last_block: u32 = (draw_start + count - 1u) / 16u;
    // SLICE-SPAN LAW: chunk-passes of p3·16 blocks each; blk grows monotonically
    // through the loop, so the early return IS the loop exit (equivalent to the
    // old one-shot over-dispatch guard).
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
    // 4 double rounds — the EXACT rng.wgsl / u::ChaCha8 shape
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
    // output word i = st[i] + w[i]; relative window slot = draw_index − draw_start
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

/// The G13 folded quarter round (rng.wgsl quarter VERBATIM: wrap add / rot / xor).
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

/// key[0..8) reader: the additive Uni pad slots p8..p15 (uni.p8 = key[0], …).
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

// ---------------------------------------------------------------------------
// k_zero (1 lane, ADDITIVE — G-T13): the step's per-step slot zeroing, folded
// into the pass (replaces the primitive path's two host queue.write_buffer
// zeroing calls — engine_step_gpu KEEPS its host zeros, the batched/deferred
// driver dispatches this instead). Zeroes:
//   · chg[0..12] (the 7 changed-BYTE counters + 4 F4 actual-consumed totals), and
//   · rb[256..271] — the readback law slots (the legacy law EXACTLY: the
//     primitive's host zero writes (RB_WORDS − 256) words = slots 256..270).
//     The DEVICE CURSOR slot rb[271] is deliberately NOT zeroed: it is a RUNNING
//     device register across the batch (k_cursor_log's += folds onto it; the
//     next step's k_rng_folded reads the post-advance cursor) — it is WRITTEN
//     (re-seated) at the mirror-reseat seams by the host and advanced after
//     every step. Zeroing it would rewind the device stream to position 0
//     every step (a desync class the folded-rng pin would catch).
//   rb[0..256] (the p region) is NOT touched: K5/K5e recompute it every step.
//   THE fp32 STALE rb[265] LAW (per-step semantics, mirrored): at state==fp32
//   K9 is not dispatched, so rb[265] must read 0 EVERY step — the zeroing above
//   (256..271 includes 265) reproduces the legacy per-step zeroing law exactly
//   (k_cursor_log then advances the cursor by rb[264] + 0 — documented in the
//   G13 rb-law appendix; do NOT "fix" this asymmetry).
//   (The folded rng's window count + cursor ride the row's own Uni words p6/p8..p15
//   and the DEVICE CURSOR rb[271] respectively — see k_rng_folded.)
// ---------------------------------------------------------------------------
@compute @workgroup_size(1)
fn k_zero(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x != 0u { return; }
    var i: u32 = 0u;
    while (i < 12u) {
        atomicStore(&chg[i], 0u);
        i = i + 1u;
    }
    // rb[256..271] (271 EXCLUSIVE — the cursor slot is a running register)
    var k: u32 = 256u;
    while (k < 271u) {
        rb[k] = 0u;
        k = k + 1u;
    }
}

// ---------------------------------------------------------------------------
// k_cursor_log (1 lane, ADDITIVE — G-T13, the FINAL per-step dispatch): (1) copies
// the WHOLE rb (all 272 words) into the log slab row uni.p16 (the row index the
// driver stamps per step) and (2) advances the device cursor
// rb[271] += rb[264] + rb[265] (the law total + the state tail — the EXACT
// arithmetic the host mirror's skip_words applies per step; consumed_i is
// replayed host-side from the log row at the batch boundary, so the HOST mirror
// lands on the same draws via skip_words(consumed_i) — never from rb[271]
// itself, which is the DEVICE-side cursor only).
// ---------------------------------------------------------------------------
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
    // F3 law (engine.rs ensure_stream_window): draw_start + window < 2^32 is
    // guaranteed BEFORE any batch is dispatched, so this u32 add CANNOT wrap —
    // unreachable by construction; relaxing the host law turns this += into a
    // silent-corruption site (verifier F3, 2026-12-20).
    rb[271] = rb[271] + rb[264] + rb[265];
}
