use crate::model::DeepParams;

pub const DEEP_RMS_EPS: f32 = 1e-5;

pub fn rmsnorm(x: &[f32], g: &[u16], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n.max(1) as f32 + eps).sqrt();
    x.iter()
        .zip(g.iter())
        .map(|(&v, &gi)| v * inv * crate::u::f16_to_f32(gi))
        .collect()
}

pub fn ssd_block_step(
    blk: &crate::model::DeepLayer,
    u: &[f32],
    s: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let n = u.len();
    let p = blk.w_ssd_b.rows;
    let pn = p * n;
    assert_eq!(s.len(), pn + 3 * n, "ssd state row is [S (p·n), ring (3·n)]");
    let x = rmsnorm(u, &blk.norm_g, DEEP_RMS_EPS);
    let ring = &s[pn..];
    let mut xt = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = blk.w_conv.dequant(j, 0) * x[j];
        for r in 0..3usize {
            acc += blk.w_conv.dequant(j, r + 1) * ring[r * n + j];
        }
        xt[j] = acc;
    }
    let mut b_vec = vec![0.0f32; p];
    for i in 0..p {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_ssd_b.dequant(i, j) * xt[j];
        }
        b_vec[i] = acc;
    }
    let mut c_vec = vec![0.0f32; p];
    for i in 0..p {
        let mut acc = 0.0f32;
        for j in 0..n {
            acc += blk.w_ssd_c.dequant(i, j) * xt[j];
        }
        c_vec[i] = acc;
    }
    let mut x_vec = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = crate::u::f16_to_f32(blk.b[j]);
        for i in 0..n {
            acc += blk.w_ssd_x.dequant(j, i) * xt[i];
        }
        x_vec[j] = acc;
    }
    let mut a: Vec<f32> = vec![0.0f32; p];
    for i in 0..p {
        let mut logit = crate::u::f16_to_f32(blk.b_ssd_a[i]);
        for j in 0..n {
            logit += blk.w_ssd_a.dequant(i, j) * xt[j];
        }
        a[i] = crate::u::sigmoid(logit);
    }
    let mut s2 = vec![0.0f32; pn];
    for i in 0..p {
        let ai = a[i];
        let bi = b_vec[i];
        for j in 0..n {
            s2[i * n + j] = ai * s[i * n + j] + bi * x_vec[j];
        }
    }
    let mut y = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f32;
        for i in 0..p {
            acc += c_vec[i] * (a[i] * s[i * n + j] + b_vec[i] * x_vec[j]);
        }
        y[j] = acc + crate::u::f16_to_f32(blk.d_skip[j]) * x_vec[j];
    }
    let mut ring_new = Vec::with_capacity(3 * n);
    ring_new.extend_from_slice(&ring[n..2 * n]);
    ring_new.extend_from_slice(&ring[2 * n..3 * n]);
    ring_new.extend_from_slice(&x);
    s2.extend_from_slice(&ring_new);
    (s2, y)
}

/// item-3 (wave C): the SWA block step — the HOST MIRROR of the wave C GPU
/// kernels, in the kernels' op order. Layer-kind law: an SWA layer has NO
/// conv/scan; its state row is the [K̂ ring (W·hkvd), V ring (W·hkvd)] pair
/// (no cursor). The ring is dense: slot k (0 = oldest..W−1 = newest) holds
/// global position T₀′ − W + k where T₀′ = tokens consumed at the last
/// commit — the caller's `pos` is the CURRENT token's global index, so
/// T₀′ = pos (the pre-chunk ring covers the previous W tokens).
/// Math (§1, exact):
///   x = rmsnorm(u, norm_g_l)
///   Q̂ = R(pos)·(W_q·x)   (block-diag W_q: row j = head j/d's own d-slice)
///   K̂ = R(pos_key)·(W_k·x), V = W_v·x   per key head
///   pre(e,h) = ⟨Q̂_t[h], K̂[kvh(h)]⟩·SWA_SCALE, key(e) at global
///     g − (W−1−e); in-chunk keys (≥ T₀′+1 … n/a in the single-step host
///     mirror — a host step has ONE token, so EVERY window entry e > 0 is a
///     RING entry; e == W−1 is the current token itself (in-chunk, s = t)).
///   Host one-step walk: entry e reads in-chunk K̂/V only when e == W−1 (the
///   current token, s == t); e < W−1 is ring slot k = t + e + 1 with
///   t == 0 ⇒ k = e + 1 — masked iff key_pos = pos − (W−1−e) < 0.
///   softmax: max-subtract, ascending e (mx pass → z pass → one division).
///   A[c] = Σ_e p·V[...] ; y = W_o·A ; u' = u + y.
///   Ring roll (per-token, T = 1): (r_0..r_{W−1}) ← (r_1.., x̂); the new
///   token's Ĥ/V pair enters as the newest slot.
pub fn swa_block_step(
    blk: &crate::model::DeepLayer,
    u: &[f32],
    s: &[f32],
    pos: u64,
) -> (Vec<f32>, Vec<f32>) {
    let n = u.len();
    let (dd, h_kv, h_q) = crate::model::swa_geom(n);
    // The window rides the layer's model (blk.w_swa_* non-empty ⇒ swa layer);
    // this mirror needs the window W — threaded via the model. (The blk
    // itself carries no W; the CALLER's DeepParams does. To keep the
    // block-step signature type-agnostic we derive W from the RING LENGTH:
    // row words = 2·W·h_kv·d ⇒ W = ring_len / (2·h_kv·d).)
    let hkvd = h_kv * dd;
    let ring_len = s.len();
    // item-3 (wave C) FIX: the ring holds W slots per half — the row is
    // 2·W·hkvd (swa-9 state-row law), so W is DERIVED FIRST
    // (W = ring_len / (2·h_kv·d), ≥ 1) and the assert checks the exact
    // multiple (the previous order asserted ring_len == 2·hkvd BEFORE w was
    // derived, which panicked for every W ≥ 2 — i.e. every lawful build).
    assert_eq!(
        ring_len % (2 * hkvd),
        0,
        "swa state row is [K̂ ring (W·hkvd), V ring (W·hkvd)] — ring_len must be 2·W·hkvd"
    );
    let w = ring_len / (2 * hkvd);
    assert!(w >= 1, "the SWA ring must hold at least the current token");
    let theta = crate::model::swa_theta_ladder(n);
    let x = rmsnorm(u, &blk.norm_g, DEEP_RMS_EPS);
    // Q̂ (block-diag W_q rows + query-time rotation)
    let mut qh = vec![0.0f32; n];
    for (h, out) in qh.chunks_mut(dd).enumerate() {
        for i in 0..dd / 2 {
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            // BLOCK-DIAG W_q LAW: the tensor is n rows × d cols — one d-wide
            // local matrix per query head; row (h·d + local) multiplies the
            // head's d-slice of x. The pre-fix loop dotted j over 0..n (at
            // every h_q ≥ 2 geometry rows are only d wide → out-of-row reads
            // and the wrong dot). Column index = the LOCAL j ∈ 0..d (the
            // tensor's cols == d); the x factor carries the head offset.
            for j in 0..dd {
                d0 += blk.w_swa_q.dequant(h * dd + i, j) * x[h * dd + j];
                d1 += blk.w_swa_q.dequant(h * dd + i + dd / 2, j) * x[h * dd + j];
            }
            let a = pos as f32 * theta[i];
            let c = a.cos();
            let sn = a.sin();
            out[i] = d0 * c - d1 * sn;
            out[i + dd / 2] = d0 * sn + d1 * c;
        }
    }
    // K̂ and V (staged; the ring stores pre-rotated K̂)
    let mut kh = vec![0.0f32; hkvd];
    let mut v = vec![0.0f32; hkvd];
    for g in 0..h_kv {
        for i in 0..dd / 2 {
            let c0 = g * dd + i;
            let c1 = c0 + dd / 2;
            let mut k0 = 0.0f32;
            let mut k1 = 0.0f32;
            let mut v0 = 0.0f32;
            let mut v1 = 0.0f32;
            for j in 0..n {
                k0 += blk.w_swa_k.dequant(c0, j) * x[j];
                k1 += blk.w_swa_k.dequant(c1, j) * x[j];
                v0 += blk.w_swa_v.dequant(c0, j) * x[j];
                v1 += blk.w_swa_v.dequant(c1, j) * x[j];
            }
            let a = pos as f32 * theta[i];
            let c = a.cos();
            let sn = a.sin();
            kh[c0] = k0 * c - k1 * sn;
            kh[c1] = k0 * sn + k1 * c;
            v[c0] = v0;
            v[c1] = v1;
        }
    }
    const SWA_SCALE: f32 = 0.125;
    // ring halves: [K̂ ring (W·hkvd) | V ring (W·hkvd)]
    let kring = &s[..w * hkvd];
    let vring = &s[w * hkvd..];
    // unified window walk (softmax association law: mx pass → z pass → one
    // division); per (h, e). Entry e reads the IN-CHUNK key only when
    // e == W−1 (s == t == 0 in the one-step mirror); else ring slot
    // k = e + 1; masked iff key_pos = pos − (W−1−e) < 0.
    let mut p_tbl = vec![0.0f32; h_q * w];
    let mut mx_tbl = vec![f32::NEG_INFINITY; h_q];
    let mut z_tbl = vec![0.0f32; h_q];
    let heads_per_kv = h_q / h_kv;
    for h in 0..h_q {
        let kvh = h / heads_per_kv;
        let mut mx = f32::NEG_INFINITY;
        for e in 0..w {
            if pos < (w - 1 - e) as u64 {
                continue;
            }
            let mut pre = 0.0f32;
            let key_head_base = kvh * dd;
            if e == w - 1 {
                for r in 0..dd {
                    pre += qh[h * dd + r] * kh[key_head_base + r];
                }
            } else {
                let k = e + 1;
                for r in 0..dd {
                    pre += qh[h * dd + r] * kring[k * hkvd + key_head_base + r];
                }
            }
            pre *= SWA_SCALE;
            mx = mx.max(pre);
        }
        mx_tbl[h] = mx;
        let mut z = 0.0f32;
        for e in 0..w {
            if pos < (w - 1 - e) as u64 {
                continue;
            }
            let mut pre = 0.0f32;
            let key_head_base = kvh * dd;
            if e == w - 1 {
                for r in 0..dd {
                    pre += qh[h * dd + r] * kh[key_head_base + r];
                }
            } else {
                let k = e + 1;
                for r in 0..dd {
                    pre += qh[h * dd + r] * kring[k * hkvd + key_head_base + r];
                }
            }
            pre *= SWA_SCALE;
            let pz = (pre - mx).exp();
            z += pz;
            p_tbl[h * w + e] = pz;
        }
        for e in 0..w {
            if pos < (w - 1 - e) as u64 {
                continue;
            }
            p_tbl[h * w + e] /= z;
        }
        z_tbl[h] = z;
    }
    // A[c] = Σ_e p·V (ascending e)
    let mut a = vec![0.0f32; n];
    for h in 0..h_q {
        let kvh = h / heads_per_kv;
        for e in 0..w {
            let pz = p_tbl[h * w + e];
            if pz == 0.0 {
                continue;
            }
            let key = if e == w - 1 {
                &v[kvh * dd..(kvh + 1) * dd]
            } else {
                let k = e + 1;
                &vring[k * hkvd + kvh * dd..k * hkvd + (kvh + 1) * dd]
            };
            for cc in 0..dd {
                a[h * dd + cc] += pz * key[cc];
            }
        }
    }
    // y = W_o·A (full n×n, inner ascending)
    let mut y = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = 0.0f32;
        for i in 0..n {
            acc += blk.w_swa_o.dequant(j, i) * a[i];
        }
        y[j] = acc;
    }
    // ring roll (per-token, T = 1): (r_0..r_{W−1}) ← (r_1.., new)
    let mut kring_new = Vec::with_capacity(w * hkvd);
    kring_new.extend_from_slice(&kring[hkvd..]);
    kring_new.extend_from_slice(&kh);
    let mut vring_new = Vec::with_capacity(w * hkvd);
    vring_new.extend_from_slice(&vring[hkvd..]);
    vring_new.extend_from_slice(&v);
    let mut s2 = kring_new;
    s2.extend_from_slice(&vring_new);
    (s2, y)
}

pub fn deep_zero_states(p: &DeepParams) -> Vec<Vec<f32>> {
    // item-3 (wave C): the fresh-state rows ride the per-layer law (mixed ssd
    // [S, ring(3n)] / SWA [K̂ ring, V ring] rows).
    (0..p.layers)
        .map(|l| vec![0.0f32; crate::model::deep_layer_state_words(p, l, p.swa_every)])
        .collect()
}

pub fn deep_forward(p: &DeepParams, states: &[Vec<f32>], x_t: u8) -> (Vec<Vec<f32>>, Vec<f32>) {
    deep_forward_pos(p, states, x_t, 0)
}

/// item-3 (wave C): `deep_forward` carrying the token's GLOBAL position (the
/// SWA ring reads need absolute positions; the eval walk passes the walk-local
/// counter, eval semantics: positions walk-local from 0 with states starting
/// from zeros — self-consistent and documented here).
pub fn deep_forward_pos(
    p: &DeepParams,
    states: &[Vec<f32>],
    x_t: u8,
    pos: u64,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let n = p.nh;
    let mut stream = vec![0.0f32; n];
    for i in 0..n {
        stream[i] = p.embed.dequant(i, x_t as usize);
    }
    let mut new_states = Vec::with_capacity(p.layers);
    for (l, blk) in p.blocks.iter().enumerate() {
        if p.ssd && crate::model::deep_is_swa_layer(p, l) {
            let (s2, y) = swa_block_step(blk, &stream, &states[l], pos);
            for i in 0..n {
                stream[i] += y[i];
            }
            new_states.push(s2);
            continue;
        }
        if p.ssd {
            let (s2, y) = ssd_block_step(blk, &stream, &states[l]);
            for i in 0..n {
                stream[i] += y[i];
            }
            new_states.push(s2);
            continue;
        }
        let normed = rmsnorm(&stream, &blk.norm_g, DEEP_RMS_EPS);
        let h_prev = &states[l];
        let mut cell = vec![0.0f32; n];
        for i in 0..n {
            let mut s = crate::u::f16_to_f32(blk.b[i]);
            let mut ga = s;
            for j in 0..n {
                s += blk.w_in_c.dequant(i, j) * normed[j];
                ga += blk.w_in_g.dequant(i, j) * normed[j];
            }
            if !p.scan {
                for (j, &hp) in h_prev.iter().enumerate().take(n) {
                    s += blk.w_rec_c.dequant(i, j) * hp;
                    ga += blk.w_rec_g.dequant(i, j) * hp;
                }
            }
            let cand = (crate::config::GAMMA_CAND * s).tanh();
            let gate = crate::u::sigmoid(ga);
            cell[i] = (1.0 - gate) * h_prev[i] + gate * cand;
        }
        for i in 0..n {
            stream[i] += cell[i];
        }
        new_states.push(cell);
    }
    let normed = rmsnorm(&stream, &p.out_norm_g, DEEP_RMS_EPS);
    let mut logits = vec![0.0f32; 256];
    for r in 0..256 {
        let mut s = crate::u::f16_to_f32(p.b_out[r]);
        for j in 0..n {
            s += p.w_out.dequant(r, j) * normed[j];
        }
        logits[r] = s;
    }
    (new_states, logits)
}

// =======================================================================
// item-4 (patch, memo4 law v4 — wave 2 owns THIS FILE: the HOST MIRROR).
// The GPU wave must reproduce every f32 op of `deep_forward_patch_pos`
// bit-for-bit (the host-as-oracle protocol, L10/L11).
//
// THE WALK IS THE POOLING UNIVERSE (L10 — the SWA walk-local precedent):
// a PatchWalk carries every transient seam quantity of ONE contiguous walk
// of bytes, counted WALK-LOCALLY from 0 (a fresh walk's byte 0 = group 1,
// member 1). The walk's byte k belongs to group m_k = floor(k / P) + 1 with
// cnt_k = (k mod P) + 1. A fresh walk (eval slice start / gen prompt start)
// realigns every group boundary and resets every accumulator. NOTHING here
// is savefile or model state — the pooled/seam rows are TRANSIENT (the
// final-flush law: a walk that ends mid-group is simply dropped; the next
// step's walks are fresh, so no flush computation is ever needed).
//
// Per walk byte j, the EXACT op order (the GPU copies this verbatim):
//   1. BYTE STEM (layer 0, byte-rate, today's machinery VERBATIM):
//        stream = embed_col(x_t); (s2, y) = ssd_block_step(blk0, embed_col,
//        states[0]); stream += y — new_states[0] = s2. The output residual
//        row is stream0_j: it is BOTH pooled at the seam-in AND re-entered
//        byte-rate at the seam-out (the U-Net skip).
//   2. SEAM-IN accumulation: u_in_sum += stream0_j (f32, ascending byte
//      order); u_in_cnt += 1.
//   3. GROUP COMPLETION (when u_in_cnt == P — byte j is its group's LAST
//      member). The patch-rate machinery fires ONCE (the L3.2 token-count
//      knob: ONE ssd segment per group at patched layers; frozen between
//      completions):
//        u_in(m) = u_in_sum · (1.0 / P as f32)   — the L1 pinned mean form
//          (f32 sum, then the reciprocal MULTIPLY; NEVER a division),
//        block1(j) = u_out(m−1) = the PRE-step u_out_prev (the last patched
//          layer's output residual row of group m−1; the ZERO arm when
//          m = 1) — the L1 v4 causality law: the byte NEVER reads its own
//          group's u_out (block 2 carries the byte's own group, prefix-only),
//        per patched layer l = 1..=L−2 (in ascending order):
//            x_l = (l == 1 ? u_in(m) : patched_rows[l−1])  (the patch-rate
//              residual stream; NO re-pooling at deeper patched layers),
//            t = W_patch·x_l  (n×q, q = n/4; Σ_r ascending),
//            h = x_l + t      (the core residual FIRST — h is the ssd INPUT),
//            (s2, y) = ssd_block_step(blk_l, h, states[l])  — ONE call,
//            patched_rows[l] = h + y  (the layer's patch-rate output row),
//            new_states[l] = s2,
//        u_out_prev := patched_rows[L−2]  (= u_out(m): served as block 1 to
//          the NEXT group's bytes).
//   4. SEAM-OUT (every byte, into the byte decoder layer L−1, byte-rate):
//        u_curr(j) = u_in_sum · (1.0 / cnt as f32)  — the prefix mean over
//          the byte's OWN group, bytes ≤ j ONLY (at a completion byte this
//          is exactly the sealed u_in(m); NEVER a partial future mean),
//        in_j = [ block1 | u_curr(j) ]  (2n words),
//        x̂_j = D·in_j + d_0   — D (n×2n), d_0 (n fp16 codes, zero-init):
//          the SEAM-OUT tensors are the LAST PATCHED layer's patch block
//          (p.blocks[L−2]): wave-1 slot law puts 0×0 placeholders on the
//          byte stem/decoder, so the seam source is layer L−2,
//        z_j = W_d·x̂_j  (n×n),
//        decoder_input_j = stream0_j + z_j  (the byte-side skip),
//        (s2, y) = ssd_block_step(blk_{L−1}, decoder_input_j, states[L−1]),
//        new_states[L−1] = s2; the head's residual stream is the decoder
//          layer's OWN input row + y = (stream0_j + z_j) + y — the layer's
//          residual add lands on its input row (the z seam survives into
//          the logits). (The byte decoder layer and the head advance PER
//          BYTE — only the patched layers are group-rate.)
//   5. HEAD (byte-rate, per byte ALWAYS — pooled logits are FORBIDDEN):
//        normed = rmsnorm(stream, out_norm_g), logits = w_out·normed + b_out
//        — today's head code verbatim.
//   6. If j completed its group: u_in_sum ← 0, u_in_cnt ← 0 — AFTER byte j's
//      seam-out consumed the sealed row (group m+1's accumulation starts at
//      byte j+1).
// Positions (pos) flow exactly as today (SWA semantics untouched; a patched
// build has swa_every == 0 by construction — L0 — so the ssd rows never read
// pos). Patch-off models: deep_forward_patch_pos DELEGATES to
// deep_forward_pos (the bit-law: the patch-off path IS the unchanged fn).
pub struct PatchWalk {
    /// The effective patch period P (0 = this walk is a byte-rate delegate).
    pub patch_every: usize,
    /// A patched layer exists (ssd spine, P ≠ 0, L ≥ 3 — the landed predicate).
    pub has_patch: bool,
    /// The patched layer positions (1..=L−2), ascending.
    pub patch_layers: Vec<usize>,
    /// Running f32 sum of stream0 rows of the CURRENT group (the seam-in
    /// accumulator; also the seam-out u_curr numerator).
    pub u_in_sum: Vec<f32>,
    /// Members of the current group accumulated so far (reaches P at a
    /// completion byte's seam time, then resets after the byte is served).
    pub u_in_cnt: u32,
    /// The LAST COMPLETED group's pooled seam-in row u_in(m) (diagnostics
    /// knob for tests/the GPU wave — the seam math consumes u_in(m) the
    /// moment it is sealed; this copy is not read by the mirror itself).
    pub u_in_last: Vec<f32>,
    /// Per patched layer (ascending): the CURRENT patch-rate output residual
    /// row (the m-indexed u_out stream of the batched GPU view; transient).
    pub patched_rows: Vec<Vec<f32>>,
    /// The LAST patched layer's output residual row of the last COMPLETE
    /// group — u_out(m−1) for the bytes currently being served (None ⇒ the
    /// zero arm, before any completion).
    pub u_out_prev: Option<Vec<f32>>,
    /// Walk-local byte counter (the pooling universe's clock; diagnostics).
    pub bytes_walked: u64,
}

/// A fresh walk: a NEW pooling universe (L10). Every transient row starts at
/// its zero/None arm; the recurrent states are the caller's usual
/// deep_zero_states rows (no new state law).
pub fn patch_walk_new(p: &DeepParams) -> PatchWalk {
    let patch_layers: Vec<usize> = (0..p.layers)
        .filter(|&l| crate::model::deep_is_patched_layer(p, l))
        .collect();
    let n = p.nh;
    let n_pl = patch_layers.len();
    PatchWalk {
        patch_every: if n_pl == 0 { 0 } else { p.patch_every },
        has_patch: n_pl != 0,
        patch_layers,
        u_in_sum: vec![0.0f32; n],
        u_in_cnt: 0,
        u_in_last: vec![0.0f32; n],
        patched_rows: vec![vec![0.0f32; n]; n_pl],
        u_out_prev: None,
        bytes_walked: 0,
    }
}

/// item-4 (patch): the patch-aware host mirror — ONE byte step of a walk
/// that carries its own pooling universe (see the PatchWalk law block).
/// Patch-off models delegate to deep_forward_pos (bitwise the pre-item-4
/// path); patch-on models run the L10/L2/L1/L3 op order documented above.
pub fn deep_forward_patch_pos(
    p: &DeepParams,
    states: &[Vec<f32>],
    x_t: u8,
    pos: u64,
    walk: &mut PatchWalk,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    if !walk.has_patch {
        return deep_forward_pos(p, states, x_t, pos);
    }
    let n = p.nh;
    let big_p = walk.patch_every;

    // (1) BYTE STEM — layer 0, byte rate, today's ssd machinery VERBATIM.
    let mut stream: Vec<f32> = (0..n)
        .map(|i| p.embed.dequant(i, x_t as usize))
        .collect();
    let mut new_states: Vec<Vec<f32>> = Vec::with_capacity(p.layers);
    {
        let (s2, y) = ssd_block_step(&p.blocks[0], &stream, &states[0]);
        for i in 0..n {
            stream[i] += y[i];
        }
        new_states.push(s2);
    }
    // stream == stream0_j from here on.

    // (2) SEAM-IN accumulation (f32 sum, ascending byte order).
    for i in 0..n {
        walk.u_in_sum[i] += stream[i];
    }
    walk.u_in_cnt += 1;

    // (3) GROUP COMPLETION: the patch-rate machinery fires at the byte that
    // COMPLETES the group (u_in_cnt == P) — frozen otherwise.
    let completes = walk.u_in_cnt as usize == big_p;
    let block1_j: Vec<f32>;
    if completes {
        // the L1 pinned mean: f32 sum × reciprocal-MULTIPLY (never a divide)
        let inv = 1.0f32 / big_p as f32;
        let u_in_m: Vec<f32> = walk.u_in_sum.iter().map(|&s| s * inv).collect();
        // block1 for THIS byte = the PRE-step u_out_prev = u_out(m−1): the
        // byte's own group rows do not exist yet for the seam (the L1 v4
        // causality law); the zero arm when m = 1.
        block1_j = match &walk.u_out_prev {
            Some(r) => r.clone(),
            None => vec![0.0f32; n],
        };
        // ONE patch step per patched layer, ascending (the L3.2 token-count
        // knob: the S/ring rows advance ONE segment per group completion).
        for (pi, &l) in walk.patch_layers.iter().enumerate() {
            let blk = &p.blocks[l];
            let x_l: Vec<f32> = if pi == 0 {
                u_in_m.clone()
            } else {
                walk.patched_rows[pi - 1].clone()
            };
            let q = blk.w_patch.cols;
            let mut t = vec![0.0f32; n];
            for i in 0..n {
                let mut acc = 0.0f32;
                for r in 0..q {
                    acc += blk.w_patch.dequant(i, r) * x_l[r];
                }
                t[i] = acc;
            }
            // the core residual FIRST — h is the ssd machinery's INPUT row;
            // the layer's output row is h + y (the patch-rate stream).
            let mut h = vec![0.0f32; n];
            for i in 0..n {
                h[i] = x_l[i] + t[i];
            }
            let (s2, y) = ssd_block_step(blk, &h, &states[l]);
            let row = h
                .iter()
                .zip(y.iter())
                .map(|(&a, &b)| a + b)
                .collect::<Vec<f32>>();
            walk.patched_rows[pi] = row;
            new_states.push(s2);
        }
        // u_out(m) is served as block 1 to the NEXT group's bytes.
        let last = walk.patched_rows.len() - 1;
        walk.u_out_prev = Some(walk.patched_rows[last].clone());
        walk.u_in_last = u_in_m;
    } else {
        // frozen between completions: the patched layers' state rows DO NOT
        // move (one segment = one layer step per group completion).
        block1_j = Vec::new();
        for &l in &walk.patch_layers {
            new_states.push(states[l].clone());
        }
    }

    // (4) SEAM-OUT + BYTE DECODER (layer L−1) — PER BYTE, byte rate.
    let block1: Vec<f32> = if completes {
        block1_j
    } else {
        match &walk.u_out_prev {
            Some(r) => r.clone(),
            None => vec![0.0f32; n],
        }
    };
    // u_curr(j): the prefix mean over the byte's OWN group, bytes ≤ j ONLY —
    // at a completion byte this is exactly the sealed u_in(m).
    let u_curr_j: Vec<f32> = if completes {
        walk.u_in_last.clone()
    } else {
        let inv_cnt = 1.0f32 / walk.u_in_cnt as f32;
        walk.u_in_sum.iter().map(|&s| s * inv_cnt).collect()
    };
    let mut in_j = vec![0.0f32; 2 * n];
    in_j[..n].copy_from_slice(&block1);
    in_j[n..].copy_from_slice(&u_curr_j);
    // The SEAM-OUT tensors (D n×2n, W_d n×n, d_0 fp16 codes) ride the LAST
    // PATCHED layer's patch block (p.blocks[L−2]) — the byte decoder's own
    // patch slots are 0×0 lane-neutral placeholders (the wave-1 slot law).
    let seam_l = walk.patch_layers[walk.patch_layers.len() - 1];
    let seb = &p.blocks[seam_l];
    let mut xh = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = crate::u::f16_to_f32(seb.patch_d0[i]);
        for r in 0..2 * n {
            acc += seb.patch_d.dequant(i, r) * in_j[r];
        }
        xh[i] = acc;
    }
    let mut z = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f32;
        for r in 0..n {
            acc += seb.patch_w_d.dequant(i, r) * xh[r];
        }
        z[i] = acc;
    }
    let mut din = vec![0.0f32; n];
    for i in 0..n {
        din[i] = stream[i] + z[i];
    }
    let dec_l = p.layers - 1;
    let (s2, y) = ssd_block_step(&p.blocks[dec_l], &din, &states[dec_l]);
    // the decoder layer's residual add lands ON ITS OWN INPUT ROW: the
    // residual stream the head reads is (stream0 + z) + y — byte 2's probe
    // lesson (the z seam must survive into the logits; adding y onto the
    // bare stream0 row would silently drop the seam).
    for i in 0..n {
        din[i] += y[i];
    }
    new_states.push(s2);

    // (5) HEAD — byte rate, per byte ALWAYS (today's head code verbatim).
    let normed = rmsnorm(&din, &p.out_norm_g, DEEP_RMS_EPS);
    let mut logits = vec![0.0f32; 256];
    for r in 0..256 {
        let mut s = crate::u::f16_to_f32(p.b_out[r]);
        for j in 0..n {
            s += p.w_out.dequant(r, j) * normed[j];
        }
        logits[r] = s;
    }

    walk.bytes_walked += 1;
    // (6) the completed group's accumulator resets AFTER byte j's seam-out
    // consumed the sealed row (group m+1's accumulation starts at byte j+1).
    if completes {
        for v in walk.u_in_sum.iter_mut() {
            *v = 0.0;
        }
        walk.u_in_cnt = 0;
    }
    (new_states, logits)
}

pub fn deep_next_state(p: &DeepParams, states: &[Vec<f32>], x_t: u8) -> Vec<Vec<f32>> {
    // item-4 (patch): the state-only convenience threads a THROWN-AWAY walk
    // (the signature is unchanged for the old callers). With patch off this
    // is bitwise deep_forward(...).0 (the walk delegates); with patch on the
    // walk-local seam machinery runs on a fresh universe — callers that need
    // CONTINUOUS pooled-patch semantics must thread a persistent PatchWalk
    // through deep_forward_patch_pos (gen/eval do exactly that).
    let mut walk = patch_walk_new(p);
    deep_forward_patch_pos(p, states, x_t, 0, &mut walk).0
}

pub fn ce_from_logits(logits: &[f32], y: u8) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for &l in logits {
        mx = mx.max(l);
    }
    let mut z = 0.0f32;
    let e: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    for &v in &e {
        z += v;
    }
    -(e[y as usize] / z).max(f32::EPSILON).ln()
}

pub fn deep_eval_slice_tick(
    p: &DeepParams,
    held_out: &[u8],
    start: usize,
    weval: usize,
    states_in: &[Vec<f32>],
    h1: f64,
) -> (EvalTick, Vec<Vec<f32>>) {
    let burn = 1usize << 12;
    let end = (start + weval).min(held_out.len());
    let mut states = states_in.to_vec();
    let mut ce_sum = 0.0f64;
    let mut ce_n = 0usize;
    // item-3 (wave C): the eval walk threads walk-local positions (eval
    // semantics: positions walk-local from 0 with states starting from zeros
    // — self-consistent; states_in carry the ring but the SLICE walk restarts
    // its position counter at the walk-local 0, mirroring warm-booted eval).
    // item-4 (patch, L10): the slice walk is a SELF-CONTAINED pooling
    // universe — the PatchWalk (walk-local group/pooling state) is FRESH at
    // every slice start (a slice restart realigns the patch groups over the
    // slice's own byte counter from 0; the transient seam rows are not
    // model state — nothing to carry across slices, the final-flush law).
    let mut walk = patch_walk_new(p);
    for (k_off, k) in (start..end).enumerate() {
        let y = held_out.get(k + 1).copied().unwrap_or(held_out[k]);
        let (s2, logits) =
            deep_forward_patch_pos(p, &states, held_out[k], k_off as u64, &mut walk);
        let ce = ce_from_logits(&logits, y);
        states = s2;
        if k >= burn {
            ce_sum += ce as f64;
            ce_n += 1;
        }
    }
    let ce = if ce_n > 0 {
        (ce_sum / ce_n as f64) as f32
    } else {
        f32::NAN
    };
    (
        EvalTick {
            tick: 0,
            ce,
            delta1: ce - h1 as f32,
        },
        states,
    )
}

pub fn deep_heldout_protocol(
    p: &DeepParams,
    held_out: &[u8],
    eval_shift: u32,
    h1: f64,
) -> Vec<EvalTick> {
    let weval = 1usize << eval_shift;
    let mut states = deep_zero_states(p);
    let mut out = Vec::new();
    let mut tick = 0u64;
    let mut i = 0usize;
    while i < held_out.len() {
        let (t, s2) = deep_eval_slice_tick(p, held_out, i, weval, &states, h1);
        out.push(EvalTick { tick, ..t });
        states = s2;
        tick += 1;
        i += weval;
    }
    out
}

#[derive(Clone, Copy)]
pub struct EvalTick {
    pub tick: u64,
    pub ce: f32,
    pub delta1: f32,
}

#[allow(clippy::too_many_arguments)]
pub fn ssd_gate_backward_fixture(
    blk: &crate::model::DeepLayer,
    u: &[f32],
    s_prev: &[f32],
    ds: &[f32],
) -> (f32, Vec<f32>, f32) {
    let n = u.len();
    let x = rmsnorm(u, &blk.norm_g, DEEP_RMS_EPS);
    let x_t = conv_output(blk, &x, &s_prev[x.len()..]);
    let (s_t, _) = ssd_block_step(blk, u, s_prev);
    let mut ssum = 0.0f32;
    for j in 0..n {
        ssum += ds[j] * s_t[j];
    }
    let mut logit = crate::u::f16_to_f32(blk.b_ssd_a[0]);
    for j in 0..n {
        logit += blk.w_ssd_a.dequant(0, j) * x_t[j];
    }
    let a = crate::u::sigmoid(logit);
    let dz = ssum * a * (1.0 - a);
    let dwa_row = (0..n).map(|j| dz * x_t[j]).collect::<Vec<f32>>();
    (dz, dwa_row, dz)
}

fn conv_output(blk: &crate::model::DeepLayer, x: &[f32], ring: &[f32]) -> Vec<f32> {
    let n = x.len();
    let mut xt = vec![0.0f32; n];
    for j in 0..n {
        let mut acc = blk.w_conv.dequant(j, 0) * x[j];
        for r in 0..3usize {
            acc += blk.w_conv.dequant(j, r + 1) * ring[r * n + j];
        }
        xt[j] = acc;
    }
    xt
}

pub fn ssd_conv_grad_fixture(
    blk: &crate::model::DeepLayer,
    xs: &[Vec<f32>],
    dxs_t: &[f32],
) -> Vec<Vec<f32>> {
    assert_eq!(xs.len(), 4, "xs must hold the four conv inputs for t-3..=t (oldest first)");
    let n = dxs_t.len();
    assert_eq!(blk.w_conv.rows, n, "w_conv taps are one 4-row per channel");
    assert_eq!(blk.w_conv.cols, 4, "k=4 taps");
    let mut grad = vec![vec![0.0f32; 4]; n];
    for j in 0..n {
        for r in 0..4usize {
            grad[j][r] = dxs_t[j] * xs[r][j];
        }
    }
    grad
}

pub fn ssd_conv_bwd_fixture(blk: &crate::model::DeepLayer, dxt: &[Vec<f32>]) -> Vec<f32> {
    assert!(dxt.len() >= 1 && dxt.len() <= 4, "dxt: dX̃ rows at global t..t+3 (1..=4, current first)");
    let n = dxt[0].len();
    assert_eq!(blk.w_conv.rows, n, "w_conv taps are one 4-row per channel");
    let mut dx = vec![0.0f32; n];
    for r in 0..dxt.len() {
        for j in 0..n {
            dx[j] += blk.w_conv.dequant(j, r) * dxt[r][j];
        }
    }
    dx
}
