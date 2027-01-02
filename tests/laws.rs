//! Host-side law pins for memo item 1 (per-head SSD decay, 2027-01-02 wave).
//! The pre-checkout suite of the SSD spine (13 laws) was not part of this
//! checkout — this file re-pins the per-head wave's laws against the live
//! source; the deep_host pins (sequential == chunk, identities) live in
//! tests/deep_host.rs.
use teen6::matter::Rung;
use teen6::model::{
    deep_param_count, deep_param_count_scan, deep_param_count_ssd, ssd_dt_ladder, ssd_gate_bias,
    DeepLayer, Exec, Params, SSD_DSTATE_MAX, SSD_DT_MAX, SSD_DT_MIN,
};
use teen6::savefile::{deep_state_words, EvalMeta, SaveError};
use teen6::u::{f16_to_f32, SplitMix64};

fn meta() -> EvalMeta {
    EvalMeta {
        heldout_start: 0,
        eval_shift: 1,
        seed_chain: 0,
        gen_seed: 0,
        runlog_digest: 0,
    }
}

fn fresh_ssd(n: usize, l: usize, p: usize, rung: Rung, seed: u64) -> (Params, Exec) {
    let mut rng = SplitMix64::new(seed);
    let params = Params::new_deep_ssd_ex(n, 64, l, rung, false, false, true, p, &mut rng);
    let mut exec = Exec::new(n, 14);
    // LAW (ssd state row, item 2): the per-layer state row is [S (p·n),
    // ring (3·n)] — sized via deep_state_words, never by a literal.
    exec.h_layers = vec![vec![0.0; deep_state_words(&params.deep)]; l];
    (params, exec)
}

/// item-4 (patch): the patched-spine twin of fresh_ssd — the FULL ctor path
/// (Params::new_deep_patch_ex, the new_deep_ssd_ex delegate's own backend) so
/// the draw stream is the engine's. patch P ≠ 0 requires L ≥ 3, even n ≥ 4.
fn fresh_patch(
    n: usize,
    l: usize,
    p: usize,
    patch_every: usize,
    rung: Rung,
    seed: u64,
) -> (Params, Exec) {
    let mut rng = SplitMix64::new(seed);
    let params = Params::new_deep_patch_ex(
        n, 64, l, rung, false, false, true, p, 0, 0, patch_every, &mut rng,
    );
    let mut exec = Exec::new(n, 14);
    exec.h_layers = vec![vec![0.0; deep_state_words(&params.deep)]; l];
    (params, exec)
}

// ---- param formulas --------------------------------------------------------

/// P_ssd = L·(n² + 3·n·p + 7·n + p) + 513·n + 256, re-derived from the tensor
/// composition by summing every per-layer tensor/vector by hand. The +4·n per
/// layer over the item-1 formula is w_conv (item 2's n×4 tap tensor, always
/// R0).
#[test]
fn ssd_param_formula_matches_tensor_composition() {
    let n = 8usize;
    let l = 2usize;
    for p in [1usize, 3, 4, 16, 255, 256] {
        let mut rng = SplitMix64::new(0xBEEF + p as u64);
        let params = Params::new_deep_ssd_ex(n, 64, l, Rung::R0, false, false, true, p, &mut rng);
        // direct composition
        let mut sum: u64 = 0;
        sum += (n * 256) as u64; // embed
        sum += n as u64; // out_norm_g
        sum += (256 * n) as u64; // w_out
        sum += 256; // b_out
        for blk in &params.deep.blocks {
            let DeepLayer {
                w_ssd_b,
                w_ssd_c,
                w_ssd_x,
                w_ssd_a,
                b,
                norm_g,
                d_skip,
                b_ssd_a,
                w_conv,
                w_in_c: _,
                w_in_g: _,
                w_rec_c: _,
                w_rec_g: _,
                ..
            } = blk;
            assert_eq!((w_ssd_b.rows, w_ssd_b.cols), (p, n));
            assert_eq!((w_ssd_c.rows, w_ssd_c.cols), (p, n));
            assert_eq!((w_ssd_x.rows, w_ssd_x.cols), (n, n));
            assert_eq!((w_ssd_a.rows, w_ssd_a.cols), (p, n)); // per-head: p rows
            assert_eq!(b_ssd_a.len(), p);
            assert_eq!((w_conv.rows, w_conv.cols), (n, 4)); // item-2 taps
            assert_eq!(w_conv.rung, Rung::R0, "w_conv is ALWAYS R0");
            sum += (p * n + p * n + n * n + p * n) as u64;
            sum += (b.len() + norm_g.len() + d_skip.len() + b_ssd_a.len()) as u64;
            sum += (w_conv.rows * w_conv.cols) as u64; // +4·n per layer
        }
        assert_eq!(params.param_count(), sum);
        assert_eq!(params.param_count(), deep_param_count_ssd(n, l, p));
        // closed form
        let closed = (l as u64) * ((n as u64) * (n as u64) + 3 * (n as u64) * (p as u64) + 7 * (n as u64) + (p as u64))
            + 513 * (n as u64)
            + 256;
        assert_eq!(deep_param_count_ssd(n, l, p), closed);
    }
    // Delta vs the item-1 (per-head gate) law: +L·4n for w_conv.
    // item-1 per layer: n² + 3np + 3n + p = 64 + 384 + 24 + 16 = 488;
    // new per layer: n² + 3np + 7n + p = 520 → +4n = 32 per layer, +64 total.
    let new = deep_param_count_ssd(8, 2, 16);
    let item1 = 2 * (8 * 8 + 3 * 16 * 8 + 3 * 8 + 16) as u64 + 513 * 8 + 256;
    assert_eq!(item1, 5336);
    assert_eq!(new, item1 + 2 * 4 * 8);
}

#[test]
fn recurrent_and_scan_param_formulas_unchanged() {
    assert_eq!(
        deep_param_count(16, 2),
        4 * 16 * 16 * 2 + (2 * 2 + 513) * 16 + 256
    );
    assert_eq!(
        deep_param_count_scan(16, 2),
        2 * 16 * 16 * 2 + (2 * 2 + 513) * 16 + 256
    );
}

// ---- section-28 wire format ------------------------------------------------

#[test]
fn ssd_section28_roundtrip_byte_identity_incl_bias() {
    for (n, l, p) in [(16usize, 2usize, 4usize), (16, 1, 256), (256, 2, 16)] {
        let (params, exec) = fresh_ssd(n, l, p, Rung::R0, 0x57A7 + p as u64);
        let bytes = teen6::savefile::save(&params, &exec, &meta());
        let (p2, e2, m2) = teen6::savefile::load(&bytes).expect("load roundtrip");
        let bytes2 = teen6::savefile::save(&p2, &e2, &m2);
        assert_eq!(
            bytes, bytes2,
            "save→load→save must be byte-identical at n={n} l={l} p={p}"
        );
        let m2 = m2.clone();
        let _ = m2;
    }
}

/// The per-head layout's per-layer payload: b_ssd_a survives the wire with its
/// exact fp16 codes, and w_ssd_a carries the p zero rows.
#[test]
fn ssd_section28_zero_rows_and_bias_codes_survive_the_wire() {
    let (params, exec) = fresh_ssd(24, 2, 5, Rung::R1, 0xFA11);
    let bytes = teen6::savefile::save(&params, &exec, &meta());
    let (p2, _e2, _m2) = teen6::savefile::load(&bytes).expect("load");
    for (blk0, blk1) in params.deep.blocks.iter().zip(p2.deep.blocks.iter()) {
        assert_eq!(blk1.w_ssd_a.rows, 5, "w_ssd_a is p×n");
        for i in 0..5 {
            for j in 0..24 {
                assert_eq!(blk1.w_ssd_a.dequant(i, j), 0.0, "zero-seeded gate row");
                assert_eq!(blk1.w_ssd_a.dequant(i, j), blk0.w_ssd_a.dequant(i, j));
            }
        }
        assert_eq!(blk1.b_ssd_a, blk0.b_ssd_a, "bias codes survive bitwise");
        // b_ssd_a must equal the ladder's fp16 codes
        let ladder = ssd_dt_ladder(5);
        for (i, &dt) in ladder.iter().enumerate() {
            assert_eq!(blk1.b_ssd_a[i], teen6::matter::f16_code(ssd_gate_bias(dt)));
        }
    }
}

/// Old scalar-gate section-28 payload (w_ssd_a 1×n, no b_ssd_a): the loader
/// must reject it with a CLEAN SaveError (exit-3 class), never a panic.
#[test]
fn old_scalar_gate_s28_payload_is_cleanly_refused() {
    // Build a per-head savefile, then patch its section-28 body back to the
    // old layout: swap the w_ssd_a tensor's rows field to 1 and splice the
    // b_ssd_a vector out (drop 8 + 2p bytes), re-frame the section + checksum.
    let (params, exec) = fresh_ssd(16, 1, 4, Rung::R0, 0x1A2B);
    let bytes = teen6::savefile::save(&params, &exec, &meta());
    // locate sections: walk framing like savefile::load does
    let mut sections: Vec<(u32, usize, usize)> = Vec::new();
    let mut cur = 8usize;
    let end = bytes.len() - 4;
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len64 = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap());
        let blen = len64 as usize;
        sections.push((id, cur, cur + 20 + blen));
        cur = cur + 20 + blen;
    }
    let (sid, sof, send) = sections
        .iter()
        .copied()
        .find(|(id, _, _)| *id == 28)
        .expect("28 section present");
    let body = &bytes[sof + 20..send];
    let p = 4usize;
    // body: [layers][mixed][nh][slab][dstate] then embed tensor then per-layer:
    //   w_b tensor w_c tensor w_x tensor w_a tensor b_ssd_a vec b vec norm_g vec
    //   d_skip vec h f32[·] hq bytes[·]
    // then out_norm_g vec w_out tensor b_out vec
    // item-3/-4 format break (mechanical re-derivation, see report): the s28
    // header is now 8 u64 words (layers, mixed, nh, slab, dstate, swa_every,
    // swa_window, patch_every) — skip the LIVE header to land on the embed
    // tensor exactly as the 5-word walk did.
    let mut o = 64usize;
    // skip embed tensor: 56 hdr + codes + alpha
    let rows = u64::from_le_bytes(body[o..o + 8].try_into().unwrap());
    assert_eq!(rows, 16);
    let cols = u64::from_le_bytes(body[o + 8..o + 16].try_into().unwrap());
    assert_eq!(cols, 256);
    let clen = u64::from_le_bytes(body[o + 40..o + 48].try_into().unwrap());
    let alen = u64::from_le_bytes(body[o + 48..o + 56].try_into().unwrap());
    o += 56 + clen as usize + alen as usize;
    // helper to skip a tensor + read its (clen, alen, header bytes)
    let skip_tensor = |body: &[u8], o: &mut usize| -> Vec<u8> {
        let clen = u64::from_le_bytes(body[*o + 40..*o + 48].try_into().unwrap());
        let alen = u64::from_le_bytes(body[*o + 48..*o + 56].try_into().unwrap());
        let hdr = 56 + clen as usize + alen as usize;
        let blob = body[*o..*o + hdr].to_vec();
        *o += hdr;
        blob
    };
    let _wb = skip_tensor(body, &mut o);
    let _wc = skip_tensor(body, &mut o);
    let _wx = skip_tensor(body, &mut o);
    let wa_start = o;
    let mut wa_blob = skip_tensor(body, &mut o);
    // patch the wa header: rows 4 → 1 (offset 0 of the tensor blob)
    wa_blob[0..8].copy_from_slice(&1u64.to_le_bytes());
    // read the 4 vecs (b_ssd_a, b, norm_g, d_skip) — drop b_ssd_a
    let read_vec_len = |body: &[u8], o: usize| -> usize {
        u64::from_le_bytes(body[o..o + 8].try_into().unwrap()) as usize
    };
    let ba_len = read_vec_len(body, o);
    assert_eq!(ba_len, p);
    let ba_bytes = 8 + 2 * ba_len;
    let b_len = read_vec_len(body, o + ba_bytes);
    assert_eq!(b_len, 16);
    let ng_len = read_vec_len(body, o + ba_bytes + 8 + 2 * b_len);
    assert_eq!(ng_len, 16);
    let ds_len = read_vec_len(body, o + ba_bytes + 8 + 2 * b_len + 8 + 2 * ng_len);
    assert_eq!(ds_len, 16);
    let vecs_total = ba_bytes + 8 + 2 * b_len + 8 + 2 * ng_len + 8 + 2 * ds_len;
    let vecs_blob_start = o + ba_bytes;
    let vecs_blob = body[vecs_blob_start..o + vecs_total].to_vec();
    o += vecs_total;
    // tail after the vecs (h, hq, out_norm, w_out, b_out)
    let rest = body[o..].to_vec();
    // reassemble the old-layout body
    let mut new_body: Vec<u8> = Vec::new();
    new_body.extend_from_slice(&body[..wa_start]);
    new_body.extend_from_slice(&wa_blob);
    new_body.extend_from_slice(&vecs_blob);
    new_body.extend_from_slice(&rest);
    // swap the section back in, recompute the section checksum + file trailer.
    // The tail splice EXCLUDES the old file trailer (it is rebuilt below).
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&bytes[..sof]);
    out.extend_from_slice(&sid.to_le_bytes());
    out.extend_from_slice(&(new_body.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&teen6::u::fnv1a32(&new_body).to_le_bytes());
    out.extend_from_slice(&new_body);
    out.extend_from_slice(&bytes[send..bytes.len() - 4]);
    let trailer = teen6::u::fnv1a32(&out);
    out.extend_from_slice(&trailer.to_le_bytes());
    // the old payload's clen for wa (p·n fp16 codes) still equals the patched
    // header's expectation? No: rows 1 but clen p·n·2 — the clen law fires.
    match teen6::savefile::load(&out) {
        Err(SaveError::RangeViolation) => {}
        Ok(_) => panic!("old s28 payload must not load"),
        Err(e) => panic!("old s28 payload must be refused with a clean SaveError, got {e:?}"),
    }
    // A payload whose wa header is consistent (rows 1, clen 1·rn) but with the
    // b_ssd_a vector still present fails at the trailing clen check — either
    // way a CLEAN error, no panic, and the file is the old format's shape.
    // (the old file simply never validates: both arms are SaveError).
    assert_eq!(sid, teen6::savefile::SSD_SECTION_ID);
}

#[test]
fn recurrent_savefile_still_roundtrips() {
    let mut rng = SplitMix64::new(0x5EED6);
    let params = Params::new_deep_ex(16, 64, 2, Rung::R0, false, false, &mut rng);
    let mut exec = Exec::new(16, 14);
    exec.h_layers = vec![vec![0.0; 16]; 2];
    let bytes = teen6::savefile::save(&params, &exec, &meta());
    let (p2, e2, m2) = teen6::savefile::load(&bytes).expect("recurrent load");
    assert_eq!(bytes, teen6::savefile::save(&p2, &e2, &m2));
    assert!(!p2.deep.ssd && !p2.deep.scan);
    assert!(p2.deep.blocks.iter().all(|b| b.b_ssd_a.is_empty()));
    assert_eq!(bytes.len() as u64, teen6::savefile::model_len(&p2, &e2, &m2));
}

#[test]
fn scan_savefile_still_roundtrips() {
    let mut rng = SplitMix64::new(0x5CA0);
    let params = Params::new_deep_ex(16, 64, 2, Rung::R0, false, true, &mut rng);
    let mut exec = Exec::new(16, 14);
    exec.h_layers = vec![vec![0.0; 16]; 2];
    let bytes = teen6::savefile::save(&params, &exec, &meta());
    let (p2, e2, m2) = teen6::savefile::load(&bytes).expect("scan load");
    assert_eq!(bytes, teen6::savefile::save(&p2, &e2, &m2));
    assert!(p2.deep.scan && !p2.deep.ssd);
    assert_eq!(p2.param_count(), deep_param_count_scan(16, 2));
    assert_eq!(bytes.len() as u64, teen6::savefile::model_len(&p2, &e2, &m2));
}

// ---- pack layout (stride 13) ------------------------------------------------

/// item-4 (patch, wave 5 RE-PIN of the stale stride-9 pin): the ssd slot map
/// is stride 13 — [0]=w_ssd_b [1]=w_ssd_c [2]=w_ssd_x [3]=w_ssd_a [4]=b_ssd_a
/// [5]=b [6]=norm_g [7]=d_skip [8]=w_conv (the item-2 n×4 taps), then the
/// swa/patch slots [9]=w_patch-or-w_swa_q [10]=D-or-w_swa_k [11]=W_d-or-w_swa_v
/// [12]=d_0-or-w_swa_o. On a PLAIN ssd build slots 9..12 are 0×0 LANE-NEUTRAL
/// placeholders (push_tensor advances codes/alpha/scratch by rows·cols = 0); on
/// PATCHED layers (and ONLY patched layers — the byte stem 0 and byte decoder
/// L−1 never carry the patch block, even at P that divides their position)
/// slots 9..12 carry the REAL patch tensors (w_patch n×q, D n×2n, W_d n×n,
/// d_0 1×n zero codes) and the ssd slots stay REAL (the pack's patched arm
/// feeds `false` — "the ssd slots are 0×0 placeholders" — into the dims map;
/// the transcription bug that zeroed the 948 ssd lanes would break every
/// w_ssd_* bitwise assert below).
#[test]
fn ssd_pack_layout_roundtrip_stride13() {
    let (params, _exec) = fresh_ssd(16, 2, 4, Rung::R0, 0x70AD);
    let state = teen6::state_matter::StateMatter::Fp32;
    let hq: Vec<Vec<u8>> = vec![Vec::new(); 2];
    let (packed, layout) =
        teen6::gpu::deep_pack::pack_params(&params.deep, state, &hq);
    assert!(layout.ssd);
    // THE RESUME-IDENTITY LAW (the 9456/9456-vs-9464 regression): the GPU
    // pack's Adam lane universe equals the savefile param_count law. Item 2
    // grew the law by L·4n (w_conv) and the pack lays the matching slot 8:
    // 9592 lanes at (16, 2, 4).
    assert_eq!(
        layout.param_count,
        params.deep.param_count() as usize,
        "layout lane universe must equal deep_param_count_ssd (bias lanes included)"
    );
    assert_eq!(layout.param_count, 9592, "the item-2 lane law at (16, 2, 4)");
    for ids in &layout.layer_tensors {
        // SLOT MAP (item-4 wave 5, was item-2 stride 9): the ssd slot map is
        // stride 13 — slots 0..=8 ssd (order unchanged), 9..12 the
        // swa/patch family (0×0 placeholders off both).
        assert_eq!(ids.len(), 13, "ssd layer_tensors stride is 13: got {:?}", ids);
    }
    // ARM A (plain ssd slots): slots 9..12 are 0×0 lane-neutral
    // placeholders on EVERY layer of a patch-off build (zero wire, zero
    // lanes) — and the byte stem/byte decoder rule CANNOT fire here (2
    // layers, no patch flag); the patched arm below pins the real shapes.
    for ids in &layout.layer_tensors {
        for &tid in &ids[9..13] {
            let t = &layout.tensors[tid];
            assert_eq!(
                (t.rows, t.cols),
                (0, 0),
                "plain ssd slots 9..12 must be 0×0 placeholders"
            );
        }
    }
    // the placeholders contributed ZERO scratch lanes (the lane-neutral law —
    // 9592 above already implies it against the law value; pin the sum
    // directly too): Σ slots 9..12 rows·cols over both layers == 0.
    let tail_lanes: usize = (0..2)
        .map(|l| {
            layout.layer_tensors[l][9..13]
                .iter()
                .map(|&tid| layout.tensors[tid].rows * layout.tensors[tid].cols)
                .sum::<usize>()
        })
        .sum();
    assert_eq!(tail_lanes, 0, "0×0 placeholders carry no Adam lanes");
    // ARM B (patched slots): the FULL ctor path — interior layers 1..=L−2
    // carry the REAL patch block w_patch n×q / D n×2n / W_d n×n / d_0 1×n;
    // the ssd slots stay REAL on the patched layer (the flag=false transcription
    // bug would zero the 948+ w_ssd_* lanes and break the bitwise asserts).
    let (pp, _ex) = fresh_patch(16, 5, 4, 2, Rung::R0, 0x70AF);
    let hqp: Vec<Vec<u8>> = vec![Vec::new(); 5];
    let (_ppacked, lp) = teen6::gpu::deep_pack::pack_params(&pp.deep, state, &hqp);
    assert_eq!(lp.param_count as u64, 13828, "patch-on lane law at (16,5,4,P=2)");
    for (l, ids) in lp.layer_tensors.iter().enumerate() {
        assert_eq!(ids.len(), 13, "patched stack keeps stride 13");
        let patched = l >= 1 && l + 2 <= 5; // is_patched_pos(P=2, l, L=5)
        if patched {
            // slot 9: w_patch n×q, q = n/4; slot 10: D n×2n; slot 11: W_d n×n;
            // slot 12: d_0 1×n (the fp16 zero codes ride a REAL tensor shape).
            let (r9, c9) = (lp.tensors[ids[9]].rows, lp.tensors[ids[9]].cols);
            let (r10, c10) = (lp.tensors[ids[10]].rows, lp.tensors[ids[10]].cols);
            let (r11, c11) = (lp.tensors[ids[11]].rows, lp.tensors[ids[11]].cols);
            let (r12, c12) = (lp.tensors[ids[12]].rows, lp.tensors[ids[12]].cols);
            assert_eq!((r9, c9), (16, 4), "patched slot 9 = w_patch n×(q=4)");
            assert_eq!((r10, c10), (16, 32), "patched slot 10 = D n×2n");
            assert_eq!((r11, c11), (16, 16), "patched slot 11 = W_d n×n");
            assert_eq!((r12, c12), (1, 16), "patched slot 12 = d_0 1×n");
            // the patched layer's ssd slots stay REAL (w_ssd_x n×n probed):
            assert_eq!(
                (lp.tensors[ids[2]].rows, lp.tensors[ids[2]].cols),
                (16, 16),
                "patched layer's ssd slots stay REAL (the 948-lane transcription bug would zero these)"
            );
        } else {
            // byte stem 0 / byte decoder 4: slots 9..12 back to 0×0.
            for &tid in &ids[9..13] {
                let t = &lp.tensors[tid];
                assert_eq!((t.rows, t.cols), (0, 0), "stem/decoder slots 9..12 are 0×0");
            }
        }
    }
    // per-tensor patched-lane sum: 3·(64 + 512 + 256 + 16) = 2544 = 3·848 ✓
    // (matches the param-law patch term at n=16, L=5: +3·848 over 11284).
    let patch_lanes: usize = (1..4)
        .map(|l| {
            lp.layer_tensors[l][9..13]
                .iter()
                .map(|&tid| lp.tensors[tid].rows * lp.tensors[tid].cols)
                .sum::<usize>()
        })
        .sum();
    assert_eq!(patch_lanes, 2544, "3 patched layers · 848 patch lanes");
    // UNPACK ROUNDTRIP (the stale pin's surviving law, re-expressed for the
    // 13-slot path): every packed tensor reproduces bitwise — slot-4 bias
    // codes, w_conv codes/alphas, and (on the patched build) slots 9..12.
    let (p2, _hq2) = teen6::gpu::deep_pack::unpack_params(
        &layout,
        &packed.codes,
        &packed.alpha,
        state,
        &packed.state,
        &params.deep,
    );
    for (b0, b1) in params.deep.blocks.iter().zip(p2.blocks.iter()) {
        assert_eq!(b0.w_ssd_a.codes, b1.w_ssd_a.codes);
        assert_eq!(b0.w_ssd_a.alpha, b1.w_ssd_a.alpha);
        assert_eq!(b0.w_ssd_a.rows, b1.w_ssd_a.rows);
        assert_eq!(b1.w_ssd_a.rows, 4, "per-head gate is a (p,n) tensor");
        // slot 4 is a REAL 1·p R0 tensor: the biases survive the wire as
        // packed codes (no longer a template clone)
        let ids4 = &layout.layer_tensors[0];
        let t = &layout.tensors[ids4[4]];
        assert_eq!(t.rows, 1, "slot 4 is a 1-row tensor ...");
        assert_eq!(t.cols, 4, "... with p=4 columns (one entry per head)");
        assert_eq!(b0.b_ssd_a, b1.b_ssd_a, "the bias codes survive the wire");
        assert_eq!(b0.d_skip, b1.d_skip);
        assert_eq!(b0.norm_g, b1.norm_g);
        assert_eq!(b0.b, b1.b);
        // slot 8 is the w_conv taps — n×4 always-R0, surviving
        // pack→unpack bitwise (codes AND alphas).
        let ids8 = &layout.layer_tensors[0];
        let tc = &layout.tensors[ids8[8]];
        assert_eq!((tc.rows, tc.cols), (16, 4), "w_conv slot is n×4");
        assert_eq!(tc.rung, teen6::matter::Rung::R0, "w_conv is ALWAYS R0");
        assert_eq!(b0.w_conv.codes, b1.w_conv.codes, "w_conv codes survive the wire");
        assert_eq!(b0.w_conv.alpha, b1.w_conv.alpha, "w_conv alphas survive the wire");
        assert_eq!(b0.w_conv.rows, b1.w_conv.rows);
        assert_eq!(b0.w_conv.cols, b1.w_conv.cols);
        assert_eq!(
            b0.w_conv.rung, b1.w_conv.rung,
            "w_conv rung survives the wire (always R0)"
        );
    }
    // patched build's slots 9..12 survive the wire bitwise (codes + alphas +
    // the zero d_0 codes) AND the unpacked model still roundtrips the whole
    // patched lane universe.
    let (ppacked, _lp2) = teen6::gpu::deep_pack::pack_params(&pp.deep, state, &hqp);
    let (p3, _hq3) = teen6::gpu::deep_pack::unpack_params(
        &lp,
        &ppacked.codes,
        &ppacked.alpha,
        state,
        &ppacked.state,
        &pp.deep,
    );
    for (l, (b0, b1)) in pp.deep.blocks.iter().zip(p3.blocks.iter()).enumerate() {
        if l >= 1 && l + 2 <= 5 {
            assert_eq!(b0.w_patch.codes, b1.w_patch.codes, "w_patch codes survive the wire");
            assert_eq!(b0.w_patch.alpha, b1.w_patch.alpha, "w_patch alphas survive the wire");
            assert_eq!(b0.patch_d.codes, b1.patch_d.codes, "D codes survive the wire");
            assert_eq!(b0.patch_w_d.codes, b1.patch_w_d.codes, "W_d codes survive the wire");
        }
        assert_eq!(b0.patch_d0, b1.patch_d0, "d_0 zero codes survive the wire");
    }
    assert!(p3.patch_every == 2 && p3.ssd);
}

/// The GPU pack layout's Adam lane universe EQUALS the savefile param_count
/// law on real spines — the exact regression that refused resume with
/// "moments 9456·9456 words != param_count(16) = 9464" (the missing L·p bias
/// lanes). Slot 4 (b_ssd_a) is a real 1·p R0 tensor, mirroring d_skip; the
/// static b_ssd snapshot buffer and its uni-mirror are retired.
///
/// ITEM-2 (wave-B) LANDED: P_ssd = L·(n² + 3np + 7n + p) + 513n + 256
/// (each want below hand-recomputed); the pack's Adam lane universe now
/// carries the +L·4n w_conv slot (slot 8), so the layout-vs-law assertion is
/// GREEN against the real pack.
#[test]
fn ssd_layout_lane_universe_equals_param_count() {
    for (n, l, p, want) in [
        (16usize, 2usize, 4usize, 9592u64), // resume-identity fixture: 2·(256+192+112+4)+513·16+256
        (8usize, 2usize, 4usize, 4800), // tiny-n odd-p coverage: 2·(64+96+56+4)+513·8+256
        (16, 2, 16, 10768), // sidecar-formula fixture: 2·(256+768+112+16)+513·16+256
        (256, 2, 4, 272392), // doc example: 2·(65536+3072+1792+4)+513·256+256
    ] {
        let (params, _exec) = fresh_ssd(n, l, p, Rung::R0, 0x70AD + p as u64);
        let state = teen6::state_matter::StateMatter::Fp32;
        let hq: Vec<Vec<u8>> = vec![Vec::new(); l];
        let (_packed, layout) =
            teen6::gpu::deep_pack::pack_params(&params.deep, state, &hq);
        // the closed forms
        let law = deep_param_count_ssd(n, l, p);
        let closed = (l as u64) * ((n as u64) * (n as u64) + 3 * (n as u64) * (p as u64) + 7 * (n as u64) + (p as u64))
            + 513 * (n as u64)
            + 256;
        assert_eq!(law, closed, "closed form at (n={n}, l={l}, p={p})");
        assert_eq!(want, law, "fixture law value at (n={n}, l={l}, p={p})");
        // THE LAW: layout lanes == savefile law — landed by wave B (the pack
        // pushes the n×4 R0 w_conv slot, scratch_off advance covers the
        // +L·4n lanes).
        assert_eq!(
            layout.param_count as u64,
            law,
            "layout lane universe must equal the savefile law at (n={n}, l={l}, p={p})"
        );
        // per-slot: slot 4's desc shape is 1·p at rows 1
        let desc4 = &layout.tensors[layout.layer_tensors[0][4]];
        assert_eq!(desc4.rows, 1);
        assert_eq!(desc4.cols, p);
    }
    // the minGRU/scan spines stay UNTOUCHED (their lane universe never carried
    // bias lanes): the pack roundtrip on the scan spine still reproduces the
    // recurrent/scan law.
    let mut rng = SplitMix64::new(0x5CA4 as u64);
    let scan = Params::new_deep_ex(16, 64, 2, Rung::R0, false, true, &mut rng);
    let scan_law = deep_param_count_scan(16, 2);
    assert_eq!(scan.param_count(), scan_law);
    let state = teen6::state_matter::StateMatter::Fp32;
    let hq: Vec<Vec<u8>> = vec![Vec::new(); 2];
    let (_packed, layout) = teen6::gpu::deep_pack::pack_params(&scan.deep, state, &hq);
    assert_eq!(layout.param_count as u64, scan_law);
    assert!(layout.layer_tensors.iter().all(|ids| ids.len() == 6));
}

// ---- s5 mirror + sidecar + rng cap -----------------------------------------

#[test]
fn ssd_s5_mirror_words_follow_p_n() {
    let n = 16usize;
    for p in [1usize, 4, 16] {
        let (params, exec) = fresh_ssd(n, 2, p, Rung::R0, 0x51E5);
        let bytes = teen6::savefile::save(&params, &exec, &meta());
        let (p2, _e2, _m2) = teen6::savefile::load(&bytes).expect("load");
        // s5 section: find, verify its h-payload length == state words + hq
        // bytes (item 2: the state row is [S p·n, ring 3·n] — sized via
        // deep_state_words, never a literal)
        let mut cur = 8usize;
        let end = bytes.len() - 4;
        while cur < end {
            let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
            let len64 = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap());
            if id == 5 {
                // 16 header + state_words·4 (hq empty for fp32); ring rides h
                let state_words = deep_state_words(&p2.deep);
                assert_eq!(state_words, p * n + 3 * n, "state row words");
                assert_eq!(len64, 16 + (state_words * 4) as u64);
                // cross-check against the recomputation
                assert_eq!(len64 as usize, 16 + (p * n + 3 * n) * 4 + 0);
            }
            cur = cur + 20 + len64 as usize;
        }
        let (p3, _e3, _m3) = teen6::savefile::load(&bytes).expect("second parse");
        assert_eq!(p3.param_count(), p2.param_count());
    }
}

#[test]
fn ssd_sidecar_v3_sizes_follow_new_p() {
    // sidecar v3 formulas with the NEW P_ssd: fp32 212 + 8·P, q8
    // 236 + 136·ceil(P/64). At miniscule P the q8 formula can be SHORTER than
    // fp32 — that is formula behavior, not a law; the law is the two closed
    // forms themselves, pinned against the engine's param_count (which the
    // tensor-composition pin derives independently).
    let (params, _exec) = fresh_ssd(16, 2, 16, Rung::R0, 0x51D3);
    let pc = params.param_count();
    assert_eq!(
        pc,
        deep_param_count_ssd(16, 2, 16),
        "P_ssd(16,2,16) = L(n² + 3·n·p + 7·n + p) + 513·n + 256"
    );
    // closed-form cross-check (same arithmetic the composition pin does):
    assert_eq!(pc, 2 * (16 * 16 + 3 * 16 * 16 + 7 * 16 + 16) + 513 * 16 + 256);
    let fp32_len = 212 + 8 * pc;
    let q8_len = 236 + 136 * pc.div_ceil(64);
    assert_eq!(fp32_len, 212 + 8 * pc);
    assert_eq!(q8_len, 236 + 136 * pc.div_ceil(64));
    // sidecar crossing numbers at the new P (formula behavior, not a law):
    // 8·10768 = 86144 vs 136·ceil(10768/64) = 136·169 = 22984; q8 wins only
    // at SMALL P — pin the crossing, not an ordering.
    assert!(fp32_len > q8_len, "fp32 sidecar is larger at P=10,768");
    assert_eq!(pc, 10768);
}

#[test]
fn ssd_rng_cap_formula_follows_new_p() {
    let (params, _exec) = fresh_ssd(16, 2, 16, Rung::R0, 0x2CA7);
    let pc = params.param_count();
    let cap = pc + (2 * 16 * 16) as u64; // P_ssd + L·p·n
    assert_eq!(cap, deep_param_count_ssd(16, 2, 16) + 512);
    assert!(cap < (1u64 << 32), "draw-stream ceiling");
    // u32 ceiling sanity at the extreme: the pregate refuses before 2^32
    let too_big = deep_param_count_ssd(SSD_DSTATE_MAX * 2, 64, SSD_DSTATE_MAX);
    let _ = too_big; // saturates to u64::MAX at absurd widths — no panic
}

// ---- init law --------------------------------------------------------------

/// The ladder-init pin: at p=16 the gates sigmoid(b_ssd_a[i]) match exp(-dt_i)
/// within fp16 tolerance and are monotone decreasing in i; the constants and
/// the edge gates match the spec numbers (≈0.4966 / 0.9995).
#[test]
fn ssd_ladder_init_matches_exp_dt() {
    assert_eq!(SSD_DT_MIN, 0.0005);
    assert_eq!(SSD_DT_MAX, 0.7);
    let ladder = ssd_dt_ladder(16);
    assert_eq!(ladder.len(), 16);
    let mut rng = SplitMix64::new(0x16AD);
    let params = Params::new_deep_ssd_ex(
        8usize,
        64usize,
        1usize,
        Rung::R0,
        false,
        false,
        true,
        16usize,
        &mut rng,
    );
    let blk = &params.deep.blocks[0];
    // zero rows
    for i in 0..16usize {
        let mut logit = f16_to_f32(blk.b_ssd_a[i]);
        for j in 0..8usize {
            logit += blk.w_ssd_a.dequant(i, j) * 0.0;
        }
        let a = teen6::u::sigmoid(logit);
        let dt = ladder[i];
        let want = (-dt).exp() as f32;
        // fp16 tolerance: 2^-11 relative on the bias code
        assert!(
            (a - want).abs() < 1e-3,
            "head {i}: sigmoid(b) = {a} vs exp(-dt) = {want}"
        );
    }
    // monotone decreasing gates
    let mut prev = f32::INFINITY;
    for i in 0..16usize {
        let logit = f16_to_f32(blk.b_ssd_a[i]);
        let a = teen6::u::sigmoid(logit);
        assert!(a < prev, "gates must decrease in i: a[{i}] = {a} vs {prev}");
        prev = a;
    }
    // edge gates
    let a0 = teen6::u::sigmoid(f16_to_f32(blk.b_ssd_a[0]));
    let a15 = teen6::u::sigmoid(f16_to_f32(blk.b_ssd_a[15]));
    assert!((a0 - 0.9995).abs() < 2e-4, "dt=0.0005 → a₀ ≈ 0.9995, got {a0}");
    assert!((a15 - 0.4966).abs() < 1e-3, "dt=0.7 → a₁₅ ≈ 0.4966, got {a15}");
    // ladder endpoints
    assert!((ladder[0] - SSD_DT_MIN).abs() < 1e-12);
    assert!((ladder[15] - SSD_DT_MAX).abs() < 1e-12);
    // p=1 collapses to dt_min
    assert_eq!(ssd_dt_ladder(1), vec![SSD_DT_MIN]);
}

#[test]
fn ssd_gate_bias_is_logit_of_exp_neg_dt() {
    for i in 0..17usize {
        let dt = SSD_DT_MIN * (SSD_DT_MAX / SSD_DT_MIN).powf(i as f64 / 16.0);
        let b = ssd_gate_bias(dt) as f64;
        let back = teen6::u::sigmoid(b as f32) as f64;
        assert!(
            (back - (-dt).exp()).abs() < 1e-5,
            "bias(logit) round-trip at dt={dt}"
        );
        // fp16-safe edge values
        let c = teen6::matter::f16_code(ssd_gate_bias(dt));
        let dv = f16_to_f32(c);
        assert!(dv.is_finite());
    }
    // the two documented edge figures (host f64; the task spec's ≈7.6 and
    // ≈−0.0136 rounded to 4 decimals — measured precisely: 7.60065221786499
    // and −0.01365899760276079; the spec's −0.0136/7.6 figures match at that
    // rounding)
    let b_low = ssd_gate_bias(0.0005) as f64;
    assert!(
        (b_low - 7.60065221786499023).abs() < 1e-12,
        "dt=0.0005 → b≈7.60065, got {b_low}"
    );
    let b_high = ssd_gate_bias(0.7) as f64;
    assert!(
        (b_high - (-0.01365899760276079)).abs() < 1e-14,
        "dt=0.7 → b≈−0.013659, got {b_high}"
    );
    // fp16 codes of the edges survive as the same magnitudes (fp16-safe)
    let c_low = f16_to_f32(teen6::matter::f16_code(ssd_gate_bias(0.0005)));
    let c_high = f16_to_f32(teen6::matter::f16_code(ssd_gate_bias(0.7)));
    assert!((c_low as f64 - 7.6006522178649902).abs() < 1e-3);
    assert!((c_high as f64 - (-0.01365899760276079)).abs() < 1e-5);
    let _ = (&c_low, &c_high);
}

// ---- item-2 conv laws ------------------------------------------------------

/// ssd state row words: ssd = dstate·nh + 3·nh (the 3·n conv ring rides the
/// state row), non-ssd unchanged (n). Hand-derived pins: (16, 4) → 112,
/// (256, 4) → 1792; s5 mirror and every wire-length formula follow
/// automatically.
#[test]
fn ssd_state_row_words_law() {
    assert_eq!(deep_state_words(&fresh_ssd(16, 2, 4, Rung::R0, 0x1).0.deep), 4 * 16 + 3 * 16);
    assert_eq!(deep_state_words(&fresh_ssd(256, 2, 4, Rung::R0, 0x2).0.deep), 4 * 256 + 3 * 256);
    assert_eq!(deep_state_words(&fresh_ssd(16, 2, 16, Rung::R0, 0x3).0.deep), 16 * 16 + 3 * 16);
    // non-ssd spines unchanged
    let mut rng = SplitMix64::new(0x5CA5);
    let rec = Params::new_deep_ex(16, 64, 2, Rung::R0, false, false, &mut rng);
    assert_eq!(deep_state_words(&rec.deep), 16);
    let mut rng = SplitMix64::new(0x5CA6);
    let scan = Params::new_deep_ex(16, 64, 2, Rung::R0, false, true, &mut rng);
    assert_eq!(deep_state_words(&scan.deep), 16);
}

/// Conv tap init: identity codes [1,0,0,0] on every row, ALWAYS R0 — and the
/// init consumes NO seed-stream draws, so every tensor seeded after it has the
/// SAME codes as a construction that skips the conv entirely (b_out
/// byte-equality is the pin; recall the w_ssd_a zero-rows event, which WAS
/// forced by a row count and does shift the stream).
#[test]
fn ssd_conv_identity_init_no_draws_law() {
    let n = 16usize;
    let l = 2usize;
    let p = 4usize;
    // (a) every w_conv row dequantizes to exactly [1, 0, 0, 0]
    let (params, _exec) = fresh_ssd(n, l, p, Rung::R0, 0xC0DE);
    for blk in &params.deep.blocks {
        assert_eq!(blk.w_conv.rung, Rung::R0, "always-R0 (same rule as w_out)");
        assert_eq!((blk.w_conv.rows, blk.w_conv.cols), (n, 4));
        for j in 0..n {
            let taps: Vec<f32> = (0..4).map(|r| blk.w_conv.dequant(j, r)).collect();
            assert_eq!(taps, vec![1.0, 0.0, 0.0, 0.0], "row {j} identity codes");
        }
    }
    // (b) the seed-stream position is unchanged: build a full model WITH the
    // conv-init step (the only path in the engine), then rebuild the SAME
    // model by hand skipping the conv entirely — the subsequent tensor
    // (b_out, the last-seeded) must be bit-identical, proving zero draws.
    let tap_codes: Vec<Vec<u8>> = params
        .deep
        .blocks
        .iter()
        .map(|b| b.w_conv.codes.clone())
        .collect();
    let b_out_ref = params.deep.b_out.clone();
    let mut rng = SplitMix64::new(0xC0DE);
    let re = DeepParamsNoConv::build(n, l, p, &mut rng);
    // the conv-less rebuild re-derives the ladder biases + b_out itself
    assert_eq!(re.b_out, b_out_ref, "b_out bit-equal with vs without the conv draws");
    // and the identity codes match a direct quantize (proving the codes ARE
    // identity, not an artifact of the draw stream)
    for (blk_codes, jc) in tap_codes.iter().zip(re.tap_codes.iter()) {
        assert_eq!(blk_codes.len(), n * 8, "R0 row_len(4) codes are 8 bytes/row (alpha is a separate vector)");
        assert_eq!(blk_codes[..8], jc[..8], "row 0 identity fp16 codes survive verbatim");
    }
}

/// Minimal hand-builder mirroring DeepParams::new_ssd_ex MINUS w_conv (the
/// w_ssd_a zero-rows + ladder + b_out stream), used by the no-draws pin.
struct DeepParamsNoConv {
    b_out: Vec<u16>,
    tap_codes: Vec<Vec<u8>>,
}

impl DeepParamsNoConv {
    fn build(n: usize, l: usize, p: usize, rng: &mut SplitMix64) -> Self {
        use teen6::matter::{f16_code, WTensor};
        let mut blocks_taps = Vec::new();
        // embed seed (sigma 0.05 R0, no anchor — mixed_rungs false)
        let _embed = {
            let mut t = WTensor::new(n, 256, 64, Rung::R0);
            let mut row = vec![0.0f32; 256];
            for r in 0..n {
                for j in 0..256 {
                    row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * 0.05;
                }
                t.quantize_row(r, &row);
            }
            t
        };
        for _ in 0..l {
            let mut w_ssd_b = WTensor::new(p, n, 64, Rung::R0);
            let mut w_ssd_c = WTensor::new(p, n, 64, Rung::R0);
            let mut w_ssd_x = WTensor::new(n, n, 64, Rung::R0);
            let _w_ssd_a = WTensor::new(p, n, 64, Rung::R0); // zero rows, no draws
            for t in [&mut w_ssd_b, &mut w_ssd_c, &mut w_ssd_x] {
                let mut row = vec![0.0f32; t.cols];
                for r in 0..t.rows {
                    for j in 0..t.cols {
                        row[j] = (rng.next_f32_unit() - 0.5) * 2.0 * 0.05;
                    }
                    t.quantize_row(r, &row);
                }
            }
            let mut w_conv = WTensor::new(n, 4, 64, Rung::R0);
            for j in 0..n {
                w_conv.quantize_row(j, &[1.0, 0.0, 0.0, 0.0]);
            }
            blocks_taps.push(w_conv.codes.clone());
        }
        let mut b_out = vec![0u16; 256];
        for b in b_out.iter_mut() {
            let mag =
                (teen6::u::LN_1E3 + rng.next_f01() * (teen6::u::LN_8 - teen6::u::LN_1E3)).exp();
            let v = if rng.next_f32_unit() < 0.5 {
                -(mag as f32)
            } else {
                mag as f32
            };
            *b = f16_code(v);
        }
        Self {
            b_out,
            tap_codes: blocks_taps,
        }
    }
}

/// At init (identity taps, zero ring) the model is BIT-EQUAL to the pre-conv
/// model: x̃ ≡ x per channel. Pinned honestly at the property the step
/// guarantees: with taps (1,0,0,0) and ring == 0 the conv output equals x
/// exactly, per channel (the same arithmetic op order ssd_block_step uses).
#[test]
fn ssd_conv_equivalence_at_init_law() {
    let n = 8usize;
    let p = 3usize;
    let (params, _exec) = fresh_ssd(n, 1, p, Rung::R0, 0x1D1);
    let blk = &params.deep.blocks[0];
    let u: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.29 - 0.7).sin()).collect();
    let x = teen6::eval::rmsnorm(&u, &blk.norm_g, teen6::eval::DEEP_RMS_EPS);
    let zero_ring = vec![0.0f32; 3 * n];
    // the exact op order of ssd_block_step's conv (tap0·x + zero ring terms)
    let mut xt = vec![0.0f32; n];
    for j in 0..n {
        xt[j] = blk.w_conv.dequant(j, 0) * x[j]
            + blk.w_conv.dequant(j, 1) * zero_ring[j]
            + blk.w_conv.dequant(j, 2) * zero_ring[n + j]
            + blk.w_conv.dequant(j, 3) * zero_ring[2 * n + j];
    }
    assert_eq!(xt, x, "identity taps + zero ring ⇒ x̃ ≡ x (bit-equal, per channel)");

    // hand-checked conv fixtures (tiny dims), pinning the wave-A backward
    // references `ssd_conv_grad_fixture` / `ssd_conv_bwd_fixture` semantics.
    // taps (1,0,0,1) with ring (1,0,0): x̃ = x + shift2(x).
    let mut blk2 = blk.clone();
    let mut t = teen6::matter::WTensor::new(n, 4, 64, Rung::R0);
    for j in 0..n {
        t.quantize_row(j, &[1.0, 0.0, 0.0, 1.0]);
    }
    blk2.w_conv = t;
    let ring: Vec<f32> = (0..3 * n)
        .map(|i| if i / n == 2 { 1.0 } else { 0.0 })
        .collect();
    let xt2 = {
        let mut xt = vec![0.0f32; n];
        for j in 0..n {
            xt[j] = blk2.w_conv.dequant(j, 0) * x[j]
                + blk2.w_conv.dequant(j, 1) * ring[j]
                + blk2.w_conv.dequant(j, 2) * ring[n + j]
                + blk2.w_conv.dequant(j, 3) * ring[2 * n + j];
        }
        xt
    };
    for j in 0..n {
        assert_eq!(xt2[j], x[j] + 1.0, "tap3 picks ring slot 2 (r=3)");
    }

    // ssd_conv_grad_fixture: grad_j[r] = dX̃_t[j]·x_{t-r}[j] with xs[0] the
    // OLDEST entry (so grad index r counts BACK in time; the tap's r=0 lands
    // at index 3) — one token hand-check plus caller-side accumulation.
    let xs = vec![
        vec![0.5f32; n], // x_{t-3} (oldest → grad index 0)
        vec![1.5; n],    // x_{t-2} → index 1
        vec![2.5; n],    // x_{t-1} → index 2
        vec![3.5; n],    // x_t → index 3
    ];
    let dxs_t: Vec<f32> = (0..n).map(|i| 2.0 + i as f32).collect();
    let grad = teen6::eval::ssd_conv_grad_fixture(blk, &xs, &dxs_t);
    for j in 0..n {
        let want_t: Vec<f32> = [0.5, 1.5, 2.5, 3.5].iter().map(|&v| dxs_t[j] * v).collect();
        assert_eq!(grad[j], want_t, "grad fixture, hand-checked (token t)");
    }
    let grad_b = teen6::eval::ssd_conv_grad_fixture(blk, &xs, &dxs_t);
    // caller-side sum over two tokens (dxs doubled): total[j][r] =
    // (dxs_t[j] + dxs_t2[j])·xs[r][j] = 2·dxs_t[j]·xs[r][j]; spot-check the
    // extremal cell (j=0, oldest input):
    let mut total = vec![vec![0.0f32; 4]; n];
    for j in 0..n {
        for r in 0..4 {
            total[j][r] = grad[j][r] + grad_b[j][r];
        }
    }
    assert_eq!(total[0][0], 2.0 * dxs_t[0] * 0.5);
    assert_eq!(total[0][3], 2.0 * dxs_t[0] * 3.5);

    // ssd_conv_bwd_fixture: dx[j] = Σ_r tap[j][r]·dxt[r][j]; with identity taps
    // only dxt[0] flows; with taps (1,0,0,1) dxt[t] and dxt[t+3] co-flow.
    let dxt: Vec<Vec<f32>> = vec![
        dxs_t.clone(),
        vec![0.0f32; n],
        vec![0.0f32; n],
        (0..n).map(|i| -(1.0 + i as f32)).collect(),
    ];
    let dx = teen6::eval::ssd_conv_bwd_fixture(blk, &dxt);
    assert_eq!(dx, dxs_t, "identity taps: only the current-row term flows");
    let dx2 = teen6::eval::ssd_conv_bwd_fixture(&blk2, &dxt);
    for j in 0..n {
        assert_eq!(dx2[j], dxs_t[j] + dxt[3][j], "taps (1,0,0,1): rows t and t+3 co-flow");
    }
}

// ---- item-4 (patch) laws ----------------------------------------------------
//
// All numbers below were re-derived from the live source before pinning:
//   P_ssd(16,2,4)  = 2·(256 + 192 + 112 + 4) + 513·16 + 256 = 2·564 + 8464
//                  = 1128 + 8464 = 9592 (the base law the patch term rides)
//   P_ssd(16,5,4)  = 5·564 + 8464 = 2820 + 8464 = 11284
//   per-patched    = (13·16²)/4 + 16 = 13·64 + 16 = 832 + 16 = 848
//                    (= w_patch 16·4 + D 16·32 + W_d 16·16 + d_0 16 = 64+512+256+16)
//   P_patch(16,5,4,P=2) = 11284 + 3·848 = 11284 + 2544 = 13828
//   patch_ws_words(c,n,P) = 0 iff P = 0, else 5·c·n + 2·g·n + 2·c·n with
//                    g = c/P floor (the v5 fresh-staging form: 7·c·n + 2·g·n)

/// item-4 (the L5/L6 param law): the FULL three-switch law with patch OFF
/// delegates verbatim; the patch-ON law adds (L−2)·((13·n²)/4 + n) over the
/// base. Historical delegate pins ((16,2,4)=9592 etc.) already exist above —
/// this pin adds the patch-on figure and the delegate identity.
#[test]
fn ssd_patch_param_law_delegate_and_patch_on_counts() {
    use teen6::model::{deep_param_count_ssd, deep_param_count_ssd_sw, deep_patch_param_count_ssd};
    // the delegate law: patch_every = 0 keeps the ssd law VERBATIM (the
    // opt-in no-lane/no-draw law), and P_ssd = deep_patch_param_count_ssd(
    // n, l, p, 0, 0, 0) == deep_param_count_ssd_sw == deep_param_count_ssd.
    assert_eq!(
        deep_param_count_ssd_sw(16, 2, 4, 0, 0),
        deep_param_count_ssd(16, 2, 4),
        "the swa-signature delegate keeps the patch-off law verbatim"
    );
    assert_eq!(
        deep_patch_param_count_ssd(16, 2, 4, 0, 0, 0),
        deep_param_count_ssd(16, 2, 4),
        "the FULL signature with patch 0 collapses to the swa law"
    );
    assert_eq!(deep_param_count_ssd_sw(16, 2, 4, 0, 0), 9592);
    assert_eq!(deep_param_count_ssd_sw(8, 2, 4, 0, 0), 4800);
    assert_eq!(deep_param_count_ssd_sw(16, 2, 16, 0, 0), 10768);
    assert_eq!(deep_param_count_ssd_sw(256, 2, 4, 0, 0), 272392);
    // the base at the pin geometry: 5·564 + 8464 = 11284
    assert_eq!(
        deep_param_count_ssd(16, 5, 4),
        5 * (16 * 16 + 3 * 4 * 16 + 7 * 16 + 4) + 513 * 16 + 256,
        "base law at (16,5,4) hand-recomputed: 2820 + 8464"
    );
    assert_eq!(deep_param_count_ssd(16, 5, 4), 11284);
    // the patch-ON law at (16, 5, 4, P=2): 11284 + 3·848 = 13828
    assert_eq!(
        deep_patch_param_count_ssd(16, 5, 4, 0, 0, 2),
        11284 + 3 * ((13 * 16 * 16) / 4 + 16),
        "patch term re-derived: per-patched = (13n²)/4 + n = 848 at n=16"
    );
    assert_eq!(deep_patch_param_count_ssd(16, 5, 4, 0, 0, 2), 13828);
    // and the model's own param_count routes through the full law
    let (params, _exec) = fresh_patch(16, 5, 4, 2, Rung::R0, 0x70AF);
    assert_eq!(params.param_count(), 13828);
    assert_eq!(params.deep.param_count(), 13828);
    // per-patched lanes check against the slot shapes the pack law pins:
    // 16·4 + 16·32 + 16·16 + 16·1 = 64 + 512 + 256 + 16 = 848
    assert_eq!(16 * 4 + 16 * 32 + 16 * 16 + 16, 848);
    // q = n/4 (the floor; lawful builds always even-n)
    assert_eq!(teen6::model::deep_patch_q(16), 4);
    assert_eq!(teen6::model::deep_patch_q(20), 5);
    // the positional predicate: patched ⟺ 1 ≤ l ≤ L−2 with patch on
    // (is_patched_pos = patch_every != 0 && l >= 1 && l + 2 <= layers)
    assert_eq!(teen6::model::is_patched_pos(2, 0, 5), false, "byte stem");
    assert_eq!(teen6::model::is_patched_pos(2, 1, 5), true);
    assert_eq!(teen6::model::is_patched_pos(2, 3, 5), true, "l = 3: l+2 = 5 ≤ 5");
    assert_eq!(teen6::model::is_patched_pos(2, 4, 5), false, "l+2 = 6 > 5 — layer 4 IS the byte decoder");
    assert_eq!(teen6::model::is_patched_pos(0, 1, 5), false, "P = 0 turns patch off");
    assert_eq!(teen6::model::deep_is_patched_layer(&params_deep(&params), 4), false, "layer 4 = L−1 is the byte decoder");
    assert_eq!(teen6::model::deep_is_patched_layer(&params_deep(&params), 1), true);
    // a patch-off model has NO patched layers
    let (off, _e2) = fresh_ssd(16, 5, 4, Rung::R0, 0x70AF);
    assert!((0..5).all(|l| !teen6::model::deep_is_patched_layer(&params_deep(&off), l)));
}

fn params_deep(p: &teen6::model::Params) -> &teen6::model::DeepParams {
    &p.deep
}

// ---- item-4 (the patch workspace law) --------------------------------------

/// The ONE shared patch-workspace formula (the round-3 rotated-uni lesson —
/// one helper feeding the engine ssd_ws sizing, the driver pregate AND the
/// uniform words u[89]/u[90]): 0 iff P = 0, else
///   5·c·n + 2·g·n + 2·c·n   with  g = c / P  (INTEGER FLOOR).
/// (The v5 fresh-backward-staging tier grew the law from 6·c·n + 2·g·n to
/// 5·c·n + 2·g·n + 2·c·n; pinned at the SOURCE's current form, incl. the
/// floor semantics — the doc's "tails are the virtual group G+1: zero-arm /
/// prefix-mean" rows are the floor's LAW, not extra words.)
#[test]
fn patch_ws_words_floor_and_zero_laws() {
    use teen6::gpu::deep_engine::patch_ws_words as ws;
    assert_eq!(ws(16, 16, 0), 0, "P = 0 ⇒ no patch region (the opt-in law)");
    assert_eq!(ws(8, 4, 0), 0);
    assert_eq!(ws(64, 32, 0), 0);
    // the exact form: (16, 16, 4): 5·256 + 2·4·16 + 2·256
    assert_eq!(
        ws(16, 16, 4),
        5 * 16 * 16 + 2 * (16 / 4) * 16 + 2 * 16 * 16,
        "the v5 three-term form at (c=16, n=16, P=4)"
    );
    assert_eq!(ws(16, 16, 4), 1280 + 128 + 512);
    assert_eq!(ws(16, 16, 4), 1920);
    assert_eq!(
        ws(16, 16, 4),
        ws(16, 16, 4) + ws(1, 1, 0),
        "the zero arm stays inside the same helper"
    );
    // a larger lawful shape (pregate smoke geometry): (c=32, n=16, P=4):
    // 5·512 + 2·8·16 + 2·512 = 2560 + 256 + 1024 = 3840
    assert_eq!(ws(32, 16, 4), 5 * 32 * 16 + 2 * 8 * 16 + 2 * 32 * 16);
    assert_eq!(ws(32, 16, 4), 3840);
    // NON-MULTIPLE c: the FLOOR semantics — G = c/P floor; the doc's virtual
    // group G+1 is the zero-arm/prefix-mean tail, NOT extra words. (16, P=5):
    // g = 3 (16/5 floor): 5·256 + 2·3·16 + 2·256 = 1280 + 96 + 512 = 1888.
    assert_eq!(ws(16, 16, 5), 5 * 16 * 16 + 2 * 3 * 16 + 2 * 16 * 16);
    // recompute independently to avoid the tautology trap:
    assert_eq!(ws(16, 16, 5), 1888);
    assert_eq!(1888, 5 * 16 * 16 + 2 * (16 / 5) * 16 + 2 * 16 * 16);
    // (c=16, n=8, P=6): g = 2 (16/6 floor) → 5·128 + 2·2·8 + 2·128 = 640+32+256
    assert_eq!(ws(16, 8, 6), 5 * 16 * 8 + 2 * (16 / 6) * 8 + 2 * 16 * 8);
    assert_eq!(ws(16, 8, 6), 928);
    // exact multiple control (no floor): (c=12, n=16, P=3): g = 4
    assert_eq!(ws(12, 16, 3), 5 * 12 * 16 + 2 * 4 * 16 + 2 * 12 * 16);
    assert_eq!(ws(12, 16, 3), 960 + 128 + 384);
    assert_eq!(ws(12, 16, 3), 1472);
    // n scaling is linear in both terms: ws(4, 64, 2) = 5·256 + 2·2·64 + 2·256
    assert_eq!(ws(4, 64, 2), 5 * 4 * 64 + 2 * 2 * 64 + 2 * 4 * 64);
    assert_eq!(ws(4, 64, 2), 2048);
}

// ---- item-4 (the seeded-init draw law) --------------------------------------

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// The ctor's SplitMix64 draw law. SplitMix64::next adds GOLDEN to the PUBLIC
/// state exactly once per draw; R0 seeding consumes rows·cols values per
/// tensor (seed_tensor_fresh with no anchor and the rung's sigma — but the
/// SIGMA never gates the draws, only the values); quantize_row draws zero.
/// One ssd layer (at n=16, p=4) = w_ssd_b (p·n) + w_ssd_c (p·n) + w_ssd_x
/// (n²) = 384 draws (w_ssd_a zero rows: NO draws; w_conv identity init: NO
/// draws; the ladder: pure host math). A patched layer adds the SEEDED
/// triple W_patch (n·q) → D (n·2n) → W_d (n²) = 832 draws at (16, 4), d_0
/// ZERO (no draws) — and the triple comes AFTER the layer's ssd tensors and
/// BEFORE b_out (the engine-level ctor chain order).
#[test]
fn patch_seeded_init_draw_law_and_patch_off_stream_bit_identity() {
    // (a) the same-geometry twin, L=4, P=2: patched layers are 1 and 2.
    let mut rng_off = SplitMix64::new(0x7EA5);
    let off = Params::new_deep_patch_ex(
        16, 64, 4, Rung::R0, false, false, true, 4, 0, 0, 0, &mut rng_off,
    );
    let embed_draws = 16u64 * 256;
    let ssd_layer = (4u64 * 16) + (4 * 16) + (16 * 16); // 384
    let b_out_draws = 2u64 * 256;
    let off_draws = embed_draws + 4 * ssd_layer + b_out_draws;
    assert_eq!(rng_off.s, 0x7EA5u64.wrapping_add(off_draws.wrapping_mul(GOLDEN)),
        "the patch-OFF build draws embed + 4·ssd-layer + b_out = {off_draws} values");
    // (b) the patched twin: same seed, P=2 → +2·(832) patch draws
    let mut rng_p = SplitMix64::new(0x7EA5);
    let patched = Params::new_deep_patch_ex(
        16, 64, 4, Rung::R0, false, false, true, 4, 0, 0, 2, &mut rng_p,
    );
    let per_layer_patch = (16 * 4 + 16 * 32 + 16 * 16) as u64; // 832 = 3.25·n²
    let delta = 2 * per_layer_patch; // L−2 = 2 patched layers
    assert_eq!(rng_p.s, rng_off.s.wrapping_add(delta.wrapping_mul(GOLDEN)),
        "s_patch == s_off + 2·(3.25·n²)·GOLDEN (mod 2^64)");
    // hand-recount: 832 = 64 + 512 + 256, delta = 1664
    assert_eq!(per_layer_patch, 64 + 512 + 256);
    assert_eq!(delta, 1664);
    // (c) the seeded patch tensors are NON-zero (the readout-lock anti-
    // pattern's anti-pin) and d_0 stays ZERO codes; rung stays R0.
    for l in 1..=2usize {
        let blk = &patched.deep.blocks[l];
        assert_eq!(blk.w_patch.rung, Rung::R0);
        assert_eq!((blk.w_patch.rows, blk.w_patch.cols), (16, 4));
        assert!(blk.w_patch.codes.iter().any(|&c| c != 0), "w_patch seeded");
        assert_eq!((blk.patch_d.rows, blk.patch_d.cols), (16, 32));
        assert!(blk.patch_d.codes.iter().any(|&c| c != 0), "D seeded");
        assert_eq!((blk.patch_w_d.rows, blk.patch_w_d.cols), (16, 16));
        assert!(blk.patch_w_d.codes.iter().any(|&c| c != 0), "W_d seeded");
        assert_eq!(blk.patch_d0, vec![0u16; 16], "d_0 ZERO fp16 codes (no draws)");
        assert_eq!(blk.patch_d0.len(), 16);
    }
    // (d) the patch-OFF stream bit identity: the ctor NEVER enters
    // new_patched_ssd off-patch, so a same-geometry off build's later tensors
    // (b_out) are bit-equal to the pre-item-4 ssd stream. Mirror by rebuilding
    // the off model through the OTHER (3-switch) ctor with the same seed —
    // the only difference may be the missing patch draws.
    let mut rng3 = SplitMix64::new(0x7EA5);
    let via3 = Params::new_deep_ssd_ex(16, 64, 4, Rung::R0, false, false, true, 4, &mut rng3);
    assert_eq!(rng3.s, rng_off.s, "the 5-arg delegate consumes the same stream");
    assert_eq!(via3.deep.b_out, off.deep.b_out, "b_out bit-equal across ctors (patch off)");
    for (a, b) in off.deep.blocks.iter().zip(via3.deep.blocks.iter()) {
        assert_eq!(a.w_ssd_b.codes, b.w_ssd_b.codes);
        assert_eq!(a.w_ssd_x.codes, b.w_ssd_x.codes);
        assert_eq!(a.w_conv.codes, b.w_conv.codes);
        assert_eq!(a.b_ssd_a, b.b_ssd_a);
    }
    // (e) the patched build's patch tensors DECOUPLE from the off build's
    // post-embedding tensors (the stream shift is REAL): the off build's
    // b_out codes ≠ the patched build's b_out codes (the 1664 shifted draws
    // must change everything seeded after the patched layers — b_out).
    assert_ne!(off.deep.b_out, patched.deep.b_out,
        "the seeded patch block must shift the draw stream for b_out");
    // (f) the SWA twin (round-5 re-creation, part (a)-style): swa_geom(16) =
    // (16, 1, 1) — ONE seeded swa block = w_swa_q (n·d) + w_swa_k (h_kv·d·n)
    // + w_swa_v (h_kv·d·n) + w_swa_o (n²) = 256 + 256 + 256 + 256 = 1024
    // draws. At (n=16, L=2, every 2, W 64) exactly position 1 is swa
    // (1 % 2 == 2−1): the swa build draws embed + 1·ssd-layer + 1024 + b_out
    // and sits exactly 1024·GOLDEN above the plain ssd twin's state.
    assert_eq!(teen6::model::swa_geom(16), (16, 1, 1));
    let mut rng_s = SplitMix64::new(0x3333);
    let swa = Params::new_deep_patch_ex(
        16, 64, 2, Rung::R0, false, false, true, 4, 2, 64, 0, &mut rng_s,
    );
    let swa_block = 1024u64;
    assert_eq!(swa_block, 3 * 256 + 256);
    assert_eq!(
        rng_s.s,
        (0x3333u64).wrapping_add((embed_draws + ssd_layer + swa_block + b_out_draws).wrapping_mul(GOLDEN)),
        "the (16, 2, every 2) build = embed + 1·ssd-layer + ONE SEEDED swa block (1024) + b_out"
    );
    // seeded swa codes are non-zero (the readout-lock anti-pattern's
    // anti-pin); the tensors stay ALWAYS R0 (the codec law) and R0 seeding
    // touches CODES only — the per-slab alpha bytes stay all-zero.
    assert!(swa.deep.blocks[1].w_swa_q.codes.iter().any(|&c| c != 0));
    assert!(swa.deep.blocks[1].w_swa_k.codes.iter().any(|&c| c != 0));
    assert!(swa.deep.blocks[1].w_swa_v.codes.iter().any(|&c| c != 0));
    assert!(swa.deep.blocks[1].w_swa_o.codes.iter().any(|&c| c != 0));
    assert_eq!(swa.deep.blocks[1].w_swa_q.rung, Rung::R0, "swa tensors ALWAYS R0");
    assert!(swa.deep.blocks[1].w_swa_q.alpha.iter().all(|&a| a == 0), "R0 quantize leaves alpha zero");
    assert!(swa.deep.blocks[1].w_swa_o.alpha.iter().all(|&a| a == 0));
    // the SAME equation in the (off − swa) direction the reference names:
    // rng_off.s == rng_swa.s − 640·GOLDEN (mod 2^64)
    // and the plain-ssd same-seed twin sits exactly 640 draws earlier: the
    // swa build REPLACES a 384-draw ssd layer with ONE 1024-draw seeded swa
    // block → delta = 1024 − 384 = 640 (the (1408 − 768) reference shape at
    // n=16 in layers-only terms: the swa build's layers draw 1408 =
    // 384 + 1024, the plain build's 2·384 = 768; whole builds 6016 vs 5376).
    let mut rng_p2 = SplitMix64::new(0x3333);
    let _plain = Params::new_deep_patch_ex(
        16, 64, 2, Rung::R0, false, false, true, 4, 0, 0, 0, &mut rng_p2,
    );
    assert_eq!(
        rng_s.s,
        rng_p2.s.wrapping_add(640u64.wrapping_mul(GOLDEN)),
        "swa-off → swa-on delta at (16, 2, every 2, W 64) is exactly 1024 − 384 = 640 draws"
    );
    assert_eq!(
        rng_p2.s,
        rng_s.s.wrapping_sub(640u64.wrapping_mul(GOLDEN)),
        "off − swa = 640 draws = (1408 − 768) — the reference's part-(a) equation form"
    );
    let _ = &_plain;
    // (g) the no-swa draw identity: with every = 4 and L = 2 the swa
    // predicate ⌊S⌋ = ⌊2/4⌋ = 0 fires NOWHERE (positions 0..1 never satisfy
    // l % 4 == 3), so the build must be BIT-EQUAL to the same-geometry swa-off
    // build — embed, alpha, per-block codes and b_out (the ctor never enters
    // new_swa; the param law's S = 0 keeps the off law).
    assert_eq!(2usize / 4usize, 0);
    let mut rng_n1 = SplitMix64::new(0x9999);
    let neutral = Params::new_deep_patch_ex(
        16, 64, 2, Rung::R0, false, false, true, 4, 4, 64, 0, &mut rng_n1,
    );
    let mut rng_n2 = SplitMix64::new(0x9999);
    let noswa = Params::new_deep_patch_ex(
        16, 64, 2, Rung::R0, false, false, true, 4, 0, 0, 0, &mut rng_n2,
    );
    assert_eq!(rng_n1.s, rng_n2.s, "the neutral-every build consumes NO extra draws");
    assert_eq!(neutral.deep.embed.codes, noswa.deep.embed.codes, "embed bit-equal");
    assert_eq!(neutral.deep.embed.alpha, noswa.deep.embed.alpha, "alpha bit-equal");
    assert_eq!(neutral.deep.b_out, noswa.deep.b_out, "b_out bit-equal");
    for (a, b) in neutral.deep.blocks.iter().zip(noswa.deep.blocks.iter()) {
        assert_eq!(a.w_ssd_b.codes, b.w_ssd_b.codes);
        assert_eq!(a.w_ssd_c.codes, b.w_ssd_c.codes);
        assert_eq!(a.w_ssd_x.codes, b.w_ssd_x.codes);
        assert_eq!(a.w_conv.codes, b.w_conv.codes);
        assert_eq!(a.b_ssd_a, b.b_ssd_a);
        assert!(a.w_swa_q.codes.is_empty() && b.w_swa_q.codes.is_empty());
    }
    assert_eq!(neutral.param_count(), noswa.param_count());
}

// ---- item-4 (the section-28 patch header law, L8) ---------------------------

/// The s28 header is EIGHT u64 words [layers][mixed][nh][slab][dstate]
/// [swa_every][swa_window][patch_every] — patch reads at body-offset 56 and
/// the header advance is 64. patch_every ∈ {0} ∪ {1..=64}; patch ≠ 0 requires
/// the ssd spine + layers ≥ 3 + even n ≥ 4; patch and swa never both nonzero.
/// A tampered header word refuses with a CLEAN SaveError (RangeViolation —
/// the exit-3 class), never a panic; a VALID patched savefile roundtrips
/// byte-identically.
#[test]
fn s28_patch_header_word_and_refusal_laws() {
    let (params, exec) = fresh_patch(16, 5, 4, 2, Rung::R0, 0xA911);
    let bytes = teen6::savefile::save(&params, &exec, &meta());
    // locate section 28 (the HEADER start + its end, the framing walk the
    // recovered old-payload test uses) and check the header's EIGHT words
    let mut cur = 8usize;
    let end = bytes.len() - 4;
    let mut s28: Option<(usize, usize)> = None;
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len64 = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap());
        if id == 28 {
            s28 = Some((cur, cur + 20 + len64 as usize));
        }
        cur = cur + 20 + len64 as usize;
    }
    let (sof, send) = s28.expect("section 28 present");
    let body = &bytes[sof + 20..send];
    assert_eq!(
        u64::from_le_bytes(body[0..8].try_into().unwrap()),
        5,
        "word 0 = layers"
    );
    assert_eq!(
        u64::from_le_bytes(body[16..24].try_into().unwrap()),
        16,
        "word 2 = nh"
    );
    assert_eq!(
        u64::from_le_bytes(body[32..40].try_into().unwrap()),
        4,
        "word 4 = dstate"
    );
    assert_eq!(
        u64::from_le_bytes(body[40..48].try_into().unwrap()),
        0,
        "word 5 = swa_every (0 on a patch build — L0)"
    );
    assert_eq!(
        u64::from_le_bytes(body[48..56].try_into().unwrap()),
        0,
        "word 6 = swa_window"
    );
    assert_eq!(
        u64::from_le_bytes(body[56..64].try_into().unwrap()),
        2,
        "word 7 = patch_every LAST (the L8 format break)"
    );
    // the VALID patched savefile roundtrips byte-identically
    let (p2, e2, m2) = teen6::savefile::load(&bytes).expect("patched load");
    assert_eq!(bytes, teen6::savefile::save(&p2, &e2, &m2), "byte-identical s28 roundtrip");
    assert_eq!(p2.deep.patch_every, 2);
    assert_eq!(p2.deep.layers, 5);
    assert_eq!(p2.deep.param_count(), 13828);
    // the patch tensors survive the wire (shape + slots)
    assert_eq!((p2.deep.blocks[1].w_patch.rows, p2.deep.blocks[1].w_patch.cols), (16, 4));
    assert_eq!((p2.deep.blocks[1].patch_d.rows, p2.deep.blocks[1].patch_d.cols), (16, 32));
    assert_eq!(p2.deep.blocks[3].patch_d0, vec![0u16; 16], "decoder d_0 placeholder");
    assert_eq!(p2.deep.blocks[1].patch_d0, params.deep.blocks[1].patch_d0);
    assert_eq!(p2.deep.blocks[1].w_patch.codes, params.deep.blocks[1].w_patch.codes);

    // --- the refusal arms (each a clean RangeViolation on a tampered word) --
    // splice helper: patch word (offset 56 of the s28 body), reframe + recheck.
    let reframe = |body_new: Vec<u8>| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&bytes[..sof]);
        out.extend_from_slice(&28u32.to_le_bytes());
        out.extend_from_slice(&(body_new.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&teen6::u::fnv1a32(&body_new).to_le_bytes());
        out.extend_from_slice(&body_new);
        out.extend_from_slice(&bytes[send..bytes.len() - 4]);
        let trailer = teen6::u::fnv1a32(&out);
        out.extend_from_slice(&trailer.to_le_bytes());
        out
    };
    let mut tampered = body.to_vec();
    tampered[56..64].copy_from_slice(&65u64.to_le_bytes()); // > PATCH_EVERY_MAX
    match teen6::savefile::load(&reframe(tampered)) {
        Err(SaveError::RangeViolation) => {}
        Err(e) => panic!("patch_every 65 must refuse with RangeViolation, got {e:?}"),
        Ok(_) => panic!("patch_every 65 must refuse, got Ok"),
    }
    let mut tampered = body.to_vec();
    tampered[56..64].copy_from_slice(&0u64.to_le_bytes()); // patch word says OFF
    match teen6::savefile::load(&reframe(tampered)) {
        // the reader's own law (src/savefile.rs, the L8 format-break comment):
        // a misaligned stream hits the bounds check OR the range law — "either
        // way a clean SaveError (exit 3)"; the exact class is the reader's
        // choice, the PIN is the clean refusal (no panic).
        Err(_) => {}
        Ok(_) => panic!("patch word 0 on a streamed-patch payload must refuse, got Ok"),
    }
    // patch/swa mutual exclusion at the HEADER (L0): both nonzero refuses.
    let (pswa, eswa) = fresh_ssd(16, 5, 4, Rung::R0, 0xA912);
    let bytes_swa = teen6::savefile::save(&pswa, &eswa, &meta());
    let mut cur = 8usize;
    let mut sof2 = 0usize;
    let mut send2 = 0usize;
    while cur < bytes_swa.len() - 4 {
        let id = u32::from_le_bytes(bytes_swa[cur..cur + 4].try_into().unwrap());
        let len64 = u64::from_le_bytes(bytes_swa[cur + 4..cur + 12].try_into().unwrap());
        if id == 28 {
            sof2 = cur;
            send2 = sof2 + 20 + len64 as usize;
        }
        cur = cur + 20 + len64 as usize;
    }
    let body_swa = &bytes_swa[sof2 + 20..send2];
    let reframe2 = |body_new: Vec<u8>| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&bytes_swa[..sof2]);
        out.extend_from_slice(&28u32.to_le_bytes());
        out.extend_from_slice(&(body_new.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&teen6::u::fnv1a32(&body_new).to_le_bytes());
        out.extend_from_slice(&body_new);
        out.extend_from_slice(&bytes_swa[send2..bytes_swa.len() - 4]);
        let trailer = teen6::u::fnv1a32(&out);
        out.extend_from_slice(&trailer.to_le_bytes());
        out
    };
    let mut tampered = body_swa.to_vec();
    tampered[56..64].copy_from_slice(&2u64.to_le_bytes()); // patch≠0 AND swa≠0
    match teen6::savefile::load(&reframe2(tampered)) {
        Err(SaveError::RangeViolation) => {}
        Err(e) => panic!("patch+swa header must refuse (L0), got {e:?}"),
        Ok(_) => panic!("patch+swa header must refuse (L0), got Ok"),
    }
    // the untampered swa file still loads (control)
    teen6::savefile::load(&bytes_swa).expect("untampered swa file loads");
}

// ---- round-7 R7-1: the GQA head-group law at the device boundary -----------

/// R7-1 (crafted-savefile refusal): the GQA head-group law — when an SWA
/// layer is active, h_q % h_kv must be 0 — lives in the two CLI refusal
/// arms and the device deep_pregate, but NOT in the constructor (new_
/// deep_patch_ex debug-asserts other laws only; the constructor hole is the
/// point) and historically NOT in the section-28 loader, so a crafted
/// hidden-320 savefile loaded cleanly and resume/eval/gen ran query head 4
/// past the key-head set (kvh = h/(h_q/h_kv) = 4/(5/2) = 4/2 = 2 ≥ h_kv;
/// h_kv·d = 128 key staging). The wire refuses it now: swa_geom(320) =
/// (64, 2, 5) violates the pairing (5 % 2 != 0 — the round-5 fixture),
/// save() through the public API must succeed (the constructor does not
/// enforce the law), and load() must refuse with a CLEAN SaveError (no
/// panic) BEFORE any tensor is parsed. Control: the lawful twin (hidden
/// 256 ⇒ swa_geom = (64, 2, 4)) still roundtrips byte-identically.
#[test]
fn s28_crafted_gqa_head_group_geometry_is_refused() {
    assert_eq!(teen6::model::swa_geom(320), (64, 2, 5), "the violating fixture");
    assert!(5 % 2 != 0, "the fixture must violate the h_q % h_kv pairing");
    // THE HOLE (R7-1): the constructor does NOT enforce the GQA law — this
    // build succeeds in-process (release builds: no debug-assert fires at
    // all; test builds: the ctor carries no h_q % h_kv assert).
    let mut rng = SplitMix64::new(0x6A7A);
    let params = Params::new_deep_swa_ex(
        320, 64, 2, Rung::R0, false, false, true, 4, 2, 64, &mut rng,
    );
    assert_eq!(params.deep.swa_every, 2, "the SWA pair is active");
    assert_eq!(params.deep.swa_window, 64);
    let mut exec = Exec::new(320, 14);
    exec.h_layers = vec![vec![0.0; deep_state_words(&params.deep)]; 2];
    let bytes = teen6::savefile::save(&params, &exec, &meta());
    match teen6::savefile::load(&bytes) {
        Err(SaveError::RangeViolation) => {}
        Err(e) => panic!(
            "crafted hidden-320 savefile must refuse with a clean RangeViolation, got {e:?}"
        ),
        Ok(_) => panic!("crafted hidden-320 savefile must refuse, got Ok"),
    }
    // CONTROL: the lawful swa twin (h_q 4 % h_kv 2 == 0) loads cleanly and
    // roundtrips byte-identically — the arm refuses geometry, not SWA.
    assert_eq!(teen6::model::swa_geom(256), (64, 2, 4));
    let mut rng = SplitMix64::new(0x6A7B);
    let legal = Params::new_deep_swa_ex(
        256, 64, 2, Rung::R0, false, false, true, 4, 2, 64, &mut rng,
    );
    let mut exec = Exec::new(256, 14);
    exec.h_layers = vec![vec![0.0; deep_state_words(&legal.deep)]; 2];
    let bytes_legal = teen6::savefile::save(&legal, &exec, &meta());
    let (p2, e2, m2) = teen6::savefile::load(&bytes_legal).expect("lawful swa twin loads");
    assert_eq!(
        bytes_legal,
        teen6::savefile::save(&p2, &e2, &m2),
        "byte-identical lawful roundtrip"
    );
}
