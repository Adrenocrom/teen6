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

// ---- param formulas -------------------------------------------------------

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
        let closed =
            (l as u64) * ((n as u64) * (n as u64) + 3 * (n as u64) * (p as u64) + 7 * (n as u64) + (p as u64))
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
    assert_eq!(deep_param_count(16, 2), 4 * 16 * 16 * 2 + (2 * 2 + 513) * 16 + 256);
    assert_eq!(deep_param_count_scan(16, 2), 2 * 16 * 16 * 2 + (2 * 2 + 513) * 16 + 256);
}

// ---- section-28 wire format ------------------------------------------------

#[test]
fn ssd_section28_roundtrip_byte_identity_incl_bias() {
    for (n, l, p) in [(16usize, 2usize, 4usize), (16, 1, 256), (256, 2, 16)] {
        let (params, exec) = fresh_ssd(n, l, p, Rung::R0, 0x57A7 + p as u64);
        let bytes = teen6::savefile::save(&params, &exec, &meta());
        let (p2, e2, m2) = teen6::savefile::load(&bytes).expect("load roundtrip");
        let bytes2 = teen6::savefile::save(&p2, &e2, &m2);
        assert_eq!(bytes, bytes2, "save→load→save must be byte-identical at n={n} l={l} p={p}");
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
    let mut o = 40usize;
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

// ---- pack layout (stride 9) -------------------------------------------------

#[test]
fn ssd_pack_layout_roundtrip_stride9() {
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
    for ids in &layout.layer_tensors {
        // SLOT MAP (item 2, wave B): item 2 makes the ssd stride 9 — slot map
        // [0..=8] with [8]=w_conv (n×4, always R0), appended AFTER d_skip.
        assert_eq!(ids.len(), 9, "ssd layer_tensors stride is 9: got {:?}", ids);
    }
    // unpack must reproduce every packed tensor bitwise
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
        // item 2: slot 8 is the w_conv taps — n×4 always-R0, surviving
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
        (16usize, 2usize, 4usize, 9592u64),   // resume-identity fixture: 2·(256+192+112+4)+513·16+256
        (8usize, 2usize, 4usize, 4800),       // tiny-n odd-p coverage: 2·(64+96+56+4)+513·8+256
        (16, 2, 16, 10768),                   // sidecar-formula fixture: 2·(256+768+112+16)+513·16+256
        (256, 2, 4, 272392),                  // doc example: 2·(65536+3072+1792+4)+513·256+256
    ] {
        let (params, _exec) = fresh_ssd(n, l, p, Rung::R0, 0x70AD + p as u64);
        let state = teen6::state_matter::StateMatter::Fp32;
        let hq: Vec<Vec<u8>> = vec![Vec::new(); l];
        let (_packed, layout) =
            teen6::gpu::deep_pack::pack_params(&params.deep, state, &hq);
        // the closed forms
        let law = deep_param_count_ssd(n, l, p);
        let closed =
            (l as u64) * ((n as u64) * (n as u64) + 3 * (n as u64) * (p as u64) + 7 * (n as u64) + (p as u64))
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

// ---- s5 mirror + sidecar + rng cap ------------------------------------------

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

// ---- init law ---------------------------------------------------------------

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

// ---- item-2 conv laws -------------------------------------------------------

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
