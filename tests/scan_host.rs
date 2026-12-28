use teen6::config::{DeepOptions, GAMMA_CAND};
use teen6::eval::{self, DEEP_RMS_EPS};
use teen6::matter::Rung;
use teen6::model::{deep_param_count, deep_param_count_scan, Exec, Params};
use teen6::savefile::{self, EvalMeta, DEEP_SECTION_ID, SCAN_SECTION_ID};
use teen6::state_matter::StateMatter;
use teen6::u::{f16_to_f32, fnv1a32, sigmoid, SplitMix64};

fn make_scan(nh: usize, layers: usize, mixed: bool) -> Params {
    let mut sm = SplitMix64::new(1234);
    Params::new_deep_ex(nh, 8, layers, Rung::R0, mixed, true, &mut sm)
}

fn meta() -> EvalMeta {
    EvalMeta {
        heldout_start: 10,
        eval_shift: 14,
        seed_chain: 7,
        gen_seed: 0,
        runlog_digest: 0,
    }
}

/// Walk the TEENV600 section headers and return the ids in file order.
fn section_ids(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(&bytes[..8], savefile::MAGIC);
    let end = bytes.len() - 4;
    let mut cur = 8usize;
    let mut ids = Vec::new();
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        ids.push(id);
        cur += 20 + len;
    }
    assert_eq!(cur, end, "section walk must land exactly on the trailer");
    ids
}

fn framed_section(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&id.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&fnv1a32(body).to_le_bytes());
    out.extend_from_slice(body);
    out
}

#[test]
fn deep_options_default_scan_false() {
    assert!(!DeepOptions::default().scan);
}

#[test]
fn scan_param_count_formula_and_dummy_recurrent() {
    for &(nh, layers) in &[(8usize, 2usize), (16, 3), (31, 4)] {
        let n = nh as u64;
        let l = layers as u64;
        let expect = 256 * n + l * (2 * n * n + 2 * n) + n + 256 * n + 256;
        assert_eq!(deep_param_count_scan(nh, layers), expect);
        let params = make_scan(nh, layers, false);
        let d = params.deep.as_ref().unwrap();
        assert!(d.scan);
        assert_eq!(d.param_count(), expect);
        assert_eq!(params.param_count(), expect);
        assert_eq!(teen6::gpu::deep_pack::deep_param_count_of(&params), expect);
        for blk in &d.blocks {
            assert_eq!((blk.w_rec_c.rows, blk.w_rec_c.cols), (0, 0));
            assert_eq!((blk.w_rec_g.rows, blk.w_rec_g.cols), (0, 0));
            assert!(blk.w_rec_c.codes.is_empty());
            assert!(blk.w_rec_g.codes.is_empty());
        }
    }
    // The legacy constructor stays scan=false with the full recurrent count.
    let mut sm = SplitMix64::new(1);
    let legacy = Params::new_deep(8, 8, 2, Rung::R0, false, &mut sm);
    let d = legacy.deep.as_ref().unwrap();
    assert!(!d.scan);
    assert_eq!(d.param_count(), deep_param_count(8, 2));
    assert_eq!(d.blocks[0].w_rec_c.rows, 8);
}

#[test]
fn scan_save_load_roundtrip_section27() {
    let nh = 16;
    let layers = 3;
    let params = make_scan(nh, layers, true);
    let mut exec = Exec::new(nh, 14);
    exec.state = StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let meta = meta();
    let bytes = savefile::save(&params, &exec, &meta);
    assert_eq!(
        bytes.len() as u64,
        savefile::model_len(&params, &exec, &meta)
    );
    let ids = section_ids(&bytes);
    assert!(
        ids.contains(&SCAN_SECTION_ID),
        "section 27 missing: {ids:?}"
    );
    assert!(
        !ids.contains(&DEEP_SECTION_ID),
        "section 26 must be absent: {ids:?}"
    );
    assert_eq!(savefile::peek_layers(&bytes).unwrap(), Some(layers));

    let (p2, e2, m2) = savefile::load(&bytes).unwrap();
    assert_eq!(m2.heldout_start, 10);
    assert_eq!(e2.h_layers.len(), layers);
    let d1 = params.deep.as_ref().unwrap();
    let d2 = p2.deep.as_ref().unwrap();
    assert!(d2.scan);
    assert_eq!(d2.param_count(), deep_param_count_scan(nh, layers));
    assert_eq!(d1.embed.codes, d2.embed.codes);
    assert_eq!(d1.w_out.codes, d2.w_out.codes);
    assert_eq!(d1.b_out, d2.b_out);
    assert_eq!(d1.out_norm_g, d2.out_norm_g);
    for (a, b) in d1.blocks.iter().zip(d2.blocks.iter()) {
        assert_eq!(a.w_in_c.codes, b.w_in_c.codes);
        assert_eq!(a.w_in_g.codes, b.w_in_g.codes);
        assert_eq!(a.b, b.b);
        assert_eq!(a.norm_g, b.norm_g);
        assert_eq!((b.w_rec_c.rows, b.w_rec_c.cols), (0, 0));
        assert_eq!((b.w_rec_g.rows, b.w_rec_g.cols), (0, 0));
    }

    // Host eval/gen walk the scan stack and stay finite.
    let states = vec![vec![0.0f32; nh]; layers];
    let (new_states, logits) = eval::deep_forward(d2, &states, b'a');
    assert_eq!(new_states.len(), layers);
    assert!(logits.iter().all(|v| v.is_finite()));
    let ce = eval::deep_forward_ce(d2, &states, b'a', b'b');
    assert!(ce.is_finite());
    let out = teen6::gen::deep_generate(d2, b"ab", 8, false, None, 1);
    assert_eq!(out.len(), 8);
}

#[test]
fn scan_forward_matches_manual_input_only_recurrence() {
    let nh = 8;
    let layers = 2;
    let params = make_scan(nh, layers, false);
    let d = params.deep.as_ref().unwrap();
    let states = vec![
        (0..nh).map(|i| 0.01 * i as f32 - 0.03).collect::<Vec<_>>(),
        (0..nh).map(|i| 0.02 * i as f32 - 0.05).collect::<Vec<_>>(),
    ];
    let x_t = b'a';
    let (got_states, got_logits) = eval::deep_forward(d, &states, x_t);

    // Manual input-only recurrence (no recurrent matmuls).
    let n = d.nh;
    let mut stream = vec![0.0f32; n];
    for (i, slot) in stream.iter_mut().enumerate().take(n) {
        *slot = d.embed.dequant(i, x_t as usize);
    }
    let mut want_states = Vec::with_capacity(layers);
    for (l, blk) in d.blocks.iter().enumerate() {
        let normed = eval::rmsnorm(&stream, &blk.norm_g, DEEP_RMS_EPS);
        let h_prev = &states[l];
        let mut cell = vec![0.0f32; n];
        for i in 0..n {
            let mut s = f16_to_f32(blk.b[i]);
            let mut ga = s;
            for (j, &nv) in normed.iter().enumerate().take(n) {
                s += blk.w_in_c.dequant(i, j) * nv;
                ga += blk.w_in_g.dequant(i, j) * nv;
            }
            let cand = (GAMMA_CAND * s).tanh();
            let gate = sigmoid(ga);
            cell[i] = (1.0 - gate) * h_prev[i] + gate * cand;
        }
        for i in 0..n {
            stream[i] += cell[i];
        }
        want_states.push(cell);
    }
    let normed = eval::rmsnorm(&stream, &d.out_norm_g, DEEP_RMS_EPS);
    let mut want_logits = vec![0.0f32; 256];
    for r in 0..256 {
        let mut s = f16_to_f32(d.b_out[r]);
        for (j, &nv) in normed.iter().enumerate().take(n) {
            s += d.w_out.dequant(r, j) * nv;
        }
        want_logits[r] = s;
    }

    for l in 0..layers {
        for i in 0..n {
            assert!(
                (got_states[l][i] - want_states[l][i]).abs() <= 1e-6,
                "state[{l}][{i}] {} != {}",
                got_states[l][i],
                want_states[l][i]
            );
        }
    }
    for r in 0..256 {
        assert!(
            (got_logits[r] - want_logits[r]).abs() <= 1e-6,
            "logit[{r}] {} != {}",
            got_logits[r],
            want_logits[r]
        );
    }
}

#[test]
fn section26_deep_still_loads_scan_false() {
    let nh = 16;
    let layers = 2;
    let mut sm = SplitMix64::new(7);
    let params = Params::new_deep(nh, 8, layers, Rung::R0, false, &mut sm);
    let mut exec = Exec::new(nh, 14);
    exec.state = StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let meta = meta();
    let bytes = savefile::save(&params, &exec, &meta);
    let ids = section_ids(&bytes);
    assert!(ids.contains(&DEEP_SECTION_ID));
    assert!(!ids.contains(&SCAN_SECTION_ID));
    assert_eq!(savefile::peek_layers(&bytes).unwrap(), Some(layers));

    let (p2, e2, m2) = savefile::load(&bytes).unwrap();
    let d2 = p2.deep.as_ref().unwrap();
    assert!(!d2.scan);
    assert_eq!(d2.param_count(), deep_param_count(nh, layers));
    assert_eq!(d2.blocks[0].w_rec_c.rows, nh);
    assert_eq!(d2.blocks[0].w_rec_g.cols, nh);
    // Section-26 save/load/save stays byte-identical.
    let bytes2 = savefile::save(&p2, &e2, &m2);
    assert_eq!(bytes, bytes2);
}

#[test]
fn files_with_both_deep_sections_are_rejected() {
    let nh = 8;
    let layers = 2;
    let params = make_scan(nh, layers, false);
    let mut exec = Exec::new(nh, 14);
    exec.state = StateMatter::Fp32;
    exec.h_layers = vec![vec![0.0; nh]; layers];
    exec.h_q_layers = vec![Vec::new(); layers];
    let mut bytes = savefile::save(&params, &exec, &meta());
    // Replace the trailer with [section 26][new trailer]: the file now carries
    // both deep architectures and must be refused by peek and load.
    bytes.truncate(bytes.len() - 4);
    bytes.extend_from_slice(&framed_section(DEEP_SECTION_ID, &2u64.to_le_bytes()));
    let cs = fnv1a32(&bytes);
    bytes.extend_from_slice(&cs.to_le_bytes());
    assert!(savefile::peek_layers(&bytes).is_err());
    assert!(savefile::load(&bytes).is_err());
}

#[test]
fn scan_layout_and_pack_omit_recurrent_tensors() {
    let nh = 16;
    let layers = 3;
    let params = make_scan(nh, layers, true);
    let d = params.deep.as_ref().unwrap();
    let layout = teen6::gpu::deep_pack::build_layout(d);
    assert!(layout.scan);
    assert_eq!(layout.param_count as u64, deep_param_count_scan(nh, layers));
    for ids in &layout.layer_tensors {
        assert_eq!(ids[2], usize::MAX);
        assert_eq!(ids[3], usize::MAX);
    }
    let h_q_layers = vec![Vec::new(); layers];
    let (packed, layout) = teen6::gpu::deep_pack::pack_params(d, StateMatter::Fp32, &h_q_layers);
    let (p2, hq2) = teen6::gpu::deep_pack::unpack_params(
        &layout,
        &packed.codes,
        &packed.alpha,
        StateMatter::Fp32,
        &packed.state,
        d,
    );
    assert!(p2.scan);
    assert_eq!(p2.param_count(), d.param_count());
    assert_eq!(hq2.len(), layers);
    for (a, b) in d.blocks.iter().zip(p2.blocks.iter()) {
        assert_eq!(a.w_in_c.codes, b.w_in_c.codes);
        assert_eq!(a.w_in_g.codes, b.w_in_g.codes);
        assert_eq!(a.b, b.b);
        assert_eq!(a.norm_g, b.norm_g);
        assert_eq!((b.w_rec_c.rows, b.w_rec_c.cols), (0, 0));
        assert_eq!((b.w_rec_g.rows, b.w_rec_g.cols), (0, 0));
    }
    assert_eq!(d.embed.codes, p2.embed.codes);
    assert_eq!(d.w_out.codes, p2.w_out.codes);
    assert_eq!(d.b_out, p2.b_out);
}
