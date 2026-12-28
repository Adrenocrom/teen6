use teen6::config::AdamFormat;
use teen6::model::{AdamMoments, Q8AdamMoments, ADAM_Q8_BLOCK};
use teen6::opt_ckpt::{self, OptCkpt};

fn test_key() -> [u32; 8] {
    [
        0x0123_4567,
        0x89ab_cdef,
        0x0f1e_2d3c,
        0x4b5a_6978,
        0xdead_beef,
        0xfeed_face,
        0x1357_9bdf,
        0x2468_ace0,
    ]
}

/// Walk the section headers of a sidecar and return the ids in file order.
fn section_ids(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(&bytes[..8], opt_ckpt::MAGIC);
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

fn section_body(bytes: &[u8], want: u32) -> &[u8] {
    let end = bytes.len() - 4;
    let mut cur = 8usize;
    while cur < end {
        let id = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap());
        let len = u64::from_le_bytes(bytes[cur + 4..cur + 12].try_into().unwrap()) as usize;
        if id == want {
            return &bytes[cur + 20..cur + 20 + len];
        }
        cur += 20 + len;
    }
    panic!("section {want} missing");
}

#[test]
fn q8_sidecar_roundtrip_non_block_aligned() {
    let pc = 65usize; // two blocks, second one mostly padding
    let mut q8 = Q8AdamMoments::zeros(pc);
    assert_eq!(q8.param_count, pc);
    assert_eq!(q8.block, ADAM_Q8_BLOCK);
    assert_eq!(q8.m_scales.len(), 2);
    assert_eq!(q8.v_scales.len(), 2);
    assert_eq!(q8.m_codes.len(), 2 * ADAM_Q8_BLOCK);
    assert_eq!(q8.v_codes.len(), 2 * ADAM_Q8_BLOCK);

    // Zero scales must survive even with nonzero codes.
    q8.m_scales[0] = 0.0;
    q8.v_scales[0] = 0.0;
    q8.m_codes[0] = 0x7f;
    q8.v_codes[0] = 0xff;

    // Negative m codes (two's complement), max codes, unsigned v codes.
    q8.m_scales[1] = 0.5;
    q8.v_scales[1] = 2.0;
    q8.m_codes[64] = (-5i8) as u8;
    q8.m_codes[65] = i8::MIN as u8;
    q8.m_codes[66] = i8::MAX as u8;
    q8.v_codes[64] = u8::MAX;
    q8.v_codes[65] = 128;
    q8.v_codes[127] = 1; // final padding slot still roundtrips

    let key = test_key();
    let bytes = opt_ckpt::save_q8(7, 11, 3, 2, &q8, key, 99);
    assert_eq!(bytes.len() as u64, opt_ckpt::ckpt_len_q8(pc as u64));
    assert_eq!(bytes.len(), 220 + 136 * 2);
    assert_eq!(section_ids(&bytes), vec![1, 4, 5, 6]);

    let ck: OptCkpt = opt_ckpt::load(&bytes).unwrap();
    assert_eq!((ck.t, ck.budget, ck.nh, ck.slab), (7, 11, 3, 2));
    assert_eq!(ck.key, key);
    assert_eq!(ck.stream_pos, 99);
    assert!(ck.m.is_empty());
    assert!(ck.v.is_empty());
    let got = ck.q8.expect("v2 sidecar must carry q8 moments");
    assert_eq!(got, q8);
}

#[test]
fn q8_exact_size_law() {
    for pc in [1u64, 63, 64, 65, 127, 128, 129, 4096] {
        let nb = pc.div_ceil(ADAM_Q8_BLOCK as u64);
        assert_eq!(opt_ckpt::ckpt_len_q8(pc), 220 + 136 * nb);
        let q8 = Q8AdamMoments::zeros(pc as usize);
        let bytes = opt_ckpt::save_q8(0, 0, 1, 1, &q8, test_key(), 0);
        assert_eq!(bytes.len() as u64, opt_ckpt::ckpt_len_q8(pc));
    }
}

#[test]
fn q8_dequantize_zero_and_sign() {
    let mut q8 = Q8AdamMoments::zeros(70);
    // Zero scales force exact zeros regardless of the codes.
    q8.m_codes[0] = 0x7f;
    q8.v_codes[0] = 0xff;

    q8.m_scales[1] = 0.25;
    q8.v_scales[1] = 0.5;
    q8.m_codes[64] = (-3i8) as u8;
    q8.m_codes[65] = i8::MIN as u8;
    q8.m_codes[66] = i8::MAX as u8;
    q8.v_codes[64] = 200;
    q8.v_codes[65] = u8::MAX;

    let (m, v) = q8.dequantize();
    assert_eq!(m.len(), 70);
    assert_eq!(v.len(), 70);
    assert_eq!(m[0], 0.0);
    assert_eq!(v[0], 0.0);
    assert_eq!(m[64], -3.0 * 0.25);
    assert_eq!(m[65], -128.0 * 0.25);
    assert_eq!(m[66], 127.0 * 0.25);
    assert_eq!(v[64], 200.0 * 0.5);
    assert_eq!(v[65], 255.0 * 0.5);
    // Padding beyond param_count is not exposed.
    assert_eq!(m[69], 0.0);
    assert_eq!(v[69], 0.0);
}

#[test]
fn adam_moments_constructors_format_and_save_dispatch() {
    let am = AdamMoments::new_q8(65);
    assert_eq!(am.format(), AdamFormat::Int8);
    assert!(am.m.is_empty() && am.v.is_empty());
    let q = am.q8.as_ref().unwrap();
    assert_eq!(q.param_count, 65);
    assert_eq!(q.block, ADAM_Q8_BLOCK);
    assert_eq!(q.m_scales, vec![0.0; 2]);
    assert_eq!(q.v_scales, vec![0.0; 2]);
    assert_eq!(q.m_codes, vec![0; 128]);
    assert_eq!(q.v_codes, vec![0; 128]);

    let fp = AdamMoments::new(65);
    assert_eq!(fp.format(), AdamFormat::Fp32);
    assert!(fp.q8.is_none());
    assert_eq!(fp.m.len(), 65);
    assert_eq!(fp.v.len(), 65);
    let (m, v) = fp.dequantize();
    assert_eq!(m, fp.m);
    assert_eq!(v, fp.v);

    let key = test_key();
    let mut q8 = Q8AdamMoments::zeros(65);
    q8.m_scales[1] = 1.0;
    q8.m_codes[64] = 0x80;
    let q8_am = AdamMoments {
        m: Vec::new(),
        v: Vec::new(),
        q8: Some(q8.clone()),
    };
    assert_eq!(
        opt_ckpt::save_moments(1, 2, 3, 4, &q8_am, key, 5),
        opt_ckpt::save_q8(1, 2, 3, 4, &q8, key, 5)
    );

    let m = vec![1.0f32; 65];
    let v = vec![2.0f32; 65];
    let fp_am = AdamMoments {
        m: m.clone(),
        v: v.clone(),
        q8: None,
    };
    assert_eq!(
        opt_ckpt::save_moments(1, 2, 3, 4, &fp_am, key, 5),
        opt_ckpt::save(1, 2, 3, 4, &m, &v, key, 5)
    );
}

#[test]
fn v1_fp32_sidecar_still_version_1_sections_size_and_roundtrip() {
    let pc = 17u64;
    let m: Vec<f32> = (0..pc).map(|i| i as f32 * 0.5 - 3.0).collect();
    let v: Vec<f32> = (0..pc).map(|i| i as f32 * 0.25 + 1.0).collect();
    let key = test_key();
    let bytes = opt_ckpt::save(5, 9, 4, 8, &m, &v, key, 123);

    // v1 byte law: version 1, sections {1,2,3,4}, 40-byte header, 196 + 8P.
    assert_eq!(bytes.len() as u64, opt_ckpt::ckpt_len(pc));
    assert_eq!(bytes.len() as u64, 196 + 8 * pc);
    assert_eq!(section_ids(&bytes), vec![1, 2, 3, 4]);
    let h1 = section_body(&bytes, 1);
    assert_eq!(h1.len(), 40);
    assert_eq!(u64::from_le_bytes(h1[0..8].try_into().unwrap()), 1);

    let ck = opt_ckpt::load(&bytes).unwrap();
    assert!(ck.q8.is_none());
    assert_eq!(ck.m, m);
    assert_eq!(ck.v, v);
    assert_eq!((ck.t, ck.budget, ck.nh, ck.slab), (5, 9, 4, 8));
    assert_eq!(ck.key, key);
    assert_eq!(ck.stream_pos, 123);
}
