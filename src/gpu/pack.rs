use crate::matter::{row_len, Rung, WTensor, VOCAB};
use crate::model::Params;
use crate::state_matter::{StateMatter, STATE_SLAB};

pub fn build_layout(nh: usize, slab: usize, rung: Rung, state: StateMatter, state_n: usize) -> Layout {
    let mats = [
        (FamKind::Hv, nh, VOCAB, rung, true),
        (FamKind::Ina, nh, VOCAB, rung, true),
        (FamKind::Hh, nh, nh, rung, true),
        (FamKind::Hha, nh, nh, rung, true),
        (FamKind::Out, VOCAB, nh, Rung::R0, true),
    ];
    let mut fams_raw: Vec<(FamKind, usize, usize, Rung, usize, usize, bool, usize)> = Vec::new();
    let mut code_word_off = 0usize;
    for (kind, rows, cols, r, has_alpha) in mats.iter().copied() {
        let rl = row_len(r, cols);
        let row_pad = rl % 2;
        let row_words = (rl + row_pad) / 2;
        fams_raw.push((kind, rows, cols, r, code_word_off, rows * row_words, has_alpha, row_pad));
        code_word_off += rows * row_words;
    }
    for (kind, cols) in [(FamKind::B, nh), (FamKind::BOut, VOCAB)] {
        let row_pad = (2 * cols) % 2;
        debug_assert_eq!(row_pad, 0);
        let row_words = cols;
        fams_raw.push((kind, 1, cols, Rung::R0, code_word_off, row_words, false, row_pad));
        code_word_off += row_words;
    }
    let codes_words = code_word_off;

    let mut alpha_byte_off = 0usize;
    let mut alpha_acc = 0usize;
    let mut fams: Vec<FamLayout> = Vec::with_capacity(7);
    for (kind, rows, cols, r, cwo, cwl, has_alpha, _pad) in fams_raw.iter().copied() {
        let nslab = (cols + slab - 1) / slab;
        let (ab_off, ab_len) = if has_alpha {
            let ab = rows * nslab;
            let off = alpha_byte_off;
            let padded = ab + (ab % 2);
            alpha_byte_off += padded;
            alpha_acc += padded;
            (off, ab)
        } else {
            (0, 0)
        };
        fams.push(FamLayout {
            kind,
            rows,
            cols,
            rung: r,
            code_word_off: cwo,
            code_word_len: cwl,
            alpha_byte_off: ab_off,
            alpha_byte_len: ab_len,
            nslab,
        });
        let _ = cols;
        let _ = &r;
    }

    let (state_alpha_off, state_alpha_len) = if let StateMatter::Int8Sr = state {
        let nslab_st = (state_n + STATE_SLAB - 1) / STATE_SLAB;
        let off = alpha_byte_off;
        let padded = nslab_st + (nslab_st % 2);
        alpha_acc += padded;
        (off, nslab_st)
    } else {
        (alpha_byte_off, 0)
    };

    Layout {
        nh,
        slab,
        fams: fams.try_into().expect("7 families"),
        codes_words,
        alpha_bytes: alpha_acc,
        state_alpha_off,
        state_alpha_len,
    }
}

pub fn pack_params(params: &Params, state: StateMatter, h_q: &[u8]) -> (Packed, Layout) {
    let n = params.nh;
    let layout = build_layout(n, params.slab, params.w_hv.rung, state, n);
    let mut codes = vec![0u32; layout.codes_words];
    let mut alpha = vec![0u8; layout.alpha_bytes];

    let tensors: [&WTensor; 5] = [&params.w_hv, &params.w_ina, &params.w_hh, &params.w_hha, &params.w_out];
    for (fi, t) in tensors.iter().enumerate() {
        let f = &layout.fams[fi];
        debug_assert_eq!(t.rows, f.rows);
        debug_assert_eq!(t.cols, f.cols);
        for r in 0..f.rows {
            let rl = row_len(f.rung, f.cols);
            let src = &t.codes[r * rl..(r + 1) * rl];
            let pad = rl % 2;
            let row_bytes = rl + pad;
            let dst_word0 = f.code_word_off + r * (row_bytes / 2);
            let row = bytes_word::pack_bytes_le(&{
                let mut v = src.to_vec();
                if pad == 1 {
                    v.push(0u8);
                }
                v
            });
            codes[dst_word0..dst_word0 + row.len()].copy_from_slice(&row);
            let a_src = &t.alpha[r * t.nslab..(r + 1) * t.nslab];
            let a_base = f.alpha_byte_off + r * f.nslab;
            for (k, &b) in a_src.iter().enumerate() {
                alpha[a_base + k] = b;
            }
        }
    }
    if let StateMatter::Int8Sr = state {
        let nslab_st = (n + STATE_SLAB - 1) / STATE_SLAB;
        let base = layout.state_alpha_off;
        if h_q.len() > n {
            let st_alphas = &h_q[n..(n + nslab_st).min(h_q.len())];
            for (k, &b) in st_alphas.iter().enumerate() {
                alpha[base + k] = b;
            }
        }
    }
    let words = bytes_word::pack_bytes_le(&alpha);

    let bias_src: [&[u16]; 2] = [&params.b, &params.b_out];
    for (bi, bs) in bias_src.iter().enumerate() {
        let fi = 5 + bi;
        let f = &layout.fams[fi];
        let mut bytes = Vec::with_capacity(2 * f.cols);
        for &c in bs.iter() {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        debug_assert_eq!(bytes.len(), 2 * f.cols);
        debug_assert_eq!(bytes.len() % 2, 0);
        let row = bytes_word::pack_bytes_le(&bytes);
        codes[f.code_word_off..f.code_word_off + row.len()].copy_from_slice(&row);
    }

    let state = match state {
        StateMatter::Fp32 => Vec::new(),
        _ => bytes_word::pack_bytes_le(h_q),
    };
    (Packed { codes, alpha: words, state }, layout)
}

pub fn unpack_param_bytes(
    layout: &Layout,
    codes: &[u32],
    alpha_words: &[u32],
    state: StateMatter,
    state_words: &[u32],
    n_state: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut codes_out = Vec::with_capacity(layout.codes_words * 2);
    let mut alpha_out: Vec<u8> = Vec::new();
    let alpha_bytes_full = bytes_word::unpack_bytes_le(alpha_words, layout.alpha_bytes);
    for f in layout.fams.iter() {
        let rl = match f.kind {
            FamKind::B | FamKind::BOut => 2 * f.cols,
            _ => row_len(f.rung, f.cols),
        };
        for r in 0..f.rows {
            let pad = rl % 2;
            let row_bytes = rl + pad;
            let dst_word0 = f.code_word_off + r * (row_bytes / 2);
            let row = bytes_word::unpack_bytes_le(&codes[dst_word0..dst_word0 + row_bytes / 2], rl);
            codes_out.extend_from_slice(&row);
        }
        if f.alpha_byte_len > 0 {
            for r in 0..f.rows {
                let base = f.alpha_byte_off + r * f.nslab;
                alpha_out.extend_from_slice(&alpha_bytes_full[base..base + f.alpha_byte_len / f.rows]);
            }
        }
    }
    if state == StateMatter::Int8Sr {
        let nslab_st = (n_state + STATE_SLAB - 1) / STATE_SLAB;
        let base = layout.state_alpha_off;
        alpha_out.extend_from_slice(&alpha_bytes_full[base..base + nslab_st]);
    }
    let state_len = match state {
        StateMatter::Fp32 => 0,
        StateMatter::Fp16Sr => 2 * n_state,
        StateMatter::Int8Sr => n_state + (n_state + STATE_SLAB - 1) / STATE_SLAB,
    };
    let state_out = bytes_word::unpack_bytes_le(state_words, state_len);
    (codes_out, alpha_out, state_out)
}

pub fn dequant_family_row(
    layout: &Layout,
    codes: &[u32],
    alpha: &[u32],
    fi: usize,
    r: usize,
    out: &mut Vec<f32>,
) {
    let f = &layout.fams[fi];
    let rl = row_len(f.rung, f.cols);
    let pad = rl % 2;
    let row_words = (rl + pad) / 2;
    let w0 = f.code_word_off + r * row_words;
    let row = bytes_word::unpack_bytes_le(&codes[w0..w0 + row_words], rl);
    let alpha_at = |k: usize| -> u8 {
        let w = alpha[k / 4];
        ((w >> (8 * (k % 4))) & 0xFF) as u8
    };
    let a0 = f.alpha_byte_off + r * f.nslab;
    for j in 0..f.cols {
        let v = match f.rung {
            Rung::R0 => {
                let o = 2 * j;
                let code = u16::from_le_bytes([row[o], row[o + 1]]);
                crate::u::f16_to_f32(code)
            }
            Rung::R1 => {
                let s = j / layout.slab;
                let a = crate::u::fp8_e4m3_decode(alpha_at(a0 + s));
                let c = row[j] as i8 as f32;
                a * c
            }
            Rung::R2 => {
                let s = j / layout.slab;
                let a = crate::u::fp8_e4m3_decode(alpha_at(a0 + s));
                let byte = row[j >> 2];
                let t = crate::matter::code_trit((byte >> ((j & 3) * 2)) & 0x3);
                if t == 0 {
                    0.0
                } else {
                    a * (t as f32)
                }
            }
        };
        out.push(v);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FamKind {
    Hv,
    Ina,
    Hh,
    Hha,
    Out,
    B,
    BOut,
}

#[derive(Clone, Debug)]
pub struct FamLayout {
    pub kind: FamKind,
    pub rows: usize,
    pub cols: usize,
    pub rung: Rung,
    pub code_word_off: usize,
    pub code_word_len: usize,
    pub alpha_byte_off: usize,
    pub alpha_byte_len: usize,
    pub nslab: usize,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub nh: usize,
    pub slab: usize,
    pub fams: [FamLayout; 7],
    pub codes_words: usize,
    pub alpha_bytes: usize,
    pub state_alpha_off: usize,
    pub state_alpha_len: usize,
}

#[derive(Clone, Debug)]
pub struct Packed {
    pub codes: Vec<u32>,
    pub alpha: Vec<u32>,
    pub state: Vec<u32>,
}

pub mod bytes_word {
    pub fn pack_bytes_le(bytes: &[u8]) -> Vec<u32> {
        let words = (bytes.len() + 3) / 4;
        let mut out = vec![0u32; words];
        for (i, chunk) in bytes.chunks(4).enumerate() {
            match chunk.len() {
                4 => {
                    out[i] = u32::from_le_bytes(chunk.try_into().unwrap());
                }
                _ => {
                    let mut b = [0u8; 4];
                    b[..chunk.len()].copy_from_slice(chunk);
                    out[i] = u32::from_le_bytes(b);
                }
            }
        }
        out
    }

    pub fn unpack_bytes_le(words: &[u32], len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let w = words[i / 4];
            let sh = 8 * (i % 4);
            out.push(((w >> sh) & 0xFF) as u8);
        }
        out
    }
}
