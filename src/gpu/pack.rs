//! CPU↔GPU byte/word packing for the WGSL backend (GPU_PORT_CONTRACT §1).
//! CPU↔GPU byte/word packing for the WGSL backend (GPU_PORT_CONTRACT §1).
//!
//! Buffer layout law:
//! - ONE u32-words storage buffer holds ALL Q-codes, families hv, ina, hh, hha, out, b,
//!   b_out in this order. Each family is the CPU `codes`/`bias` byte stream concatenated
//!   family-row-major. f16 codes: two per u32, LE (`code[j] | code[j+1]<<16`); i8 codes
//!   and R2 trit bytes go through the same byte-stream packer (1 B per code).
//! - ONE u32-words storage buffer holds all alpha bytes, packed 4 bytes per word LE,
//!   family order hv, ina, hh, hha, out (per-(row, slab) e4m3 alphas, deviation D-alpha),
//!   then the int8 STATE alpha region.
//! - ROW-ALIGNMENT PAD RULE: when a family ROW's byte length is odd, one zero byte is
//!   padded so u32 words never straddle rows. The state rung's byte stream (`h_q`, len
//!   `n` for int8 codes + `nslab` alpha bytes) is padded the same way, and the state
//!   alpha region itself is padded to an even byte count. Padding bytes are LAYOUT-ONLY:
//!   `unpack_*` strips them and must reproduce the CPU byte stream exactly; they are
//!   never compared and never savefiled (§A.2).
//!
//! This module is plain Rust (CPU-only, no wgpu): it must compile and be pin-tested on
//! any target. Only `gpu::mod` touches wgpu.

use crate::matter::{row_len, Rung, WTensor, VOCAB};
use crate::model::Params;
use crate::state_matter::{StateMatter, STATE_SLAB};

/// Build the layout WITHOUT reading/altering the tensors: pure geometry from
/// (nh, slab, rung) — the same shapes Params::new used (model.rs). Bias families are
/// single fp16 rows: b has `nh` codes, b_out has VOCAB codes.
/// Family order is FIXED: hv, ina, hh, hha, out, b, b_out (contract §1).
pub fn build_layout(nh: usize, slab: usize, rung: Rung, state: StateMatter, state_n: usize) -> Layout {
    let mats = [
        (FamKind::Hv, nh, VOCAB, rung, true),
        (FamKind::Ina, nh, VOCAB, rung, true),
        (FamKind::Hh, nh, nh, rung, true),
        (FamKind::Hha, nh, nh, rung, true),
        (FamKind::Out, VOCAB, nh, Rung::R0, true),
    ];
    // 1) codes stream: walk families, pad each row (odd -> 1 zero byte), record offsets
    let mut fams_raw: Vec<(FamKind, usize, usize, Rung, usize, usize, bool, usize)> = Vec::new();
    let mut code_word_off = 0usize;
    for (kind, rows, cols, r, has_alpha) in mats.iter().copied() {
        let rl = row_len(r, cols);
        let row_pad = rl % 2; // 0 or 1 zero byte
        let row_words = (rl + row_pad) / 2;
        fams_raw.push((kind, rows, cols, r, code_word_off, rows * row_words, has_alpha, row_pad));
        code_word_off += rows * row_words;
    }
    for (kind, cols) in [(FamKind::B, nh), (FamKind::BOut, VOCAB)] {
        // b/b_out are fp16 code vectors: 2 bytes per code, byte length 2*cols is
        // always EVEN -> no pad, row_words = cols (the pad rule degenerates).
        let row_pad = (2 * cols) % 2;
        debug_assert_eq!(row_pad, 0);
        let row_words = cols;
        fams_raw.push((kind, 1, cols, Rung::R0, code_word_off, row_words, false, row_pad));
        code_word_off += row_words;
    }
    let codes_words = code_word_off;

    // 2) alpha byte stream: matrix families only, ORDER hv, ina, hh, hha, out
    let mut alpha_byte_off = 0usize;
    let mut alpha_acc = 0usize;
    let mut fams: Vec<FamLayout> = Vec::with_capacity(7);
    for (kind, rows, cols, r, cwo, cwl, has_alpha, _pad) in fams_raw.iter().copied() {
        let nslab = (cols + slab - 1) / slab;
        let (ab_off, ab_len) = if has_alpha {
            let ab = rows * nslab;
            let off = alpha_byte_off;
            // pad the family's alpha block to even bytes (word boundary for the next family)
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

    // 3) int8 STATE alpha region: appended AFTER the 5 matrix families' alphas.
    // nslab_state = ceil(n / STATE_SLAB); pad the region to even bytes (pad rule).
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

/// Pack the WHOLE parameter set into the two u32-words buffers (codes + alphas) and the
/// state-run `h_q` stream (empty at Fp32). Row-alignment pad rule applied per row.
pub fn pack_params(params: &Params, state: StateMatter, h_q: &[u8]) -> (Packed, Layout) {
    let n = params.nh;
    let layout = build_layout(n, params.slab, params.w_hv.rung, state, n);
    let mut codes = vec![0u32; layout.codes_words];
    let mut alpha = vec![0u8; layout.alpha_bytes];

    // matrix families in fixed order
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
            // alphas (nslab bytes for this row), 4 per word LE
            let a_src = &t.alpha[r * t.nslab..(r + 1) * t.nslab];
            let a_base = f.alpha_byte_off + r * f.nslab;
            for (k, &b) in a_src.iter().enumerate() {
                alpha[a_base + k] = b;
            }
        }
    }
    // int8 STATE alpha region MUST be filled BEFORE the alpha words are packed.
    // C1 defensive fix: a FRESH int8 exec carries an EMPTY h_q (promote_state clears
    // it; the first K9 writes the stream) — the region zero-fills (the pack zeros
    // the device state anyway; the first step's k9_state_i8 writes the real scales).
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

    // bias families: b (nh codes), b_out (256 codes), plain fp16 streams
    let bias_src: [&[u16]; 2] = [&params.b, &params.b_out];
    for (bi, bs) in bias_src.iter().enumerate() {
        let fi = 5 + bi;
        let f = &layout.fams[fi];
        let mut bytes = Vec::with_capacity(2 * f.cols);
        for &c in bs.iter() {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        debug_assert_eq!(bytes.len(), 2 * f.cols);
        debug_assert_eq!(bytes.len() % 2, 0); // fp16 vector: always even, never padded
        let row = bytes_word::pack_bytes_le(&bytes);
        codes[f.code_word_off..f.code_word_off + row.len()].copy_from_slice(&row);
    }

    // state bytes (h_q) at its rung, word-packed (layout pad rule); the int8 state
    // ALPHA region was already filled above (before the alpha words were packed)
    let state = match state {
        StateMatter::Fp32 => Vec::new(),
        _ => bytes_word::pack_bytes_le(h_q),
    };
    (Packed { codes, alpha: words, state }, layout)
}

/// Strip all layout padding and reproduce the CPU byte streams exactly:
/// (codes bytes in family order WITHOUT pads, alpha bytes WITHOUT pads, state bytes).
/// Words are unpacked to bytes first; only layout padding is stripped. This is the
/// G-T10/G-T12 law: unpack must equal the CPU savefile stream.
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
        // per-family codes byte stream, stripping per-row pads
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
        // per-family alpha bytes (matrix families only)
        if f.alpha_byte_len > 0 {
            for r in 0..f.rows {
                let base = f.alpha_byte_off + r * f.nslab;
                alpha_out.extend_from_slice(&alpha_bytes_full[base..base + f.alpha_byte_len / f.rows]);
            }
        }
    }
    // int8 state alphas (nslab bytes)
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

/// Dequantize the packed codes buffer back to fp32 rows for ONE family (diagnostic /
/// readback path; K1 will read the words directly in later phases). Exact per §4.2.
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
    // alpha byte at byte offset k in the WORD buffer: word k/4, byte lane k%4 (LE)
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
//<!-- ANCHOR:TESTS -->

/// Which of the seven Q-code families a layout entry describes (§2.1 table order).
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

/// Per-family packing geometry: where the family starts inside the ONE codes-words
/// buffer (word offset/len) and inside the ONE alpha-words buffer (byte offset/len).
#[derive(Clone, Debug)]
pub struct FamLayout {
    pub kind: FamKind,
    /// Matrix families: (rows, cols, rung). Biases: rows = 1, cols = code count, R0.
    pub rows: usize,
    pub cols: usize,
    pub rung: Rung,
    /// Codes buffer: family start in words, family length in words.
    pub code_word_off: usize,
    pub code_word_len: usize,
    /// Alpha buffer: family start in bytes (padded to even), family byte length
    /// (padded). 0-width for b/b_out (fp16, no alphas).
    pub alpha_byte_off: usize,
    pub alpha_byte_len: usize,
    pub nslab: usize,
}

/// The whole buffer layout (family order fixed: hv, ina, hh, hha, out, b, b_out).
#[derive(Clone, Debug)]
pub struct Layout {
    pub nh: usize,
    pub slab: usize,
    pub fams: [FamLayout; 7],
    /// Codes buffer length in words (== sum of family lengths).
    pub codes_words: usize,
    /// Alpha buffer length in bytes, INCLUDING the padded state alpha region tail.
    pub alpha_bytes: usize,
    /// Int8 state alpha region: (byte offset, byte len) in the alpha buffer.
    /// Zero-width unless state rung == Int8Sr.
    pub state_alpha_off: usize,
    pub state_alpha_len: usize,
}

/// Packed output of `pack_params`: the three u32-words storage buffers.
#[derive(Clone, Debug)]
pub struct Packed {
    /// ALL Q-codes (7 families) as u32 words, LE pairs.
    pub codes: Vec<u32>,
    /// All alpha bytes (5 matrix families + int8 state alpha tail) as u32 words, LE.
    pub alpha: Vec<u32>,
    /// `h_q` state byte stream at its rung (fp16: 2n; int8: n+nslab), word-packed per
    /// the same pad rule. Empty at Fp32.
    pub state: Vec<u32>,
}

/// Inline byte<->word helpers (LE 4 bytes per u32; the 0..len byte prefix is kept, the
/// trailing partial word is zero-padded exactly like the pad rule requires).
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

    /// Unpack exactly `len` bytes (drops zero padding in the final word).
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matter::WritebackRule;
    use crate::u::ChaCha8;

    fn seeded_params(nh: usize, slab: usize, rung: Rung, seed: u64) -> Params {
        let mut rng = crate::u::SplitMix64::new(seed);
        let mut p = Params::new(nh, slab, rung, &mut rng);
        p.seed_input_rows(&mut rng, 0.05);
        // write some live-ish data into every family so pads carry REAL payloads
        for t_idx in [0usize, 1, 2, 3] {
            let t = match t_idx {
                0 => &mut p.w_hv,
                1 => &mut p.w_ina,
                2 => &mut p.w_hh,
                _ => &mut p.w_hha,
            };
            let mut row = vec![0.0f32; t.cols];
            let mut wr = ChaCha8::from_u64_seed(seed + t_idx as u64);
            for r in 0..t.rows {
                for j in 0..t.cols {
                    row[j] = (((r * 131 + j * 29 + t_idx * 7) % 257) as f32 - 128.0) / 160.0;
                }
                t.writeback_row(r, &row, &mut wr, WritebackRule::SR);
            }
        }
        {
            let t = &mut p.w_out;
            let mut row = vec![0.0f32; t.cols];
            let mut wr = ChaCha8::from_u64_seed(seed + 5);
            for r in 0..t.rows {
                for j in 0..t.cols {
                    row[j] = (((r * 7 + j) % 97) as f32 - 48.0) / 200.0;
                }
                t.writeback_row(r, &row, &mut wr, WritebackRule::SR);
            }
        }
        for (codes, bi) in [(&mut p.b, seed + 6), (&mut p.b_out, seed + 7)] {
            let mut wr = ChaCha8::from_u64_seed(bi);
            for c in codes.iter_mut() {
                let v = (wr.next_f01() - 0.5) * 2.0;
                *c = crate::u::f32_to_f16_rtne(v);
            }
        }
        p
    }

    /// Helper: the CPU per-family byte streams EXACTLY as savefile/matter would produce
    /// them (row-major, NO pads), for the byte-stream equality law.
    fn cpu_streams(p: &Params) -> (Vec<u8>, Vec<u8>) {
        let mut codes = Vec::new();
        let mut alpha = Vec::new();
        for t in [&p.w_hv, &p.w_ina, &p.w_hh, &p.w_hha, &p.w_out] {
            codes.extend_from_slice(&t.codes);
            alpha.extend_from_slice(&t.alpha);
        }
        let mut bias_bytes = Vec::new();
        for c in p.b.iter().chain(p.b_out.iter()) {
            bias_bytes.extend_from_slice(&c.to_le_bytes());
        }
        codes.extend_from_slice(&bias_bytes);
        (codes, alpha)
    }

    #[test]
    fn pack_roundtrip_r0() {
        let n = 24; // code-family rows: 2*24 = 48 B even; b (24 f16 = 48 B even)
        let slab = 8;
        let p = seeded_params(n, slab, Rung::R0, 0xA1);
        let (packed, layout) = pack_params(&p, StateMatter::Fp32, &[]);
        assert_eq!(packed.state.len(), 0);
        assert_eq!(packed.codes.len(), layout.codes_words);
        // row lengths: every matrix row 2*cols (even at R0); b/b_out f16 vectors
        for f in layout.fams.iter() {
            let rl = match f.kind {
                FamKind::B | FamKind::BOut => 2 * f.cols,
                _ => row_len(f.rung, f.cols),
            };
            let per_row = (rl + rl % 2) / 2;
            assert_eq!(f.code_word_len, f.rows * per_row, "family {:?}", f.kind);
        }
        // byte-stream law: unpack == CPU savefile stream
        let (codes_bytes, alpha_bytes, state_bytes) =
            unpack_param_bytes(&layout, &packed.codes, &packed.alpha, StateMatter::Fp32, &[], 0);
        let (cpu_codes, cpu_alpha) = cpu_streams(&p);
        assert_eq!(codes_bytes, cpu_codes, "codes stream must equal CPU bytes");
        assert_eq!(alpha_bytes, cpu_alpha, "alpha stream must equal CPU bytes");
        assert_eq!(state_bytes, Vec::<u8>::new());
    }

    #[test]
    fn pack_roundtrip_r1() {
        // slab 8 over VOCAB 256: nslab=32 per 256-col row (even alpha count per row);
        // the odd-family case is exercised at n where nslab rows*Nh is odd below (t8).
        let n = 24;
        let slab = 16; // nslab = 16 for both col counts (even), keeps focus on codes
        let p = seeded_params(n, slab, Rung::R1, 0xA2);
        let (packed, layout) = pack_params(&p, StateMatter::Fp32, &[]);
        let (codes_bytes, alpha_bytes, _) =
            unpack_param_bytes(&layout, &packed.codes, &packed.alpha, StateMatter::Fp32, &[], 0);
        let (cpu_codes, cpu_alpha) = cpu_streams(&p);
        assert_eq!(codes_bytes, cpu_codes);
        assert_eq!(alpha_bytes, cpu_alpha);
        // spot: R1 codes are 1 B/col; hv (cols=256) row = 256 B = 128 words,
        // family total = rows * 128 (word count, not byte count)
        assert_eq!(layout.fams[0].code_word_len, n * 128);
    }

    #[test]
    fn pack_roundtrip_r2() {
        let n = 24;
        let slab = 16;
        let p = seeded_params(n, slab, Rung::R2, 0xA3);
        let (packed, layout) = pack_params(&p, StateMatter::Fp32, &[]);
        let (codes_bytes, alpha_bytes, _) =
            unpack_param_bytes(&layout, &packed.codes, &packed.alpha, StateMatter::Fp32, &[], 0);
        let (cpu_codes, cpu_alpha) = cpu_streams(&p);
        assert_eq!(codes_bytes, cpu_codes);
        assert_eq!(alpha_bytes, cpu_alpha);
    }

    #[test]
    fn pack_odd_row_length_crosses_slab_boundary() {
        // THE contract case: R2 family with cols % 4 != 0 AND a row whose (rl + pad)
        // crosses a u32 word boundary mid-slab. n = 26, slab 8: an Nh-col row at R2 has
        // rl = ceil(26/4) = 7 (ODD) -> 1 pad byte, and the VOCAB-col row has rl = 64
        // (even, no pad). The b family also has an odd f16-COUNT row? b: 26 f16 = 52 B
        // even. So the odd row is Nh-2-col family rows: w_hh at cols=26 -> rl odd.
        let n = 26;
        let slab = 8; // nslab = ceil(26/8) = 4 (even), ceil(256/8) = 32
        let p = seeded_params(n, slab, Rung::R2, 0xA4);
        let (packed, layout) = pack_params(&p, StateMatter::Fp32, &[]);
        // the w_hh family must be the odd-row case: rl = (26+3)/4 = 7 (ODD -> padded)
        assert_eq!(row_len(Rung::R2, 26), 7);
        let fh = &layout.fams[2]; // hh
        // per-row words = (7 + 1)/2 = 4; family total = rows * 4
        assert_eq!(fh.code_word_len, fh.rows * 4);
        assert_eq!(fh.code_word_len % 2, 0, "family word span stays whole");
        // row 2 (an interior slab-boundary crosser) starts word-aligned: off + 2*4
        assert_eq!(fh.code_word_off % 4, 0, "word 0 of each row must be word-aligned start");
        // byte-stream equality pins the pad position exactly (unpack strips it)
        let (codes_bytes, alpha_bytes, _) =
            unpack_param_bytes(&layout, &packed.codes, &packed.alpha, StateMatter::Fp32, &[], 0);
        let (cpu_codes, cpu_alpha) = cpu_streams(&p);
        assert_eq!(codes_bytes, cpu_codes, "odd-row pad must be stripped exactly");
        assert_eq!(alpha_bytes, cpu_alpha);
        // dequant spot-check through the pad: row 0 of hh must dequant to the tensor row
        let mut got = Vec::new();
        dequant_family_row(&layout, &packed.codes, &packed.alpha, 2, 0, &mut got);
        let want = p.w_hh.dequant_all();
        for (a, b) in got.iter().zip(want[0..26].iter()) {
            assert_eq!(a, b, "dequant through padded layout must equal WTensor");
        }
    }

    #[test]
    fn pack_int8_state_odd_bytes_padded() {
        // int8 state: n + nslab bytes; n = 26 -> nslab = ceil(26/64) = 1 -> 27 bytes
        // (ODD) -> the state stream + the state alpha region both carry the pad rule.
        let n = 26;
        let slab = 8;
        let p = seeded_params(n, slab, Rung::R0, 0xA5);
        let mut rng = ChaCha8::from_u64_seed(0x510);
        let h: Vec<f32> = (0..n).map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.1).collect();
        let (bytes, _rel) = crate::state_matter::state_writeback(&h, StateMatter::Int8Sr, &mut rng);
        assert_eq!(bytes.len(), n + 1);
        let (packed, layout) = pack_params(&p, StateMatter::Int8Sr, &bytes);
        // state alpha region: nslab_state = 1 byte, padded to 2 in the alpha buffer
        assert_eq!(layout.state_alpha_off, layout.alpha_bytes - 2);
        assert_eq!(layout.state_alpha_len, 1);
        assert_eq!(
            packed.state.len() * 4,
            (n + 1) + (n + 1) % 2, // 28 bytes -> 7 words
            "state stream must be word-packed with the pad rule"
        );
        // unpack reproduces the CPU h_q stream exactly
        let (codes_bytes, alpha_bytes, state_bytes) =
            unpack_param_bytes(&layout, &packed.codes, &packed.alpha, StateMatter::Int8Sr, &packed.state, n);
        let (cpu_codes, cpu_alpha) = cpu_streams(&p);
        assert_eq!(codes_bytes, cpu_codes);
        // CPU stream = codes bytes + int8 state alphas appended (matter order)
        let mut cpu_alpha_full = cpu_alpha;
        cpu_alpha_full.extend_from_slice(&bytes[n..]); // the nslab state alphas
        assert_eq!(alpha_bytes, cpu_alpha_full, "int8 state alphas appended in order");
        assert_eq!(state_bytes, bytes, "h_q stream reproduced exactly (pad stripped)");
    }
}
//<!-- ANCHOR:TESTS -->
