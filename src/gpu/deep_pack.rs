
use crate::matter::{row_len, Rung, WTensor, VOCAB};
use crate::model::DeepParams;
use crate::state_matter::StateMatter;

pub const DESC_WORDS: usize = 16;
pub const D_CODE_OFF: usize = 0;
pub const D_ALPHA_OFF: usize = 1;
pub const D_SCRATCH_OFF: usize = 2;
pub const D_ROWS: usize = 3;
pub const D_COLS: usize = 4;
pub const D_SLAB: usize = 5;
pub const D_NSLAB: usize = 6;
pub const D_RUNG: usize = 7;
pub const D_ROW_WORDS: usize = 8;
pub const D_LR_OUT: usize = 9;

#[derive(Clone, Debug)]
pub struct TensorDesc {
    pub rows: usize,
    pub cols: usize,
    pub slab: usize,
    pub nslab: usize,
    pub rung: Rung,
    pub code_word_off: usize,
    pub alpha_byte_off: usize,
    pub scratch_off: usize,
    pub row_words: usize,
    pub lr_out: bool,
}

#[derive(Clone, Debug)]
pub struct DeepLayout {
    pub nh: usize,
    pub layers: usize,
    pub slab: usize,
    pub scan: bool,
    pub ssd: bool,
    pub dstate: usize,
    pub tensors: Vec<TensorDesc>,
    pub codes_words: usize,
    pub alpha_bytes: usize,
    pub param_count: usize,
    pub row_map: Vec<u32>,
    pub layer_tensors: Vec<Vec<usize>>,
    pub embed_tid: usize,
    pub out_norm_tid: usize,
    pub w_out_tid: usize,
    pub b_out_tid: usize,
}

#[derive(Clone, Debug)]
pub struct PackedDeep {
    pub codes: Vec<u32>,
    pub alpha: Vec<u32>,
    pub state: Vec<u32>,
}

fn u16_tensor(cols: usize, slab: usize, v: &[u16]) -> WTensor {
    let mut t = WTensor::new(1, cols, slab, Rung::R0);
    for (j, &c) in v.iter().enumerate() {
        let le = c.to_le_bytes();
        t.codes[2 * j] = le[0];
        t.codes[2 * j + 1] = le[1];
    }
    t
}

fn push_tensor(
    tensors: &mut Vec<TensorDesc>,
    codes_words: &mut usize,
    alpha_bytes: &mut usize,
    scratch_off: &mut usize,
    rows: usize,
    cols: usize,
    slab: usize,
    rung: Rung,
    lr_out: bool,
) -> usize {
    let nslab = (cols + slab - 1) / slab;
    let rl = row_len(rung, cols);
    let row_words = (rl + (rl & 1)) / 2;
    let code_word_off = *codes_words;
    *codes_words += rows * row_words;
    let alpha_byte_off = *alpha_bytes;
    let ab = rows * nslab;
    *alpha_bytes += ab + (ab & 1);
    let tid = tensors.len();
    tensors.push(TensorDesc {
        rows,
        cols,
        slab,
        nslab,
        rung,
        code_word_off,
        alpha_byte_off,
        scratch_off: *scratch_off,
        row_words,
        lr_out,
    });
    *scratch_off += rows * cols;
    tid
}

pub fn build_layout(p: &DeepParams) -> DeepLayout {
    let nh = p.nh;
    let slab = p.slab;
    let mut tensors = Vec::new();
    let mut codes_words = 0usize;
    let mut alpha_bytes = 0usize;
    let mut scratch_off = 0usize;
    let embed_tid = push_tensor(
        &mut tensors,
        &mut codes_words,
        &mut alpha_bytes,
        &mut scratch_off,
        nh,
        VOCAB,
        slab,
        p.embed.rung,
        false,
    );
    let mut layer_tensors = Vec::with_capacity(p.layers);
    for (tensor_layer, blk) in p.blocks.iter().enumerate() {
        if p.ssd {
            // item-3 (wave C): the slot map grows to stride 13.
            // LAW (ssd slot map, stride 9 → 13, item 2 + item 3):
            // [0]=w_ssd_b [1]=w_ssd_c [2]=w_ssd_x [3]=w_ssd_a (p·n codes)
            // [4]=b_ssd_a (1·p REAL R0 codes on non-swa layers) [5]=b
            // [6]=norm_g [7]=d_skip [8]=w_conv (the item-2 n×4 conv taps,
            // ALWAYS R0, appended AFTER d_skip — slots 0..=7 keep their
            // order) — on NON-swa layers of a mixed stack verbatim. On SWA
            // layers: [0..3] = 0×0 w_ssd_? placeholders, [4] = 0×0 b_ssd_a,
            // [5] = b (REAL), [6] = norm_g (REAL), [7] = 0×0 d_skip,
            // [8] = 0×0 w_conv, [9..12] = the REAL SEEDED R0
            //   (seed_tensor_fresh — the zero-init readout lock was the wave-C
            // defect) w_swa_q/k/v/o tensors.
            // 0×0 placeholders are LANE-NEUTRAL (push_tensor advances
            // codes/alpha/scratch by rows·cols = 0), so the lane universe
            // still EQUALS the deep_param_count_ssd_sw law (the resume-
            // identity contract).
            let (swa_on, qw, kw, vw, ow) = if crate::model::deep_is_patched_layer(p, tensor_layer)
            {
                // item-4 (patch, L5 SLOT MAP LAW): on a PATCHED layer the slots
                // 9..12 carry the REAL patch tensors in the exact slot order
                // [9]=w_patch (n×q, q = n/4) [10]=D (n×2n) [11]=W_d (n×n)
                // [12]=d_0 (1×n). The four patch tensors' lanes are the L5
                // param-law addition — the lane universe still equals
                // param_count. patch and swa are exclusive builds (L0), so
                // this arm and the swa arm below never co-fire. NOTE the
                // tuple's flag is "the ssd slots [0..8] are 0×0 placeholders"
                // (its only consumer is the dims_* branch below) — on a
                // patched layer the ssd slots stay REAL (only the byte
                // stem/decoder/swa rules neutralize them), so PATCHED → false.
                let q = crate::model::deep_patch_q(p.nh);
                let qw = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    p.nh,
                    q,
                    slab,
                    Rung::R0,
                    false,
                );
                let kw = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    p.nh,
                    2 * p.nh,
                    slab,
                    Rung::R0,
                    false,
                );
                let vw = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    p.nh,
                    p.nh,
                    slab,
                    Rung::R0,
                    false,
                );
                let ow = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    1,
                    p.nh,
                    slab,
                    Rung::R0,
                    false,
                );
                // the flag is "ssd slots neutral": on a PATCHED layer they
                // stay REAL (byte machinery verbatim), so this is false —
                // only the swa arm below neutralizes the ssd slots.
                (false, qw, kw, vw, ow)
            } else if crate::model::deep_is_swa_layer(p, tensor_layer) {
                let (dd, h_kv, _h_q) = crate::model::swa_geom(p.nh);
                let qw = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    p.nh,
                    dd,
                    slab,
                    Rung::R0,
                    false,
                );
                let kw = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    h_kv * dd,
                    p.nh,
                    slab,
                    Rung::R0,
                    false,
                );
                let vw = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    h_kv * dd,
                    p.nh,
                    slab,
                    Rung::R0,
                    false,
                );
                let ow = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    p.nh,
                    p.nh,
                    slab,
                    Rung::R0,
                    false,
                );
                (true, qw, kw, vw, ow)
            } else {
                let q0 = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    0,
                    0,
                    slab,
                    Rung::R0,
                    false,
                );
                let k0 = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    0,
                    0,
                    slab,
                    Rung::R0,
                    false,
                );
                let v0 = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    0,
                    0,
                    slab,
                    Rung::R0,
                    false,
                );
                let o0 = push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    0,
                    0,
                    slab,
                    Rung::R0,
                    false,
                );
                (false, q0, k0, v0, o0)
            };
            // item-3 (wave C, the lane-neutral slot law): on the SWA layers
            // the ssd slots (wb/wc/wx/wa/ba + d_skip + w_conv) are 0×0
            // placeholders (b/norm_g stay REAL 1·n — the two honest lanes the
            // param law carries per swa layer), so the lane universe stays
            // EQUAL to deep_param_count_ssd_sw (the resume-identity contract;
            // the Adam moment buffers are sized from param_count). item-4
            // (patch): on a PATCHED layer the ssd slots stay REAL — the byte
            // stem/decoder law verbatim (the L3/L5 slot rule; only slots
            // 9..12 carry the patch block, the swa/patch slot family is
            // exclusive per L0).
            let (dims_wb, dims_wc, dims_wx, dims_wa, dims_ba, dims_ds, dims_wcv) = if swa_on {
                ((0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0))
            } else {
                (
                    (p.dstate, nh),
                    (p.dstate, nh),
                    (nh, nh),
                    (p.dstate, nh),
                    (1, p.dstate),
                    (1, nh),
                    (nh, 4),
                )
            };
            let (b_rows, ng_rows) = if swa_on { (1, 1) } else { (1, 1) };
            let wb = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            dims_wb.0,
            dims_wb.1,
            slab,
            blk.w_ssd_b.rung,
            false,
        );
        let wc = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            dims_wc.0,
            dims_wc.1,
            slab,
            blk.w_ssd_c.rung,
            false,
        );
        let wx = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            dims_wx.0,
            dims_wx.1,
            slab,
            blk.w_ssd_x.rung,
            false,
        );
        let wa = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            dims_wa.0,
            dims_wa.1,
            slab,
            blk.w_ssd_a.rung,
            false,
        );
        let ba = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            dims_ba.0,
            dims_ba.1,
            slab,
            Rung::R0,
            false,
        );
        let b = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            b_rows,
            nh,
            slab,
            Rung::R0,
            false,
        );
        let ng = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            ng_rows,
            nh,
            slab,
            Rung::R0,
            false,
        );
        let ds = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            dims_ds.0,
            dims_ds.1,
            slab,
            Rung::R0,
            false,
        );
        let wcv = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            dims_wcv.0,
            dims_wcv.1,
            p.slab,
            Rung::R0,
            false,
        );
        // The b/norm_g slots are REAL on every layer (wave C law: every layer
        // carries the b n + norm_g n lanes + the rmsnorm g); the swa
        // placeholders (0×0) ride the swa slots [9..12] and the dropped ssd
        // slots above. Rungs: placeholders use the wave's R0 template.
        layer_tensors.push(vec![wb, wc, wx, wa, ba, b, ng, ds, wcv, qw, kw, vw, ow]);
        continue;
    }
        let in_c = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            nh,
            nh,
            slab,
            blk.w_in_c.rung,
            false,
        );
        let in_g = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            nh,
            nh,
            slab,
            blk.w_in_g.rung,
            false,
        );
        let (rec_c, rec_g) = if p.scan {
            (usize::MAX, usize::MAX)
        } else {
            (
                push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    nh,
                    nh,
                    slab,
                    blk.w_rec_c.rung,
                    false,
                ),
                push_tensor(
                    &mut tensors,
                    &mut codes_words,
                    &mut alpha_bytes,
                    &mut scratch_off,
                    nh,
                    nh,
                    slab,
                    blk.w_rec_g.rung,
                    false,
                ),
            )
        };
        let b = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            1,
            nh,
            slab,
            Rung::R0,
            false,
        );
        let ng = push_tensor(
            &mut tensors,
            &mut codes_words,
            &mut alpha_bytes,
            &mut scratch_off,
            1,
            nh,
            slab,
            Rung::R0,
            false,
        );
        layer_tensors.push(vec![in_c, in_g, rec_c, rec_g, b, ng]);
    }
    let out_norm_tid = push_tensor(
        &mut tensors,
        &mut codes_words,
        &mut alpha_bytes,
        &mut scratch_off,
        1,
        nh,
        slab,
        Rung::R0,
        false,
    );
    let w_out_tid = push_tensor(
        &mut tensors,
        &mut codes_words,
        &mut alpha_bytes,
        &mut scratch_off,
        VOCAB,
        nh,
        slab,
        Rung::R0,
        true,
    );
    let b_out_tid = push_tensor(
        &mut tensors,
        &mut codes_words,
        &mut alpha_bytes,
        &mut scratch_off,
        1,
        VOCAB,
        slab,
        Rung::R0,
        true,
    );
    let mut row_map = Vec::new();
    for (tid, t) in tensors.iter().enumerate() {
        for r in 0..t.rows {
            row_map.push(tid as u32);
            row_map.push(r as u32);
        }
    }
    DeepLayout {
        nh,
        layers: p.layers,
        slab,
        scan: p.scan,
        ssd: p.ssd,
        dstate: p.dstate,
        tensors,
        codes_words,
        alpha_bytes,
        param_count: scratch_off,
        row_map,
        layer_tensors,
        embed_tid,
        out_norm_tid,
        w_out_tid,
        b_out_tid,
    }
}

pub fn desc_words(layout: &DeepLayout) -> Vec<u32> {
    let mut out = vec![0u32; layout.tensors.len() * DESC_WORDS];
    for (tid, t) in layout.tensors.iter().enumerate() {
        let b = tid * DESC_WORDS;
        out[b + D_CODE_OFF] = t.code_word_off as u32;
        out[b + D_ALPHA_OFF] = t.alpha_byte_off as u32;
        out[b + D_SCRATCH_OFF] = t.scratch_off as u32;
        out[b + D_ROWS] = t.rows as u32;
        out[b + D_COLS] = t.cols as u32;
        out[b + D_SLAB] = t.slab as u32;
        out[b + D_NSLAB] = t.nslab as u32;
        out[b + D_RUNG] = match t.rung {
            Rung::R0 => 0,
            Rung::R1 => 1,
            Rung::R2 => 2,
        };
        out[b + D_ROW_WORDS] = t.row_words as u32;
        out[b + D_LR_OUT] = t.lr_out as u32;
    }
    out
}

fn pack_tensor_into(t: &WTensor, d: &TensorDesc, codes: &mut [u32], alpha: &mut [u8]) {
    let rl = row_len(t.rung, t.cols);
    let pad = rl & 1;
    for r in 0..t.rows {
        let src = &t.codes[r * rl..(r + 1) * rl];
        let mut bytes = src.to_vec();
        if pad == 1 {
            bytes.push(0);
        }
        let words = super::pack::bytes_word::pack_bytes_le(&bytes);
        let dst = d.code_word_off + r * d.row_words;
        codes[dst..dst + words.len()].copy_from_slice(&words);
        let a_src = &t.alpha[r * t.nslab..(r + 1) * t.nslab];
        let a_base = d.alpha_byte_off + r * t.nslab;
        alpha[a_base..a_base + t.nslab].copy_from_slice(a_src);
    }
}

pub fn pack_params(
    p: &DeepParams,
    state: StateMatter,
    h_q_layers: &[Vec<u8>],
) -> (PackedDeep, DeepLayout) {
    let layout = build_layout(p);
    let mut codes = vec![0u32; layout.codes_words];
    let mut alpha = vec![0u8; layout.alpha_bytes];
    pack_tensor_into(
        &p.embed,
        &layout.tensors[layout.embed_tid],
        &mut codes,
        &mut alpha,
    );
    for (l, blk) in p.blocks.iter().enumerate() {
        let ids = &layout.layer_tensors[l];
        if layout.ssd {
            if crate::model::deep_is_patched_layer(p, l) {
                // item-4 (patch, L5 slot law): a PATCHED layer packs the ssd
                // slots 0..8 verbatim (the byte machinery) and the slot-9..12
                // patch block (w_patch n×q, D n×2n, W_d n×n REAL tensors +
                // the d_0 1×n fp16 codes via the u16 wire — the same codes the
                // savefile's put_u16_vec carries).
                let dt0 = u16_tensor(p.nh, p.slab, &blk.patch_d0);
                pack_tensor_into(&dt0, &layout.tensors[ids[12]], &mut codes, &mut alpha);
                pack_tensor_into(&blk.w_patch, &layout.tensors[ids[9]], &mut codes, &mut alpha);
                pack_tensor_into(&blk.patch_d, &layout.tensors[ids[10]], &mut codes, &mut alpha);
                pack_tensor_into(
                    &blk.patch_w_d,
                    &layout.tensors[ids[11]],
                    &mut codes,
                    &mut alpha,
                );
            }
            if crate::model::deep_is_swa_layer(p, l) {
                // SWA layer: pack the four SEEDED R0 tensors into slots
                // 9..12; slots 0..5 (0×0 placeholders) contribute nothing.
                pack_tensor_into(&blk.w_swa_q, &layout.tensors[ids[9]], &mut codes, &mut alpha);
                pack_tensor_into(&blk.w_swa_k, &layout.tensors[ids[10]], &mut codes, &mut alpha);
                pack_tensor_into(&blk.w_swa_v, &layout.tensors[ids[11]], &mut codes, &mut alpha);
                pack_tensor_into(&blk.w_swa_o, &layout.tensors[ids[12]], &mut codes, &mut alpha);
                let bt = u16_tensor(p.nh, p.slab, &blk.b);
                pack_tensor_into(&bt, &layout.tensors[ids[5]], &mut codes, &mut alpha);
                let nt = u16_tensor(p.nh, p.slab, &blk.norm_g);
                pack_tensor_into(&nt, &layout.tensors[ids[6]], &mut codes, &mut alpha);
                continue;
            }
            pack_tensor_into(&blk.w_ssd_b, &layout.tensors[ids[0]], &mut codes, &mut alpha);
            pack_tensor_into(&blk.w_ssd_c, &layout.tensors[ids[1]], &mut codes, &mut alpha);
            pack_tensor_into(&blk.w_ssd_x, &layout.tensors[ids[2]], &mut codes, &mut alpha);
            pack_tensor_into(&blk.w_ssd_a, &layout.tensors[ids[3]], &mut codes, &mut alpha);
            // b_ssd_a slot 4: pack the per-head bias codes exactly like d_skip
            // (1·p R0 codes → the codes/alpha blobs; the desc carries rows=1).
            let bat = u16_tensor(p.dstate, p.slab, &blk.b_ssd_a);
            pack_tensor_into(&bat, &layout.tensors[ids[4]], &mut codes, &mut alpha);
            // Single source of truth: the GPU pack and the host wire carry the
            // SAME fp16 codes (no separate uni/bias buffer anywhere).
            let bt = u16_tensor(p.nh, p.slab, &blk.b);
            pack_tensor_into(&bt, &layout.tensors[ids[5]], &mut codes, &mut alpha);
            let nt = u16_tensor(p.nh, p.slab, &blk.norm_g);
            pack_tensor_into(&nt, &layout.tensors[ids[6]], &mut codes, &mut alpha);
            let dt = u16_tensor(p.nh, p.slab, &blk.d_skip);
            pack_tensor_into(&dt, &layout.tensors[ids[7]], &mut codes, &mut alpha);
            // w_conv slot 8: the item-2 n×4 tap tensor is a REAL WTensor
            // (always R0) — pack its codes/alpha blobs exactly like w_ssd_a,
            // no u16 round-trip needed.
            pack_tensor_into(&blk.w_conv, &layout.tensors[ids[8]], &mut codes, &mut alpha);
            continue;
        }
        pack_tensor_into(&blk.w_in_c, &layout.tensors[ids[0]], &mut codes, &mut alpha);
        pack_tensor_into(&blk.w_in_g, &layout.tensors[ids[1]], &mut codes, &mut alpha);
        if !layout.scan {
            pack_tensor_into(
                &blk.w_rec_c,
                &layout.tensors[ids[2]],
                &mut codes,
                &mut alpha,
            );
            pack_tensor_into(
                &blk.w_rec_g,
                &layout.tensors[ids[3]],
                &mut codes,
                &mut alpha,
            );
        }
        let bt = u16_tensor(p.nh, p.slab, &blk.b);
        pack_tensor_into(&bt, &layout.tensors[ids[4]], &mut codes, &mut alpha);
        let nt = u16_tensor(p.nh, p.slab, &blk.norm_g);
        pack_tensor_into(&nt, &layout.tensors[ids[5]], &mut codes, &mut alpha);
    }
    let ot = u16_tensor(p.nh, p.slab, &p.out_norm_g);
    pack_tensor_into(
        &ot,
        &layout.tensors[layout.out_norm_tid],
        &mut codes,
        &mut alpha,
    );
    pack_tensor_into(
        &p.w_out,
        &layout.tensors[layout.w_out_tid],
        &mut codes,
        &mut alpha,
    );
    let bot = u16_tensor(VOCAB, p.slab, &p.b_out);
    pack_tensor_into(
        &bot,
        &layout.tensors[layout.b_out_tid],
        &mut codes,
        &mut alpha,
    );
    let mut state_bytes = Vec::new();
    if state != StateMatter::Fp32 {
        for hq in h_q_layers {
            state_bytes.extend_from_slice(hq);
        }
    }
    let state_words = super::pack::bytes_word::pack_bytes_le(&state_bytes);
    (
        PackedDeep {
            codes,
            alpha: super::pack::bytes_word::pack_bytes_le(&alpha),
            state: state_words,
        },
        layout,
    )
}

fn unpack_tensor(t: &mut WTensor, d: &TensorDesc, codes: &[u32], alpha: &[u8]) {
    let rl = row_len(t.rung, t.cols);
    for r in 0..t.rows {
        let src_words =
            &codes[d.code_word_off + r * d.row_words..d.code_word_off + (r + 1) * d.row_words];
        let bytes = super::pack::bytes_word::unpack_bytes_le(src_words, rl);
        t.codes[r * rl..(r + 1) * rl].copy_from_slice(&bytes);
        let a_base = d.alpha_byte_off + r * t.nslab;
        t.alpha[r * t.nslab..(r + 1) * t.nslab].copy_from_slice(&alpha[a_base..a_base + t.nslab]);
    }
}

fn read_u16_tensor(t: &WTensor) -> Vec<u16> {
    let mut out = Vec::with_capacity(t.cols);
    for j in 0..t.cols {
        out.push(u16::from_le_bytes([t.codes[2 * j], t.codes[2 * j + 1]]));
    }
    out
}

pub fn unpack_params(
    layout: &DeepLayout,
    codes: &[u32],
    alpha_words: &[u32],
    state: StateMatter,
    state_words: &[u32],
    template: &DeepParams,
) -> (DeepParams, Vec<Vec<u8>>) {
    let alpha = super::pack::bytes_word::unpack_bytes_le(alpha_words, layout.alpha_bytes);
    let mut p = template.clone();
    unpack_tensor(
        &mut p.embed,
        &layout.tensors[layout.embed_tid],
        codes,
        &alpha,
    );
    for (l, blk) in p.blocks.iter_mut().enumerate() {
        let ids = &layout.layer_tensors[l];
        let is_swa = layout.ssd && crate::model::deep_is_swa_layer(&*template, l);
        let is_patch = layout.ssd && crate::model::deep_is_patched_layer(&*template, l);
        if template.ssd {
            if is_swa {
                // SWA layer: read slots 9..12 back into the template's R0
                // tensors; the template clone carries the shapes.
                unpack_tensor(&mut blk.w_swa_q, &layout.tensors[ids[9]], codes, &alpha);
                unpack_tensor(&mut blk.w_swa_k, &layout.tensors[ids[10]], codes, &alpha);
                unpack_tensor(&mut blk.w_swa_v, &layout.tensors[ids[11]], codes, &alpha);
                unpack_tensor(&mut blk.w_swa_o, &layout.tensors[ids[12]], codes, &alpha);
                let mut bt = WTensor::new(1, p.nh, p.slab, Rung::R0);
                unpack_tensor(&mut bt, &layout.tensors[ids[5]], codes, &alpha);
                blk.b = read_u16_tensor(&bt);
                let mut nt = WTensor::new(1, p.nh, p.slab, Rung::R0);
                unpack_tensor(&mut nt, &layout.tensors[ids[6]], codes, &alpha);
                blk.norm_g = read_u16_tensor(&nt);
                continue;
            }
            unpack_tensor(&mut blk.w_ssd_b, &layout.tensors[ids[0]], codes, &alpha);
            unpack_tensor(&mut blk.w_ssd_c, &layout.tensors[ids[1]], codes, &alpha);
            unpack_tensor(&mut blk.w_ssd_x, &layout.tensors[ids[2]], codes, &alpha);
            unpack_tensor(&mut blk.w_ssd_a, &layout.tensors[ids[3]], codes, &alpha);
            // b_ssd_a slot 4: real 1·p R0 tensor — read the bias codes back
            // (same dequant path as b/norm_g/d_skip).
            let mut bat = WTensor::new(1, p.dstate, p.slab, Rung::R0);
            unpack_tensor(&mut bat, &layout.tensors[ids[4]], codes, &alpha);
            blk.b_ssd_a = read_u16_tensor(&bat);
            if blk.b_ssd_a.len() != p.dstate {
                // shape sanity preserved from the placeholder era
                panic!("unpack: b_ssd_a len {} != dstate {}", blk.b_ssd_a.len(), p.dstate);
            }
            let mut bt = WTensor::new(1, p.nh, p.slab, Rung::R0);
            unpack_tensor(&mut bt, &layout.tensors[ids[5]], codes, &alpha);
            blk.b = read_u16_tensor(&bt);
            let mut nt = WTensor::new(1, p.nh, p.slab, Rung::R0);
            unpack_tensor(&mut nt, &layout.tensors[ids[6]], codes, &alpha);
            blk.norm_g = read_u16_tensor(&nt);
            let mut dt = WTensor::new(1, p.nh, p.slab, Rung::R0);
            unpack_tensor(&mut dt, &layout.tensors[ids[7]], codes, &alpha);
            blk.d_skip = read_u16_tensor(&dt);
            // w_conv slot 8: n×4 always-R0 — read the tap codes back into the
            // template's n×4 R0 tensor.
            unpack_tensor(&mut blk.w_conv, &layout.tensors[ids[8]], codes, &alpha);
            // item-4 (patch): read slots 9..12 back on a patched layer (the
            // template clone carries the shapes: n×q, n×2n, n×n R0 tensors +
            // the 1·n d_0 u16 wire via the same read_u16_tensor path).
            if is_patch {
                unpack_tensor(&mut blk.w_patch, &layout.tensors[ids[9]], codes, &alpha);
                unpack_tensor(&mut blk.patch_d, &layout.tensors[ids[10]], codes, &alpha);
                unpack_tensor(&mut blk.patch_w_d, &layout.tensors[ids[11]], codes, &alpha);
                let mut d0 = WTensor::new(1, p.nh, p.slab, Rung::R0);
                unpack_tensor(&mut d0, &layout.tensors[ids[12]], codes, &alpha);
                blk.patch_d0 = read_u16_tensor(&d0);
            }
            continue;
        }
        unpack_tensor(&mut blk.w_in_c, &layout.tensors[ids[0]], codes, &alpha);
        unpack_tensor(&mut blk.w_in_g, &layout.tensors[ids[1]], codes, &alpha);
        if !layout.scan {
            unpack_tensor(&mut blk.w_rec_c, &layout.tensors[ids[2]], codes, &alpha);
            unpack_tensor(&mut blk.w_rec_g, &layout.tensors[ids[3]], codes, &alpha);
        }
        let mut bt = WTensor::new(1, p.nh, p.slab, Rung::R0);
        unpack_tensor(&mut bt, &layout.tensors[ids[4]], codes, &alpha);
        blk.b = read_u16_tensor(&bt);
        let mut nt = WTensor::new(1, p.nh, p.slab, Rung::R0);
        unpack_tensor(&mut nt, &layout.tensors[ids[5]], codes, &alpha);
        blk.norm_g = read_u16_tensor(&nt);
    }
    let mut ot = WTensor::new(1, p.nh, p.slab, Rung::R0);
    unpack_tensor(&mut ot, &layout.tensors[layout.out_norm_tid], codes, &alpha);
    p.out_norm_g = read_u16_tensor(&ot);
    unpack_tensor(
        &mut p.w_out,
        &layout.tensors[layout.w_out_tid],
        codes,
        &alpha,
    );
    let mut bot = WTensor::new(1, VOCAB, p.slab, Rung::R0);
    unpack_tensor(&mut bot, &layout.tensors[layout.b_out_tid], codes, &alpha);
    p.b_out = read_u16_tensor(&bot);
    // LAW (per-layer state wire, wave C): the wire is the CONCATENATION of
    // the per-layer wire payloads — each layer's wire length is derived from
    // ITS row (deep_layer_state_words) by the state rung's formula; the
    // mixed stack therefore has per-layer lengths. The reader walks the
    // cumulative base (the same offset law the engine mirrors).
    let total_wire: usize = if layout.ssd {
        (0..p.layers)
            .map(|l| {
                let row = crate::model::deep_layer_state_words(&p, l, p.swa_every);
                match state {
                    StateMatter::Fp32 => 0,
                    StateMatter::Fp16Sr => 2 * row,
                    StateMatter::Int8Sr => {
                        row + row.div_ceil(crate::state_matter::STATE_SLAB)
                    }
                }
            })
            .sum()
    } else {
        0
    };
    let state_bytes = super::pack::bytes_word::unpack_bytes_le(state_words, total_wire);
    let mut h_q_layers = Vec::with_capacity(p.layers);
    let mut cursor = 0usize;
    for l in 0..p.layers {
        if layout.ssd {
            let row = crate::model::deep_layer_state_words(&p, l, p.swa_every);
            let wire = match state {
                StateMatter::Fp32 => 0,
                StateMatter::Fp16Sr => 2 * row,
                StateMatter::Int8Sr => row + row.div_ceil(crate::state_matter::STATE_SLAB),
            };
            h_q_layers.push(state_bytes[cursor..cursor + wire].to_vec());
            cursor += wire;
        } else {
            h_q_layers.push(Vec::new());
        }
    }
    (p, h_q_layers)
}
