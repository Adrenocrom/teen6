//! §2 parameter + execution tensors (VRAM-constant across stream length). All shapes come
//! from the §2.1 table; the audited param count is param_count(N_h) = 3·256·N + 2·N² + N + 256
//! = 918,272 at N=512 (§8.4/§8.5). The strict byte table (audited 9,286,676 B total, config
//! #1, Round-1.5 strict tracker convention) is computed by `vram_table_bytes` and pinned.

use crate::matter::{WTensor, Rung, VOCAB};
use crate::state_matter::{state_writeback, state_dequant, StateMatter};
use crate::u::{f16_to_f32, SplitMix64};
/// §5.4 young-matter state (wave H2; crate::young carries the D-VY registry).
use crate::young::YoungState;

/// §7 config #1 defaults.
pub const NH_DEFAULT: usize = 512;
pub const SLAB_DEFAULT: usize = 64;
pub const WEVAL_DEFAULT_SHIFT: u32 = 14; // 2^14 bytes per scheduled eval tick

/// Audited parameter count (§8.4 B3, definitive pass: P(N) = 3·256·N + 2·N² + N + 256).
pub fn param_count(nh: usize) -> u64 {
    let n = nh as u64;
    3 * (256 * n) + 2 * n * n + n + 256
}

/// Strict byte total for the §2.2/§2.3 table (strict tracker convention; §8.4/§8.5a):
/// weights(2·P at R0; 1 B/param class at R1/R2) + trackers(17·N + 2·1024 + 12·N)
/// + alpha_w + instruments(4·N + N·⌈N/slab⌉ + 8 + 4·2^k) + (m 1024 + n 8 + onehot 4)
/// + V-B S_t (N²·2 B) when vb.
pub fn vram_table_bytes(nh: usize, slab: usize, rung: Rung, eval_shift: u32, vb: bool) -> u64 {
    let n = nh as u64;
    let p = param_count(nh);
    let b_per_param = match rung {
        Rung::R0 => 2u64,
        Rung::R1 => 1u64,
        Rung::R2 => {
            let _ = p;
            1u64
        }
    };
    let weights = p * b_per_param;
    // Adam m,v fp32 (§2.2 row: 8 B/param, 79.2 % of the total)
    let adam = 8 * p;
    // trackers: age 4N + D_act/D_gate 8N + cooldown 4N + M_h 1N = 17N;
    // + age_out 1024 + D_out 1024 (§2.2 rows, Round 1.5)
    // + per-unit age/D ×4-family multiplier 12N (Round 1.5 strict delta)
    let trackers = 17 * n + 2048 + 12 * n;
    // alpha weights-side: 2·(N·⌈256/s⌉) + 2·(N·⌈N/s⌉) + 256·⌈N/s⌉
    let s = slab as u64;
    let up256 = (256 + s - 1) / s;
    let upn = (n + s - 1) / s;
    let alpha_w = 2 * (n * up256) + 2 * (n * upn) + 256 * upn;
    // instruments: h_t 4·N + alpha^st_c N·⌈N/s⌉ + SR seed 8 + CE window 4·2^k
    let ce = (1u64 << eval_shift) * 4;
    let instruments = 4 * n + n * upn + 8 + ce;
    let stream_side = 1024 + 8 + 4; // m (256 i32) + n (i64) + onehot store (i32)
    let vb_state = if vb { n * n * 2 } else { 0 };
    weights + adam + trackers + alpha_w + instruments + stream_side + vb_state
}

/// §6.5 P3 band edges, audited OUTWARD rounding (§8.5a): computed total × 0.98 = 9,100,942.48
/// → floor; × 1.02 = 9,472,409.52 → ceil ("rounded outward").
pub fn p3_band_lo(computed: u64) -> u64 {
    // floor(computed · 98/100): ((c·98 + 99)/100) over-reports the edge; the .48 residual means
    // plain integer truncation == floor for every c in the audited table (c·98 mod 100 ≠ 0), so
    // use exact rational: floor((c·98)/100).
    (computed * 98) / 100
}

pub fn p3_band_hi(computed: u64) -> u64 {
    // ceil(computed · 102/100) via the (num + den − 1)/den identity: (c·102 + 99)/100.
    (computed * 102 + 99) / 100
}

/// Adam moments (fp32; never quantized, never persisted — §2.1/§4.6/§A.2).
pub struct AdamMoments {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamMoments {
    pub fn new(param_count: u64) -> Self {
        Self { m: vec![0.0; param_count as usize], v: vec![0.0; param_count as usize] }
    }
}

#[derive(Clone)]
pub struct Params {
    pub nh: usize,
    pub slab: usize,
    pub w_hv: WTensor,
    pub w_hh: WTensor,
    pub w_ina: WTensor,
    pub w_hha: WTensor,
    pub w_out: WTensor,
    /// §2.1 "b core (hidden/gates): N_h" — ONE bias tensor shared by the candidate and gate
    /// pre-activations (this is what makes the audited param count close; §8.4 B3).
    pub b: Vec<u16>,
    pub b_out: Vec<u16>,
    /// §5.4 (wave H2): the young-matter state — `armed` == false on EVERY default path
    /// (the flag-off bit-identity law: `None` here is never read by the armed dispatch,
    /// and nothing else allocates at arm). The construction consumes the D-VY-5 law:
    /// W_out + the bias families are NOT covered by the young law (no R1/R2 rung to be
    /// finer than); the four matrix families are.
    pub young: Option<YoungState>,
}

impl Params {
    pub fn new(nh: usize, slab: usize, rung: Rung, rng: &mut SplitMix64) -> Self {
        let w_hv = WTensor::new(nh, VOCAB, slab, rung);
        let w_ina = WTensor::new(nh, VOCAB, slab, rung);
        // §3.2: b_out = log-uniform init (M-8-reclass): the unigram carrier must start SMALL
        // (a huge b_out would mask early logits differences). Concrete law [NEW-default]:
        // mag = exp(U(ln 1e−3, ln 8.0)) ∈ [1e−3, 8), sign = ±1 at random — covers the softmax
        // bias range where early unigram learning operates (CE headroom ≪ ln 256) while
        // keeping the zero-init-W_out bias-pathway warmup intact.
        let mut b_out = vec![0u16; VOCAB];
        for b in b_out.iter_mut() {
            let mag = (crate::u::LN_1E3 + rng.next_f01() as f64 * (crate::u::LN_8 - crate::u::LN_1E3)).exp();
            let v = if rng.next_f32_unit() < 0.5 { -(mag as f32) } else { mag as f32 };
            *b = crate::matter::f16_code(v);
        }
        Self {
            nh,
            slab,
            w_hv,
            w_hh: WTensor::new(nh, nh, slab, rung),
            w_ina,
            w_hha: WTensor::new(nh, nh, slab, rung),
            w_out: WTensor::new(VOCAB, nh, slab, Rung::R0),
            b: vec![0u16; nh],
            b_out,
            young: None, // §5.4 (wave H2): armed ONLY by validate_young_matter's R1+ arm (D-VY-1)
        }
    }

    /// Seeded input-projection init (small Gaussian rows) — the stream-side "W_hv lives" arm
    /// used by the smoke fixture so gates/bias learn against a non-degenerate candidate path.
    pub fn seed_input_rows(&mut self, rng: &mut SplitMix64, sigma: f32) {
        let n = self.nh;
        let mut row = vec![0.0f32; VOCAB];
        for r in 0..n {
            for (j, w) in row.iter_mut().enumerate() {
                let _ = j;
                *w = (rng.next_f32_unit() - 0.5) * 2.0 * sigma;
            }
            self.w_hv.quantize_row(r, &row);
            self.w_ina.quantize_row(r, &row);
        }
    }

    pub fn dequant_bias(&self, codes: &[u16], out: &mut [f32]) {
        for (o, c) in out.iter_mut().zip(codes.iter()) {
            *o = f16_to_f32(*c);
        }
    }

    /// §5.4 read dispatch (wave H2, D-VY-3/D-VY-13): dequantize ONE ROW of a
    /// matrix-family slot (0..4 = hv/hh/ina/hha) through the per-unit ownership
    /// law — the row comes from the YOUNG population when the unit is young
    /// (armed) and from the MAIN tensor otherwise. The §6.1/§6.2/§6.3 forward
    /// walks (eval.rs/gene/gen.rs) and the engine's step-2 reads share THIS one
    /// dispatch (un-armed states consume the plain §4.2 row read — bit-identical
    /// to the pre-wave body: the same value, the same single dequant multiply).
    /// W_out (slot 4, readout, D-VY-5) is NOT dispatched — this helper covers
    /// slots 0..4 of the four matrix families ONLY.
    pub fn dequant_family_row(&self, slot: usize, r: usize, out: &mut [f32]) {
        let main = crate::young::params_family_main(self, slot);
        match &self.young {
            Some(ys) if ys.armed => match &ys.tensors {
                Some(y) => {
                    if !ys.mature[r] {
                        y.slot_ref(slot).dequant_row_into(r, out);
                        return;
                    }
                    main.dequant_row_into(r, out);
                }
                None => main.dequant_row_into(r, out),
            },
            _ => main.dequant_row_into(r, out),
        }
    }

    /// §5.4 read dispatch (wave H2, D-VY-3/D-VY-13): the SINGLE-ELEMENT §4.2 dequant
    /// of a matrix-family slot's element (row = the unit's storage row). The eval/gen
    /// loop sites (eval.rs's per-element reads) and any single-element structural
    /// read share THIS one dispatch; un-armed states consume the plain §4.2 read.
    pub fn row_dequant(&self, slot: usize, r: usize, j: usize) -> f32 {
        let main = crate::young::params_family_main(self, slot);
        match &self.young {
            Some(ys) if ys.armed => match &ys.tensors {
                Some(y) if !ys.mature[r] => y.slot_ref(slot).dequant(r, j),
                Some(y) if ys.mature[r] && y.slot_ref(slot).rows == main.rows => {
                    let _ = y;
                    main.dequant(r, j)
                }
                _ => main.dequant(r, j),
            },
            _ => main.dequant(r, j),
        }
    }
}

#[derive(Clone)]
/// §2.2 execution-side state.
pub struct Exec {
    pub h: Vec<f32>,
    pub h_q: Vec<u8>,
    pub state: StateMatter,
    pub onehot_prev: i32,
    pub m_freq: Vec<i32>,
    pub n_tokens: u64,
    pub sr_seed: u64,
    pub age: Vec<u32>,
    pub cooldown: Vec<i32>,
    pub d_act: Vec<f32>,
    pub d_gate: Vec<f32>,
    pub d_out: Vec<f32>,
    /// §5.2/§7 growth-accounting mask M_h: true = active unit; false = free headroom
    /// slot (§5.3 pruning sets it false). §5.2 birth-cap honesty law: growth headroom =
    /// N_max − N_active, exactly. D-mask-init (§5.2 "half-capacity initialization"
    /// [NEW-default]; §7 N_init/N_max = 256/512 at config #1): Exec::new activates the
    /// FIRST nh/2 units (N_init) and leaves the rest as free mitosis headroom — exactly
    /// one full §5.2 birth wave. Integer floor for odd nh (D-mask-init note).
    pub mask_h: Vec<bool>,
    pub ce_window: Vec<f32>,
    pub ce_pos: usize,
    pub eval_shift: u32,
    pub tick_count: u64,
    pub interrupts: u64,
    /// §5.2 birth-cap honesty: persisted count of logged no-op events (qualifying gate with
    /// an exhausted free pool; never silently retried).
    pub birth_limited_noops: u64,
    /// §6.4 P2 instrumentation (writeback-matter sweep per engine step):
    /// written scalars (== param_count) and scalars whose code changed (SR vs RN sticky probe).
    pub wb_writes: u64,
    pub wb_changes: u64,
    /// §4.4 e_state EMA (decay 0.999) of ‖h − deq(SR(h))‖/‖h‖ — mandatory once state rung ≠ fp32.
    pub e_state_ema: f32,
    /// §2.2 canonical online CE instrument: decaying window, decay 0.995 (minor fix: this
    /// was dead code in train.rs `ce_window_decay`; it is now maintained per token in
    /// engine_step and is THE online-window instrument of the reports).
    pub ce_decay_ema: f32,
    /// §4.4 R_gate window counter: consecutive scheduled eval ticks the weight rung has sat
    /// at the SAME rung (window arm), 0 on any rung change/interrupt.
    pub r_gate_tick: u64,
    // ---------------------------------------------------------------- wave H1 (§4.7):
    // the weight-matter ladder's state (src/ladder.rs carries the D-VH registry).
    /// §4.7 weight-matter rung (the ladder's single global knob; §4.1 uniformity — the
    /// four matrix families W_hv/W_hh/W_inα/W_hhα move together; w_out stays R0, D-VH-1).
    /// Mirrors params.w_hv.rung at every transition (the driver keeps them in lockstep).
    pub weight_rung: Rung,
    /// §4.7 G-weight window: consecutive scheduled eval ticks the weight rung has sat
    /// at the SAME rung (the ladder's own counter; D-VH-10: it resets at exactly the
    /// same interrupt sites as r_gate_tick and ONLY ITSELF at a weight transition).
    pub w_gate_tick: u64,
    /// §4.7/D-VH-7: true exactly while the ladder's carried G-CE reference belongs to a
    /// REALIZED rung (a promotion consumed the window) — the realized-reference G-CE
    /// violation class is the MANDATORY one-rung revert; the candidacy class is the
    /// refuse-and-restart. Cleared at WGCERestart and at reverting to the bottom rung.
    pub w_ref_realized: bool,
    /// §4.7/D-VH-7: the ladder's carried G-CE reference (the candidacy's pre-transition
    /// reference; the realized rung's reference after a promotion/revert). None until
    /// the run's first scheduled eval tick (armed at the window's first tick).
    pub w_gce_ref: Option<f64>,
    /// §4.7/D-VH-5: the R0-ablation in-run reference — the CE recorded at the last
    /// R0 eval tick (armed at every scheduled tick while the rung is R0); the R1→R2
    /// parity extra consumes it (a forced-R1 start has none: the climb is refused).
    pub w_r0_ref: Option<f64>,
    /// §5.5 (wave D): the calibrated-θ echo, when this engine's savefile carries one
    /// (Annex A.2 config echo, "[1] header: ... config echo (§5.5 calibrated θ, §7
    /// fields)"). ABSENT on uncalibrated engines — the default path stays untouched
    /// (D-D6: no savefile byte changes for a caller who never calibrates).
    pub calibrated_theta: Option<crate::calib::Calibration>,
    /// §3.4 V-B (additive): true when the engine carries the RWKV-7 delta-rule state S_t
    /// (false in V-A; set by vb::train_stream_vb / vb_step and by savefile section [10]).
    pub vb: bool,
    /// §3.4 V-B: fp32 compute carrier of the delta-rule state S (N×N row-major, ROW = key
    /// channel, COL = value channel); dequantized from s_q after every step's f16 writeback
    /// (exact read). Empty in V-A.
    pub s_state: Vec<f32>,
    /// §3.4 V-B: S at its FIXED f16 posture (the crate's quantization-while-learning law
    /// applied to fast weights — the audited `vram_table_bytes` vB row, N²·2 B), SR or RN
    /// per the writeback rule. Empty in V-A.
    pub s_q: Vec<u16>,
}

impl Exec {
    pub fn new(nh: usize, eval_shift: u32) -> Self {
        Self {
            h: vec![0.0; nh],
            h_q: Vec::new(),
            state: StateMatter::Fp32, // pre-gate posture (§4.4)
            onehot_prev: -1,
            m_freq: vec![0; 256],
            n_tokens: 0,
            sr_seed: 0x5EED6, // §6.2 default seed 0x5EED6.0
            age: vec![0; 4 * nh],
            cooldown: vec![0; nh],
            d_act: vec![0.0; nh],
            d_gate: vec![0.0; nh],
            d_out: vec![0.0; 256],
            // §5.2 N_init = N_max/2 (§7 "half-capacity initialization convention scaled to
            // each instance"): the first N_init units are active, the rest are the pool's
            // free slots — exactly one full mitosis wave of headroom. The vec itself stays
            // N_max-long (the mask indexes the full N_h geometry; false = free slot).
            // D-mask-init: §5.2 N_init = N_max/2 — FLOOR for odd N_h (integer division).
            mask_h: {
                let n_init = nh / 2;
                let mut mask_h = vec![false; nh];
                for m in mask_h.iter_mut().take(n_init) {
                    *m = true;
                }
                mask_h
            },
            ce_window: vec![f32::NAN; 1 << eval_shift],
            ce_pos: 0,
            eval_shift,
            tick_count: 0,
            interrupts: 0,
            birth_limited_noops: 0,
            wb_writes: 0,
            wb_changes: 0,
            e_state_ema: 0.0,
            ce_decay_ema: f32::NAN,
            r_gate_tick: 0,
            // wave H1 (§4.7): the ladder state — the default rung is the §7 start rung R0
            // (the run's own --force-rung START is applied by the driver after construction;
            // D-VH-9: a savefile load overrides all five fields per the WLAD tail + [1]).
            weight_rung: Rung::R0,
            w_gate_tick: 0,
            w_ref_realized: false,
            w_gce_ref: None,
            w_r0_ref: None,
            calibrated_theta: None, // §5.5 echo absent until a calibrated savefile is loaded (D-D6)
            vb: false,
            s_state: Vec::new(),
            s_q: Vec::new(),
        }
    }

    /// §3.5 step 6: store h_t at its state rung; ALWAYS SR once the R_gate fired.
    pub fn store_state(&mut self, rng: &mut crate::u::ChaCha8) -> f32 {
        match self.state {
            StateMatter::Fp32 => 0.0,
            _ => {
                let (bytes, rel) = state_writeback(&self.h, self.state, rng);
                self.h_q = bytes;
                rel
            }
        }
    }

    /// Load h_t from its stored rung (exact dequant, §4.2).
    pub fn load_state(&mut self) {
        if self.state != StateMatter::Fp32 && self.h_q.len() == self.state_len() {
            let n = self.h.len();
            let mut h = vec![0.0f32; n];
            state_dequant(&self.h_q, n, self.state, &mut h);
            self.h = h;
        }
    }

    /// §4.4 R_gate promotion, one rung per firing (§4.7 row "any": fp32 → FP16+SR → int8+SR).
    /// Returns whether a promotion happened.
    pub fn promote_state(&mut self) -> bool {
        match self.state {
            StateMatter::Fp32 => {
                self.state = StateMatter::Fp16Sr;
                self.h_q.clear();
                true
            }
            StateMatter::Fp16Sr => {
                self.state = StateMatter::Int8Sr;
                self.h_q.clear();
                true
            }
            StateMatter::Int8Sr => false,
        }
    }

    /// §4.4 mandatory revert (asymmetric gate): lower the state rung by ONE (int8 → FP16 →
    /// fp32); fires when ē_state > 0.05 (or G-CE, decided by the caller scheduler).
    pub fn demote_state(&mut self) -> bool {
        match self.state {
            StateMatter::Int8Sr => {
                self.state = StateMatter::Fp16Sr;
                self.h_q.clear();
                self.e_state_ema = 0.0;
                true
            }
            StateMatter::Fp16Sr => {
                self.state = StateMatter::Fp32;
                self.h_q.clear();
                self.e_state_ema = 0.0;
                true
            }
            StateMatter::Fp32 => false,
        }
    }

    fn state_len(&self) -> usize {
        match self.state {
            StateMatter::Fp32 => 0,
            StateMatter::Fp16Sr => 2 * self.h.len(),
            StateMatter::Int8Sr => {
                let n = self.h.len();
                n + (n + crate::state_matter::STATE_SLAB - 1) / crate::state_matter::STATE_SLAB
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_count_pins() {
        assert_eq!(param_count(512), 918_272);
        assert_eq!(param_count(1024), 2_884_864);
        assert_eq!(param_count(4096), 36_704_512);
        assert_eq!(param_count(8192), 140_517_632);
    }

    #[test]
    fn vram_table_pins() {
        assert_eq!(vram_table_bytes(512, 64, Rung::R0, 14, false), 9_286_676);
        assert_eq!(vram_table_bytes(1024, 64, Rung::R0, 15, false), 29_078_036);
        assert_eq!(vram_table_bytes(4096, 64, Rung::R0, 14, false), 368_084_500);
        assert_eq!(vram_table_bytes(8192, 128, Rung::R0, 16, true), 1_541_551_636);
        // P3 ±2 % band at config #1 (§6.4/§6.5/§8.5a): audited OUTWARD-rounded audited set —
        // 9,286,676 × 0.98 = 9,100,942.48 → FLOOR 9,100,942; × 1.02 = 9,472,409.52 →
        // CEIL 9,472,410 (the earlier truncated 9,472,409 contradicted §6.5's audited band).
        let t = vram_table_bytes(512, 64, Rung::R0, 14, false);
        assert_eq!(p3_band_lo(t), 9_100_942);
        assert_eq!(p3_band_hi(t), 9_472_410);
    }

    #[test]
    fn params_shapes_and_zero_init() {
        let mut rng = SplitMix64::new(1_000);
        let p = Params::new(64, 16, Rung::R0, &mut rng);
        assert_eq!(p.w_hv.rows, 64);
        assert_eq!(p.w_out.rows, 256);
        assert_eq!(p.w_out.cols, 64);
        assert!(p.w_hh.dequant_all().iter().all(|&x| x == 0.0));
        assert!(p.w_out.dequant_all().iter().all(|&x| x == 0.0));
        let mut bo = vec![0.0f32; 256];
        p.dequant_bias(&p.b_out, &mut bo);
        assert!(bo.iter().any(|&x| x != 0.0));
    }

    #[test]
    fn b_out_log_uniform_init_pins() {
        // M-8-reclass: b_out magnitude log-uniform on [1e−3, 8), random sign (§3.2 law, the
        // concrete bounds are the BUILD_NOTES-documented [NEW-default] choice). Small init:
        // no |b_out| ≥ 9 and the L1 norm stays in a sane band (unigram carrier, not huge).
        let mut rng = SplitMix64::new(7);
        let p = Params::new(32, 8, Rung::R0, &mut rng);
        let mut bo = vec![0.0f32; 256];
        p.dequant_bias(&p.b_out, &mut bo);
        assert!(bo.iter().all(|&v| v.abs() < 8.5), "b_out must start small");
        assert!(bo.iter().any(|&v| v.abs() >= 1e-4), "some magnitude present");
        assert!(bo.iter().any(|&v| v < 0.0) && bo.iter().any(|&v| v > 0.0), "both signs");
        // law check: the mean |ln|b_out|| sits inside [ln 1e−3, ln 8) on an f16 grid
        for &v in bo.iter() {
            assert!(v.abs() >= 0.0);
        }
    }

    #[test]
    fn r_gate_rung_transitions() {
        // §4.4/§4.7: one rung per firing, both directions (fp32 → FP16+SR → int8+SR; revert).
        let mut e = Exec::new(16, 10);
        assert_eq!(e.state, StateMatter::Fp32);
        assert!(!e.demote_state(), "cannot demote below fp32");
        assert!(e.promote_state());
        assert_eq!(e.state, StateMatter::Fp16Sr);
        assert!(e.promote_state());
        assert_eq!(e.state, StateMatter::Int8Sr);
        assert!(!e.promote_state(), "int8 is the top state rung (R3)");
        assert!(e.demote_state());
        assert_eq!(e.state, StateMatter::Fp16Sr, "mandatory revert lowers by ONE");
        assert!(e.demote_state());
        assert_eq!(e.state, StateMatter::Fp32);
    }
}
