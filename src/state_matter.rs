//! State-side matter rungs (§4.1 row "State dtype"; §4.4 R_gate posture): fp32 storage
//! pre-gate, FP16+SR, int8+SR (per-channel slab alphas). The §4.4 G-SR rule holds: the state
//! writeback is ALWAYS the SR rule once the R_gate fired.
//!
//! Deviation D-alpha applies to the int8 state scale bytes too (e4m3 per-slab alpha, see
//! matter.rs doc).

use crate::u::{f16_to_f32, ChaCha8, fp8_e4m3_decode, fp8_e4m3_encode};

pub const STATE_SLAB: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateMatter {
    Fp32,
    Fp16Sr,
    Int8Sr,
}

/// State writeback (always SR, §4.4 G-SR): quantizes `h` at the state rung; returns
/// (bytes, rel_err) with rel_err = ‖h − deq‖/‖h‖ for the §4.4 e_state EMA (mandatory F3
/// accounting once state rung ≠ fp32).
pub fn state_writeback(h: &[f32], matter: StateMatter, rng: &mut ChaCha8) -> (Vec<u8>, f32) {
    match matter {
        StateMatter::Fp32 => (Vec::new(), 0.0),
        StateMatter::Fp16Sr => {
            let mut err2 = 0.0f64;
            let mut norm2 = 0.0f64;
            let mut bytes = Vec::with_capacity(2 * h.len());
            for &v in h {
                let code = crate::u::sr_f16_code(v, rng);
                bytes.extend_from_slice(&code.to_le_bytes());
                let d = f16_to_f32(code);
                err2 += ((v - d) * (v - d)) as f64;
                norm2 += (v * v) as f64;
            }
            let rel = if norm2 > 0.0 { (err2.sqrt() / norm2.sqrt()) as f32 } else { 0.0 };
            (bytes, rel)
        }
        StateMatter::Int8Sr => {
            let n = h.len();
            let nslab = (n + STATE_SLAB - 1) / STATE_SLAB;
            let mut codes = vec![0i8; n];
            let mut alphas = vec![0u8; nslab];
            let mut err2 = 0.0f64;
            let mut norm2 = 0.0f64;
            for s in 0..nslab {
                let lo = s * STATE_SLAB;
                let hi = ((s + 1) * STATE_SLAB).min(n);
                let mut mx = 0.0f32;
                for v in &h[lo..hi] {
                    mx = mx.max(v.abs());
                }
                let a = fp8_e4m3_encode(mx / 127.0);
                let af = fp8_e4m3_decode(a);
                alphas[s] = a;
                for k in lo..hi {
                    let c = if af == 0.0 {
                        0i8
                    } else {
                        let q = h[k] as f64 / af as f64;
                        let nn = q.floor();
                        let frac = ((q - nn).max(0.0).min(0.999_999_9)) as f32;
                        let up = (rng.next_f01() < frac) as i32;
                        (((nn as i32) + up).clamp(-127, 127)) as i8
                    };
                    let dv = af * (c as f32);
                    err2 += ((h[k] - dv) * (h[k] - dv)) as f64;
                    norm2 += (h[k] * h[k]) as f64;
                    codes[k] = c;
                }
            }
            let mut bytes = Vec::with_capacity(n + nslab);
            for c in codes {
                bytes.push(c as u8);
            }
            bytes.extend_from_slice(&alphas);
            let rel = if norm2 > 0.0 { (err2.sqrt() / norm2.sqrt()) as f32 } else { 0.0 };
            (bytes, rel)
        }
    }
}

/// Decode a state_writeback buffer back into fp32 (exact read, §4.2).
pub fn state_dequant(bytes: &[u8], n: usize, matter: StateMatter, out: &mut [f32]) {
    match matter {
        StateMatter::Fp32 => {}
        StateMatter::Fp16Sr => {
            for i in 0..n {
                let code = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                out[i] = f16_to_f32(code);
            }
        }
        StateMatter::Int8Sr => {
            for i in 0..n {
                let af = fp8_e4m3_decode(bytes[n + i / STATE_SLAB]);
                out[i] = af * (bytes[i] as i8 as f32);
            }
        }
    }
}

#[allow(dead_code)]
mod _doc {
    fn _t(_: crate::matter::WritebackRule) {}
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::u::ChaCha8;

    #[test]
    fn state_fp16_sr_roundtrip_close() {
        let mut rng = ChaCha8::from_u64_seed(31);
        let n = 512;
        let h: Vec<f32> = (0..n).map(|i| ((i % 37) as f32 - 18.0) * 0.03).collect();
        let (bytes, rel) = state_writeback(&h, StateMatter::Fp16Sr, &mut rng);
        assert_eq!(bytes.len(), 2 * n);
        assert!(rel < 0.001, "rel={rel}");
        let mut back = vec![0.0f32; n];
        state_dequant(&bytes, n, StateMatter::Fp16Sr, &mut back);
        for i in (0..n).step_by(7) {
            assert!((back[i] - h[i]).abs() < 0.002);
        }
    }

    #[test]
    fn state_int8_sr_roundtrip_bounded() {
        let mut rng = ChaCha8::from_u64_seed(41);
        let n = 512;
        let h: Vec<f32> = (0..n).map(|i| (((i * 13) % 101) as f32 - 50.0) * 0.02).collect();
        let (bytes, rel) = state_writeback(&h, StateMatter::Int8Sr, &mut rng);
        assert_eq!(bytes.len(), n + (n + STATE_SLAB - 1) / STATE_SLAB);
        // per-slab relative error is bounded by ~1.5/127 · √(spread/mean²); with a wide-mix
        // fixture the mixed-lattice error sits near 1.2% — the e_state gate bound is 5%.
        assert!(rel < 0.02, "rel={rel}");
        let mut back = vec![0.0f32; n];
        state_dequant(&bytes, n, StateMatter::Int8Sr, &mut back);
        for i in (0..n).step_by(11) {
            assert!((back[i] - h[i]).abs() < 0.02);
        }
    }

    #[test]
    fn state_zero_vector_zeroes_out() {
        let mut rng = ChaCha8::from_u64_seed(43);
        let h = vec![0.0f32; 256];
        let (bytes, rel) = state_writeback(&h, StateMatter::Fp16Sr, &mut rng);
        assert_eq!(rel, 0.0);
        assert!(bytes.iter().all(|&b| b == 0));
    }
}
