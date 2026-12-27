use crate::u::{f16_to_f32, ChaCha8, fp8_e4m3_decode, fp8_e4m3_encode};

pub const STATE_SLAB: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateMatter {
    Fp32,
    Fp16Sr,
    Int8Sr,
}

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
                let mut a = fp8_e4m3_encode(mx / 127.0);
                // Positive-underflow floor: e4m3's smallest subnormal is 2⁻⁹, so
                // mx/127 below 2⁻¹⁰ (mx ≲ 0.124) would otherwise encode to zero and
                // erase an ordinary early-training state slab. Keep true zero slabs
                // at alpha=0 (and draw-free); lift only nonzero slabs to 0x01.
                if a == 0 && mx > 0.0 {
                    a = 0x01;
                }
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
