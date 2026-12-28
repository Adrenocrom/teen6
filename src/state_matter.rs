use crate::u::{f16_to_f32, fp8_e4m3_decode};

pub const STATE_SLAB: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateMatter {
    Fp32,
    Fp16Sr,
    Int8Sr,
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
