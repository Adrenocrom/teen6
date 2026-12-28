pub const STATE_SLAB: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateMatter {
    Fp32,
    Fp16Sr,
    Int8Sr,
}
