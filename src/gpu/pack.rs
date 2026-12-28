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
