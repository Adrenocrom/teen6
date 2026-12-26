pub fn h1_unigram(data: &[u8]) -> f64 {
    let mut c = vec![0u64; 256];
    for &b in data {
        c[b as usize] += 1;
    }
    let n = data.len() as f64;
    if n == 0.0 {
        return f64::NAN;
    }
    let mut h = 0.0;
    for &v in c.iter() {
        if v > 0 {
            let p = v as f64 / n;
            h -= p * p.ln();
        }
    }
    h
}

pub fn h2_bigram(data: &[u8]) -> f64 {
    if data.len() < 2 {
        return f64::NAN;
    }
    let mut c = vec![0u64; 65536];
    for w in data.windows(2) {
        c[(w[0] as usize) * 256 + (w[1] as usize)] += 1;
    }
    let n = (data.len() - 1) as f64;
    let mut h = 0.0f64;
    for &v in c.iter() {
        if v > 0 {
            let p = v as f64 / n;
            h -= p * p.ln();
        }
    }
    h
}

pub fn periodic_fixture(len: usize, motif: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        out.extend_from_slice(motif);
    }
    out.truncate(len);
    out
}

