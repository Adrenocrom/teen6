//! TEMPORARY wave-A probe (to be deleted before commit; the shipped pins live in src/train.rs).

#[test]
fn probe_wava_d_act_lifecycle() {
    use teen6::engine::{engine_step, structural_tick, TEVO, TWARM};
    use teen6::matter::{Rung, WritebackRule};
    use teen6::model::{AdamMoments, Exec, Params, param_count};
    use teen6::train::{TrainCfg, train_stream};
    use teen6::u::{ChaCha8, SplitMix64};
    use teen6::vbytes::{periodic_fixture, synthetic_fixture};

    let nh = 12usize;
    let base = TrainCfg {
        nh,
        slab: 4,
        rung: Rung::R0,
        eval_shift: 7,
        state_rung_auto: false,
        .. teen6::train::TrainCfg::default()
    };
    let held = periodic_fixture(2048, b"abc");

    let mut period = periodic_fixture(8192, b"abcabx");
    // mixed corpus: 2 KiB periodic blocks + 256 B random blocks (real conflict)
    let mut mixed = Vec::new();
    let rnd = synthetic_fixture(8192, 0xBEEF);
    for i in 0..4 {
        mixed.extend_from_slice(&periodic_fixture(2048, b"abcabx"));
        let s = (i * 256) % 7936;
        mixed.extend_from_slice(&rnd[s..s + 256]);
    }
    period.truncate(8192);
    mixed.truncate(8192);

    for (name, corpus) in [("periodic", &period), ("mixed", &mixed)] {
        for tok in [4096usize, 8192, 16384, 32768, 65536, 131072] {
            let cfg2 = TrainCfg { max_tokens: tok as u64, ..base.clone() };
            let (_r, _p, e) = train_stream(&cfg2, corpus, &held, true);
            let maxa = e.d_act.iter().cloned().fold(0.0f32, f32::max);
            let maxg = e.d_gate.iter().cloned().fold(0.0f32, f32::max);
            eprintln!("probe[{name}] tok={tok}: max d_act={maxa:.6} max d_gate={maxg:.6}");
        }
    }

    // ---- continuation probe: prefix 4096 (real), then learning-strum + event cadence at θ = 0.05
    let corpus = mixed.clone();
    let cfgp = TrainCfg { max_tokens: 4096, ..base.clone() };
    let (rep, mut params, mut exec) = train_stream(&cfgp, &corpus, &held, true);
    let maxp = exec.d_act.iter().cloned().fold(0.0f32, f32::max);
    eprintln!("probe-continue: prefix 4096 births={} prunes={} noops={} max d_act={maxp:.6}", rep.births, rep.prunes, rep.birth_limited_noops);
    let mut sm = SplitMix64::new(cfgp.seed);
    let mut adam = AdamMoments::new(param_count(nh));
    let step_rng = &mut ChaCha8::from_u64_seed(cfgp.seed ^ 0x5A5A_5A5A_5A5A_5A5A);
    let struct_salt = sm.next();
    let theta_split = 0.05f32;
    let theta_prune = cfgp.theta_prune;
    let mut born_at = None;
    for t in 4096..TWARM as usize {
        let _ = engine_step(&mut params, &mut exec, &mut adam, WritebackRule::SR, true, cfgp.eta_core, cfgp.eta_out_factor, corpus[t % corpus.len()], corpus[(t + 1) % corpus.len()], t as u64 + 1, step_rng);
        if (t + 1) % TEVO as usize == 0 {
            let _ = structural_tick(&mut params, &mut exec, theta_split, theta_prune, (t + 1) as u64, struct_salt, step_rng);
        }
    }
    eprintln!("probe-continue: at t_warm max d_act={:.6} n_active={}", exec.d_act.iter().cloned().fold(0.0f32, f32::max), exec.mask_h.iter().filter(|&&m| m).count());
    // strum+event cadence: 320 tokens learning per event (sampling ~2 real ticks)
    let mut tick = TWARM as u64 / TEVO as u64;
    for k in 0.. {
        for t in 0..320 {
            let tt = TWARM as usize + k * 320 + t;
            let _ = engine_step(&mut params, &mut exec, &mut adam, WritebackRule::SR, true, cfgp.eta_core, cfgp.eta_out_factor, corpus[tt % corpus.len()], corpus[(tt + 1) % corpus.len()], tt as u64 + 1, step_rng);
        }
        tick += 1;
        let (b, p_) = structural_tick(&mut params, &mut exec, theta_split, theta_prune, tick * TEVO, struct_salt, step_rng);
        let maxa = exec.d_act.iter().cloned().fold(0.0f32, f32::max);
        let maxage = (0..nh).map(|c| exec.age[c * 4]).fold(0u32, u32::max);
        if b > 0 || p_ > 0 || k % 400 == 0 {
            eprintln!("probe-continue: event k={k} tick={tick} births={b} prunes={p_} max d_act={maxa:.6} max age={maxage} n_active={}", exec.mask_h.iter().filter(|&&m| m).count());
        }
        if b > 0 {
            born_at = Some((k, tick));
            break;
        }
        if k > 30000 {
            break;
        }
    }
    eprintln!("probe-continue: born_at = {born_at:?}");
    assert!(born_at.is_some(), "probe result");
}
