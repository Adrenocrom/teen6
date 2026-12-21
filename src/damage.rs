//! §6.3 damage/repair harness (4 damage classes; spike + τ_rec with learning on vs off).
//! Run as a dedicated seeded benchmark: damage → immediate CE spike (256-token mean) →
//! recovery time constant τ_rec = tokens until window CE ≤ pre + 0.05 nats, capped 2^17.

use crate::engine::engine_step;
use crate::gates::{damage_class_apply, DamageClass};
use crate::matter::WritebackRule;
use crate::model::{AdamMoments, Exec, Params};
use crate::train::TrainCfg;
use crate::u::{ChaCha8, SplitMix64};

pub struct DamageResult {
    pub class: DamageClass,
    pub p_pct: u32,
    pub spike: f32,
    pub tau_rec: Option<u64>, // None = capped horizon reached without recovery
    pub learning_on: bool,
}

/// One damage event + measurement window (learning on/off; pre-damage CE supplied).
pub fn damage_repair_once(
    cfg: &TrainCfg,
    params: &mut Params,
    exec: &mut Exec,
    adam: &mut AdamMoments,
    class: DamageClass,
    p_pct: u32,
    salt: u64,
    stream: &[u8],
    pre_ce: f32,
    learning_on: bool,
    rng: &mut ChaCha8,
) -> DamageResult {
    damage_class_apply(params, exec, class, p_pct, salt);
    let spike_n = 256usize; // §6.3: mean CE over the 256 tokens after the event
    let horizon = 1usize << 17; // capped τ_rec horizon
    let margin = 0.05; // §6.3 recovery margin (nats)
    let mut spike_sum = 0.0f64;
    let mut tau: Option<u64> = None;
    let mut done = false;
    let start = 0usize;
    let mut window: Vec<f32> = Vec::with_capacity(1024);
    for (k, &b) in stream.iter().take(spike_n.max(horizon)).enumerate() {
        let x_t = b;
        let x_t1 = *stream.get(k + 1).unwrap_or(&b);
        let ce = if learning_on {
            engine_step(params, exec, adam, cfg.rule, cfg.softcap, cfg.eta_core * if learning_on { 1.0 } else { 0.0 }, cfg.eta_out_factor, x_t, x_t1, (k + 1) as u64, rng)
        } else {
            // learning off: forward-only walk through the SAME params (repair structurally
            // impossible beyond state re-adaptation; the Δ vs the on-arm isolates SR repair)
            crate::eval::forward_ce(params, &exec.h, x_t, x_t1)
        };
        if k < spike_n {
            spike_sum += ce as f64;
        }
        window.push(ce);
        if !done && k >= spike_n {
            let w = &window[window.len() - 1024.min(window.len())..];
            let mean = w.iter().sum::<f32>() / w.len() as f32;
            if mean <= pre_ce + margin {
                tau = Some((k - spike_n) as u64);
                done = true;
            }
        }
        if k - start > horizon {
            break;
        }
    }
    DamageResult {
        class,
        p_pct,
        spike: (spike_sum / spike_n as f64) as f32,
        tau_rec: tau,
        learning_on,
    }
}

/// Full §6.3 benchmark: all 4 classes at p ∈ {5,10,25,50}%, learning on vs off.
pub fn damage_benchmark(cfg: &TrainCfg, train_stream_bytes: &[u8], seed_stream: &[u8]) -> Vec<DamageResult> {
    let mut out = Vec::new();
    for class in [DamageClass::ZeroUnits, DamageClass::RandomSynapse, DamageClass::StateReset, DamageClass::KillTopSyn] {
        for &p in [5u32, 10, 25, 50].iter() {
            for &on in [true, false].iter() {
                let mut sm = SplitMix64::new(cfg.seed ^ 0xD4A0_1111);
                let mut params = Params::new(cfg.nh, cfg.slab, cfg.rung, &mut sm);
                params.seed_input_rows(&mut sm, 0.05);
                let mut adam = AdamMoments::new(crate::model::param_count(cfg.nh));
                let mut exec = Exec::new(cfg.nh, cfg.eval_shift);
                let _ = train_stream_bytes;
                let pre = crate::eval::forward_ce(&params, &exec.h, seed_stream[0], seed_stream[1]);
                let mut rng = ChaCha8::from_u64_seed(cfg.seed);
                let r = damage_repair_once(cfg, &mut params, &mut exec, &mut adam, class, p, cfg.seed, seed_stream, pre, on, &mut rng);
                out.push(r);
            }
        }
    }
    out
}

/// P4-H comparator (§6.4): mean τ_rec under SR vs RN, learning on, code-randomization class.
pub fn p4_h(cfg: &TrainCfg, seed_stream: &[u8]) -> (f64, f64) {
    let mut taus = (Vec::new(), Vec::new());
    for (rule, t) in [(WritebackRule::SR, &mut taus.0), (WritebackRule::RN, &mut taus.1)] {
        let mut c2 = TrainCfg { rule, ..cfg.clone() };
        let res = damage_benchmark(&c2, seed_stream, seed_stream);
        for r in res.iter().filter(|r| r.class == DamageClass::RandomSynapse && r.learning_on) {
            if let Some(tau) = r.tau_rec {
                t.push(tau as f64);
            }
        }
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::INFINITY } else { v.iter().sum::<f64>() / v.len() as f64 };
    (mean(&taus.0), mean(&taus.1))
}
