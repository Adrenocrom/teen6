# paper.md — Building an AI system with online learning, tested on byte streams

**Date:** 2026-12-19 · **Question:** What is the best approach to construct an AI system that learns
*online* (single-pass, on live byte streams), with **quantization during learning** as a first-class
feature, and with tokenization deliberately deferred (byte-level first)?
**Provenance:** synthesized from 3 sources — (1) stored research skills `online_lm_architectures_consumer`
and `reservoir_readout_online_algorithms` (web-verified Dec 2026), (2) the research session transcript
preserved in `last.txt` (NCA + quantised-learning + equilibrium-propagation literature, primary sources
fetched from arXiv API / distill.pub), (3) the lsnn/teen/predlm project experience (see skills).
Verification status of each reference is marked: **[V]** = primary source verified,
**[N]** = from research notes, re-verify ID before formal citation, **[M]** = from memory.

---

## 0. TL;DR — the recommendation

1. **Tokenization deferral is safe.** Byte-level architectures are first-class and competitive
   (RWKV char-level: 0.72 bpc enwik8 at 27M params; MambaByte outperforms subword transformers on
   byte streams). No architectural lock-in requires tokens.
2. **"Online learning" splits into 3 distinct regimes; pick consciously** (§2):
   (a) *state-learning* — update the network's state per token with frozen weights (RWKV-7 delta rule,
   Titans/TTT), (b) *weight-streaming* — continued low-LR weight updates on stream windows,
   (c) *readout-only* — RLS/FORCE/LMS on a frozen backbone. The strongest published analogue of
   "AI system with true online learning" is the **delta-rule family (RWKV-7 / Titans / TTT):
   the model test-time-trains its own state at every token by construction.**
3. **Best constructible path on your stack (Rust + wgpu, existing e-prop/TEEN engines):**
   - **Short term:** keep measuring on byte streams; fix the known readout-lock failure mode with the
     ranked fixes in §6 (LR split, zero-init W_out, logit softcap — ~30 lines), and add phase
     diagnostics (unigram/bigram references) so progress past the statistical phase is measurable (§8).
   - **Core build:** port **minGRU first (~100 LOC recurrence, full pseudocode in paper), then an
     RWKV-7-style delta-rule block**; integrate quantization-aware training *from step one*: int8
     symmetric per-channel weights with **stochastic rounding writeback** and fp32 accumulators
     (§5 is the core literature for this).
   - **Research vector:** the energy/EP substrate (TEEN) is where "quantized matter learning" is
     genuinely unexplored territory — the NCA + EP + quantization gap is real (§5.5). Binary *states*
     with EP have a documented failure caveat (susceptibility bottleneck, §5.4).
4. **The single most important quantization-while-learning fact:** round-to-nearest writeback in
   online/low-LR regimes silently discards 83–95% of updates ("weight sticking", documented Nov 2026
   in BF16/FP8 continual-training papers). **Stochastic rounding is unbiased (E[ΔW_q] = ΔW) and is
   the documented fix** — in recurrent LM state quantization, FP8 RL post-training, and QLoRA-style
   online fine-tuning. If you quantize *anything* during online learning, quantize the *writeback* rule.

---

## 1. Frame of the problem

Requirements distilled from the project intent:

| Requirement | Consequence for architecture choice |
|---|---|
| Learns online, single pass, on live byte streams | No BPTT (no stored activations); constant memory; per-token cost bounded |
| Tested on byte streams | Vocab = 256; byte-level native architectures preferred; tokens later |
| Quantization during learning | Training loop must live at low precision → stochastic rounding / STE / metaplasticity; optimizer state stays fp16/fp32 |
| (Your own history) readout-lock/unigram-plateau risk | Phase diagnostics + output-layer treatment mandatory from day 1 |

---

## 2. Taxonomy of "online learning" (from the survey skill, web-verified)

- **(a) State-learning:** the model updates its own recurrent state from the stream even with frozen
  weights. RWKV-7 delta rule (arXiv:2503.14456 — "meta-in-context learner, test-time-training its
  state at every token"); Titans (arXiv:2501.00663) and TTT (arXiv:2407.04620) update neural memory
  by momentum-GD per token. **This regime gives you online *behaviour* with no training loop at all.**
- **(b) Weight-streaming:** any constant-memory architecture + continued low-LR Adam on stream windows
  (1e-5–1e-4; standard practice). This is what your lsnn/train does today (e-prop on ring buffer).
- **(c) Readout-only online:** RLS/FORCE or plain LMS on a frozen recurrent backbone (ESN-style).
  FORCE = Sussillo & Abbott, Neuron 2009 [V]; P (inverse covariance) is fan-in×fan-in per class —
  4096² × 256 classes = 17 GB full (not CPU-feasible), diagonal-P = 4.2 MB ≈ 4 MFLOPs/token (feasible).
  **No FORCE-on-softmax-categorical LM publication exists** (multi-output regression only) [V].

A practical system usually combines (a) in-context adaptation + (b) slow weight streaming.

---

## 3. Architecture candidates (byte-stream fitness, consumer hardware)

Ranked for *your* constraints (Rust, wgpu, 16–32 GB, online, byte-level):

| Arch | Online mechanics | Byte-level evidence | Port cost to Rust/wgpu | Ecosystem | Ref |
|---|---|---|---|---|---|
| **RWKV-7 "Goose"** | delta-rule fast weights = per-token in-context SGD | RWKV v2 27M = 0.72 bpc enwik8 (char-level first-class) [V] | medium (recurrence ~App. G/H pseudocode; **no verified Rust training impl** — web-rwkv is inference-only) | huge (RWKV-LM 14.8k★) | arXiv:2503.14456 [V] |
| **minGRU / minLSTM** | O(d) state; parallel-scan train, sequential online | Shakespeare char: test loss 1.548/1.555 vs Transformer 1.547, Mamba 1.575 [V] | **lowest (~100 LOC; full pseudocode in paper)** | small | arXiv:2410.01201 [V] |
| **Mamba-2 / MambaByte** | SSM state; bytes native | MambaByte beats subword on byte streams; enwik8 ~1.2 bpc not re-verified [N] | worst (fast path CUDA-first) | big (state-spaces 19k★) | 2405.21060 / 2401.13660 [V] |
| **Titans / TTT** | neural memory updated by GD per token (TTT by construction) | Titans 340M MAG wiki ppl 25.07 vs Gated DeltaNet 30.94, Transformer++ 31.52 [V] | research-grade | no official Titans repo (community pytorch); TTT official JAX | 2501.00663 / 2407.04620 [V] |
| **xLSTM** | mLSTM = gated matrix-memory RNN | solid | medium | smallest | arXiv:2405.04517 [V] |
| **e-prop SNN (your lsnn)** | eligibility traces, BPTT-free, online-native | (your engine; unigram plateau history) | — (exists) | NEST first-class | Bellec 2020, DOI 10.1038/s41467-020-17236-y [V] |
| **EP/energy relaxation (your TEEN)** | 2-phase free/nudged relax + local contrastive update | (your engine) | — (exists) | active 2026 field | Scellier & Bengio 2017 + §5.4 [V] |

Practical hub for delta-rule/GLA/GDN kernels: **fla-org/flash-linear-attention** (6.1k★, MIT,
CPU/XPU/NPU backends; Gated DeltaNet is in Qwen3-Next) [V].

**Decision:** minGRU port as the lowest-risk constant-memory backbone; RWKV-7 delta-rule block as the
upgraded target; keep e-prop and EP engines as the alternative/substrate tracks.

---

## 4. Online training algorithms (no BPTT) — what to use for *weight* learning

Verified equation-level survey exists; the essentials:

| Algorithm | Rule shape | Memory | Cost/token (256-way readout, 4096-d h) | Verdict |
|---|---|---|---|---|
| **FORCE/RLS** (Sussillo & Abbott 2009 [V], DOI 10.1016/j.neuron.2009.07.018) | rank-1 P updates `P -= Pr rᵀP / (1+rᵀPr)`; P ≈ (Σrrᵀ+αI)⁻¹, α ≈ N | fan-in² per class | 8.6 GFLOPs (full P) — infeasible; diagonal-P 4.2 MFLOPs | only regression-style outputs published; unpublished for softmax LM [V] |
| **LMS / Widrow-Hoff** | `w -= η (p−y) r` per token | fan-in | ~3–4 MFLOPs (cheapest) | needs η ≾ 1/λ_max; slow on ill-conditioned hidden states |
| **e-prop** (Bellec et al. 2020 [V]) | `w += η·L_t·ē(t)`: per-synapse eligibility trace + broadcast learning signal | 1 trace/synapse (~4 MB f32/layer at 512×2048) ≈ 2–4× fwd traffic | ~25–50 MFLOPs | **your lsnn has this**; the principled online option for hidden layers |
| **DECOLLE** (Kaiser et al. 2020 [V], DOI 10.3389/fnins.2020.00424) | local random fixed readouts Gˡ per layer, per-layer local losses; AdaMax lr 1e-9, β1=0, β2=0.95 | per-neuron traces | minimal | transferable to non-spiking nets via Mostafa 2018 (DOI 10.3389/fnins.2018.00608) [V] |
| **C-EP** (Ernoult et al. 2020, arXiv:2005.04168 [V]) | EP with weight updates local in space AND time (continual) | none beyond W | relax + local contrastive | the legitimate "weights move during relaxation" online version of EP |
| **Streamed Adam low-LR** (b) | Adam on stream windows | 2× W | standard | what your engines do; pairs with §6 fixes |

---

## 5. Quantization **while** learning (your special interest) — the state of the art

### 5.1 STE family (weights quantized in forward pass, float gradient backward)
- **BNN** (Hubara et al., arXiv:1602.02830, JMLR 18 (2018)) [V]: binary weights+activations via
  straight-through estimator; the canonical *training with 1-bit weights* template.
- **TWN** (Li & Liu, arXiv:1605.04711) [V]: ternary {−1,0,+1} with threshold-based quantization and
  L2-optimal per-channel scale α — the practical recipe for ternary weights.
- Galloway et al. (arXiv:1709.02260, ICLR 2018) [V]: binary networks are **more robust to adversarial
  attacks** (gradient-masking-like effect) — supports the "discreteness ⇒ robustness" hypothesis.
- **Synaptic metaplasticity in BNNs** (Laborieux et al., Nat Commun 12:2134, DOI
  10.1038/s41467-021-22768-y, arXiv:2101.07592) [V]: extra slow discrete state per synapse
  **reduces catastrophic forgetting** in low-precision nets — directly relevant to online streams
  with distribution shifts.

### 5.2 Stochastic rounding (SR) — the load-bearing technique for online low-precision training
This is the block I recommend you implement first:

- **Unbiasedness:** E[ΔW_q] = ΔW (the value written equals, in expectation, the float update).
- **The documented failure mode without it — "weight sticking":** round-to-nearest writeback
  discards sub-step updates; in BF16 RL post-training measurements **83–95% of weights never
  changed**; SR spreads the updates. Documented in two Nov-2026 papers (BF16 writeback freezing [N,
  arXiv 2611.xxxx "BFloat16 Writeback Freezing..."], BF16↔FP16 RL gap closure [N, arXiv 2611.11780]) —
  the exact regime of *quantized weights + small online LR*.
- **Recurrent-LM state quantization:** SR used to limit error accumulation under repeated
  requantization of hidden state [N, arXiv 2611.10991 "Quantizing Recurrent Language Models…"].
- **FP8 continual RL:** CoSR — joint stochastic rounding of weights+activations [N, arXiv 2612.10972].
- Costs: 1 random draw per writeback; accumulate in fp32/f16, quantize on write.
- Your lsnn history validates the accumulation-side need: the fused fixed-point DELW + f16-pair EPSA
  design (lsnn_part1 skill) is the same pattern — fast accumulators stay high-precision, storage is
  quantized.

### 5.3 What to quantize, in what order (engineering recipe synthesized from the above)
1. **Weights W → int8 symmetric per-output-channel (or ternary TWN)** + fp32/f16 accumulator + SR
   writeback. First and safest.
2. **Recurrent state h → int8 (or fp16)** only after weights are stable; SR again on state writeback;
   recurrent-error-accumulation literature says requantization noise compounds per step.
3. **Optimizer state (Adam m, v) and eligibility traces: keep fp16/fp32.** DECOLLE's AdaMax runs in
   fp32 at lr 1e-9; Adam moments are precision-critical; low-precision moments are where QNN papers
   show breakdowns.
4. **Readout logits: keep fp32** for softmax (and a Gemma-2-style logit softcap tanh(logits/30)·30
   during training if instability appears; arXiv:2408.00118 [V] — *not* GPT-2; no GPT-2 softcap docs).
5. Schedules: start with coarser matter → anneal precision as bytes processed (BNN annealing,
   Whetstone-style sharpening [N]) — or per-unit: newly-mitosed units fp16 "young matter", mature
   units int8/ternary (age-differentiated matter maturity).

### 5.4 Energy/EP-specific quantization (TEEN track)
- **Quantized W keeps the energy landscape legitimate:** quantized-but-still-symmetric couplings
  still define a quadratic-in-s energy with exact fixed-point relaxation; only basin geometry changes
  (mitigate: per-channel scale α like TWN; SR).
- **Binary STATES + EP: documented warning.** Farasat et al. (Nov 2026) "Susceptibility Bottlenecks
  in Equilibrium Propagation Using Oscillator Ising Machines" [N]: realizing the energy landscape is
  *not enough* — the **susceptibility** (how strongly nudging transmits through the network) is the
  second requirement; at binary/phase-locked states mixed curvature can vanish and the local
  contrastive learning signal dries up. **Implication: prefer multi-valued (int8) states over binary
  states for EP-style learning, or add thermal noise (p-bit-style).**
- **p-bits — the hardware version of stochastic binary states + local learning already exists:**
  Camsari et al., "Stochastic p-bits for invertible logic", Phys. Rev. X 7:031014 (2017) [V];
  Singh et al., Nature Comm 15:2685 (2024), CMOS+sMTJ p-bits with **asynchronous Gibbs sampling that
  is invariant to update order** (arXiv:2303.10728) [V]; Niazi et al., Nature Electronics (2024),
  "Training Deep Boltzmann Networks with Sparse Ising Machines" (arXiv:2304.05949) — CD-n with
  millions of asynchronous sweeps on stochastic binary units [V]. A binary-state TEEN variant is
  literally a discrete energy model trained by two-sample contrast — *the same math p-bit hardware runs*.
- **Continual/online EP:** C-EP (arXiv:2005.04168) [V]; EB-Gen — **generative replay for continual
  learning in Hopfield/EP networks where the network itself generates pseudo-data to fight
  forgetting** (Cook et al., Oct 2026, arXiv:2610.37139) [V], 75% split-MNIST without buffers.
- **Noise helps EP:** EP training is robust to hardware uncertainty, and *moderate noise improves*
  convergence (Peters & Talatchian, arXiv:2503.22810 [V]); EP-trained deep attractor EBMs are robust
  to adversarial/corruption (Mansingh et al., arXiv:2401.11543 [V]) ⇒ an SR-jittered quantized EP net
  should inherit robustness — testable.
- **Theory umbrellas:** EP ≡ recurrent backprop (Scellier & Bengio, arXiv:1711.08416) [V];
  PC/EP/CHL unified as backprop approximations in energy-based models at free equilibrium
  (Millidge et al., TMLR 2022, arXiv:2206.02629) [V]; the contrastive Hebbian update ΔW ∝ s⁺s⁺ − s⁻s⁻
  is an exact free-energy gradient estimator at *finite* nudge (Litman, arXiv:2511.22024 [V]);

### 5.5 The confirmed gap (novelty statement for your project)
No published work trains NCA-style / energy-relaxation networks with quantized weights AND states
**during** learning: theclosest are (i) distill.pub growing-CA's *post-hoc* INT8 weight+activation
quantization of a trained model (most survived; arctan compression notes; distill.pub/2020/growing-ca/)
[V], (ii) DiffLogic CA (Miotti et al. 2025, arXiv:2506.04912) — differentiable logic gates, fully
discrete at *inference*, damage-robust [V], (iii) μNCA — texture NCA with **1-byte-per-parameter**
quantization as part of the objective, 68–588 bytes total (Mordvintsev & Niklasson 2021,
arXiv:2111.13545) [V]. Your combination — *EP/contrastive rule + quantized matter + strict online
byte-stream learning + growth/mitosis* — is therefore positioned as genuinely open territory,
borrowing published pieces: STE/TWN (how to discretize), SR (how to keep online updates alive),
metaplasticity (how to resist forgetting at low precision), p-bits (stochastic binary states),
C-EP/EB-Gen (online + anti-forgetting in energy nets).

---

## 6. Readout-lock fixes (ranked, smallest first) — for the e-prop/TEEN engines

Context: your engines' documented unigram-plateau/readout-lock failure (19 runs stalled ~4.6 nats;
literature says early-LM training is ~98% unigram before escaping — Michaelov et al. NeurIPS 2025,
arXiv:2510.24963 [V]; "statistical → relational phase" — Ge et al. ICLR 2026, arXiv:2509.17196 [V]).
Your t8 constructive pole (3.032 = H1 + 0.027) suggests the fixes work together:

1. **Per-parameter-group LR split:** eta_out ≈ 10–100× eta_bias, or bias-frozen warmup then W_out ramp
   (LARS/LAMB output-layer practice: LAMB's trust ratio *excludes* last-layer weights; arXiv:1708.03888,
   arXiv:1904.00962 [V]). ~10–30 lines.
2. **Zero-init W_out** (Mu & Li, OpenReview p7e3jTb7fAq [V]) — already the t8 recipe.
3. **Logit softcap** tanh(logits/30)·30 (Gemma 2, arXiv:2408.00118) [V]. ~5 lines.
4. **Readout-only plain SGD/LMS instead of Adam** (Adam's per-coordinate normalization masks the
   W_out-vs-bias gradient-magnitude difference; DECOLLE-style local readouts as the structural variant).
5. **DECOLLE-style random fixed local readouts + per-layer local losses** (Mostafa 2018) [V].
6. **Full e-prop conversion of the dense path** (your engine's spiking path already has it).

---

## 7. Recommended build plan (phases with gates)

- **Phase 0 — instrumentation (days):** add unigram-H1 and bigram reference losses to eval; held-out
  byte-stream eval (`run --learn off` pattern you already have); preregister pass/fail gates (your
  preregistration practice). Gate: diagnostics reproducible.
- **Phase 1 — readout-lock fixes on the existing engine (days):** fixes §6.1–§6.3; A/B against t8
  baseline. Gate: held-out CE beats unigram H1 by a pre-registered margin.
- **Phase 2 — quantization pilot (1–2 weeks):** int8 W_out (+ternary option) with SR writeback and
  fp32 accumulators; ablate SR vs round-to-nearest; measure stuck-synapse fraction and online CE.
  Gate: SR ≥ RN in online CE; stuck-synapse fraction ~0 under SR (per §5.2 expectation).
- **Phase 3 — new backbone (2–4 weeks):** minGRU port (Rust/wgpu, byte-level); then RWKV-7 delta-rule
  block; quantization-aware from step 1 (per §5.3 recipe); state quantization only after weights stable.
  Gate: held-out bpc vs lsnn baseline on identical byte budget; bytes/param and VRAM tables.
- **Phase 4 — robustness & forgetting (1 week):** damage/repair benchmark (zero p% hidden units, bit-
  flips in W codes, state resets) with and without continued online learning; forgetting via re-injected
  old segments; optionally EB-Gen-style self-replay on idle steps. Gate: quantized+SR vs fp32 damage
  curves — is the quantized net *more* robust (binary-net robustness hint, §5.1/§5.4)?
- **Phase 5 — TEEN/EP quantised-matter research track (parallel):** int8-state EP with susceptibility
  monitoring (§5.4 warning); p-bit-binary-state variant = Glauber dynamics + contrastive update;
  age-differentiated precision; mitosis-growth vs fixed-size per-byte comparison.

Process guardrails inherited from your own project history (skills): bit-exact GPU contract tests for
any quantization change (lsnn gpu_contract practice); batch-1 == reference identity pins; ring-buffer
corpus wrap accounting; machine-summed tables only (3-way hand-arithmetic disagreement precedent);
warm-start savefile semantics (Adam moments not persisted ⇒ first-window boost expected, t9 precedent).

---

## 8. Evaluation protocol on byte streams

- **Primary metric:** online CE in nats/byte on the live stream (your existing convention).
- **Held-out eval:** contiguous unseen byte stream(s), periodic windows (every 2^k bytes), fixed seeds.
- **Phase references:** unigram H1 (the "statistical phase" trap), bigram model — both as cheap
  baselines; track *escape* from H1 explicitly (Michaelov/Ge literature, §6).
- **Forgetting:** re-inject 1k-byte segments seen at distance d bytes; CE(d) curve (drop after N
  steps = forgetting coefficient).
- **Damage/repair (NCA-style robustness unit):** perturb classes — (a) zero p% hidden units,
  (b) randomize p% of synapse codes, (c) state resets, (d) kill most-used synapses; measure immediate
  CE spike and recovery time constant, with vs without learning on.
- **Cost:** bytes/param, MFLOPs/byte, wall-time/byte, VRAM at fixed topology (your lsnn/teen
  VRAM-table practice).
- **Bit-exactness:** any quantization change must keep batch-1 bit-identical to a pinned CPU/GPU
  reference (webgpu compute parity skill).

---

## 9. References (annotated; verification status per §provenance)

1. Mordvintsev, Randazzo, Niklasson, Levin 2020, "Growing Neural Cellular Automata", Distill,
   https://distill.pub/2020/growing-ca/ — **[V]** growth + regeneration; stochastic per-cell updates
   (async by construction); damage-during-training ⇒ regeneration; 8-bit quantization of weights AND
   activations survived as an implementation afterthought.
2. Mordvintsev & Niklasson 2021, "μNCA: Texture Generation with a Tiny Neural Cellular Automaton",
   arXiv:2111.13545 — **[V]** 68–588 bytes total; **quantization to 1 byte/parameter is part of the
   learning objective** (closest existing thing to "quantised NCA trained in quantisation").
3. Miotti, Niklasson, Randazzo, Mordvintsev 2025, "DiffLogic CA", arXiv:2506.04912 — **[V]**
   differentiable logic gates; discrete at inference; damage-robust; "programmable matter" claim.
4. Etcheverry, Miotti, Niklasson et al. 2026, "Reasoning with Neural Cellular Automata",
   arXiv:2609.36126 — **[V]** mazes/Sudoku/ARC; OOD generalization depends on **sample replay +
   stochastic perturbations**; asynchronous updates; test-time stochasticity beneficial; recovery
   from damage via dynamic compute modulation.
5. Kang et al. 2024, "Autoregressive Neural Cellular Automata" (L4DC), arXiv:2404.06460 — **[V]**
   NCA learns discrete-state transition rules for prediction of interacting systems (NCA × prediction).
6. Zhechev & Walas 2026, "NCPU" (IEEE SSCI/ALIFE-CIS), arXiv:2611.32750 — **[N]** NCA learns exact
   digital logic, bits as cell clusters; 3-bit adder generalizes to 8-bit; correctness bounded to
   trained rollout length (caution for discrete substrates).
7. Agüera y Arcas et al. 2024, "Computational Life", arXiv:2406.19108 — **[V]** self-replicators
   emerge on a discrete substrate without being programmed.
8. Scellier & Bengio 2017, "Equilibrium Propagation…", Neural Computation
   (DOI 10.1162/neco_a_00963; arXiv:1602.05179) — **[V]** the 2-phase nudging + local contrastive rule
   ≈ free-energy gradient.
9. Scellier & Bengio 2017, arXiv:1711.08416 — EP ≡ recurrent backprop; temporal derivatives ≈ error
   signals — **[V]**.
10. Ernoult, Grollier, Querlioz, Bengio, Scellier 2020, C-EP, arXiv:2005.04168 — **[V]** EP local in
    space AND time (continual weight updates during relaxation) — the principled online EP.
11. Ernoult et al. 2020, discrete-time EP + CNN, arXiv:2005.04169 — **[V]** discrete-time EP, MNIST.
12. Millidge, Song, Salvatori, Lukasiewicz, Bogacz 2022, TMLR, arXiv:2206.02629 — **[V]** PC/EP/CHL
    unified as BP approximations in EBMs at equilibrium (theory umbrella for the contrastive rule).
13. Litman 2025/26, arXiv:2511.22024 — **[V]** finite-nudge EP: CHL update = exact free-energy
    gradient estimator at finite nudging; SNR advantage at moderate nudge — grounds the s⁺s⁺−s⁻s⁻ rule.
14. Peters & Talatchian 2025, arXiv:2503.22810 — **[V]** EP tolerates hardware uncertainty; moderate
    noise improves training (noise-as-benefit evidence).
15. Mansingh et al. 2024, arXiv:2401.11543 — **[V]** EP-trained deep attractor EBMs robust to
    adversarial/corruption (damage/repair hypothesis support).
16. Cook, Sassatelli, Gil, Watfa, Reyboz 2026, EB-Gen, arXiv:2610.37139 — **[V]** generative replay
    for continual learning in EP Hopfield networks; anti-forgetting without buffers.
17. Farasat, Rathnayake, Shukla 2026, "Susceptibility Bottlenecks in EP Using Oscillator Ising
    Machines" (arXiv Nov 2026) — **[N]** energy landscape alone insufficient; binary states can kill
    the nudging signal — the **key caveat against fully binary EP states**.
18. Gower 2026, PotentialEP, arXiv:2610.14409 — **[N]** EP trains CIFAR-10 generative models
    (FID 3.33), demonstrating EP scale.
19. Wang, Gills, Fan et al. 2026, "Hybridizing EP with Ising Machines", arXiv:2606.09112 — **[N]**
    extended phase-space dynamics improves noise robustness of EP.
20. Vanden Abeele et al. 2026, optical EP on Spatial Photonic Ising Machines — **[N]** rank-1 binary
    trainable patterns; gauge transformation (hardware EP).
21. Hubara et al. 2016/2018, BNN, arXiv:1602.02830 (JMLR 18) — **[V]** STE training of binary nets.
22. Li & Liu 2016, TWN, arXiv:1605.04711 — **[V]** ternary weights, threshold + L2-optimal scales.
23. Galloway et al. 2018 (ICLR), arXiv:1709.02260 — **[V]** binary nets more adversarially robust.
24. Laborieux et al. 2021, Nat Commun 12:2134, arXiv:2101.07592 — **[V]** synaptic metaplasticity in
    binarized nets reduces catastrophic forgetting.
25. Nov-2026 weight-sticking papers: "BFloat16 Writeback Freezing…" (RN drops sub-step updates,
    83–95% weights unchanged) and "Closing the BF16-FP16 convergence gap in RL post-training with SR"
    (arXiv:2611.11780) — **[N]** the concrete failure mode of quantized *online* learning + SR fix.
26. "Quantizing Recurrent Language Models…" (LoReS-style), arXiv:2611.10991 — **[N]** SR limits error
    accumulation under repeated state requantization.
27. CoSR 2026, arXiv:2612.10972 — **[N]** joint SR (weights+activations) for FP8 continual RL.
28. Camsari, Faria, Sutton, Datta 2017, "Stochastic p-bits for invertible logic", PRX 7:031014 — **[V]**
    stochastic binary units as Boltzmann samplers.
29. Singh et al. 2024, Nat Commun 15:2685, arXiv:2303.10728 — **[V]** CMOS+sMTJ p-bits; **async Gibbs
    sampling invariant to update order** (local stochastic rule, online substrate).
30. Niazi et al. 2024, Nature Electronics, arXiv:2304.05949 — **[V]** training deep Boltzmann
    networks on sparse Ising machines (CD with async sweeps).
31. Sussillo & Abbott 2009, FORCE, Neuron 63(4):544-557, DOI 10.1016/j.neuron.2009.07.018 — **[V]**
    RLS-on-readout exact equations; no softmax-LM version exists.
32. Bellec et al. 2020, e-prop, Nat Commun 11:3625, DOI 10.1038/s41467-020-17236-y — **[V]** eligibility
    traces give BPTT-quality credit assignment online (your lsnn engine).
33. Kaiser, Mostafa, Neftci 2020, DECOLLE, Front Neurosci 14:424 — **[V]** local layerwise learning,
    minimal memory; AdaMax lr 1e-9.
34. Mu & Li 2023, "Why you should use zero-initialized attention output…", OpenReview p7e3jTb7fAq —
    **[V]** zero-init output projections.
35. Gemma 2 (Team 2024), arXiv:2408.00118 — **[V]** logit softcap 30 during training.
36. You et al. LARS arXiv:1708.03888; LAMB ICLR 2020 arXiv:1904.00962 — **[V]** last-layer excluded
    from trust-ratio rescaling.
37. Michaelov, Levy, Bergen 2025, NeurIPS, arXiv:2510.24963 — **[V]** ~98% of early-LM behaviour is
    unigram; phase sequence unigram→n-gram→semantic.
38. Ge et al. 2026, ICLR, arXiv:2509.17196 — **[V]** "statistical phase" → "relational phase".
39. Haas et al. 2024, µP², arXiv:2411.00075 — **[V]** layerwise LR scaling.
40. Peng et al. RWKV-7, arXiv:2503.14456 — **[V]**; Pognan et al./Kaufmann et al. Titans 2501.00663 [V];
    TTT 2407.04620 [V]; xLSTM 2405.04517 [V]; minGRU 2410.01201 [V]; Mamba-2 2405.21060 [V];
    MambaByte 2401.13660 [V].

---

## 10. Open questions / unverified (honest list)

- SR paper arXiv IDs marked [N] above (2611.13545-candidate for "BF16 writeback freezing" and the
  Labonne QLoRA-SR note) — re-verify before formal citation.
- No published tokens/s for 1–50M-param delta-rule models on consumer hardware [V-skill].
- No FORCE/RLS-on-softmax-LM publication [V]; RLS with diagonal-P on a 256-way readout is an
  *untested design* (4.2 MB, ~4 MFLOPs/token — cheap enough to try as a Phase-2 control).
- "SR jitter acts as damage-curriculum and improves repair" — plausible (§5.1, §5.4 evidence) but
  untested as such; treat as hypothesis H for Phase 4.
- e-prop for a 256-way LM readout at 4096-d on CPU: no published benchmark [V-skill].
- The "readout-bias dominance causes unigram collapse" mechanism is still *your* hypothesis — the
  literature documents the phases (unigram trap) but not this cause.

## Appendix — provenance / research trail

- Skills used (web-verified Dec 2026 before this session): `online_lm_architectures_consumer`,
  `reservoir_readout_online_algorithms`, plus 60+ lsnn/teen/snn project skills for engine context.
- Fresh session this date (preserved in `last.txt`): arXiv API + distill.pub fetches — growing-CA
  full text (INT8 quantization notes, async stochastic updates verified), self-classifying MNIST NCA
  (async masks, mutation-training verified), μNCA, DiffLogic CA, AR-NCA, Reasoning-with-NCAs, NCPU,
  Computational Life, EP 2026 wave (C-EP, EB-Gen, PotentialEP, SPIM, Ising-hybrid EP, susceptibility
  bottleneck, two-state synapses, conservation law), BNN/TWN/SR/metaplasticity/p-bit canon.
- This file supersedes none of the spec_v_*.md series; it is the *research log* feeding them.
- Next research legs (queued): (a) SR specifics for ternary writeback in WGSL (atomics/rng on GPU),
  (b) minGRU parallel-scan in Rust vs strictly-sequential online pass (scan needed only for bulk
  pre-training, not for online), (c) FORCE-diagonal-P softmax readout pilot, (d) EB-Gen replay on
  byte streams.
