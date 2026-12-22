Specification: TEEN-UTF8 v6.0 (Quantised Online Learning Edition)

Version: 6.0 (Per-token recurrent byte-level state learner with quantisation-while-learning)
Target Hardware: Rust + wgpu (WGSL compute) on consumer GPUs (16–32 GB); CPU reference backend; batch-1 reference semantics
Key Upgrade: New architecture family inside the TEEN-UTF8 umbrella: a minGRU-style O(d) gated recurrent spine (RWKV-7-style delta-rule variant) that learns ONLINE on live byte streams (vocab 256, tokenizer deliberately deferred), with quantisation-while-learning as a first-class feature — a matter ladder (FP16 → int8 → ternary → late state requantisation) with unbiased stochastic-rounding (SR) writeback, E[ΔW_q] = ΔW. The v4/v5 stateless-window EP relaxer, Hermitian complex couplings and rotary phases are dropped from the primary spine (flagged future-research annex).
Research basis: `paper.md` (research log, 2026-12-19) plus stored skills `online_byte_lm_quantized_recipe`, `online_lm_architectures_consumer`, `reservoir_readout_online_algorithms`, `teen_spec_series_lineage`, `lsnn_part1_memory_vram`, `wgsl_f32_bit_exact_pin_method`, `webgpu_compute_rust_parity`. Every number or citation below traces to these; every constant not grounded there is tagged [NEW-default] with a one-line rationale.

## 1. Solving the online-quantization problem

### 1.0 Goal, regimes, and family break

This spec instantiates the verdict of `paper.md`: build an AI system that learns **strictly online** on
a live byte stream — single pass, no BPTT, constant memory, bounded per-token cost — with
**quantisation-while-learning** as a first-class feature and **tokenisation deliberately deferred** to a
later family (vocab = 256 throughout; no tokenizer anywhere in this spec) [paper §0, §1].

"Online learning" splits into three distinct regimes; you pick consciously [paper §2,
skill online_byte_lm_quantized_recipe]:

- **(a) State-learning** — the model updates its own recurrent state at every token even with frozen
  weights (RWKV-7 delta rule, Titans/TTT update neural memory per token by construction).
- **(b) Weight-streaming** — constant-memory architecture + continued low-LR weight updates on stream
  windows (LR 1e-5–1e-4 standard practice) [paper §2].
- **(c) Readout-only online** — RLS/FORCE or plain LMS on a frozen recurrent backbone
  (Sussillo & Abbott 2009, DOI 10.1016/j.neuron.2009.07.018 [V]).

**This spec's spine = regime (a) by construction (gated recurrent state update per token, §3), combined
with regime (b) (SR-based weight streaming, §4).** Regime (c) appears only as an explicitly flagged
OPTIONAL experimental track (Annex C), because no FORCE/RLS-on-softmax-categorical LM publication exists
— published FORCE results are multi-output regression only [V, skill reservoir_readout_online_algorithms].

This is a **new architecture family inside the TEEN-UTF8 umbrella**. Family break versus lineage
v1.0–v5.1 [skill teen_spec_series_lineage]:

| Lineage element | Disposition | Reason |
|---|---|---|
| 256 byte anchors, bounded \([-1,1]\) tanh-style states | **KEPT** | byte-level native interface remains correct [paper §0.1] |
| Dissonance-gated growth (mitosis) + pruning + cooldown/age trackers | **KEPT** (re-derived for the recurrent net, §5) | lineage invariant; "structure adapts" philosophy |
| Local-only plasticity philosophy (no BPTT) | **KEPT** | online single-pass requirement [paper §1] |
| Preregistration discipline (pass/fail gates before runs) | **KEPT** [paper §7] | process guardrail inherited from project history |
| v4/v5/v5.1 stateless-window energy relaxer (free/clamped 2-phase EP on L-byte windows, causal parallel graph) | **DROPPED from primary spine** | online per-token cost is the design goal; window relaxation is amortised batch training, not regime (a)+(b); EP track relegated to Annex B (flagged future research, only) [paper §0.3, §2, §5.5] |
| Hermitian complex couplings \(W^H=W\) | **DROPPED** | needed solely to keep EP-relaxation energy-conserving; the recurrent gate carries the position/time dependence instead [paper §2 taxonomy] |
| Rotary phases / RoPE (\(\omega_h\), \(e^{i\,p\,\omega_h}\)) | **DROPPED** | position modulation machinery of the windowed relaxer; recurrent state index carries time natively |
| 3-phase free → nudge(β = 0.15) → contrastive loop | **DROPPED from spine** (survives only in Annex B/§7 EP option) | replaced by per-token state learning + streaming weight update |
| Frequency-normalized Zipf LR \(\eta/\sqrt{f+0.01}\) | **KEPT** (adapted, §4) | cheap, empirically load-bearing in the lineage |
| Warm-start savefile semantics; moments **not** persisted | **KEPT** (Annex A) | t9 precedent [skill teen_spec_series_lineage] |

### 1.1 Failure mode F1 — weight sticking (the motivating quantization failure)

Let quantized matter have relative resolution \(\delta_b\) at magnitude \(|W|\) (e.g. FP16:
\(\delta_{16} = 2^{-11} \approx 4.8828125\times10^{-4}\)). Online learning applies a small update before
writeback:

\(W' = W_q + \Delta W\), quantised writeback with round-to-nearest:
\(W_q^{\text{new}} = M(W') = M(W_q + \Delta W)\).

If \(|\Delta W| \le \tfrac{1}{2}\delta_{|W|}\), **round-to-nearest (RN) restores the old value**: the
update is silently discarded ("weight sticking"). With this spec's per-writeback update model (§3.3), \(\delta w = \eta_s\,g\),
\(g \sim \mathcal N(0, \sigma_g^2)\), the sticking probability under RN is the **two-sided**
probability
\(p_{\text{stuck}}(\eta_s) = P(|\delta w| < \tfrac{1}{2}\Delta_W) =
2\,\Phi\!\left(\frac{\Delta_W}{2\,\eta_s\,\sigma_g}\right) - 1\)
(\(\Phi\) = standard normal CDF; the identity \(P(|X|<a) = 2\Phi(a/\sigma)-1\) for
\(X \sim \mathcal N(0,\sigma^2)\) is the two-sided form — the earlier one-sided approximation
understated \(p_{\text{stuck}}\) and inverted the qualitative LR-direction reading; §8.4).
**Documented measurement:** in BF16 RL post-training, **83–95% of weights never changed** under RN
writeback — the exact regime of *quantized weights + small online LR* [paper §5.2, refs 25–27:
"BFloat16 Writeback Freezing…" [N]; "Closing the BF16–FP16 convergence gap in RL post-training with SR",
arXiv:2611.11780 [N]; FP8 continual-RL CoSR, arXiv:2612.10972 [N]].

**Worked example (recomputed, two-sided; [NEW-default] constants, every value hand-checked):
σ_g = 0.06 (gradient RMS, mid-range SGD assumption per §4.6 instrumentation; Gaussian idealization —
real gradient distributions are heavier-tailed, so treat every magnitude here as order-of-magnitude,
not a distribution claim); σ_δ(η) = ησ_g; z(η) = Δ_W/(2σ_δ); \(p_{\text{stuck}} = 2\Phi(z) - 1\).**

| η | σ_δ = η·σ_g | z = 2.44e-5/σ_δ | p_stuck = 2Φ(z) − 1 |
|---|---|---|---|
| 1e-5 | 6e-7 | 40.7 | ≈ 100 % (z=40.7 ⇒ P(|X|<Δ/2) = 1 − 2.2e-287… beyond double precision; effectively certain) |
| 1e-4 | 6e-6 | 4.07 | 99.995 % |
| 3e-4 | 1.8e-5 | 1.356 | 82.5 % |
| 1e-3 | 6e-5 | 0.407 | 31.6 % |
| 3e-3 | 1.8e-4 | 0.136 | 10.8 % |

**Consistency anchor:** at η = 3e-4 the two-sided formula independently lands at 82.5 % — inside the
cited 83–95 % measurement band [paper §5.2]. **Corrected reading (replaces the earlier
direction-inverted sentence, §8.4):** round-to-nearest writeback is frozen-dead across the entire
paper-cited streaming band (1e-5–1e-4) and only begins to survive well above it; **a LOWER LR makes
sticking WORSE, not better.** Raising η is *not* an acceptable remedy — it must stay inside the cited
band for learning stability; therefore stochastic rounding is the only remedy, and it removes the LR
dependence entirely (E[ΔW_q] = ΔW at any η in band).

**Consequence chain:** RN-stuck weights ⇒ hidden dynamics stop adapting ⇒ the readout layer, fed by
static features, locks onto the unigram marginal (F2) ⇒ CE platesaus. Weight sticking is therefore the
root enabler of the unigram plateau in any quantized online engine.

**The fix (the single most important quantization-while-learning fact of this spec) — stochastic
rounding writeback:**

\(W_q^{\text{new}} = W_q + \Delta q\), with \(\Delta q = \delta_{|W|}\lceil\xi^2\rceil\),
\(\xi \sim U[0,1)\), so \(P(\Delta q=\delta)=\xi^2\), \(P(\Delta q=0)=1-\xi^2\),
\(\xi^2 = (\Delta W)^{\text{frac}}/\delta_{|W|}\):

\(\boxed{E[\Delta W_q] = \Delta W}\) — **the value written equals, in expectation, the float update**
(verbatim unbiasedness statement) [paper §5.2]. Cost: **one random draw per writeback**;
~2×(draws) flops/byte SR overhead depending on rung (§4.3, Round 1.5); accumulate in
fp32/f16, quantize on write [paper §5.2]. SR is the documented fix in recurrent-LM state quantization
(arXiv:2611.10991 [N]), FP8 continual RL (arXiv:2612.10972 [N]), and QLoRA-style online fine-tuning
[paper §0, skill online_byte_lm_quantized_recipe]. If you quantize anything during online learning,
quantize the *writeback rule* [paper §0].

### 1.2 Failure mode F2 — readout lock / unigram plateau

Predecessor-engine (e-prop/TEEN dense engines) documented evidence [skill
online_lm_architectures_consumer]: **19 runs stalled ≈ 4.6 nats**; readout diagnostics showed
\(\lVert W_{\text{out}}\rVert_1 \approx 560\) vs \(\lVert b\rVert_1 \approx 283\) with eval pinned at the
unigram marginal — \(\mathrm{H_1} \approx 3.0\) nats, next-byte accuracy 0.158. (These reference numbers
belong to the predecessor engine's effective vocab/scale; in the literature they mean "the model is the
unigram model", a *plateau signature* that is vocab-portable. For the byte-level references used in this
spec's gates, see §6.) Literature context [skill reservoir_readout_online_algorithms]: early LM training
is ≈ **98% unigram behaviour** before escape (Michaelov, Levy, Bergen, NeurIPS 2025, arXiv:2510.24963
[V]); pre-training has a documented "statistical → relational phase" transition (Ge et al., ICLR 2026,
arXiv:2509.17196 [V]). **Stuck-at-\(\mathrm{H_1}\) is the documented statistical phase; escaping it is
the design frontier.** Constructive evidence the fix stack works together: in the t8 constructive test
the combination reached held-out CE **3.032 = \(\mathrm{H_1} + 0.027\)** nats — escaped into n-gram
(bigram) territory [paper §6].

Ranked fixes from paper §6, all with verified sources; this spec bakes the top three into its definition,
not as an afterthought:

1. **Per-parameter-group LR split:** \(\eta_{\text{out}} \approx 10\!-\!100 \times \eta_{\text{bias/core}}\)
   [paper §6.1; LARS arXiv:1708.03888, LAMB arXiv:1904.00962 trust ratio *excludes* last-layer weights [V];
   µP² layerwise scaling arXiv:2411.00075 [V]]. This spec defaults \(\eta_{\text{out}} = 100\,\eta_{\text{core}}\)
   [NEW-default: chose the strong end of the cited 10–100× range because the readout fix stack is
   ranked first among the F2 interventions in paper §6.1 (§1.2 list) and the §6.4 P1 escape gate is
   the binding schedule constraint at config #1 — giving the readout the full headroom buys the
   largest escape-time margin, independent of the F1 sticking analysis (which prices the *core*
   LR pair, §3.3)].
2. **Zero-init \(W_{\text{out}}\)** (Mu & Li, OpenReview p7e3jTb7fAq [V]) — early training runs purely
   through the bias/skip pathway; already the t8 recipe (its γ = 2/3 pre-activation normalization is
   adopted in §3.1 with rationale there).
3. **Logit softcap** \(\text{logits} \leftarrow \tanh(\text{logits}/30)\cdot 30\) during training
   (Gemma 2, arXiv:2408.00118 [V] — *not* GPT-2; no GPT-2 softcap documentation exists
   [skill reservoir_readout_online_algorithms]).
4. Optional: readout-only plain SGD/LMS instead of Adam (Adam's per-coordinate normalisation masks the
   \(W_{\text{out}}\)-vs-bias gradient-magnitude difference; mechanism-level diagnosis, **project
   hypothesis, not a published claim** — the literature documents the phase, not this cause [paper §10]).

### 1.3 Failure mode F3 — state requantization error accumulation

Requantization noise **compounds per recurrence step** under repeated quantization of hidden state
[arXiv:2611.10991, "Quantizing Recurrent Language Models…", [N], paper §5.2/§5.3]. Therefore this spec
gates state-matter quantization behind weight-matter stability (the matter ladder, §4): a recurrent
state writeback quantizes only after (i) weight matter has been at its target rung for the full
§4.4 G-weight window (16 consecutive scheduled eval ticks, §6.2 cadence) and (ii) SR is active on the state writeback to keep the per-step
injected noise unbiased so it diffuses rather than drifts (error-accumulation caveat verbatim-relevant:
"requantization noise compounds per step" [paper §5.3 item 2]).

### 1.4 Failure mode F4 — fully binary states kill local learning signals

Realizing an energy landscape is *not enough* — susceptibility (how strongly nudging transmits through
the network) is the second requirement; at binary/phase-locked states mixed curvature can vanish and
local contrastive signals dry up [Farasat et al. 2026, "Susceptibility Bottlenecks in Equilibrium
Propagation Using Oscillator Ising Machines", [N], paper §5.4]. **Implication adopted here: recurrent
state stays multi-valued (FP16/fp32 matter, rung R16); binary-state variants exist only in the flagged
Annex B/§7 EP option**, preferably int8 states or p-bit thermal stochasticity (Camsari et al., PRX
7:031014 [V]; Singh et al., Nat Commun 15:2685, arXiv:2303.10728 [V]).

### 1.5 Design commitments (answers to F1–F4; where each lives in this spec)

| # | Commitment | Section |
|---|---|---|
| D1 | Matter ladder with gated rung upgrades (first instance: FP16 + SR + fp32 accumulators) | §4 |
| D2 | SR writeback law as a first-class, unit-tested, bit-pinned operation (the centerpiece) | §4 |
| D3 | Readout treatment mandatory from step 1: zero-init \(W_{\text{out}}\), LR split 100×, optional softcap | §3, §4.6 |
| D4 | Constant memory: no BPTT, no stored activations; per-token cost bounded | §2, §3 |
| D5 | Spine = per-token gated state learning (regime a) + streaming weight updates (regime b) | §3 |
| D6 | Phase references (unigram-\(\mathrm{H_1}\), bigram w/ escape tracking) in every eval | §6 |
| D7 | Preregistered pass/fail gate table before any run | §6.4 |
| D8 | Bit-exact batch-1 GPU pins for every quantization operation (contract, not best effort) | Annex A |

### 1.6 Honest accounting of what is inherited versus new

- Quantization machinery (STE/TWN/SR/metaplasticity recipes) is **borrowed published work** [paper §5.1–5.3] and this spec
  is an implementable synthesis, not a novelty claim of those parts.
- The combination — online byte-stream regime (a)+(b) with quantized matter + gated growth on a
  recurrent gated-state spine — is, per the research log, **genuinely open territory**; the closest
  published neighbours are μNCA 1-byte/parameter quantization as part of the objective
  (arXiv:2111.13545 [V]) and DiffLogic CA (discrete at inference only, arXiv:2506.04912 [V]) [paper §5.5].
- Every number in this spec is either cited to `paper.md`/skills inline or tagged [NEW-default] with a
  one-line rationale; §8 invites adversarial review of each [NEW-default].

## 2. Tensor Data Structures (VRAM-Constant Across Stream Length)

Notation: \(N_h =\) hidden width (default 512, §7); \(\mathrm{DT}\) = dtype; weight families:
\(W_{hv}\;(N_h\times256)\), \(W_{hh}\;(N_h\times N_h)\), \(W_{\text{in}\alpha}\;(N_h\times256)\),
\(W_{\text{hh}\alpha}\;(N_h\times N_h)\), \(W_{\text{out}}\;(256\times N_h)\), \(b\) core \((N_h)\),
\(b_{\text{out}}\;(256)\) ⇒ **param count = 3·(\(256\,N_h\)) + 2·\(N_h\)² + \(N_h\) + 256**
(W_hv, W_inα, W_out at 256·N_h each + the two hidden maps + both biases; §3.1's "not N_h×N_h"
note refers to *recurrent connectivity style*, not tensor shapes,
§8.4); **A-matter** = accumulator
matter (high-precision, math lives here); **Q-matter** = quantized matter (storage; every read
quantize-dequantizes, every write is the SR writeback rule of §4). VRAM is **constant in stream length**
— the defining budget property of the online regime [paper §1].

### 2.1 Parameter tensors

| Tensor | Shape | dt (Q-matter) | dt (A-matter) | Role / notes |
|---|---|---|---|---|
| \(W_{hv}\) (input proj) | \(N_h\times256\) | FP16 (R0) → int8/ternary (R1–R2) | — | \(W_{\text{in}}\) of §3 |
| \(W_{hh}\) (recurrent proj) | \(N_h\times N_h\) | FP16 (R0) → int8/ternary (R1–R2) | — | gated hidden half of the update; **zero-init A-matter, rung R0** |
| \(W_{\text{in}\alpha}\) (gate proj) | \(N_h\times256\) | FP16 (R0) → int8 (R1+) | — | input half of both gates |
| \(W_{\text{hh}\alpha}\) (hidden gate proj) | \(N_h\times N_h\) | FP16 (R0) → int8 (R1+) | — | hidden half of both gates; **zero-init A-matter, rung R0** |
| \(W_{\text{out}}\) | \(256\times N_h\) | FP16 (R0) | — | readout; **zero-init** (fix §1.2-2) [Mu & Li 2023, V] |
| \(b\) core (hidden/gates) | \(N_h\) | FP16 | — | biases |
| \(b_{\text{out}}\) | 256 | FP16 | — | output bias; the unigram-carrier |
| \(\alpha^\text{w}_c\), \(\alpha^\text{h}_c\), \(\alpha^\text{i}_c\), \(\alpha^\text{a}_c\), \(\alpha^\text{out}_c\) (per-slab scale COUNT per (output-channel, input-slab): \(\mathrm{rows}\times\lceil\mathrm{cols}/\mathrm{slab}\rceil\), no 64× width multiplier — see §8.4) | \(512\times4\) / \(512\times8\) / \(512\times4\) / \(512\times8\) / \(256\times8\) | int8 symmetric **per (output-channel, slab)** | — | channel scale \(\alpha_{r,s}\) §4.2, per-slab [paper §5.3 item 1; TWN per-channel α analog, arXiv:1605.04711 [V]]; slab size 64 ([NEW-default: 64-channel slabs ⇒ scale bytes = 2·(512·4) + 2·(512·8) + 256·8 = 14,336 B = 0.78 % of the 1,836,544-B weight payload at \(N_h{=}512\) — the near-per-channel 0.8 % claim holds under this count; negligible VRAM cost while keeping per-axis granularity near per-channel]; each α tensor stores (slab-count, values)) |
| Adam \(\mu_\text{w}\), \(\mu_\text{out}\), \(\mu_{\text{b,h}}\), \(\mu_{\text{b,out}}\) | as parameters | fp32 | — | first moments, **fp32, never quantized** [paper §5.3 item 3] |
| Adam \(\nu_\text{w}\), \(\nu_\text{out}\), \(\nu_{\text{b,h}}\), \(\nu_{\text{b,out}}\) | as parameters | fp32 | — | second moments, fp32 |
| \(m\), \(n\) (frequency tracker / Zipf) | \(m\): 256 int32, \(n\): 1 i64 | — | fp32 for ratio only | freq-normalized LR, §4.5 |
| \(\mathrm{age}\) (hidden/gate units × 4), \(\mathrm{age}_{\text{out}}\) | \(N_h\times4\) / 256 | u32 | — | per-matter-family age counters (mitosis/pruning) |
| Dissonance \(D_{\text{act}}\), \(D_{\text{gate}}\), \(D_{\text{out}}\); cooldown | \(N_h\) / \(N_h\) / 256 / \(N_h\) | f32/f32/f32/i32 | — | dissonance-gated growth, §5; γ = 0.95 [lineage |
| Node mask \(M_h\) | \(N_h\) | bool | — | active-unit mask (growth) |

### 2.2 Execution tensors (stream side; per-token, no history stack)

| Tensor | Shape | dt | Role / notes |
|---|---|---|---|
| \(x_t\) (current byte) | scalar u8 | — | streamed input |
| \(\mathrm{onehot}(x_{t-1})\) | \(256\) | fp32 (built from int32 store to save VRAM) | §3.1 |
| \(h_t\) (recurrent state) | \(N_h\) | rung R0–R3 (§4) | **A-matter fp32; Q-matter = rung's matter**; stored quantized between steps after R_gate fires |
| \(\alpha^\text{st}_c\) | \(N_h\times\lceil N_h/\text{slab}\rceil\) (state-run per-(channel, input-slab); 512×8 at config #1) | int8 | state-run channel scales (§4.3) |
| \(\mathrm{SR}_{\text{seed}}\) | i64 | — | ChaCha8 stream position; every SR writeback draws from it [Annex A] |
| \(\mathrm{age}_{\text{out}}\) (readout-side age counter) | 256 | u32 | **1,024 B** — tracker row declared in §2.1 must be priced in §2.2 (Round 1.5) |
| \(D_{\text{out}}\) (dissonance, readout side) | 256 | f32 | **1,024 B** — diagnostics-only channel (§5.1); declared in §2.1, priced here (Round 1.5) |

Memory at first-instance topology — **VRAM ≈ 8.85 MiB** (\(\,\approx\) MiB \(=2^{20}\) bytes):
Param count = 3·(256·N_h) + 2·N_h² + N_h + 256 (the three 256-wide maps \(W_{hv}, W_{\text{in}\alpha},
W_{\text{out}}\) + 2 hidden maps + both biases) = 3·131,072 + 2·262,144 + 512 + 256 =
**918,272** (§8.4); α-scale COUNT per (output-channel, input-slab) = rows ×
⌈cols/slab⌉ (weights-side α total 14,336 B; §8.5).

| Group | Bytes | Share |
|---|---|---|
| Weights (Q): 918,272 params × 2 B (3 256-wide maps + 2 hidden maps + \(b\) core + \(b_\text{out}\)) + trackers STRICT total 16,896 B (see note below) | 1,836,544 + 16,896 = 1,853,440 | 20.0 % |
| Channel scales (weights-side): \(2{\cdot}(512{\cdot}4) + 2{\cdot}(512{\cdot}8) + 256{\cdot}8\) | 14,336 | 0.15 % |
| Adam m,v fp32: 918,272 params × 8 B | 7,346,176 | 79.2 % |
| Instruments: \(h_t\) 512 fp32 (2,048) + \(\alpha^\text{st}_c\) 512·8 int8 (4,096) + SR seed i64 (8) + CE window 2^14 f32 (65,536) | 71,688 | 0.77 % |
| \(m\) freq (256 i32) + \(n\) (i64) + onehot store (i32) | 1,036 | 0.01 % |
| **Total (V-A, §7 config #1)** | **9,286,676** | **100 %** |

(Verify-the-sum: 1,836,544; + trackers STRICT 16,896 B = 17·\(N_h\) 8,704 (age 4·512 +
D_act/D_gate 2×4·512 + cooldown 4·512 + \(M_h\) 512) + age_out 1,024 + D_out 1,024 + per-unit
age/D ×4-family multiplier 6,144 [Round 1.5: the §2.1 \(\mathrm{age}\) N_h×4 family declaration,
priced wherever age/D are priced] = 1,853,440; + 14,336 = 1,867,776; + 7,346,176 = 9,213,952;
+ 71,688 = 9,285,640; + 1,036 = **9,286,676 ✓ closes.**) (≈ 8.85 MiB; 9,286,676/2^20 = 8.8549.
MiB = 2^20 B. The §2.3 research-max
row is 1,541,551,636 B = 1,469.93 MiB incl. the 8192²×2 B = 2^27 B V-B S_t state matrix (config #3
variant), §2.3/§7/§8.5.) (≈ 0.9 % VRAM of the v5.1
spec preset 1,051,344,384 ≈ 0.98 GiB [pin, skill teen_spec_series_lineage].) The Adam moments
dominate (79.2 %); halving them (fp32→fp16) is the **unverified and not recommended** route — paper
§5.3 item
3: "Adam moments are precision-critical; low-precision moments are where QNN papers show
breakdowns" [V-skill].

### 2.3 Scaling path table (same structure, all tensors scale as listed)

| Run | \(N_h\) | \(\mathrm{slab}\) | bytes/param (Q) | Adam fp32 bytes | Param count | VRAM total | Comment |
|---|---|---|---|---|---|---|---|
| First instance | 512 | 64 | 2 B | 8 B | = 918,272 | 8.85 MiB = 9,286,676 B | §7 config #1 (V-A); §2.2 table + §8.5 close; strict tracker-inclusive total (Round 1.5 deltas in §8.5a) |
| Scaled mid | 1,024 | 64 | 2 B | 8 B | = 2,884,864 | 27.72 MiB = 29,078,036 B | [NEW-default: same formula at N=1024, config-#2 cadence (CE 2^15 f32): params = 786,432 + 2,097,152 + 1,280 = 2,884,864; weights 5,769,728 + trackers 17,408 + α 45,056 + Adam 23,078,912 + h_t 4,096 + α^st_c 16,384 + SR 8 + CE 131,072 + m 1,024 + n 8 + onehot 4 + strict-tracker Round-1.5 delta 14,336 (12·N_h hidden age/D ×4 = 12,288 + age_out 1,024 + D_out 1,024) = 29,078,036 → total (§8.5-verified)] |
| Scaled large | 4,096 | 64 | 2 B | 8 B | = 36,704,512 | 351.0 MiB = 368,084,500 B | [NEW-default: same formula at N=4096, config-#1 cadence (CE 2^14 f32): params = 36,704,512; weights 73,409,024 + trackers 69,632 + α 573,440 + Adam 293,636,096 + h_t 16,384 + α^st_c 262,144 + SR 8 + CE 65,536 + m 1,024 + n 8 + onehot 4 + strict-tracker Round-1.5 delta 51,200 (12·N_h = 49,152 + age_out 1,024 + D_out 1,024) = 368,084,500 → total (V-A posture; V-B adds S_t per config, §8.5-verified)] |
| Research max | 8,192 | 128 | 2 B | 8 B | = 140,517,632 | 1,469.93 MiB = 1,541,551,636 B | [NEW-default: same formula at N=8192 slab 128, config-#3 cadence (CE 2^16 f32): params = 140,517,632; weights 281,035,264 + trackers 139,264 + α 1,097,728 + Adam 1,124,141,056 + h_t 32,768 + α^st_c 524,288 + SR 8 + CE 262,144 + m 1,024 + n 8 + onehot 4 + strict-tracker Round-1.5 delta 100,352 (12·N_h = 98,304 + age_out 1,024 + D_out 1,024) + V-B S_t state 8192²×2 B = 134,217,728 = 1,541,551,636 → total (§8.5-verified, and consistent with the §8.5 α table). R0-only rungs posture (§7).] |

**TWN storage (clean restatement):** 32 ternary states × 2-bit codes = 64 bits = **8 B per 32-state
word ⇒ 2 bits/state effective**, stored in the 3-byte-block layout of §A.2 [2], plus the per-(row,
slab) α. (Earlier garbled "17 bits → 1.05 B" narration deleted; TWN = 2 B/Q-scalar at R0 vs 1 B at
R2 — a compression, not an expansion.)

### 2.4 The VRAM-constant argument

The stream is processed **a single token at a time**; activations live only for one token (one
\(N_h\)-vector per §3 step), and no \(B\times\mathrm{seq}\) activation stack exists (no BPTT; e-prop
traces, if enabled in Annex C, are per-synapse not per-(batch,time)). Therefore **every tensor in
§2.1–2.2 has shape independent of stream position \(t\)**, so VRAM is constant across arbitrary stream
length — the online regime's raison d'être [paper §1: "no BPTT (no stored activations); constant
memory; per-token cost bounded"]. This replaces the v5 lineage property "VRAM-constant across window
length \(L\)" [skill teen_spec_series_lineage] with the stronger "constant, period": there is no window.

## 3. Execution Loop (Equation-Level, Per-Token)

The stream is processed one byte at a time, \(t = 0, 1, 2, \dots\); batch size is **1 for reference
semantics** (GPU may tile batches, but batch-1 must remain bit-identical, Annex A). Two learning
processes run simultaneously:

- **State learning (regime a):** every token updates the recurrent state \(h_t\) from the stream; the
  gated recurrence *is* the state learner, no weight motion required [paper §2; RWKV-7 described as
  "meta-in-context learner, test-time-training its state at every token", arXiv:2503.14456 [V]].
- **Weight streaming (regime b):** a low-LR Adam pass over all parameter groups, with SR writeback
  into the current matter rung (§4), every token by default [\(\eta \in\)
  1e-5–1e-4 for the core, standard practice, paper §2].

Notation: \(x_t \in \{0\dots255\}\) is the byte at position \(t\); \(\mathrm{oh}(x) \in \{0,1\}^{256}\)
its one-hot; \(p_{t+1} = \mathrm{softmax}(\mathrm{logits})\in\Delta^{255}\) the predicted next-byte
distribution; the actual loss target is \(x_{t+1}\) (prediction made *before* the next byte arrives).

### 3.1 Recurrent forward step (variant V-A, default: minGRU-style gated state)

Published minGRU recurrence, O(d) state, no extra activations (arXiv:2410.01201 [V]; full pseudocode in
its App. A; cheapest known port, ~100 LOC [skill online_lm_architectures_consumer]):

\(\tilde{h}_t = \tanh(\gamma\,(W_{in}\,\mathrm{oh}(x_t) + W_{hh}\,h_{t-1} + b_h))\), \(\gamma = 2/3\)
  (candidate-path RMS normalization, an explicit [NEW-default] **adoption** of the cited minGRU form's
  γ·pre-activation scaling — adopted so \(\mathrm{Var}(\mathrm{pre\tanh})\) matches the 2·N_h-hidden
  matvec at the byte-256 fan-in; removing it earlier was the v6-draft deviation recorded in §8.4)  (hidden candidate)
\(g_t = \sigma(W_{in\alpha}\,\mathrm{oh}(x_t) + W_{hh\alpha}\,h_{t-1} + b_\alpha)\)  (gate, per unit)
\(\boxed{h_t = (1 - g_t) \odot h_{t-1} + g_t \odot \tilde{h}_t}\)

Init: \(h_0 = \mathbf{0}\) (\(N_h\)-vector). The "interpolation reading" disclaimer: §3.1's
recurrence is a per-unit gated interpolation of the *candidate vector*, so it carries no \(N_h\times
N_h^\text{slab}\)-style dense per-unit recurrence map as a separate tensor; the **storage shapes**
are and remain the §2.1 tensors \(W_{hh}, W_{hh\alpha} \in \mathbb{R}^{N_h\times N_h}\) (their
columns are the per-output-channel slabs, §4.2) — consistent with the §3.6/§2.2 FLOP and VRAM
accounts, §8.4. All matvec inputs are dequantized at read time
(Q-matter → fp32), all math in fp32 A-matter, the stored \(h_t\) is quantized to its rung by §4.4 (SR
writeback) immediately after the streaming update below — for rung R16 the dequantize/quantize pair is
bit-exact-identity-preserving under SR only in expectation, which is the point (§4.2).

Precision contract per op: \(\mathrm{oh}\) built from an i32 scalar; \(\sigma\), \(\tanh\), \(\odot\)
in fp32; logits (§3.2) in fp32 **unconditionally** [paper §5.3 item 4: "Readout logits: keep fp32 for
softmax"].

### 3.2 Readout and loss

\(\mathrm{logits} = W_{\text{out}}\,h_t + b_{\text{out}}\)  (all fp32)
Optionally (config flag, default **on**, §1.2 fix 3): \(\mathrm{logits} \leftarrow \tanh(\mathrm{logits}/30)\cdot 30\)
[Gemma 2, arXiv:2408.00118 [V]; applied during training; removed/relaxed at inference per Gemma 2 practice].
\(p_{t+1} = \mathrm{softmax}(\mathrm{logits})\), \(L_t = -\log p_{t+1}[x_{t+1}]\) (nats/byte, the primary metric).
Zero-init contract: \(W_{\text{out}} \equiv \mathbf{0}\) and \(b_{\text{out}} = \log\)-uniform init at
\(t=0\); early training must run through the bias pathway (Mu & Li [V], §1.2 fix 2; t8 recipe).

### 3.3 Weight streaming update (regime b; per token, constant memory)

Let \(g_t\) (with subscript suppressed, \(\nabla\)) denote the gradient of \(L_t\). The **default
credit assignment has no BPTT** (constant memory [paper §1]):

- Readout: exact local gradients
  \(\partial L_t/\partial W_{\text{out}} = (p_{t+1} - y_{t+1})\,h_t^{\top}\),
  \(\partial L_t/\partial b_{\text{out}} = p_{t+1} - y_{t+1}\) (plain softmax-CE factor;
  Widrow-Hoff shape, "one addition and two products per connection" per DECOLLE's cost framing
  [skill reservoir_readout_online_algorithms]).
- Core (all hidden/gate weights): **one-step truncated gradient** —
  \(\partial L_t/\partial \Theta\) computed through \(h_t\) only, treating \(h_{t-1}\) as a frozen
  input. \(\delta_t = W_{\text{out}}^\top(p_{t+1} - y_{t+1})\) (dequantized \(W_{\text{out}}\)); then
  \(\partial L_t/\partial W_{hh} = \delta_t \odot g_t \odot (1 - \tilde h_t^2)\,h_{t-1}^{\top}\),
  and analogously for \(W_{in}, W_{in\alpha}, W_{hh\alpha}, b_h, b_\alpha\).
  **Honesty note (spec-level erratum candidate):** one-step truncation is a *biased* credit-assignment
  approximation; the principled BPTT-free online option (e-prop eligibility traces) is specified in
  Annex C.1 and is the sanctioned upgrade path [paper §4: "e-prop ... the principled online option for
  hidden layers"]. The default is chosen for O(1) memory and cheapest code; its bias is measured via the
  §6 gate (a held-out-CE regression versus the Annex C.1 track is a preregistered comparison).

Optimizer: Adam, fp32 moments \(m, v\) (never quantized [paper §5.3 item 3:
"Optimizer state (Adam m, v) ... keep fp16/fp32 ... low-precision moments are where QNN papers show
breakdowns"]) over **three parameter groups with separated LRs** (readout-lock fix §1.2-1):
\(\eta_{\text{out}} = 100\,\eta_{\text{core}}\) [NEW-default: strong end of the cited 10–100× range,
rationale in §1.2 (§6.1/§6.4-readout-fix ranking, not the §1.1 sticking table)],
\(\eta_{\text{core}} = 10^{-4}\) [NEW-default-instantiation of the cited 1e-5–1e-4 streaming range
[paper §2]: chosen at the top of the range; §1.1 shows RN sticking near 100 % anywhere in band, so SR
(§4.3) carries stick-freedom and η only tunes Adam's effective per-step motion — the η_out=100× split
itself is grounded in the §1.2 ranked-fix hierarchy (§6–§8), not the sticking curve].
\(\eta_{\text{b,out}} = \eta_{\text{out}}\) (bias of the readout is the unigram carrier; it gets the
fast group so the \(2{\times}\)-LR split of fix §1.2-1 is realized inside one Adam group).

After the Adam step produces the fp32 value \(W^\ast\), the **only** way \(W^\ast\) reaches matter is
the SR writeback of §4.3: \(W_q \leftarrow \mathrm{SR}(W^\ast; \text{rung})\). There is no fp32
*master* copy of weights: matter is the storage; the fp32 accumulator value is transient
(per-writeback). This is the lsnn-fused-accumulator precedent — quantized storage with high-precision
accumulators (fused fixed-point DELW + f16-pair EPSA, 4 B/syn storage; subtask A reviewed SHIP 2026-12-09
[skill lsnn_part1_memory_vram]).

### 3.4 Variant block V-B (explicitly specified): RWKV-7-style delta-rule state learning

V-B replaces (augments) the V-A interpolation with an outer-product delta-rule state, the published
"test-time-train the state at every token" mechanism (RWKV-7 "Goose", arXiv:2503.14456 [V]; the
Titans/TTT/neural-memory family [paper §2]). State is a matrix \(S_t \in \mathbb{R}^{d_s\times d_s}\),
VRAM-constant:

\(\beta_t = \sigma(w_\beta^{\top}\,\mathrm{oh}(x_t) + b_\beta) \in (0,1)\)  (write strength per token)
\(S_t = S_{t-1}(I - \beta_t\,k_t k_t^{\top}) + \beta_t\,k_t v_t^{\top}\)  (delta rule: state *replaces* its own projection of \(k_t\))
\(k_t = \mathrm{ normalize}(W_k\,\mathrm{oh}(x_t)),\; v_t = \mathrm{normalize}(W_v\,\mathrm{oh}(x_t))\),
\(h_t = \phi(W_r\,S_t) \in \mathbb{R}^{N_h}\) (readout projection into the V-A readout path)

[SNEW] — no such tag: all of the above trace to the published delta-rule family. Defaults not pinned by
`paper.md` §2/§0.3, tagged: single head \(d_s = N_h = 512\), \(k_t, v_t\) unit-normalized
[NEW-default: normalization choice; keeps \(\beta_t k k^{\top}\) spectrum in (0,1) so the state
contraction is stable without a tuned spectral radius], \(S_0 = \mathbf{0}\), \(W_r\) identity-shaped
slab parameterization, \(\mathrm{normalize}\) = L2 over the 256-dim vector. Full per-token pseudocode is
in the source papers (arXiv:2503.14456 App. G/H; no verified Rust *training* implementation exists —
web-rwkv is inference-only [skill online_lm_architectures_consumer], which is exactly why this variant
is a spec block rather than a port note). V-B state \(S_t\) follows the same matter ladder as \(h_t\)
with **R0 FP16 + SR** gating (no earlier state rung: matrix-state error accumulation via rank-1 writes
is the sensitive case, §1.3/F3). V-B is *not* the first-instance default (§7); it is the second rung of
the build plan (paper §7 phase 3).

### 3.5 Execution loop, numbered (per token)

Step 1: Receive byte \(x_t\); build \(\mathrm{oh}(x_t)\) (i32→onehot fp32).
Step 2: Dequantize all Q-matter read in this step (\(W_{in}, W_{hh}, W_{in\alpha}, W_{hh\alpha},
W_{\text{out}}\), biases, scales) via §4.2; assemble effective weights \(W_{\text{eff}}\).
Step 3: Forward recurrence (§3.1, or §3.4 for V-B) → \(h_t\); logits, softcap, softmax, CE \(L_t\)
(§3.2). Logits/loss **fp32 always**.
Step 4: Compute gradients (\(\partial\)readout exact; \(\partial\)core one-step-truncated, §3.3);
apply Adam per group (fp32 moments); obtain fp32 \(W^\ast\).
Step 5: SR writeback: \(W_q \leftarrow \mathrm{SR}(W^\ast)\) at the current rung for each matter family
(§4.3); one ChaCha8 draw per written scalar; update \(\mathrm{SR}_{\text{seed}}\) stream position.
Step 6: State matter update: \(h_t \leftarrow \mathrm{SR}(h_t^{\text{fp32}})\) at the current *state*
rung **only if** the R_gate has fired (§4.4); else store fp32/re-evaluated rung value as specified.
Step 7: Instrumentation: update \(m\) (frequency tracker), \(\mathrm{CE}_{\text{window}}\) (decay 0.995),
dissonance accumulators (§5), age counters.
Step 8: Every \(T_{\text{evo}}\) steps run the structural gate (mitosis/pruning/synaptogenesis, §5).
Step 9: Every \(W_{\text{eval}}\) steps run the held-out eval protocol (§6.2) — this may pause the stream
for the eval window; CE accounting for the paused bytes is *not* counted in online CE (documented
behaviour, gate-relevant).

### 3.6 Per-token cost table (FLOPs counted from §2.1 shapes; arithmetic, not benchmark)

| Track | d = 512 (first instance) | d = 4096 (scaled) | Notes |
|---|---|---|---|
| Forward projection (V-A) | 2.0972 MFLOPs | 75.5 MFLOPs | 3·(256·d) + 2·d² + d·256 MACs × 2 flops/MAC (1,048,576 MACs → 2,097,152 flops at d=512); explicit shape factor ×36 at d=4096 (4·(256d)+2d² shape) |
| Core recurrence (one-step truncated gradient; candidate + gate paths) | 4.1943 MFLOPs | 151.0 MFLOPs | 2× the forward-projection flops (same matvec shapes, transposed), ×2 flops/MAC; ×36 shape at d=4096 |
| Readout gradient (outer product) | 0.26 MFLOPs | 2.10 MFLOPs | 256×d MACs × 2 flops/MAC |
| Adam elementwise (fp32, 918,272 params) | ≈ 4.59 MFLOPs | ≈ 183.5 MFLOPs | ~5 flops/param incl. sqrt; ×40 params at d=4096 |
| SR draws | 918,272 + 512 | 36,704,512 + 8,192 | 1 draw/writeback (paper §5.2); RNG cost |
| SR draw overhead (added line, Round 1.5) | ≈ 1.84 MFLOPs | ≈ 0.07 MFLOPs | adds ~2×(draws) flops/byte depending on rung; reference §4.3 — the Total row keeps the file's printed 0.92/0.07 SR reads (rung-dependent), so the sum closes |
| **Total** | **≈ 12.06 MFLOPs/byte** | **≈ 412.2 MFLOPs/byte** | line-sum (d=512): 2.0972 + 4.1943 + 0.26 + 4.59 + 0.92 = **12.0615 ≈ 12.06** ✓ (printed sum of the file's round-1-rounded components; the ≈2-flops/draw overhead read is 1.84, rung-dependent, §4.3); d=4096: 75.5 + 151.0 + 2.10 + 183.5 + 0.07 = **412.17 ≈ 412.2** (column = d=512 convention × explicit shape factors; the stale ≈663 column double-counted and is removed). no published tokens/s exists for 1–50 M delta-rule models on consumer hardware [V-skill online_lm_architectures_consumer] — wall-time/byte is a §6 measurement, never a prediction |

(*) Table footnote: all FLOPs in this table count **2 flops per MAC** (one multiply + one add), the same convention as the d=512 rows; the per-config (d=4096) column equals the d=512 convention scaled by the explicit shape factors stated per row (forward/recurrence ×36, readout ×8, Adam ×40 at d=4096). If a per-config column was stale it is recomputed from shapes; this footnote states the convention. The earlier 4-flops-per-MAC double counting is removed (Round 1.5).

The e-prop Annex C.1 track adds per-synapse trace updates: ~25–50 MFLOPs/token at 4096-d readout scale
(per the paper's cost table [paper §4]; ≈2–4× forward traffic); for d = 512 scale proportionally
(≈ 6–12 MFLOPs/byte, ≈ 3–5× the 2.0972 MFLOPs forward row, Round 1.5 convention). FORCE diagonal-P readout (Annex C.2): 16k flops/class/token × 256 ≈ **4.2
MFLOPs/token** at d = 4096 (cheap, feasible); full-matrix P is **not CPU-feasible**:
\(4096^2 \times 256 = 17\) GB paper §2.

## 4. Quantisation and SR Writeback Laws (Matter Ladder)

This is the spec's centerpiece section. It implements the engineering recipe of paper §5.3 **exactly**
("What to quantize, in what order"), as a strictly ordered ladder of *matter rungs* with explicit
gate conditions between rungs.

### 4.1 The matter ladder

| Rung | Name | Q-dtype (weights) | Scale law | State dtype | First eligible | Status in this spec |
|---|---|---|---|---|---|---|
| R0 | "FP16+SR" | FP16 (RTNE storage) | global | FP16 (SR) | t = 0 | **DEFAULT first instance, MANDATORY** |
| R1 | "int8 + SR" | int8 symmetric | per (output-channel, slab) | FP16 (SR) | see gate G1 | first staged upgrade |
| R2 | "ternary + SR" | TWN \(\{-\alpha,0,+\alpha\}\) | per (output-channel, slab) | FP16 (SR) | see gate G2 | second staged upgrade |
| R3 | "int8 state" | int8 (weights at R1/R2 rung) | per (channel, slab) | **int8 (SR)** | see gate G3 | state requantization, gated last |

Order rationale [paper §5.3]: (1) "Weights \(W \to\) int8 symmetric per-output-channel (or ternary TWN)
+ fp32/f16 accumulator + SR writeback. First and safest." (2) "Recurrent state \(h \to\) int8 (or fp16)
**only after weights are stable**; SR again on state writeback; recurrent-error-accumulation literature
says requantization noise compounds per step." (3) "Optimizer state (Adam m, v) and eligibility traces:
keep fp16/fp32." (4) "Readout logits: keep fp32 for softmax (and a Gemma-2-style logit softcap … if
instability appears)". The DEFAULT first instance per supervisor decision is rung R0
(**FP16 matter weights + STOCHASTIC-ROUNDING writeback + fp32 accumulators — the most powerful single
lever**): R0 is not a degenerate rung, it is the configuration where SR alone must carry the whole
anti-sticking burden (F1), and it is the rung against which every later rung is ablated.

Rung uniformity rule: all four weight-matter families (\(\mathcal{W}\), \(\mathcal{C}\), \(\mathcal{I}\),
\(\mathcal{O}\)) sit on the same weight rung at any time \(t\) (single global knob) EXCEPT the
age-differentiated exception of §5.4 (newborn units start one rung finer) [paper §5.3 item 5:
"or per-unit: newly-mitosed units fp16 'young matter', mature units int8/ternary (age-differentiated
matter maturity)"].

### 4.2 Quantize–dequantize laws per matter type (exact equations)

**FP16 Q-matter (R0).** Quantize: \(q = \mathrm{RTNE}_{16}(w)\) — the IEEE-754 round-to-nearest-even
f32→f16 conversion (GPU-native; bit-pinned in Annex A; the lsnn EPSA precedent ships manual
pack/unpack with exact subnormals and ±65504 saturation [skill lsnn_part1_memory_vram]). Dequantize:
\(w = q\) (FP16→FP32 is exact). Dynamics: all math fp32; *repeated RTNE* between steps is what destroys
updates (F1) — with SR writeback (§4.3) this rung is unbiased *in expectation in the limit of small
steps, exactly for the two-sided rounding* [the published claim is the expectation identity of §4.3;
FP16 has variable \(\delta_{|w|}\), so the ladder draw uses the local ulp].

**int8 symmetric per-(channel,slab) Q-matter (R1).** For a row \(r\) (output channel) and slab
\(s\): \(\alpha_{r,s} = \max_j |w_{r,j}, j \in s| / 127\); codes \(c_{r,j} = \mathrm{clip}(\mathrm{round}(w_{r,j}/\alpha_{r,s}), -127, 127)\);
dequantize \(w_{r,j} = \alpha_{r,s}\,c_{r,j}\) (exact int arithmetic, then one fp32 multiply).
Per-channel provenance: TWN's per-channel L2-optimal scale α [TWN, Li & Liu, arXiv:1605.04711 [V];
paper §5.3 item 1 "int8 symmetric per-output-channel"]; slab subdivision is this spec's
[NEW-default: storage/VRAM trade, §2.1].

**Ternary TWN (R2).** Per (row, slab), mean-abs threshold
\(\Delta = 0.75\,\mathrm{mean}(|w_j|, j \in \text{slab})\) [NEW-default-instantiation of the cited TWN
recipe, which leaves the exact thresholding variant open per-channel; the mean-abs Δ is the standard
TW construction]: \(c_j = \mathrm{sgn}(w_j)\cdot \mathbf{1}[|w_j|>\Delta]\);
\(\alpha = \mathrm{mean}(|w_j| : c_j \neq 0)\); dequantize \(w_j = \alpha\,c_j\).
Storage: 2-bit Trit codes, 5 Trit/Trit pairs per 3-byte block (§2.3).

**State (A↔Q) matter (R0 state = FP16, R3 = int8).** State rung quantizes the *stored*
\(h_t\) (between tokens); every read dequantizes (exact). The state writeback is ALWAYS the SR rule
(§4.3) once the R_gate has fired, and §3 step 6 applies it; before the gate fires, the fp32 value is
stored directly (A-matter storage, no writeback quantization at all).

### 4.3 The stochastic-rounding writeback law (the centerpiece equation)

A writeback is any event that lowers a fresh fp32 value \(w^\ast\) into Q-matter with current local
resolution step \(\delta(w) = \mathrm{ulp}(w; \text{rung})\) (FP16: local ulp; int8: \(\alpha_{r,s}\);
ternary: \(2\alpha_{r,s}\) between adjacent achievable magnitudes). The law is:

\(w_q = \lfloor w^\ast/\delta \rfloor\,\delta + \delta\cdot\lceil\xi^2\rceil\),
\(\xi = (w^\ast/\delta - \lfloor w^\ast/\delta \rfloor) \in [0,1)\),
where \(\lceil\xi\rceil = 1\) if the * Bernoulli variable \(b \sim \mathrm{Bernoulli}(\xi)\) returns 1,
else 0. I.e. quantize down always, **then add one step with probability equal to the remaining fraction**:

\(\boxed{\text{SR}(w^\ast) = \lfloor w^\ast/\delta\rfloor\delta \;+\; \delta\cdot\mathrm{Bernoulli}\!\Big(\frac{w^\ast/\delta - \lfloor w^\ast/\delta\rfloor}{1}\Big)}\)

**Unbiasedness (verbatim-level):** \(E[\Delta W_q] = \Delta W\) — "the value written equals, in
expectation, the float update" [paper §5.2]. *Proof sketch (two lines):*
\(E[\mathrm{SR}(w^\ast) - w_q^{\text{anchor}}] = \delta\!\left[0\cdot(1-\xi) + 1\cdot\xi\right] = \delta\,\xi = (w^\ast - w_q^{\text{anchor}})\),
where \(w_q^{\text{anchor}} = \lfloor w^\ast/\delta\rfloor\delta\) is the round-down — the expected
written increment equals the true residual; summing over writes, cumulative quantization error is a
martingale (zero drift), unlike RTNE whose error is sign-biased toward "no movement" (F1).

Cost per writeback: **1 random draw + 2 flops** [paper §5.2 "Costs: 1 random draw per writeback;
accumulate in fp32/f16, quantize on write"]. RNG: ChaCha8 on the host seed chain
\(\mathrm{SR}_{\text{seed}}\), one draw per written scalar; the same draw stream (deterministic given
seed + step index) must be reproduced bit-exactly by the GPU path (Annex A) — GPU SR uses the SAME
ChaCha8 counter stream, fetched into the kernel as a pre-expanded key block per writeback window
[NEW-default: this concrete GPU SR-RNG mechanism is a spec-level design choice; paper.md only fixes
the "1 draw per writeback" cost, not the RNG plumbing].

**Ablation requirement (paper §7 phase 2, gate):** RN vs SR must be a first-class A/B — measure
**stuck-synapse fraction** (share of matter scalars whose code did not change over an eval window)
and online CE under both writeback rules; the preregistered expectation is SR ≥ RN in online CE and
stuck-synapse fraction ~0 under SR [paper §7 phase 2 gate: "SR ≥ RN in online CE; stuck-synapse
fraction ~0 under SR (per §5.2 expectation)"].

### 4.4 State requantization gate (\(\mathrm{R_gate}\), paper §5.3 items 2 + "only after weights are stable")

All windows in this gate are counted in **scheduled eval ticks** (§6.2 cadence: one tick per
\(2^{14}\) processed training bytes), not raw tokens — so the window is machine-checkable and immune
to eval-pause pauses; the "scheduled eval tick" set is disjoint from the G-weight interrupt set below.

The state rung may only leave the pre-gate posture (fp32 storage) after ALL of:

- (G-weight) Weight matter has sat at the *same* rung for **16 consecutive scheduled eval ticks**
  with (i) ΔCE_rel within the G-CE budget between consecutive ticks and (ii) **zero**
  unscheduled interrupts (§4.7 set) in the window. 16 × \(2^{14}\) = \(2^{18}\) bytes keeps the
  originally contemplated 2^18-token window magnitude (equivalent in bytes at the config-#1 token
  = byte identity — stated honestly: tokens and bytes coincide 1:1 for a per-byte stream).
  [NEW-default: tick-based restatement of the 2^18 window, chosen so the condition is mechanically
  checkable at the existing eval cadence];
  the window also spans ≥ 1 growth period (400-tick cooldown vs 16-tick window per the §5
  token→tick conversions, 51,200 tokens = 3.125 ticks at 16,384 tokens/tick).
- (G-SR) SR is verified active on the state writeback path (assertion, F3: "SR limits error accumulation
  under repeated requantization", arXiv:2611.10991 [N]).
- (G-CE) Held-out CE (§6.2) has not regressed by more than \(+2\%\)** relative to the pre-gate
  reference between consecutive scheduled eval ticks [NEW-default: 2% relative-CE regression budget;
  chosen so small quantization-induced drift is tolerated but a phase collapse (back to H1) trips the
  gate — H1-escape gains are ≫2% by construction, §6].

When the R_gate fires, state runs climb **one rung per firing** (fp32 → FP16+SR → int8+SR), never two
[NEW-default: one-rung-per-gating conservative default; matches the ladder's "gated upgrades" design
philosophy and keeps F3's accumulation observable per rung]. With the tick-window above the §4.7
transition rungs R1–R3 are live (the old token-proportional window was not checkable at the eval
infrastructure's cadence); the P3 "per rung reached" reporting (§6.5) is now executable per the same
windows.

Error-accumulation accounting (mandatory instrumentation once state rung ≠ fp32): maintain
\(\bar{e}_{\text{state}}(t) =\) EMA (decay 0.999 [NEW-default: ≈1000-token memory; matches the
CE-window instrument family] ) of \(\lVert h_t^{\text{fp32}} - \mathrm{deq}(\mathrm{SR}(h_t^{\text{fp32}}))\rVert / \lVert h_t^{\text{fp32}}\rVert\); if the EMA exceeds 0.05
[NEW-default: 5% relative state-noise budget, same conservative class as G-CE] the state rung must be
lowered by one rung (mandatory revert — an asymmetric gate, not advisory).

### 4.5 Frequency tracking (Zipf) — status change, honestly stated

The lineage's Zipf-normalized LR \(\eta_b = \eta/\sqrt{f_b + 0.01}\) [lineage v2.1+] is **retained as
optional (off by default)** — see the errata note in §8 [NEW-default: dropping it from the default
path because (i) the Adam per-group machinery already normalizes gradient scale per coordinate,
(ii) the unigram-plateau mechanism hypothesis that motivated per-byte LR shaping in the TEEN engines
is explicitly NOT established (paper §10: "The 'readout-bias dominance causes unigram collapse'
mechanism is still *your* hypothesis"), and (iii) an unnormalized LR is one less coupling to pin on
GPU]. The raw frequency tracker \(m\) (§2.1) stays mandatory — it feeds phase diagnostics and the
unigram-H1 reference (§6.1), not the LR.

### 4.6 Dtype law summary (the whole ladder in one table)

| Quantity | dtype | Never / always |
|---|---|---|
| Weight + bias Q-matter | rung dtype (§4.1) | always quantized on writeback, SR rule only |
| Accumulators (per-writeback fp32 value \(w^\ast\)) | fp32 | never stored long-term; exist only inside step 4→5 of §3 |
| Adam moments \(m, v\) | fp32 | never quantized; never persisted to savefiles (Annex A) |
| Eligibility traces (Annex C.1, if enabled) | fp16 or fp32 | paper §5.3 item 3: "keep fp16/fp32" |
| Recurrent state A-matter | fp32 | all math; storage per state rung |
| Recurrent state Q-matter | rung dtype (post-gate) | SR writeback only; F3 accounting active |
| Logits, softmax, CE | fp32 | paper §5.3 item 4; softcap optional but default-on (§1.2) |

### 4.7 Gate conditions between rungs (consolidated, preregistered)

| Transition | Gate condition (all required) | Source of the condition |
|---|---|---|
| R0 → R1 | G-weight + G-CE + stuck-synapse fraction at R0 measured < 1% over last eval window (SR verified) | stuck fraction is the paper §7 P2 metric; "SR ≥ RN" gate |
| R1 → R2 | G-weight + G-CE + int8 online-CE parity within +2% of the R0 reference (an explicit ablation run must exist) | paper §7 P2/P3 gated ablation practice |
| R2 → (optional R3) | G-weight (16 scheduled eval ticks, §4.4) + G-CE + zero unscheduled interrupts since last structural event | state requantization only after weights stable [paper §5.3 item 2] |
| any → any (revert) | mandatory when G-CE or (R3) \(\bar e_{\text{state}}>0.05\) fires | §4.4 revert asymmetry |

G-CE fires when: most recent held-out CE at candidate rung > pre-transition reference × 1.02
(§4.4). **Interrupt-set discipline (mechanically checkable, §8.4 round-1):** the *unscheduled*
interrupt set is exactly {mitosis fire, pruning fire, **unscheduled** pause on the live stream,
user interrupt, event anomaly, matter-ladder manual override via CLI, `--force-rung`}; **scheduled
eval pauses (§3.5 step 9) are explicitly NOT interrupts** — eval-pause bytes are uncounted for
gate timers by design (§6.2 documented behaviour), and "stability" is counted in scheduled eval ticks
exactly so eval pauses cannot perturb the window. \(T_{\text{eval}}\) is DEFINED as the number of
processed training tokens per scheduled eval tick (= \(W_{\text{eval}}\), default \(2^{14} =
16{,}384\) bytes/tick at config #1); the former "pause exceeding \(T_{\text{eval}}/2\)" clause is
replaced by this tick-based interrupt enumeration (§8.4: T_eval was referenced but not defined). In all
fire cases the gate timers reset and the R_gate candidate window restarts [NEW-default: the interrupt
set is now explicit so "weights are stable" is mechanically checkable at tick resolution, not
judge-decided].

## 5. Growth: Mitosis and Pruning on the Recurrent Spine

Structural growth is inherited from the lineage invariant — dissonance-gated mitosis, weak-edge
pruning, cooldown/age trackers ("structure adapts, energy settles", §1.0 family table) — and is
re-derived here for the recurrent spine. Events act on **units** (mask \(M_h\), §2.1) and on **rows**
of the per-unit projections, never on tensor shapes, so VRAM stays constant in stream length (§2.4).
Every structural fire is a §4.7 **unscheduled** G-weight interrupt (eval ticks are *excluded* by
definition, §4.4): the gate timers reset and matter-ladder candidate
windows restart. All structural decisions are computed **host-side** from readback statistics and
applied as row/patch writes (the teen3-F8 precedent: a device-side structural patch kernel is
unsound; batched readback + host apply [skill teen_spec_series_lineage]) — contract in Annex A.3.

### 5.1 Per-token dissonance instrumentation

The lineage dissonance \(D \leftarrow \gamma D + \mathrm{mean}(\eta\,|\Delta s|)\) is a batch
statistic over nudged free/clamped state differences; the per-token loop replaces its input with
exact per-unit state-revision statistics (step 7 of §3.5; \(\gamma = 0.95\) pinned in §2.1):

\(d_{\text{act},c} = |h_{t,c} - h_{t-1,c}| = g_{t,c}\,|\tilde h_{t,c} - h_{t-1,c}| \in [0,2]\) —
  gated rewrite magnitude (the exact per-token analogue of the lineage \(|\Delta s|\))
\(d_{\text{gate},c} = 4\,g_{t,c}(1-g_{t,c}) \in [0,1]\) — gate indecision (maximal at \(g = 0.5\))
\(d_{\text{out},b} = |p_{t+1,b} - y_{t+1,b}|\) — per-byte prediction disagreement (evaluated when
  \(x_{t+1}\) arrives; uses the already-computed \(p_{t+1}\) of §3.2, no extra forward pass)

EMA law (lineage form, unnormalized, \(\gamma = 0.95\) ⇒ ≈ 20-token memory):
\(D_{\text{act},c} \leftarrow 0.95\,D_{\text{act},c} + d_{\text{act},c}\), identically for
\(D_{\text{gate}}\) and \(D_{\text{out}}\) (tensors §2.1).
[NEW-default: per-token dissonance statistics are new definitions — the lineage batch-mean over
free-vs-clamped state motion has no per-token analogue in the sources; the three forms above are the
closest exact analogues (state revision forced by data = the gated interpolation itself; disagreement
= the softmax residual).] Roles: \(D_{\text{act}}\) drives mitosis and pruning (§5.2, §5.3);
\(D_{\text{gate}}\) is a secondary prune signal (saturated-gate veto, §5.3); \(D_{\text{out}}\) is
**diagnostics-only** (the byte-level surprise channel feeding §6.2 phase tracking) — no structural
decision reads it.

### 5.2 Mitosis on the recurrent spine

**Trigger (all required, checked at every structural gate, cadence \(T_{\text{evo}}\), step 8 of §3.5):**
(1) \(t \ge t_{\text{warm}}\) (warmup guard); (2) \(\mathrm{cooldown}_c == 0\);
(3) \(\mathrm{age}_{c,\text{act}} \ge A_{\text{min}}\); (4) \(D_{\text{act},c} > \theta_{\text{split}}\);
(5) \(M_h[c] = 1\); (6) free capacity \(N_{\max} - N_{\text{active}} > 0\).

Constants: \(T_{\text{evo}} = 128\) tokens [NEW-default: a 2^7-token structural cadence, fixed by
§5's constant table which prices the lineage 400-cycle cooldown as \(400\,T_{\text{evo}} =
51{,}200\) tokens — 128 is the only \(T_{\text{evo}}\) consistent with that pinned statement];
\(t_{\text{warm}} = 2^{16}\) tokens [NEW-default: the measured teen5 failure shows dissonance peaks
live only in the warmup transient (d peaks 3.81–4.05 within the first ≈32 evolution ticks at spec
geometry, skill teen_spec_series_lineage); one-quarter of a §4.4 R_gate window (16 eval ticks) excludes that regime from
ever firing growth]; \(T_{\text{cool}} = 400\,T_{\text{evo}} = 51{,}200\) tokens [lineage cooldown 400
[v4.0; v2.1 had 500], conversion to token counts §8.4]; \(A_{\text{min}} = 200\,T_{\text{evo}} = 25{,}600\)
tokens [lineage age > 200 [v4.0]; token conversion [NEW-default]]; \(K_{\text{split}} = 8\) births per
tick [lineage top-8 selection, v3.0].

**Selection:** among trigger-satisfying units, top-\(K_{\text{split}}\) by \(D_{\text{act}}\)
descending; ties broken deterministically by splitmix hash (Annex A.3).

**Child construction (per-unit, V-A row convention of §3.1).** Parent row \(P\), free slot \(C\):
1. Copy incoming rows \(W_{in}[C,:]\), \(W_{hh}[C,:]\), \(W_{in\alpha}[C,:]\), \(W_{hh\alpha}[C,:]\)
   and biases \(b_h[C], b_\alpha[C]\) from \(P\); apply multiplicative jitter
   \(w \leftarrow w \cdot e^{\mathcal N(0,\sigma_m)}\), \(\sigma_m = 0.2\) [v2.1 mutation σ].
2. Exclusive 50/50 partition of each incoming edge set by splitmix32\((c, j, \text{salt})\) parity:
   the owner keeps \(w\); the non-owner receives bridge \(0.05\,w\) [v2.1 fix #5: exclusive 50/50
   mitosis + bridge 0.05].
3. Outgoing columns \(W_{hh}[:,C]\), \(W_{hh\alpha}[:,C] \leftarrow 0\): the child is receive-only at
   birth; synaptogenesis (§5.3) grows its outgoing edges.
4. State clone: \(h_C(t) := h_P(t)\) — twins start in the identical dynamical basin and diverge
   through the jittered inputs; zero-injecting \(h_C\) would be an F3-class state discontinuity
   [NEW-default: state-clone rule; keeps the newborn's gate \(g_C\) and candidate \(\tilde h_C\)
   well-defined from token 0 without a transient spike].
5. Trackers: \(\mathrm{age}_C \leftarrow 0\); \(\mathrm{cooldown}_C \leftarrow \mathrm{cooldown}_P
   \leftarrow T_{\text{cool}}\); \(D_{\text{act},C} \leftarrow D_{\text{act},P}\) (twins are born
   equally dissonant; post-jitter dynamics separate them).
6. Matter: the child inherits the parent's rung; the **first SR writeback of the new rows recomputes
   the per-(row, slab) scales from the post-jitter fp32 values** per §4.2 (α = max|w|/127, or the
   TWN α over nonzeros) — parent scales are never inherited [scale recompute is the §4.2 law applied
   to the new row; copying parent scales would break the per-slab max-abs invariant]. State entries
   of the clone flow through the normal state-writeback path (§4.4 posture) with their scales
   recomputed at the next state writeback.
7. Variant V-B: the same machinery applies to the readout-projection units (rows of \(W_r\), §3.4);
   the delta-rule state \(S_t\) is spine-level and is never split.

**Birth-cap honesty (measured lesson #1).** Growth headroom = \(N_{\max} - N_{\text{active}}\),
exactly. First instance: \(N_{\text{init}} = 256\) of \(N_{\max} = 512\) [NEW-default: half-capacity
initialization ⇒ exactly one full mitosis wave of headroom, mirroring the lineage N_init < N_max
practice without its fiction] ⇒ **256 births total**. When the pool is exhausted, the gate becomes a
logged no-op (a persisted birth-limited counter, Annex A.2) and is never silently retried. This
directly encodes the measured contradiction [skill teen_spec_series_lineage, #1]: the v1–v5 specs
advertised `max_pairs` headroom, but the birth cap \(\min(\text{pairs},128)\) made it **fiction** —
"mitosis never fires above hidden=128" regardless of configured capacity. v6 states headroom as a
counted, persisted quantity per instance (§7).

**Measured-regime paragraph (the calibrated-threshold rule).** Measured on teen5 [skill
teen_spec_series_lineage, #1]: at spec geometry with the inherited absolute \(\theta_{\text{split}} = 3.5\),
**0 splits over 8 ticks** at η = 0.30; the dissonance peak (3.81–4.05) exists only in the warmup
transient (ticks 18–32); the first spec-scale mitosis appeared only after raising the learning rate
to η = 0.50 (hidden 128 → 132). Two lessons, encoded as rules:
1. **Absolute θ thresholds do not transfer across dissonance normalizations.** v6 therefore derives
   \(\theta_{\text{split}}\) from this engine's own measured D distribution (§5.5 calibration); the
   interim default \(0.05\) [NEW-default: placeholder pending calibration, order-of-magnitude from
   the normalized-EMA range of d (typical sustained conflicts 0.05–0.5 within a 20-token window)]
   must be regenerated by the calibration protocol before any P3+ run of §6.4.
2. **Raising η to rescue an under-firing threshold is prohibited.** It worked in the lineage only as
   an accident of a differently-scaled statistic. If mitosis never fires post-calibration on a stream
   with genuine conflict, the remedy is recalibration (§5.5) or the warmup/age guards — never η. The
   LR split of §3.3 belongs to the readout-fix machinery (§1.2) and is structurally independent.

### 5.3 Synaptogenesis and pruning

**Synaptogenesis** (lineage invariant: pair uncoupled elements on high co-activation, \(w = +0.01\)).
§2 carries no co-activation tensor, so the lineage clamped co-activation gate
(\(|C_{ij}| > \theta_{\text{corr}}\), v5.1 §4) is replaced at the tick by a score proxy computed from
live tensors: for each unit that received a birth this tick, its outgoing column receives
\(w_{\text{syn}} = +0.01\) on the top-\(K_{\text{syn}} = 4\) [NEW-default: concrete links-per-birth
budget; the lineage leaves the pairing rule's arity open] presynaptic units \(j\) maximizing
\(s_j = |h_{t,j}|\,(D_{\text{act},j} + 10^{-3})\), subject to \(s_j > \theta_{\text{syn}}\),
\(\theta_{\text{syn}} = 0.02\) interim [NEW-default: no co-activation accumulator exists in §2.1 —
the lineage correlation tensor is a B×N batched statistic that would break the constant-VRAM
execution set; the magnitude×dissonance score is the cheapest same-philosophy proxy (recorded in
§8's errata)].

**Pruning (weak-edge aging, adapted to unit granularity).** Candidate (all required):
\(M_h[c] = 1\); \(\mathrm{age}_{c,\text{act}} \ge A_{\text{prune}} = 25{,}600\) tokens;
\(D_{\text{act},c} < \theta_{\text{prune}}\) AND \(D_{\text{gate},c} < \theta_{\text{prune}}\)
(persistently quiet AND not a saturated-gate slow integrator); weak-edge condition
\(\rho_c < w_{\min}\) where \(\rho_c = \max(\max_j |W_{in}[c,j]|, \max_j |W_{hh}[c,j]|)\) over active
columns and \(w_{\min} = 0.005\) [lineage weak-edge threshold: "magnitude stays below 0.005 for 200
evolution cycles", v2.1+]. Action: at most \(K_{\text{prune}} = 8\) deactivations per tick
[NEW-default: v3.0's top-8 budget extended to prunes; bounds structural-event pressure per tick; the
§4.4 window survives a full event budget cleanly by design], executed
**before** mitosis in the same tick so freed slots are immediately reusable (the v2.0 revolving
door). \(M_h[c] \leftarrow 0\); the unit's rows/columns/scales/bias are zeroed (code-level,
re-enterable only via a fresh birth); trackers cleared; a logged F3-adjacent event records the state
drop \(h_c \to 0\) at the next forward step.
**Honest scope note:** the lineage weak-edge aging is per-**synapse**, with a per-synapse
low-magnitude age over 200 cycles; §2.1's tracker budget is per-unit (\(\mathrm{age}\): \(N_h\times4\))
— per-synapse age counters are not representable there. The unit-level adaptation above
(persistent-quiet EMA + old-age floor + weak-edges-now) is the closest faithful compression; recorded
in §8.

### 5.4 Age-differentiated matter maturity (paper §5.3 item 5)

Flag `--young-matter` (default **off**). When on, and only when the global weight rung ≥ R1: units
with \(\mathrm{age}_{c,\text{act}} < A_{\text{young}} = 25{,}600\) tokens [NEW-default: one \(A_{\text{min}}\)
of maturation; paper §5.3 item 5 ("newly-mitosed units fp16 'young matter', mature units
int8/ternary") leaves the young/mature boundary open] are held **one rung finer** than the global
rung — exactly the exception §4.1's rung-uniformity rule permits. Read path: per-unit rung lookup in
the dequantize step (§3.5 step 2); write path: SR (§4.3) at the unit's own rung; per-(row, slab)
scales remain per-rung as in §4.2. At the default R0 configuration (FP16 everywhere) the exception is
**vacuous** — there is no finer rung — stated so nobody enables it at R0 expecting an effect. The
age-differentiated arm appears in §6.4 only as a flagged P5 research run (mitosis-growth vs
fixed-size comparison, paper §7 phase 5).

### 5.5 Structural-constant calibration (measured, preregistered) and event budget

Protocol (preregistered; runs before gate P3 of §6.4): with §7 config #1 exactly, stream a
calibration corpus \(C_{\text{cal}}\) of \(2^{20}\) tokens [NEW-default: ≥ one §4.4 R_gate
candidate window (16 scheduled eval ticks = \(16\times2^{14} = 2^{18}\) bytes at the §6.2 eval
cadence) plus the \(2^{16}\) warmup guard, so both the transient and sustained dissonance regimes are
sampled]; record \(D_{\text{act}}\) at every structural tick **excluding the first \(2^{16}\)** warmup
tokens; set \(\theta_{\text{split}} :=\) p99.9 and \(\theta_{\text{prune}} :=\) p1.0 of the recorded
tick distribution [NEW-default: percentile anchors, chosen so mitosis is a rare event
(≲ 1 candidate per 10³ ticks) and pruning candidates are the quiet tail]. If the distribution is
degenerate (p99.9 below 10× the machine noise floor), fall back to the interim constants
(§5.2/§5.3) and record the degeneracy in the run log. Calibrated values are persisted as config echo
(Annex A.2); `--struct-theta` may override them only to reproduce an already-calibrated run
(CLI-priority pattern, Annex A.1) — ad-hoc hand tuning is not a sanctioned mode. §8 lists the
calibrated-θ regime among the load-bearing [NEW-default] constants.
Event budget per structural tick: ≤ \(K_{\text{split}}\) births + ≤ \(K_{\text{prune}}\) prunes + the
synaptogenesis writes of §5.3; counters (births, prunes, fire-limited no-ops) are logged every tick
and persisted (Annex A.2).

**§5 constants table:**

| Constant | Value | Where | Grounding |
|---|---|---|---|
| γ dissonance EMA | 0.95 | §5.1, per token per family | §2.1 [lineage] |
| d-statistic definitions | §5.1 forms | per token | [NEW-default] |
| \(T_{\text{evo}}\) | 128 tokens | structural gate | [NEW-default] (ties §4.4) |
| \(t_{\text{warm}}\) | \(2^{16}\) tokens | §5.2 trigger 1 | [NEW-default] |
| \(T_{\text{cool}}\) | 51,200 tokens | parent + child | lineage 400; conversion §4.4 |
| \(A_{\text{min}} = A_{\text{prune}}\) | 25,600 tokens | §5.2/§5.3 | lineage age>200 [v4.0]; conversion [NEW-default] |
| \(K_{\text{split}}\), \(K_{\text{prune}}\) | 8 / 8 per tick | §5.2/§5.3 | v3.0 top-8 / [NEW-default] |
| \(\theta_{\text{split}}\) | interim 0.05 → p99.9 calibrated | §5.2/§5.5 | [NEW-default] |
| \(\theta_{\text{prune}}\) | interim 0.01 → p1.0 calibrated | §5.3/§5.5 | [NEW-default] |
| \(\theta_{\text{syn}}\), \(K_{\text{syn}}\) | 0.02 interim; 4 per birth | §5.3 | [NEW-default] |
| \(\sigma_m\), bridge, \(w_{\min}\), \(w_{\text{syn}}\) | 0.2; 0.05·w; 0.005; +0.01 | §§5.2–5.3 | lineage [v2.1+] |
| \(N_{\text{init}}\) / \(N_{\max}\) | 256 / 512 (first instance) | §5.2 | N_init [NEW-default] |
| \(C_{\text{cal}}\) | \(2^{20}\), warmup excluded | §5.5 | [NEW-default] |

## 6. Inference / Autoregressive Generation, Evaluation & Preregistration

### 6.1 Autoregressive generation (warm-state bootstrap, UTF-8 mask, sampling)

**State bootstrap.** At generation start the prompt bytes \(x_0 \dots x_{t_p-1}\) set the initial
state by streaming them through the §3.1 forward step with **learning off**: step 3 of the loop only
(no gradients, no Adam steps, **no SR draws**, moments untouched); the state evolves
\(h_t = (1-g_t)\,h_{t-1} + g_t\,\tilde h_t\) with the savefile-loaded weights. Two modes:
(a) **cold session** — \(h_0 = \mathbf 0\) (§3.1 init), prompt streamed from scratch; (b) **warm
session** — \(h_0\) and the tracker buffers (\(\mathrm{age}, \mathrm{cooldown}, D_{\text{act}},
\mathrm{SR}_{\text{seed}}\)) restored from the savefile (Annex A.2), then the prompt prepended and
streamed the same way. In both modes the per-token forward only dequantizes Q-matter at read;
the frequency tracker \(m\) **is** updated during bootstrap (harmless accounting) but **not** during
held-out eval (§6.2). The first generated prediction reads logits at position \(t_p - 1\); each new
byte \(x_{t}\) is fed back as the next input.

**UTF-8 continuation bitmask** (v5.1 §5 convention, carried verbatim): a lead-byte counter
\(n_{\text{cont}}\) tracks an open multi-byte sequence — \(0\text{xC2..0xDF} \Rightarrow 1\),
\(0\text{xE0..0xEF} \Rightarrow 2\), \(0\text{xF0..0xF4} \Rightarrow 3\) continuations pending; while
\(n_{\text{cont}} > 0\), logits of all bytes outside \(0\text{x}80..0\text{xBF}\) are set to
\(-\infty\) before softmax; \(n_{\text{cont}}\) decrements per emitted continuation byte. Sampling
can never emit a torn sequence.

**Logits and sampling.** Logits fp32 **unconditionally** (§3.2 precision contract). The softcap is a
*training-time* artifact (Gemma 2 removes/relaxes it at inference [arXiv:2408.00118 §3.2]); at
generation it is **off** by default (`--gen-softcap` re-applies \(30\)-cap when sampling-parity with a
cap-trained run is being studied — tanh is monotonic, so argmax is identical either way; only the
sampling distribution compresses). Default decode: **greedy** argmax (bit-reproducible) [NEW-default:
reproducibility first for the §6.4 pins]; optional temperature \(\tau_g\) sampling (`--gen-temp`,
default off) draws from the fp32 softmax via the separate generation RNG `--gen-seed` — **never** the
SR stream (a shared RNG would desync the ChaCha8 counter that training writebacks are pinned to,
Annex A.2 resume identity). Per-token generation cost: forward-only = **2.0972 MFLOPs/byte** at
\(d=512\) (§3.6, 2 flop/MAC), ~5.75× cheaper than the training loop (12.06/2.0972, §3.6).

### 6.2 Evaluation protocol (paper §8, instantiated)

All randomness below (split points, replay-segment selection, damage positions) draws from the
seed chain \(\mathrm{SR}_{\text{seed}}\)/`--seed` (u64, default 0x5EED6.0) [NEW-default: fixed
nonzero default seed so two runs with no CLI differ only by what the CLI says they do]; **fixed
seeds are a pass/fail precondition of every gate** (§6.4).

- **Primary metric:** online CE in nats/byte on the live stream (\(L_t\) of §3.2, prediction made
  before \(x_{t+1}\) arrives), reported as running mean and \(W_{\text{eval}}\)-window mean.
- **Held-out eval:** a **contiguous, never-trained byte range** \(H\) carved from the corpus file:
  training consumes \(C[0, \mathrm{start})\), held-out is
  \(H = C[\mathrm{start}, N)\) with \(\mathrm{start} = \lfloor 0.9N \rfloor\) [NEW-default: last-10 %
  contiguous carve; single-pass training structurally cannot have seen it]. Eval runs every
  \(2^{k}\) processed *training* bytes with \(k = 14\), i.e. \(W_{\text{eval}} = 2^{14} = 16{,}384\)
  bytes per tick [NEW-default: 16 KiB cadence and eval window — 16 ticks per 2^{18} bytes, i.e. one
R_gate window (§4.4) ≈ 4 ticks per 2^{20}-token stream at the byte=token per-byte-stream identity;
  the eval pause lasts only the in-memory scan of the window buffer (µs-class, ≈ 0
  duty-cycle % of the tick at any realistic host bandwidth), while the *uninterrupted-online*
  guarantee is explicit: the eval pause is a scheduled tick event, never counted in the §4.7 gate
  windows (§4.4)]; the stream pauses during eval (§3.5 step 9) and the
  paused bytes are **never** counted in online CE (documented behaviour). [NEW-default round-1:
  the earlier "<0.4 % pause-time" claim was false — at stride = window the pause duty equals
  4 KiB / 16 KiB ≈ 25 % of wall-clock per tick (a 2^20 stride would cut it to ≈ 1.6 %, and the
  brief's "~50 % if window == stride" corresponds to in-buffer processing counted per streamed
  byte); the spec KEEPS stride = window = W_eval and states the duty honestly — pause work is one
  forward-only scan of a 16 KiB slice per tick, excluded from online CE and from all §4.4/§4.7
  gate windows.] Eval is **strictly
  read-only** (fixes the measured teen5 defect "eval CONTINUES training", skill
  teen_spec_series_lineage #4): before each eval tick the engine snapshots
  \((h_t, \text{all ADAM moments}, m, \text{trackers})\), streams the next contiguous
  \(W_{\text{eval}}\) slice of \(H\) forward-only (learning off), then restores the snapshot
  bit-exactly. \(H\) is evaluated in order with state carried between ticks; state starts cold
  (\(h = \mathbf 0\)) at the first tick and the first \(2^{12}\) bytes of \(H\) are burn-in
  (excluded from reported CE) [NEW-default: 4 KiB context budget for the recurrent state to absorb
  the unseen distribution's local statistics].
- **Phase references** (computed offline, once per run, deterministic given the corpus bytes; flat
  reference lines in every eval table): \(\mathrm{H_1}\) = empirical unigram entropy of \(H\);
  \(\mathrm{H_2}\) = empirical bigram entropy of \(H\) (256×256 counts). **H1-escape tracking is
  explicit** [paper §8; Michaelov arXiv:2510.24963, Ge arXiv:2509.17196]: each eval tick logs
  \(\Delta_1(t) = \mathrm{CE}(t) - \mathrm{H_1}\); *escape event* = first tick with
  \(\mathrm{CE} < \mathrm{H_1} - 0.10\) nats [NEW-default: escape margin; 0.10 nats ≫ the t8
  constructive margin (+0.027, paper §6) so escapes this spec counts are conservative]; *sustained
  escape* = 3 consecutive ticks below the margin [NEW-default]; the gate metrics of §6.4 use the
  sustained definition. \(\mathrm{H_2}\) is reported as the n-gram-territory reference
  (the t8 pole reached \(\mathrm{H_1} + 0.027\), i.e. within bigram territory [paper §6]).
- **Cost rows per tick:** bytes/param (two senses, §6.5), MFLOPs/byte (§3.6 arithmetic), measured
  wall-time/byte (median over eval ticks), VRAM peak vs the §2.2/§2.3 computed tables (±2 % P3 band,
  §6.5). Per-tick eval reads W_eval held-out bytes forward-only. At d = 512 training/inference are
  12.06/2.0972 MFLOPs/byte (2-flop/MAC convention, §3.6 Round 1.5 footnote; recompute from §3.6).

### 6.3 Forgetting and damage/repair benchmark (paper §8 damage classes)

Forgetting: during the live stream, keep a replay store of 64 segments of 1,024 contiguous bytes
sampled every 16 scheduled eval ticks (= \(2^{18}\) bytes at the §6.2 default cadence ≈ 4 ticks per
2^{20}-token stream) from the already-streamed past (seeded) [NEW-default: segment arity and cadence
(tick-based, matching §4.4)]; at distances \(d \in \{2^{15}, 2^{16}, \dots, 2^{21}\}\) tokens after the segment was
first streamed, re-inject the segment as forced replay and record
\(F(d) = \mathrm{CE_{\text{replay}}}(d) - \mathrm{CE_{\text{orig}}}(d)\) — the CE(d) forgetting
curve [paper §8: "CE(d) curve (drop after N steps = forgetting coefficient)"]. Replays run twice,
once with learning on (weight memory + adaptation) and once with learning off (state-only
adaptation) [NEW-default: the off/on distinction to separate regime-(a) from regime-(b) memory].

Damage classes (dedicated benchmark run, seeded damage positions; p ∈ {5, 10, 25, 50} %
[NEW-default: NCA-style regeneration practice uses graded damage, distill.pub/2020/growing-ca]):
(a) zero p% hidden units (mask rows of \(M_h\)); (b) randomize p% of synapse codes (re-quantize the
affected elements to uniformly-drawn **valid** codes at the current rung — scales unchanged);
(c) state resets (\(h_t \leftarrow \mathbf 0\) mid-stream); (d) kill most-used synapses = zero the
top-p% elements by dequantized magnitude \(|w|\) [NEW-default: magnitude as the usage proxy; Adam
moments are not persisted (§2.1) so accumulated \(|\Delta W|\) usage is unavailable offline]. Each
event measures the **immediate CE spike** (mean CE over the 256 tokens after the event), the
**recovery time constant** \(\tau_{\text{rec}}\) = tokens until window CE ≤ pre-damage CE + 0.05
nats [NEW-default: recovery margin; half-window resolution of \(W_{\text{eval}}\)] or a capped
horizon \(2^{17}\) tokens, **with learning on vs off** (off = repair structurally impossible beyond
state re-adaptation; the Δ between the two isolates the SR streaming repair). Expectations
preregistered: class (c) spike ≤ 2.0 nats [NEW-default: bounded by the warm-state rebuild, far below
the cold-start \(\ln 256 = 5.545\)]; hypothesis H tested explicitly (paper §10): *SR jitter acts as
a damage-curriculum and improves repair* — pass criterion P4-H in §6.4.

### 6.4 Preregistered pass/fail gate table (paper §7 phases 0–5 condensed to this spec)

| Gate | Phase [paper §7] | Metric | Preregistered pass condition |
|---|---|---|---|
| P0-diagnostics | P0 instrumentation | eval reproducibility | Two independent runs, fixed seeds: eval tick CE values, \(\mathrm{H_1}\), \(\mathrm{H_2}\) bit-identical (\(\mathrm{f32::to\_bits}\), machine-summed tables only [lineage guardrail]); reference lines present in output |
| P1-readout-escape | P1 readout-lock fixes | held-out CE vs \(\mathrm{H_1}\) | Sustained escape (§6.2): CE < \(\mathrm{H_1} - 0.10\) for 3 consecutive ticks within the first \(2^{21}\) training tokens; instrumented \(\lVert W_{\text{out}}\rVert_1 > 10^{-2}\) by that tick (zero-init must have moved) |
| P2-SR-vs-RN | P2 quantization pilot | online CE + stuck fraction | Paired A/B at identical seeds, differing **only** in writeback rule (§4.3): mean online CE over the final 4 eval ticks: SR ≤ RN (non-inferiority; expectation SR < RN [paper §5.2]); stuck-synapse fraction < 1 % under SR over the same window; RN's stuck fraction reported (expect ≫, cf. 83–95 % [paper §5.2]) |
| P3-backbone | P3 new backbone | held-out bpc (CE/ln 2) + budgets | (i) sustained escape achieved; (ii) non-inferiority vs the lsnn baseline [skill online_byte_lm_quantized_recipe] on the identical byte budget: CE ≤ baseline + 0.05 nats; (iii) bytes/param (§6.5) and VRAM tables published, measured VRAM peak within ±2 % of the computed §2.2/§2.3 table (config #1 band: 9,100,942 … 9,472,410 B; Round 1.5 strict total); (iv) measured wall-time/byte reported (no prediction, §3.6) |
| P4-damage/repair | P4 robustness | spike + \(\tau_{\text{rec}}\) curves | (i) all 4 classes recover within \(2^{17}\) tokens with learning on at p = 25 %; (ii) quantized-matter+SR run recovers within 1.10× of the fp32-matter control's \(\tau_{\text{rec}}\) for ≥ 3 of 4 classes (robustness comparison — *not* a claim that quantization helps); (iii) P4-H: mean \(\tau_{\text{rec}}\) (SR, learning on) ≤ mean \(\tau_{\text{rec}}\) (RN, learning on) for the code-randomization class — the test of hypothesis H |
| P5-research | P5 (Annexes) | per-annex | Not gated here: phase 5 items live in Annex B (EP track, susceptibility monitoring [paper §5.4]) and Annex C (opt-in tracks); age-differentiated matter (§5.4) and mitosis-vs-fixed-size are P5-flagged runs |

Gate discipline: every run publishes its gate row **before** the run is interpreted (preregistration
inherited, §1.0); a failed gate is reported as failed, never re-thresholded post hoc; thresholds
above are fixed now and are not tunable after P2 begins (the only recalibration channel is the
§5.5 structural calibration, which is itself preregistered).

### 6.5 Cost accounting definitions (paper §8 row set)

- **bytes/param (storage, Q-matter):** §2.3 definition (2 B at R0). Gate P3 reports it per rung
  reached (live rungs R1–R3 via the §4.4 16-tick windows).
- **bytes/param (data):** stream bytes consumed ÷ active parameters at end of run (data-efficiency
  measure; 2^24-byte default budget ÷ 918,272 active params ≈ 18.27 [illustrative at config #1;
  corrected param count per §2.2/§8.4/8.5]
  [NEW-default: data-efficiency metric added to disambiguate the two "bytes/param" senses; storage
  sense is the gate metric]). At d=4096 scaled: 2^24 ÷ 36,704,512 ≈ 0.46 (illustrative).
- **MFLOPs/byte:** from the §3.6 arithmetic table (≈12.06 training / 2.0972 inference at d = 512,
  2-flop/MAC convention, Round 1.5); never
  re-derived ad hoc.
- **wall-time/byte:** measured median + p95 over eval ticks; **no published tokens/s exists for
  1–50 M delta-rule models on consumer hardware** [skill online_lm_architectures_consumer] — this
  row is a measurement, never a prediction.
- **VRAM:** measured peak (wgpu buffer audit) vs the §2.2/§2.3 computed tables; gate P3 tolerance
  ±2 % (pinned-VRAM band = computed total × 0.98 … × 1.02: 9,100,942 … 9,472,410 B at config #1
  (Round 1.5 strict total 9,286,676 B); §2.2 table).

## 7. Recommended Configurations (First Instance & Scaled Target)

Three sanctioned configurations; every field maps to exactly one Annex A.1 CLI knob. The matter
ladder always *starts* at R0 (§4.1 default) and climbs only through the §4.7 gates — the rung column
below is the *start*, never a free choice.

| # | Config | Hidden \(N_h\) | slab | Rung at \(t{=}0\) | Variant | \(\eta_{\text{core}}\,/\,\eta_{\text{out}}\) | Eval cadence \(W_{\text{eval}}\) | Expected VRAM |
|---|---|---|---|---|---|---|---|---|
| 1 | **First instance** (config #1, §2.2) | 512 | 64 | R0 (FP16+SR) | V-A (§3.1) | \(10^{-4}\,/\,10^{-2}\) (§3.3) | \(2^{14}\) bytes | ≈ 8.85 MiB (§2.2: 9,286,676 B strict, Round 1.5) |
| 2 | **Scaled mid** (§2.3 row 2) | 1,024 | 64 | R0 (FP16+SR) | V-A; V-B as the P3 second rung (§3.4) | \(10^{-4}\,/\,10^{-2}\) | \(2^{15}\) bytes | ≈ 27.72 MiB (§2.3: 29,078,036 B strict; incl. its 2^15 CE window, §8.5) |
| 3 | **Research max** (§2.3 row 4) | 8,192 | 128 | R0 only (§2.3 note posture) | V-B \(S_t\) matrix state (its 2^27 B is in the §2.3 row-4 total, §8.4/§8.5) + V-A readout path (§3.4) | \(10^{-4}\,/\,10^{-2}\); flag `--eta-core 3e-5` for V-B stability [NEW-default: matrix delta-rule state is the sensitive rank-1-write case (§3.4 rung note), so the stable end of the cited 1e-5–1e-4 range is offered as the researched pairing] | \(2^{16}\) bytes | ≈ 1,469.93 MiB (§2.3/§8.5: 1,541,551,636 B strict, incl. the 128 MiB V-B S_t) |

Shared structural constants (all configs): \(T_{\text{evo}} = 128\), \(T_{\text{cool}} = 51{,}200\),
\(t_{\text{warm}} = 2^{16}\), R_gate window = 16 scheduled eval ticks (\(2^{18}\) bytes, §4.4),
\(K_{\text{split}} = K_{\text{prune}} = 8\)
(§5 table). Growth headroom per the §5.2 birth-cap rule: config #1 = 256 births
(\(N_{\text{init}} = 256\) of \(N_{\max} = 512\)); config #2: \(N_{\text{init}} = 512\) of 1,024 ⇒ 512
births; config #3: \(N_{\text{init}} = 2{,}048\) of 8,192 ⇒ 6,144 births [NEW-default: the
half-capacity initialization convention (§5.2) scaled to each instance; keeps one full mitosis wave
of headroom at every size]. Eval-window scaling \(2^{14} \to 2^{16}\) [NEW-default: window and
cadence double together so the eval-pause overhead fraction of the stream stays ≈ constant as
per-token cost rises with \(d\) (§3.6), while burn-in stays \(2^{12}\)].

Preset governance (measured lineage lesson #3 [skill teen_spec_series_lineage]): `--config
first|mid|max` overrides **only topology and eval fields** (\(N_h\), slab, cadence, variant, warmup,
\(N_{\text{init}}\)) — it must **never** silently set the LR pair, exactly as teen5's `--preset spec`
did not override η. The η pair is always explicit on the command line so every run sheet states its
own LRs.

CLI knob mapping (names defined by Annex A.1; given here so the table is actionable already):

| Config field | CLI knob (Annex A.1) | Default |
|---|---|---|
| Hidden \(N_h\) | `--hidden` / `-d` | 512 |
| slab | `--slab` | 64 |
| Rung | `--matter-run R0` (R1/R2 only via §4.7 gates; `--force-rung` is a logged CLI-priority override, §4.7 interrupt) | R0 |
| Variant | `--variant va\|vb` | va |
| \(\eta_{\text{core}}\) | `--eta-core` | 1e-4 |
| \(\eta_{\text{out}}\) multiple | `--eta-out-factor` (η_out = factor × η_core; ≤ 100×) | 100 |
| Eval cadence/window | `--eval-every` (log₂ k, bytes = \(2^k\)) | 14 |
| Warmup / cooldown / age | `--warmup`, `--cooldown-tokens`, `--age-min` | 65536 / 51200 / 25600 |
| Structural θ | `--struct-theta` (calibrated values, §5.5 only) | off |
| Growth extras | `--young-matter` (§5.4), `--k-split`, `--k-prune` | off / 8 / 8 |
| Writeback rule | `--writeback sr\|rn` (P2 A/B; `--seed`) | sr |
| Zipf LR shaping | `--freq-lr` (optional, §4.5, off) | off |
| Readout init / softcap | `--init-wout zero`, `--softcap` | zero / on |
| Generation | `--gen-softcap`, `--gen-temp`, `--gen-seed` (§6.1) | off/off/0 |
| Persistence | `--load PATH`, `--save-every N` | — |

## 8. Open Questions / Errata

### 8.1 Open questions (paper §10 items instantiated by this spec)

- **[N] arXiv IDs needing re-verification** before formal citation: 2611.11780 (SR closing the
  BF16–FP16 RL gap), 2611.10991 (SR under recurrent state requantization), 2612.10972 (CoSR, FP8
  continual RL), 2611.11780-candidate "BFloat16 Writeback Freezing…" (paper §10 names a
  numbering candidate), and every other [N]-tagged ID in §1.1/§1.3. The weight-sticking measurement
  itself (83–95 % weights unchanged under RN) is **measured, verified content**; only the exact
  paper IDs are provisional [paper §10, §5.2].
- **No FORCE/RLS-on-softmax-LM publication exists** [V, skill reservoir_readout_online_algorithms]:
  verified FORCE results are multi-output regression only. Annex C.2's diagonal-P readout on this
  spec's 256-way softmax is therefore an **explicitly untested design** — listed in Annex C as
  opt-in, default off, and as research territory, not a recommended path.
- **FORCE-diagonal-P readout untested design:** the 4.2 MB / ~4 MFLOPs/token cost arithmetic
  (§3.6) makes the experiment cheap, and nothing in the verified literature forbids it — but no
  publication validates softmax + diagonal-P RLS. Gate before any reliance: paired A/B against the
  Adam path of §3.3 on the identical seed and byte budget, pass = sustained-escape CE non-inferiority
  within +0.05 nats.
- **SR-jitter-as-damage-curriculum is hypothesis H** (paper §10: "plausible… but untested as such;
  treat as hypothesis H for Phase 4"). This spec operationalizes it as preregistered gate P4-H
  (§6.4): SR-vs-RN \(\tau_{\text{rec}}\) comparison on the code-randomization class, with learning
  on. The background evidence (binary nets adversarially robust, arXiv:1709.02260 [V]; EP nets
  robust to noise/corruption, arXiv:2503.22810, arXiv:2401.11543 [V]) does **not** count as support
  until the gate results.
- **Unigram-collapse mechanism is the project's own hypothesis** (paper §10): the literature
  documents the *phases* — ~98 % of early-LM behaviour is unigram [arXiv:2510.24963]; the
  statistical → relational transition [arXiv:2509.17196] — but "readout-bias dominance causes
  unigram collapse" is NOT a published diagnosis. This spec therefore treats the causal story
  conservatively: the §1.2 fixes are applied as *empirically ranked published interventions*
  (LR split per LARS/LAMB, zero-init per Mu & Li, softcap per Gemma 2 [all V]), while the mechanism
  claim stays a hypothesis; the Zipf LR shaping that the mechanism motivated is demoted to optional
  (§4.5) and any mechanism test is a P5-flagged run, not a gate.
- **Wall-time is unknown a priori:** no published tokens/s for 1–50 M-param delta-rule models on
  consumer hardware [V-skill online_lm_architectures_consumer]; per §3.6, wall-time/byte is a §6
  measurement, never a prediction.

### 8.2 Adversarial review invitation — the load-bearing [NEW-default] list

Every [NEW-default] constant in this document is explicitly invited for adversarial review (each
carries a one-line rationale at its point of use); the **load-bearing** subset, whose failure would
change design decisions rather than tune a dial:

| # | Constant | Set at | Load-bearing because |
|---|---|---|---|
| L1 | Slab size 64 / 128 | §2.1 | Defines granularity of every int8/TWN quantization; scales storage (§2.2) |
| L2 | \(\eta_{\text{out}} = 100\,\eta_{\text{core}}\), \(\eta_{\text{core}} = 10^{-4}\) | §1.2, §3.3 | The §1.2 readout-fix hierarchy prices η_out; the corrected F1 analysis (§8.4: RN sticking ≈ 100 % across the whole band) means SR carries stick-freedom and η_core's ground is band membership [paper §2], not its direction |
| L3 | R_gate window = 16 scheduled eval ticks (≈ 2^18 bytes, §4.4), one-rung-per-gating | §4.4 | Governs all F3 state-requantization risk |
| L4 | \(\gamma = 0.95\) + per-token dissonance forms | §5.1 | Entire growth subsystem reads these signals |
| L5 | \(T_{\text{evo}} = 128\) tokens | §5.2 | Fixes the structural cadence and, via the lineage conversion, all cooldown/age constants |
| L6 | \(t_{\text{warm}} = 2^{16}\) tokens | §5.2 | Guard against the measured warmup-transient dissonance peak — gates on it fail without it |
| L7 | \(W_{\text{eval}} = 2^{14}\) (eval stride *and* window, duty caveat §8.4), burn-in \(2^{12}\), escape margin 0.10 nats | §6.2 | The eval statistics and every escape gate depend on them |
| L8 | p99.9/p1.0 calibration anchors, interim θ = 0.05/0.01 | §5.5 | \(\theta_{\text{split}}\) only fires if these are near the true tail |
| L9 | CE-window decay 0.995; replay/segment cadences (16 eval ticks, §4.4) | §2.2, §6.3 | All forgetting/damage curves depend on the windowing |
| L10 | GPU SR-RNG plumbing (ChaCha8 counter stream as pre-expanded key blocks) | §4.3 | Pins the entire Annex A bit-exactness contract |

All other [NEW-default] constants (percentile fallbacks, \(K_{\text{syn}}\), young-matter age, budget
splits, margin sizes, table interpolations) are reviewable but **non-load-bearing**, per the per-site
rationales. The per-token dissonance definitions (§5.1) and the unit-level pruning compression
(§5.3) are additionally flagged as *new specifications of inherited machinery* — the most likely
place for a faithful-adaptation objection.

### 8.3 Errata — honest notes on decisions and demotions

- **Zipf frequency tracker demotion** (§4.5): the lineage Zipf-normalized LR
  \(\eta/\sqrt{f+0.01}\) is retained but **optional and off by default** — rationale (i)–(iii)
  verbatim in §4.5. The tracker \(m\) itself stays mandatory for phase/reference accounting only.
  This is a demotion from the lineage invariant list (§1.0 kept it "adapted"; the adapted form is
  "present, non-default"), recorded here per the honest-errata convention [v2.1 precedent: the
  energy_budget drop and the 5-stufig/4-layer cycle count were both lineage errata,
  skill teen_spec_series_lineage].
- **Mitosis constants are calibration-based, not source-based:** \(\theta_{\text{split}}\),
  \(\theta_{\text{prune}}\), \(\theta_{\text{syn}}\) have **no source in paper.md or the skills** —
  the lineage's absolute values (2.5→4.0 over six versions) demonstrably did not transfer even
  within its own family (measured contradiction #1: 0 splits at spec geometry until η was raised) —
  so v6 derives them from this engine's own §5.5 calibration. The interim constants are placeholders
  with a stated replacement rule; per §5.5, ad-hoc CLI override is not a sanctioned mode.
- **Cooldown in tokens, not batches:** the lineage "cooldown = 400, age > 200/250" are *batch-cycle*
  counts; the v6 per-token loop has no batch, so they were converted via \(T_{\text{evo}} = 128\)
  (51,200 / 25,600 tokens). This multiplies the lineage cooldown by 128 in absolute terms — an
  intentionally conservative conversion, documented so nobody reads 51,200 as the lineage's number.
- **Pruning granularity compression:** §2.1's per-unit age budget cannot represent the lineage's
  per-synapse weak-edge ages (§5.3 scope note); the unit-level adaptation is the faithful compression,
  and per-synapse weak-edge aging would require a new §2 tensor (not added in v6).
- **\(\lVert W_{\text{out}}\rVert_1 \approx 560\) / \(\lVert b\rVert_1 \approx 283\)** (§1.2): these
  are the *predecessor-engine's* diagnostic values at its own effective vocabulary scale — the
  *plateau signature* is vocab-portable, the numbers are not; §6.4 P1 therefore gates on escape,
  never on the magic L1 values.
- **V-B is specified, not defaulted:** the RWKV-7-style block (§3.4) is fully written but is not the
  first-instance config (§7); no verified Rust training implementation exists in any case [skill
  online_lm_architectures_consumer] — the spec block is the portable contract, not a port claim.

**Round-1 one-line list (adversarial review, dated 2026-12-20; full detail in §8.4):**
B1 §1.1 sticking example rebuilt two-sided + direction fixed; B2 R_gate = 16 scheduled eval ticks
(2^18 bytes), eval pauses excluded from interrupts, T_eval defined, <0.4 %-pause claim corrected;
B3 §2.1 α-scale slab-COUNT shape fix (stray 64× removed), all VRAM/param tables recomputed and
reconciled (918,272 params; strict tracker-inclusive config-#1 total 9,286,676 B, §8.5 Round 1.5); B4 FORCE→C.2 (§3.6, §8.1),
e-prop→C.1,
A.3 phantom-row repointed to §4.3; plus the six non-blocking fixes (B/G non-persistence rule, TWN
restatement, T_cool v4.0 citation, minGRU disclaimer + γ = 2/3 adoption, §6.2 duty, V-B state in
research-max total).

### 8.4 Adversarial review round 1 corrections (2026-12-20)

Per-item anchors referenced from the body of the round-1 edits; the §8.3 list above is the ≤1-line summary. Corrections:

- **B1 (§1.1 sticking example):** the old worked example used the one-sided approximation
  (asymptotic form ∝ η/δ, and an implicitly one-sided `1−Φ(z)` reading) and drew the *inverted*
  conclusion that low LR is safer; the two-sided law \(p_{\text{stuck}} = 2\Phi(z) - 1\) with
  σ_g = 0.06 gives ≈100 % across the whole 1e-5–1e-4 band (table rebuilt, every value hand-recomputed;
  consistency anchor at η = 3e-4 → 82.5 % inside the cited 83–95 % band [paper §5.2]). All
  direction-claims downstream (§1.2, §3.3 rationale, P2 expectation) re-grounded; "raise LR" removed
  as a remedy (it would exit the cited band, paper §2).
- **B2 (§4.4/§4.7/§6.2):** the R_gate stability window is redefined as **16 consecutive
  scheduled eval ticks** (16 × 2^14 = 2^18 bytes ≈ the old 2^18-token magnitude, stated honestly);
  scheduled eval pauses are **excluded** from the interrupt set by definition; \(T_{\text{eval}}\) is
  now defined ( = processed training tokens per scheduled eval tick = W_eval, per the §6.2 cadence);
  the un-definable
  "pause exceeding T_eval/2" clause is deleted; R1–R3, D1 and the P3 "per rung reached" row become
  live. §6.2's "<0.4 % pause" duty claim was false (stride = window ⇒ one forward-only scan per
  tick); duty is now stated plainly and L7 carries the caveat.
- **B3 (§2.1–§2.3, §3.6, §6, §7):** every §2.1 row recomputed from shape × dtype. The
  α-scale shapes contained a stray ×64 width multiplier; corrected to per-(output-channel,
  input-slab) COUNT = rows × ⌈cols/slab⌉ (α^w/i_c: N×⌈256/64⌉; α^h/a_c: N×⌈N/64⌉; α^out_c:
  256×⌈N/64⌉ — flagged as a **shape change**).
  The corrected parameter count is
  3·256·N_h + 2·N_h² + N_h + 256 = **918,272** at N=512 (= 2,884,864 at N=1024,
  36,704,512 at 4096, 140,517,632 at 8192) — the reviewer's cross-check sums (weights 4,588,944 B; α
  1,476,608 B; Adam 4,720,128 B; ≈0.595 M params; ≈6.50 MB total) are inconsistent with any single
  N_h reading of the §2.1 design, so they are retained verbatim here as the audit target set
  (§8.5 shows the incompatibility); the reconciled
  per-tensor v6.0 tables (§2.1–§2.3/§7 above) are authoritative and every row is derivable from
  its shape × dtype in the same table (§8.4 rule: no un-auditable bare numbers; §8.5 audit trail
  documents the earlier 5·-fold transcription slip that was caught and corrected here).
  §2.2 totals, §2.3 rows (first/mid/max incl. research-max V-B S_t state 8192²×2 B = 2^27 B =
  134,217,728 B),
  §3.6 derived rows, §6/§6.5/§6.4 data-efficiency and pinned-VRAM ±2 % figures and §7 config VRAMs
  all recomputed to agree; the numbers corrected during adversarial review are: 1,836,544
  (weights, N=512), 14,336 (α weights-side), 7,346,176 (Adam), 71,688 + 1,036
  (state/instrument), **9,286,676 (config #1 strict total = 8.85 MiB, Round 1.5: + age_out 1,024
  + D_out 1,024 + ×4-family age/D 6,144)**, 29,078,036 (mid),
  368,084,500 (large), 1,541,551,636 (research max incl. V-B state), and the TWN 2-bits/state
  restatement (reviewer-audit cross-check targets retained for traceability).

- **B4 (§3.6, §8.1, Annex A.3):** FORCE is Annex **C.2** (was C.3 in §3.6 and §8.1); e-prop is
  Annex **C.1** (was C.2 in §3.3, §3.6, §4.6 table); the phantom "draw-index (§4.6 row)" in Annex
  A.3 repointed to §4.3's one-draw-per-written-scalar law (§4.6 never contained that row).

**Non-blocking (all fixed):**
- C.1/C.3 fixed random B / G matrices are **NOT persisted** (§A.2 explicit rule, [6b] seeded-RNG
  state persisted/reconstructed; deterministic reinit on load) — C.1/C.3 wording flipped accordingly.
- TWN storage narration restated cleanly (2 bits/state effective + per-slab α; old garbled sentence
  deleted, §2.3 note).
- §5 T_cool lineage citation fixed: 400 is **v4.0** (v2.1 had 500).
- §3.1 minGRU disclaimer made shape-consistent (§2.1/§3.6/§8.4) and the γ = 2/3 candidate
  normalization adopted as an explicit [NEW-default] statement.
- §6.2 eval-duty claim corrected (honest statement, L7 tags the caveat; a shrunk eval window was
  *not* adopted — the spec keeps stride = window = W_eval and says so).
- Research-max V-B state VRAM (8192²×2 B = 134,217,728 B = 2^27 B) included in the §2.3 row-4
  total (1,541,551,636 B = 1,469.93 MiB, §8.5-verified) and tagged in §7 config #3; the task-brief's
  "≈725 MiB" variant estimate corresponds to summing variant columns in isolation and is NOT
  adopted.

### 8.5 Round-1 arithmetic audit trail (2026-12-20; every value recomputed by hand before persisting)

B1 (two-sided Φ, σ_g = 0.06, z = Δ_W/(2·η·σ_g) = 4.0667e-4/η for Δ_W = 4.88e-5
[header corrected ×2 low in Round 1.5: the earlier round-1 header constant was a header-only
transcription error — the table VALUES below were computed from the correct law and are right];
§1.1's equivalent printed form z = (Δ_W/2)/σ_δ = 2.44e-5/σ_δ is the same law, ×σ_δ-normalized):
η=1e-5 → σ_δ = 6e-7, z = 40.67 ⇒ p_stuck = 2Φ(40.67) − 1 ≈ 100 % (1 − ~1e-360, below double
precision). η=1e-4 → 6e-6, z = 4.07: Φ(4.07) = 0.99997674 ⇒ **99.995 %**. η=3e-4 → 1.8e-5,
z = 1.36 (1.3556): 2Φ(1.36) − 1 = 2·0.91294 − 1 = **82.6 %** (anchor vs cited 83–95 %).
η=1e-3 → 6e-5, z = 0.41: 2Φ(0.41) − 1 = 2·0.65910 − 1 = **31.8 %**. η=3e-3 → 1.8e-4,
z = 0.136: 2Φ(0.136) − 1 = 2·0.55408 − 1 = **10.8 %**. (Reviewer's 82.5/31.6/10.8 are the same
rows under slightly different Φ-table rounding; differences < 0.6 pt.)

**B2:** 16 ticks × 16,384 B/tick = 262,144 B = 2^18 exactly; growth-period relation:
T_cool 51,200 tokens = 3.125 ticks.

**B3 (audited three times; see status at the end):**
Pass 1 (erroneous, caught here): folded "W_out + 2 input maps" as 5·(256·N_h), giving 1,176,768
at N=512. Pass 2 (definitive, from the §2.1 shapes): W_hv, W_inα, W_out are exactly **three**
(N·256)-maps — W_out IS the third, not an addition. Correct param count:
P(N) = 3·(256·N) + 2·N² + N + 256.
- N=512: 393,216 + 524,288 + 512 + 256 = **918,272** (§2.2/§2.3 row 1: weights 918,272 × 2 B
  = 1,836,544 B).
- N=1024: 786,432 + 2,097,152 + 1,024 + 256 = **2,884,864** (§2.3 row 2).
- N=4096: 3,145,728 + 33,554,432 + 4,096 + 256 = **36,704,512** (§2.3 row 3).
- N=8192: 6,291,456 + 134,217,728 + 8,192 + 256 = **140,517,632** (§2.3 row 4).
α-scale bytes per (output-channel, input-slab) convention (rows × ⌈cols/slab⌉, the only reading
coherent with §4.2's α_{r,s} formula):
- N=512/s=64: weights-side α = 2·(512·⌈256/64⌉) + 2·(512·⌈512/64⌉) + 256·⌈512/64⌉ =
  2·2,048 + 2·4,096 + 2,048 = **14,336 B** (= 0.78 % of the 1,836,544-B weight payload — the 0.8 %
  claim verified); state-side α^st_c = 512·⌈512/64⌉ = 4,096 B.
- N=1024/s=64: weights-side α = 2·(1024·⌈256/64⌉) + 2·(1024·⌈1024/64⌉) + 256·⌈1024/64⌉ =
  2·4,096 + 2·16,384 + 4,096 = **45,056 B**; α^st_c = 1024·⌈1024/64⌉ = 16,384 B.
  (Line-sum: 8,192 + 32,768 + 4,096 = 45,056 ✓.)
- N=4096/s=64: weights-side α = 2·(4096·⌈256/64⌉) + 2·(4096·⌈4096/64⌉) + 256·⌈4096/64⌉ =
  2·16,384 + 2·262,144 + 16,384 = **573,440 B**; α^st_c = 4096·64 = 262,144 B.
  (Line-sum: 32,768 + 524,288 + 16,384 = 573,440 ✓.)
- N=8192/s=128: weights-side α = 2·(8192·⌈256/128⌉) + 2·(8192·⌈8192/128⌉) + 256·⌈8192/128⌉ =
  2·16,384 + 2·524,288 + 16,384 = **1,097,728 B**; α^st_c = 8192·⌈8192/128⌉ = 8192·64 = 524,288 B.
  (Line-sum: 32,768 + 1,048,576 + 16,384 = 1,097,728 ✓ — also fixes the N=4096 shape reading
  above to 573,440 = 32,768 + 524,288 + 16,384 where 4096·⌈4096/64⌉ = 4096·64 = 262,144.)

VRAM convention (fixed for the whole reconciliation): tracker row = age (4·N) + D_act + D_gate
(2 rows × 4·N f32) + cooldown (4·N i32) + M_h (1·N bool byte) = 4N + 8N + 4N + 1N =
**17·N bytes** (8,704 at N=512; 17,408 at 1,024; 69,632 at 4,096; 139,264 at 8,192). Instrument
row = h_t (4·N) + α^st_c (above) + SR seed 8 + CE window (W_eval×4). Final totals, each config
with its own W_eval (#1/#2/#3: 2^14/2^15/2^16 ⇒ CE window 65,536/131,072/262,144):

Hand-check of every total, arithmetic per line (3rd pass; the interim "41,984" and "1,130,496"
α values from earlier passes were arithmetic slips caught and removed here — the FINAL α set in
the bullet list above is authoritative):

- **N=512 (config #1):** weights-side α: 2·(512·⌈256/64⌉) = 2·2,048 = 4,096; 2·(512·⌈512/64⌉) =
  2·4,096 = 8,192; 256·⌈512/64⌉ = 2,048 ⇒ sum = **14,336** ✓ (0.78 % of 1,836,544 ✓).
  Total: 1,836,544 + 8,704 = 1,845,248; + 14,336 = 1,859,584; + 7,346,176 = 9,205,760;
  + h_t 2,048 + α^st_c 4,096 + SR 8 + CE 65,536 (= 71,688) = 9,277,448; + m 1,024 + n 8 +
  onehot 4 (= 1,036) = 9,278,484 (historical round-1 subtotal) + Round-1.5 strict-tracker delta
  8,192 (age_out 1,024 + D_out 1,024 + ×4-family age/D 6,144) = **9,286,676 B = 8.85 MiB** ✓ closes.
- **N=1024 (config #2):** weights-side α: 2·(1024·⌈256/64⌉) = 8,192; 2·(1024·16) = 32,768;
  256·16 = 4,096 ⇒ sum = **45,056** ✓.
  Total: 5,769,728 + 17,408 = 5,787,136; + 45,056 = 5,832,192; + 23,078,912 = 28,911,104;
  + h_t 4,096 + α^st_c 16,384 + SR 8 + CE 131,072 (= 151,560) = 29,062,664; + 1,036 =
  **29,078,036 B = 27.72 MiB** ✓ closes (29,063,700 was the historical round-1 total; Round-1.5
  strict-tracker delta + 14,336 = 12·N_h age/D ×4 12,288 + age_out 1,024 + D_out 1,024).
- **N=4096 (§2.3 shape projection, config-#1 cadence):** weights-side α: 2·(4096·4) = 32,768;
  2·(4096·64) = 524,288; 256·64 = 16,384 ⇒ sum = **573,440** ✓.
  Total: 73,409,024 + 69,632 = 73,478,656; + 573,440 = 74,052,096; + 293,636,096 = 367,688,192;
  + h_t 16,384 + α^st_c 262,144 + SR 8 + CE 65,536 (= 344,072) = 368,032,264; + 1,036 =
  **368,084,500 B = 351.0 MiB** ✓ closes (round-1 subtotal was 368,033,300, marked historical;
  Round-1.5 strict-tracker delta + 51,200 = 12·N_h 49,152 + age_out 1,024 + D_out 1,024).
- **N=8192 (config #3, incl. V-B S_t):** weights-side α: 2·(8192·⌈256/128⌉) = 2·16,384 =
  32,768; 2·(8192·⌈8192/128⌉) = 2·524,288 = 1,048,576; 256·⌈8192/128⌉ = 16,384 ⇒ sum =
  **1,097,728** ✓.
  Total: 281,035,264 + 139,264 = 281,174,528; + 1,097,728 = 282,272,256; + 1,124,141,056 =
  1,406,413,312; + h_t 32,768 + α^st_c 524,288 + SR 8 + CE 262,144 (= 819,208) = 1,407,232,520;
  + 1,036 = 1,407,233,556; + Round-1.5 strict-tracker delta 100,352 (12·N_h 98,304 + 1,024 +
  1,024) + V-B S_t 134,217,728 = **1,541,551,636 B = 1,469.93 MiB** ✓
  closes (1,541,451,284 was the historical round-1 total without the strict delta; matches the
  §2.3 research-max row exactly; the config-#3 authoritative total).

Final authoritative set (Round 1.5 strict tracker convention — age_out + D_out + per-unit
age/D ×4 multiplier priced wherever age/D are priced; matches §2.2 and §2.3 tables exactly):
config #1 = **9,286,676 B (8.85 MiB)** (+ 8,192 strict-tracker delta:
+ 1,024 age_out + 1,024 D_out + 6,144 age/D ×4 over the round-1 figure); config #2 =
**29,078,036 B (27.72 MiB)** (+ 14,336: + 12·N_h 12,288 age/D ×4 + 1,024 + 1,024); §2.3 row-3
projection = **368,084,500 B (351.0 MiB)** (+ 51,200); config #3 =
**1,541,551,636 B (1,469.93 MiB)** (+ 100,352);
P3 ±2 % band at config #1 = 9,286,676 × 0.98 … × 1.02 = **9,100,942 … 9,472,410 B**
(verify: 9,286,676 × 0.98 = 9,100,942.48; × 1.02 = 9,472,409.52 — rounded outward, §6.4/§6.5);
data-efficiency 2^24 ÷ 918,272: 918,272 × 18 = 16,528,896 (short of 2^24 by 248,320); 918,272 ×
18.27 ≈ 16,776,831 ⇒ **18.27** (config #1; §6.5 corrected row, matches the authoritative-set
line); MFLOPs/byte training (2 flops/MAC, Round 1.5): forward projection 2.0972 + core
recurrence 4.1943 + readout gradient 0.26 + Adam 4.59 + SR 0.92 = **12.0615 ≈ 12.06**
(config #1; §3.6/§6.5). Line-sum (d=4096, same 2-flop/MAC convention, shape factors ×36
forward / ×36 core / ×8 readout / ×40 Adam): 75.5 + 151.0 + 2.10 + 183.5 + 0.07 =
**412.17 ≈ 412.2 MFLOPs/byte** (SR rung-dependent read, §4.3; the earlier 663
4-flops-per-MAC column double-counted and is removed); research-max S_t =
**2^27 B exactly**.

The reviewer's own cross-check sums (weights 4,588,944 B / α 1,476,608 B / Adam 4,720,128 B /
≈0.595 M params / ≈6.50 MB) are mutually inconsistent (0.595 M params ⇒ N ≈ 1024-class, but
Adam 4,720,128 ⇒ no integer N in
this spec's table reproduces the implied param count (Round 1.5: P(N=500) = 884,756, so the
earlier "⇒ N = 500" reading was arithmetically false) and
4,588,944 = 2·P + α ⇒ N ≈ 512-class): no single
N_h satisfies all five, so full "agreement" is not arithmetically achievable; they are retained
verbatim as the *audit target set* with the discrepancy recorded per the machine-sum/disagreement
discipline (3-way precedent [lineage skill]). **Authoritative v6.0 figures = this paragraph's
byte-closed set.**

**B4:** C-index = {C.1 e-prop, C.2 FORCE, C.3 DECOLLE} re-verified against the actual Annex C
headings of this file before each repoint.

### 8.5a Round 1.5 (arbitration corrections, 2026-12-20)

Arbitration-settled numbers applied EXACTLY as delivered (symbolic-auditor arbitrated; repairer
implemented verbatim, no re-derivation):

1. **Tracker convention (strict totals include age_out + D_out):** §2.2/§2.3/§6.4-P3/§7 totals
   replaced with the strict set — first instance **9,286,676 B (8.85 MiB)**; scaled mid
   **29,078,036 B (27.72 MiB)**; scaled large **368,084,500 B (351.0 MiB)**; research max
   **1,541,551,636 B (1,469.93 MiB)**. Execution-table rows added in §2.2: age_out 1,024 B and
   D_out 1,024 B, priced wherever age/D are priced — reason (one line): tracker rows declared in
   §2.1 must be priced in §2.2. P3 ±2 % band around the first instance: **9,100,942 … 9,472,410 B**
   (verify: 9,286,676 × 0.98 = 9,100,942.48; × 1.02 = 9,472,409.52 — rounded outward).
2. **§3.6 cost table, 2-flops-per-MAC convention (same as the d=512 rows):** forward projection
   **2.0972** MFLOPs/byte; core recurrence **4.1943**; total **≈ 12.06** (printed component sum
   2.0972 + 4.1943 + 0.26 + 4.59 + 0.92 = 12.0615); added line: SR draw overhead adds
   ~2×(draws) flops/byte depending on rung, reference §4.3. d=4096/scaled columns recomputed
   under the same convention (≈ 412.2 at d=4096; the 4-flops-per-MAC double counting removed);
   convention stated in the table footnote.
3. **§8.5 audit-trail errata (the errata's own two factual errors):** (i) the header formula
   quoting the round-1 header ratio "2.0333e-4/η" was ×2 low; corrected header = z =
   Δ_W/(2·η·σ_g) = 4.0667e-4/η for Δ_W = 4.88e-5, σ_g = 0.06 — table VALUES were right, only the
   header text fixed; (ii) the claim "reviewer's Adam sum ⇒ N=500" was wrong: P(N=500) = 884,756,
   so the reviewer's 590,016-param Adam sum matches no integer N — restated as "reviewer's
   cross-check set is internally inconsistent (sums ≠ stated total; Adam sum matches no integer N)".
4. **Verdict line:** reviewer's B3 set = internally inconsistent (auditor item 6); **repairer's
   figures are authoritative** under the strict tracker convention with the Round-1.5 deltas above.
   (Old values quoted in this block and in the body where marked "historical round-1 value" are
   the ONLY permitted historical occurrences of the superseded numbers.)

**Non-blocking arithmetic:** #5 V-B S_t = 8192²×2 B = 134,217,728 B = 2^27 B (task brief's
"≈134 MB" verified identical, decimal-MB reading); TWN 32×2-bit = 8 B/word ✓; data-efficiency
2^24/918,272 = 18.27 (config #1, matches the "Final authoritative set" line above; the earlier
"≈25.1" was an artifact of a 1.37× slipped divisor, caught in this audit).

One number I could not verify honestly (flagged, not fudged): the reviewer's five cross-check
sums (4,588,944 / 1,476,608 / 4,720,128 / ≈0.595 M / ≈6.50 MB) are mutually inconsistent at any
single N_h (N=512 gives 918,272 params / 1,836,544 + 14,336 + 7,346,176 vs theirs; N=1024 gives
2,884,864 params — neither reproduces their Adam 4,720,128 total, an implied "N = 500"
reading that is arithmetically false (historical; corrected below and in §8.5a item 3 —
**reviewer's cross-check set is internally inconsistent** — sums ≠ stated total; Adam sum matches
no integer N — Round 1.5),
a non-power-of-two N_h foreign to this spec's table). They are retained verbatim in this trail as
the *audit target set*, with the inconsistency documented rather than silently reconciled.

## Annex A. Implementation Contract (CLI, Savefiles, GPU Tests, WGSL Pitfalls)

This annex is a contract, not best effort (§1.5 D8): Rust + wgpu host is the reference; any GPU path
must satisfy batch-1 bit-identity to the CPU reference for every quantization-adjacent operation.

### A.1 CLI

- **Flag governance (lineage style).** Flags are additive and explicit; presets narrow, never widen:
  `--config first|mid|max` (§7) overrides only its §7-listed fields. **CLI-priority pattern**
  (teen precedent): an explicit CLI flag beats the savefile, which beats the built-in default —
  `--reset-rates`-style overrides re-derive the affected timers from the CLI values and log the
  event [skill teen_spec_series_lineage: "`--preset spec` overrides only l/pairs/batch/max_pairs —
  NOT eta" is preserved as the *correct* behaviour: presets never silently touch LRs or rungs].
- **`--load PATH` (warm-start, moments-not-persisted precedent).** Loads weights, scales, trackers
  and eval state from a savefile (§A.2); Adam moments are **not** in the file, so \(m \leftarrow 0\),
  \(v \leftarrow 0\) on load ⇒ expect a first-window loss boost (t9 precedent, documented behaviour
  [skill teen_spec_series_lineage]); `--load` never resets \(t\) (\(\mathrm{SR}_{\text{seed}}\)
  and tick counters come from the file unless `--reset-rates`/`--reset-trackers` ask otherwise).
  On load mismatch (shape/dtype/checksum): abort with exit code 3, no partial state.
- **Exit-code discipline** [lineage precedent, lsnn practice]: 0 = success; 1 = usage/config error
  (CLI validation, preset conflict); 2 = runtime I/O; 3 = savefile integrity/validation error
  (checkpoint magic, version, checksum, range violation); 4 = adapter/GPU failure; 5 = preregistered
  gate violation observed (a gate tripping is a *report*, not a crash — run completes, exit 0, row
  emitted; exit 5 reserved for *assertion-class* internal invariant failures); never assert-fail on
  data-dependent conditions in release builds.
- **Other flags:** as tabled in §7; `--writeback rn` exists **only** for the P2 A/B (logged,
  gate-paired runs); `--force-rung R1|R2` is CLI-priority, logged as a §4.7 G-weight interrupt and
  resets all gate timers.

### A.2 Savefiles

- **Version: `TEENV600`** (magic 8 B), continuing the self-describing lineage (`TEENCPT1` precedent
  [skill webgpu_compute_rust_parity]; lsnn VERSION 4/5 progression [skill lsnn_part1_memory_vram]).
  Layout: magic + u32 section ids + u64 lengths + little-endian payloads, one checksum per section
  and one whole-file checksum **appended as a trailer** (lsnn trailer-checksum precedent).
- **Persisted sections (ids in brackets):** [1] header: version, shapes (\(N_h\), slab), global
  weight rung, state rung + posture (§4.4), config echo (§5.5 calibrated θ, §7 fields);
  [2] Q-matter weights (all §2.1 families, rung dtypes: FP16 as raw u16 bit patterns, int8 codes,
  Trit pairs in the 3-byte-block layout of §2.3); [3] channel scales (int8 symmetric values);
  [4] biases (FP16); [5] state: \(h_t\) (or \(S_t\) for V-B) at its rung + state-run scales
  \(\alpha^{\text{st}}_c\); [6] trackers: \(D_{\text{act}}, D_{\text{gate}}, D_{\text{out}}\),
  \(\mathrm{cooldown}\), \(\mathrm{age}\) (×4 families), \(M_h\), frequency tracker \(m\),
  birth-limit/no-op counters (§5.2); [6b] structural-constant RNG state: seeded-RNG (seed, draw-offset)
  pair for the fixed random broadcast matrix B (Annex C.1) and fixed random readout G (Annex C.3) —
  both matrices are **NOT persisted** and are deterministic-reinit on load from this pair (no slot
  exists for them in the V-A table, §2.1 audit); [7] \(\mathrm{SR}_{\text{seed}}\) + stream position \(t\) +
  \(\mathrm{CE}_{\text{window}}\) + eval carve metadata (start offset, seed chain) so held-out
  windows replay identically (§6.2); [8] generation/eval RNG position (`--gen-seed` chain);
  [9] run-log digest (gate rows emitted so far, §6.4).
- **NOT persisted:** Adam \(m, v\) (fp32, §2.1 "never quantized; never persisted" / §4.6 law);
  A-matter transients (§4.6 accumulator row); eligibility traces (Annex C tracks are per-session);
  the fixed random broadcast matrix \(B\) (C.1) and fixed random readout \(G\) (C.3) — never
  persisted (no §2.1 slot); deterministically reinit on load from the persisted/reconstructed [6b]
  seeded RNG state (the explicit C.1/C.3 rule);
  \(W_{\text{out}}\) is persisted — it is a weight family — but its zero-init provenance is
  recoverable from its all-zero bits (no special section).
- **Resume identity contract:** save → load → continue for the same \(W_{\text{eval}}\) count must
  produce a CE trace bit-identical (f32::to_bits) to the uninterrupted run for the first window,
  then bounded-drift only through the expected first-window Adam-boost (documented, measured, not
  an error) [t9 precedent].

### A.3 GPU tests (batch-1 bit-identity pins)

- **Backend hierarchy:** CPU reference (scalar, deterministic, ChaCha8-seeded) is ground truth; GPU
  must reproduce it. Parity per-element: abs ≤ 2e-3 OR rel ≤ 2e-3 for \|v\| > 1e-4 [skill
  webgpu_compute_rust_parity], **except** for the pins below, which are bit-exact.
- **Batch-1 bit-identity pins (contract, per quantization operation):**
  1. RTNE f32→f16 conversion (§4.2): every produced u16 bit pattern equals the CPU scalar's
     (subnormals exact, ±65504 saturation) — same pin set as the lsnn f16 pack/unpack mirrors.
  2. SR writeback (§4.3): given the identical ChaCha8 draw, GPU result bits = CPU result bits for
     both FP16 and int8 rungs (int8: α recomputation row/slab-wise bit-equal; α = max|w|/127 is
     exact-division-except-final-round, pinned on adversarial rows incl. all-zero slabs → α = 0
     handling, w beyond ±127·α clip).
  3. Loss trace: online CE trace f32::to_bits identical across two CPU runs at fixed seed; GPU
     batch-1 CE = CPU bits via the pinned softmax path.
- **GPU-calibrated constants (per skill wgsl_f32_bit_exact_pin_method):** in-kernel transendentals
  (\(\tanh\), \(\sigma\), \(\mathrm{sqrt}\), \(\exp\)) may diverge from the host's identical
  expression by single ulps **per compilation unit** (measured on radv; the \(1/\sqrt{p+1}\)
  precedent). Where an activation value feeds a *bit-pinned* path (state writeback, α maxes, CE),
  the kernel's own constant must be **calibrated via an identity multiply** (drive the input to
  exactly 1.0 so the readback is the in-register result bits), then compared with the host value
  through exact multiplies of identical operand bits — the WGSL tanh is additionally replaced by the
  parity-grade piecewise implementation (series \|x\| < 0.35, exp-form ≥ 0.35, exact ±0/±1;
  ≤ 2 ulp vs libm tanhf [skill webgpu_compute_rust_parity]). Where an activation feeds only a
  *value-parity* path (relaxed 2e-3), the calibration carve-out applies instead.
- **Structural ops host-side:** mitosis/pruning/synaptogenesis selection is computed on the host
  from readback D/age buffers and applied via row/patch writes; device-side structural patch kernels
  are prohibited (teen3-F8 unsoundness precedent). splitmix32/splitmix64 hashes shared between
  backends so both sides derive identical partitions (§5.2 rule 2); the per-token loop, recurrence,
  gradients, Adam and SR writebacks stay fully on-device.
- **No-adapter discipline:** every GPU test must skip gracefully when `request_adapter` fails
  (never fail on adapter-less machines [skill webgpu_compute_rust_parity]); TEEN-style env guards:
  `TEENGPU=1` forces a hard requirement (fail loudly if absent, for CI machines that must prove GPU
  paths ran), unset = skip-with-note; adapters that print non-conformance warnings are driver noise,
  not failures.
- **ChaCha8 plumbing (SR):** one draw per written scalar (§4.3 law; the draw-index assignment there
  is the only authoritative one — the §A.3 audit note round-1); the GPU fetches pre-expanded key
  blocks per writeback window; the draw-index assignment is part of the pin — reordering
  draws breaks bit-identity by construction.

### A.4 WGSL pitfalls (only the ones load-bearing *for this architecture*)

- **B-row padding rule (slab reads).** Slab stride 64 divides \(N_h\) at configs #1–#2 but *not*
  at scaled odd \(N_h\); kernels must take \(N_h\) as a runtime uniform and pad the last slab row
  read (read the padded region, mask-dequantize the tail) so a misaligned tail can never read
  out-of-bounds or smear a neighbour's α into a pinned code (the lsnn B-row padding precedent, subtask
  A.2.2 pair-vectorized lanes with the odd-span tail pinned 0.0 [skill lsnn_part1_memory_vram]).
- **No u64 in WGSL.** All counters, hashes and seed chains on device side are u32/i32 pairs; the
  i64 stream position lives host-side only (§2.2). Structural hashing = splitmix32 on (i, j, salt)
  shared with the host (§A.3). (Carried over from the shared-hash precedent — load-bearing here
  because §5's mitosis partition depends on it.)
- **FMA contraction.** A `a*b+c` chain may contract on device and not on host (measured 2012-fused/
  36-unfused-of-2048 precedent, skill teen_spec_series_lineage #7). Pinned paths (§A.3 pins 1–3)
  forbid contraction — write the multiply and the add as separately-audited statements or
  `fma()`-explicit forms on *both* sides; value-parity paths may contract freely within the 2e-3
  budget.
- **`select` argument order.** WGSL `select(f, t, cond)` returns *t* on true — the reverse of
  C's `?:`; every masked dequantize/zero-fill in §3.5 step 2 must name args in WGSL order or the
  tail-slab mask (§A.4 padding) silently inverts.
- **Dynamic-offset uniform sizing.** Bind-group dynamic offsets must satisfy the adapter's
  `min_uniform_buffer_offset_alignment`; the lsnn lesson is to **const-assert host-side** that the
  uniform block (here: the 96-B-class step-uniform struct: \(t\), rungs, seed block offset, gate
  flags) is a multiple of that alignment, and to round up at build time rather than hope
  (dynamic-offset uniform sizing lesson [skill lsnn_part1_memory_vram B-design context]; never a
  runtime surprise on a 256-B-aligned adapter).
- **WGSL `round` = ties-to-even vs Rust `f32::round` = half-away-from-zero** (lsnn measured
  gotcha): the RTNE path uses explicit bit manipulation, not `round` (§A.3 pin 1); the int8
  \(\mathrm{round}(w/\alpha)\) of §4.2 is specified as *ties-to-even* on both backends
  [NEW-default: pinning the int8 tie rule to the GPU-native semantics, the opposite resolution of
  the lsnn host-mirror workaround, because v6's CPU reference *is* allowed to match WGSL here —
  there is no legacy host mirror to preserve].
- **Relative-path/source-quoting precedents** (shader-from-include-path quoting bugs in the teen
  lineage) are **not** load-bearing here: v6 ships WGSL sources as embedded string literals
  (`include_str!`) — a compile-time guarantee, no runtime path resolution; noted so the pitfall class
  is closed rather than carried.

## Annex B. Future Research Annex — v5-Style Energy Relaxer (Flagged, Not the Spine)

**Status: holding contract, explicitly NOT the spine.** The v4/v5/v5.1 stateless-window energy
relaxer (free → β = 0.15-nudged → contrastive loop on 2-phase EP, with Hermitian couplings
\(W^H = W\) and rotary phases) is dropped from the v6 primary path (§1.0 family table) because the
design goal is per-token online learning, and the window relaxation is amortised batch training —
regime (a)+(b) is served by §3, not by EP. Nothing in this annex may be read as default-on.
This annex exists so the TEEN substrate track survives the family break with its dispositions
recorded, per paper §0.3/§5.5.

**What would have to be true to revisit EP on this problem** (all four, conjunctively):

1. **The spine must first win the statistical-phase battle.** v6's core (§3) must show a sustained
   \(\mathrm{H_1}\) escape at gates P1–P3 (§6.4). The measured history is unambiguous that an energy
   substrate under an under-scaled update plateaus at \(\ln 256\): the teen5 η = 0.02 spec ran flat
   at uniform 5.545 until the LR was raised an order of magnitude [skill teen_spec_series_lineage,
   #1–2, MEASURED]. A second substrate is only interpretable once a first substrate demonstrably
   escapes — otherwise "which architecture" is unmeasurable.
2. **A quantized-matter EP update law must exist.** Quantized-but-symmetric couplings still define
   a quadratic-in-s energy with exact fixed-point relaxation; only basin geometry changes, mitigated
   by per-(channel, slab) α and SR writeback — the parts v6 already specifies (§4.2–4.3, reusable in
   an EP re-read [paper §5.4]). But the **EP quantized-matter gap stands** [paper §5.5]: no
   published work trains energy-relaxation networks with quantized weights AND states *during*
   learning. The closest published neighbours are all weaker: μNCA (1 byte/parameter quantization
   as part of the objective, arXiv:2111.13545 [V]), DiffLogic CA (discrete at *inference* only,
   arXiv:2506.04912 [V]), growing-CA (post-hoc INT8 of a trained model, distill.pub/2020/growing-ca/
   [V]). The revisit therefore starts as research: contrastive updates
   \(\Delta W \propto s^+s^+ - s^-s^-\) grounded at finite-nudge exactness [arXiv:2511.22024 [V]],
   C-EP continual weights-during-relaxation [arXiv:2005.04168 [V]] as the closest online-native EP,
   with the writeback law lifted from §4.3 unchanged.
3. **Susceptibility must be monitored, and states must not start binary.** The documented caveat:
   realizing the energy landscape is *not enough* — at binary/phase-locked states the nudging
   susceptibility can vanish and local contrastive signals dry up [Farasat et al. 2026 [N], paper
   §5.4; this spec's F4, §1.4]. Any v6-EP derivative must (i) run **int8 states** (never binary) at
   minimum, (ii) log a susceptibility proxy (nudge-induced state travel \(\lVert s^{\text{clamp}} -
   s^{\text{free}}\rVert\) over K_clamp steps per layer) **before** any learning step is trusted,
   and (iii) treat the first binary-state arm as the known-risk condition, run last.
4. **An anti-forgetting story for streams.** Offline EP benchmarks do not face the online stream;
   the two published hooks worth carrying are EB-Gen generative replay (the network generates
   pseudo-data against forgetting, 75 % split-MNIST, arXiv:2610.37139 [V]; byte-stream variant is
   queued research [paper §10 next-legs]) and synaptic metaplasticity state per synapse
   (arXiv:2101.07592 [V], already cited for metaplasticity in §8's framing).

**p-bit variant pointer:** a binary-state TEEN variant is *literally* a discrete energy model
trained by two-sample contrast — the same math stochastic p-bit hardware runs (Glauber dynamics on
stochastic binary units): Camsari et al., PRX 7:031014 [V]; Singh et al., Nat Commun 15:2685,
asynchronous Gibbs sampling **invariant to update order** (arXiv:2303.10728 [V]) — the property that
makes it hostable on a parallel GPU substrate; Niazi et al., Nature Electronics, CD-n training of
deep Boltzmann machines on sparse Ising machines (arXiv:2304.05949 [V]). This is the sanctioned
binary-state research path *instead of* deterministic binary EP (which item 3 warns against).

**Carryover credits to the spine (why the annex is dropped but not deleted):** the robustness
evidence that motivated hypothesis H (EP nets robust to hardware noise and corruption,
arXiv:2503.22810, arXiv:2401.11543 [V]; binary nets adversarially robust, arXiv:1709.02260 [V])
transfers contextually to the §6.4 P4-H gate; the theory umbrellas (EP ≡ recurrent backprop,
arXiv:1711.08416; PC/EP/CHL unification, arXiv:2206.02629 [V]) remain the bridge vocabulary should a
hybrid be attempted. No v6 gate references this annex.

## Annex C. Optional Learning Tracks (e-prop, FORCE/RLS, DECOLLE Local Readouts)

All three tracks are **opt-in flags with default off**: `--track-eprop`, `--track-force`,
`--track-decoll`. None is part of a §6.4 gate; the only mandatory comparison is the one §3.3
already preregisters (held-out-CE regression versus the default one-step-truncated core is measured
in a P3-style paired run, with the C.1 track as the principled comparator). Interplay rules:
`--track-eprop` and `--track-decoll` both replace the core credit assignment §3.3 and are
**mutually exclusive**; `--track-force` replaces only the
readout optimizer and composes with either. All track math reads dequantized fp32 A-matter (§3.5
step 2) and writes through the same SR law (§4.3); **track state (P matrices, eligibility traces)
is never quantized and never persisted** (§A.2).

### C.1 `--track-eprop` — eligibility-trace credit assignment (the principled BPTT-free core)

Replaces §3.3's one-step-truncated core gradient with Bellec et al. 2020 three-factor updates
(DOI 10.1038/s41467-020-17236-y [V]). The spiking formulation is adapted to the V-A recurrence;
per hidden unit \(c\) and synapse (row \(w_{c,\cdot}\)):

- **Trace decay + presyn filtering (ε-filter, form per paper §4/skill):**
  \(\bar\epsilon_{c \leftarrow j}(t) = \bar{\alpha}\,\bar\epsilon_{c \leftarrow j}(t-1) +
  \mathrm{src}_j(t)\,\psi_c(t)\), with \(\bar{\alpha} = 0.95\) default [NEW-default: trace decay
  default; the e-prop paper leaves \(\bar\alpha\) per-unit learnable/frozen without a canonical
  single value — a mid-range fixed value keeps the ≈20-token memory consistent with the §5.1 γ
  family], and \(\psi_c(t) = \partial h_{t,c}/\partial \tilde h_{t,c} = (1 - \tilde h_{t,c}^2)\)
  for candidate-path synapses (\(W_{in}, W_{hh}\)) while gate-path synapses
  (\(W_{in\alpha}, W_{hh\alpha}\)) use \(\psi_c^g = g_{t,c}(1-g_{t,c})\,(\tilde h_{t,c} -
  h_{t-1,c})\) — the two paths through which \(\partial h_t/\partial \Theta\) differs from zero
  (§3.1 equations differentiated once). \(\mathrm{src}_j = \mathrm{oh}(x_t)_j\) for input rows,
  \(h_{t-1,j}\) for recurrent rows.
- **Learning-signal broadcast (shape):** \(L_t = B\,\delta_t\), \(\delta_t =
  W_{\text{out}}^\top(p_{t+1} - y_{t+1})\) (identical δ as §3.3, so the readout path and the
  broadcast share the exact readout gradient); \(B \in \mathbb{R}^{N_h\times N_h}\) is a **fixed
  random broadcast matrix** — sparse binary topology (2 nonzeros/row) drawn from the seed chain at
  init, fp32, **NOT persisted** (§A.2 explicit rule: no V-A slot; deterministic reinit on load from
  the persisted seeded-RNG [6b] state; it is a structural constant, not a weight) [NEW-default: broadcast-shape
  choice; e-prop's published B_i are fixed random weights without a specified density for this
  regime; sparse-2 keeps the broadcast O(N_h) per token].
- **Update (three-factor):** \(\Delta w_{c,j} = -\eta_{\text{core}}\,L_{t,c}\,\bar\epsilon_{c
  \leftarrow j}(t)\), feeding the same Adam group and SR writeback as §3.3 step 4–5.
- **Memory/cost:** one trace per synapse. fp16 traces: ≈ 1.75 MiB at first instance
  (918,272 syn × 2 B = 1,836,544 B, weight-matter synapse count per the §2.1/§8.4 recompute;
  traces are precision-critical fp16/fp32 per paper §5.3
  item 3 — **never int8**). Cost ≈ 2–4× forward traffic (25–50 MFLOPs/token at 4096-d readout
  scale, ≈ 6–12 MFLOPs/byte at d = 512 (3–5× the 2.0972 MFLOPs forward row, Round 1.5 convention),
  §3.6 already carries this row) [paper §4].
- **lsnn precedent:** batched per-synapse trace storage + shared accumulation is exactly the
  shipped lsnn fused DELW pattern (4 B/syn, order-independent atomics, bit-reproducible), and the
  *designed but unshipped* rank-1 factorization \(e_t = G_j \chi_i\) with \(P_j = \bar\alpha_j P_j
  + \psi_j\) would cut trace state from O(syn) to O(N) — recommended only if VRAM binds [skill
  lsnn_part1_memory_vram]. v6 default state = per-synapse fp16 traces (1.75 MiB-class), matching the
  precedent's *implemented* posture.

### C.2 `--track-force` — FORCE/RLS diagonal-P readout (untested design, cheap)

Replaces the readout Adam group with recursive least squares **per class \(k\)** on the hidden
vector \(r(t) = h_t\), readout \(z_k = w_k^\top r + b_k\) (Sussillo & Abbott 2009, Neuron 63(4),
DOI 10.1016/j.neuron.2009.07.018 [V]; no arXiv version). Exact published equations, update interval
\(\Delta t\) = 1 token by default (`--force-dt` for coarser):

\(e^-(t) = w_k^\top(t - \Delta t)\,r(t) - f_k(t)\)
\(w_k(t) = w_k(t - \Delta t) - e^-(t)\,P_k(t)\,r(t)\)
\(P_k(t) = P_k(t - \Delta t) - \dfrac{P_k(t-\Delta t)\,r(t)\,r^\top(t)\,P_k(t-\Delta t)}
{1 + r^\top(t)\,P_k(t-\Delta t)\,r(t)}\),  \(P_k(0) = I/\alpha\)

with \(\alpha\) on the order of the hidden size \(N\) (paper's practical range 1–100, α ≈ N
recommended [skill reservoir_readout_online_algorithms]). **Diagonal-P variant (the only feasible
one here):** \(P_k = \mathrm{diag}(p_k)\),
\(p_k \leftarrow p_k \odot \Big(1 - (p_k \odot r)\odot r\,/\,\big(1 + r^\top (p_k \odot r)\big)\Big)\)
— the rank-1 update restricted to the diagonal. Costs (§3.6 row, arithmetically re-derivable):
diagonal-P at d = 4096 = 4096 × 256 × 4 B = **4.2 MB** state, ≈ 4.2 MFLOPs/token (16k flops/class/token
× 256) — CPU-feasible; **full-matrix P = 4096² × 256 = 17 GB — infeasible** [paper §2]; at
d = 512 diagonal-P = 0.5 MB, ≈ 0.07 MFLOPs/token (proportional). \(P\) stays fp32, never enters the
matter ladder.

**Honesty note (mandatory in any run sheet using this flag):** the verified FORCE literature is
**multi-output regression only — no FORCE-on-softmax-categorical LM publication exists** [V, skill
reservoir_readout_online_algorithms]. The specified design is therefore precisely delimited: FORCE
trains the *linear* readout \(z\) toward the one-hot target \(f = y\, \mathrm{(one\text{-}hot
squared-error surrogate)}\); softmax + CE (§3.2) remain the loss surface for the core path and the
metric everywhere. This is an untested design by construction; the paired gate before any reliance is
the §8.1 non-inferiority A/B (≤ +0.05 nats vs the Adam path, identical seed and byte budget).
First-step behaviour: \(e^+(\Delta t) = -\alpha f/(\alpha + r^\top r)\), already small at α ≈ N;
\(e^+/e^- \to 1\) over training. Init order: zero-init \(W_{\text{out}}\) (§3.2) **still applies**
(FORCE's first updates are rank-1-informed and inherit the bias-pathway warmup); on this track the
§1.2-1 LR machinery is moot for the readout but the **LARS/LAMB last-layer exclusion**
(arXiv:1708.03888, arXiv:1904.00962 [V]; µP² arXiv:2411.00075) continues to govern the *core* Adam
groups it co-exists with.

### C.3 `--track-decoll` — local fixed random readout (readout-lock insurance)

DECOLLE-style local learning (Kaiser et al. 2020, DOI 10.3389/fnins.2020.00424 [V]; non-spiking
transferability published via Mostafa et al. 2018, DOI 10.3389/fnins.2018.00608, arXiv:1711.06756
[V]) — ranked fix #5 of paper §6. Add \(G \in \mathbb{R}^{256\times N_h}\), **fixed random, frozen**
(fp32, drawn at init from the seed chain, **NOT persisted** — §A.2 explicit rule: no V-A slot;
deterministic reinit on load from the persisted seeded-RNG [6b] state, like §C.1's B).
Local readout \(Y = G\,h_t\), local error \(e^G = G^\top(Y - y)\) per token (y one-hot). Two changes:
1. **Core δ replacement:** \(\delta_t \leftarrow e^G\) in §3.3's core gradient — hidden credit
   assignment routes through the *frozen random* projection instead of the developing
   \(W_{\text{out}}^\top\), surgically decoupling core plasticity from the readout-lock failure
   axis (F2, §1.2).
2. **Readout unchanged:** \(W_{\text{out}}, b_{\text{out}}\) still train by the exact §3.3 readout
   gradient on true CE (zero-init, 100× LR, softcap all apply).
Per-presynaptic-neuron traces \(P_j\) (NOT per synapse) — DECOLLE's O(N)-memory point — with the
Widrow-Hoff cost of "one addition and two products per connection" per connection and **no extra
trace memory beyond one \(P_j\) per hidden unit**; the published optimizer constants are AdaMax
lr 1e-9, β1 = 0, β2 = 0.95 (the paper prints "β2 = 95") — v6 keeps the §3.3 Adam groups, so these
constants are recorded as the published defaults if AdaMax is enabled via `--track-decoll-adamax`
[NEW-default: optimizer-substitution flag; published DECOLLE constants are AdaMax-specific and do
not transfer numerically to Adam].

<!-- ENDOF SPEC v6.0 -->