Specification: TEEN-UTF8 v5.1 (Causal Parallel Sliding-Window Edition)

Version: 5.1 (Full-Sequence Parallel Training Architecture)
Target Hardware: GPU (CUDA / ROCm via PyTorch torch.compile or JAX jax.jit)
Key Upgrade: Simultaneous next-byte prediction and contrastive Hebbian learning across all L positions (\(x_0 \to x_1, x_1 \to x_2, \dots, x_{L-1} \to x_L\)) in a single relaxation pass.

1. Solving the Causal-Symmetry Paradox

In a purely symmetric energy network, if position p and position p+1 are both visible in the same graph, energy leaks backward from p+1 to p (cheating). To predict \(x_{p+1}\) at every position \(p \in \{0 \dots L-1\}\) simultaneously without future leakage:
• Dual-Channel Visible States (\(S_{v}^{\text{in}}\) vs. \(S_{v}^{\text{pred}}\)):
	• Context Channel (\(S_{v}^{\text{in}}\)): Clamped to the known input sequence \(X_{:,0:L-1}\). Energy only flows forward in time from \(S_{v}^{\text{in}}\) via a strictly causal lower-triangular prefix pool.
	• Prediction Channel (\(S_{v}^{\text{pred}}\)): Unclamped during free relaxation. At every position p, \(S_{v,:,p}^{\text{pred}}\) receives energy strictly from causal hidden states \(0 \dots p\) and settles into the predicted distribution for \(X_{:,p+1}\).
• Hermitian Symmetry Preserved: Within each causal slice and across the bidirectional coupling between \(S_{h}\) and \(S_{v}^{\text{pred}}\), the exact conjugate transpose (\(W^H = W\)) holds, guaranteeing stable Equilibrium Propagation convergence.

2. Tensor Data Structures (VRAM-Constant Across Window Length L)

Let \(N_{\text{vis}} = 256\) and \(N_{\text{hid}}\) be maximum hidden capacity (e.g., 4,096 complex pairs).

2.1 Global Graph Tensors

• W_vh \(\in \mathbb{C}^{256\times N_{\text{hid}}}\): Complex coupling between UTF-8 byte anchors and hidden oscillatory pairs.
• W_hh \(\in \mathbb{C}^{N_{\text{hid}}\times N_{\text{hid}}}\): Hermitian hidden-to-hidden coupling (\(W_{hh} = \frac{1}{2}(W_{\text{raw}} + W_{\text{raw}}^H)\), \(\text{diag}(W_{hh}) = 0\)).
• M_vh \(\in \{0, 1\}^{256 \times N_{\text{hid}}}\), M_hh \(\in \{0, 1\}^{N_{\text{hid}} \times N_{\text{hid}}}\): Binary adjacency masks.
• M_node \(\in \{0, 1\}^{N_{\text{hid}}}\): Active hidden node mask (0 .. N_init-1 initialized to 1.0).
• omega \(\in \mathbb{R}^{N_{\text{hid}}}\): Log-spaced rotational frequencies \(\omega_h = 10000^{-h / N_{\text{hid}}}\).
• bias_v \(\in \mathbb{R}^{256}\), bias_h \(\in \mathbb{C}^{N_{\text{hid}}}\): Resting potentials.
• freq \(\in (0, 1]^{256}\): Running byte frequency tracker for Zipf normalization.
• dissonance \(\in \mathbb{R}^{N_{\text{hid}}}\), cooldown \(\in \mathbb{Z}^{N_{\text{hid}}}\), age_vh, age_hh: Structural evolution trackers.

2.2 Batch Execution Tensors (Batch Size B, Sequence Length L)

Given a sequence chunk \(X \in \{0 \dots 255\}^{B \times (L+1)}\), inputs are \(X_{\text{in}} = X_{:, 0:L}\) and targets are \(X_{\text{tgt}} = X_{:, 1:L+1}\):
• S_v_in \(\in \mathbb{R}^{B\times L\times 256}\): Fixed one-hot input bytes \(X_{\text{in}}\).
• S_v_pred \(\in \mathbb{R}^{B\times L\times 256}\): Free next-byte prediction states at every position \(0 \dots L-1\).
• S_h \(\in \mathbb{C}^{B\times L\times N_{\text{hid}}}\): Complex hidden states at every position \(0 \dots L-1\).
• RoPE \(\in \mathbb{C}^{L\times N_{\text{hid}}}\): Precomputed phase tensor \(\text{RoPE}_{p, h} = e^{i \cdot p \cdot \omega_h}\).
• M_causal \(\in \mathbb{R}^{L\times L}\): Scaled causal lower-triangular mask where \(M_{\text{causal}}[p, q] = \frac{1}{\sqrt{p + 1}}\) for q ≤ p, and 0 for q > p.

3. Execution Loop (Full-Sequence Parallel Pass)


Step 1: Precompute Fixed Input Projections

1. Reset S_v_pred.zero_() and S_h.zero_().
2. Apply adjacency masks: \(W_{vh,\text{eff}} = W_{vh} \odot M_{vh}\) and \(W_{hh,\text{eff}} = W_{hh} \odot M_{hh}\).
3. Precompute phase-rotated input drive across all L positions at once (constant throughout relaxation):
\(I_{\text{in}}=(S_{v,\text{in}}@W_{vh,\text{eff}})\odot \text{RoPE}\)

Step 2: Causal Free Relaxation (\(K_{\text{free}} = 16\) Steps)

At every iteration \(k = 1 \dots K_{\text{free}}\), energy propagates forward causally across positions and bidirectionally between \(S_{h}\) and \(S_{v,\text{pred}}\):
1. Causal Prefix Context Aggregation (No Future Leakage):
Aggregate phase-aligned hidden states over all past and current positions q ≤ p via a single batched matrix multiply with \(M_{\text{causal}}\):
\(C_{\text{causal}}=M_{\text{causal}}@S_{h}\)
2. Bidirectional Feedback from Prediction Channel:
\(I_{\text{pred}\rightarrow h}=(S_{v,\text{pred}}@W_{vh,\text{eff}})\odot \text{RoPE}\)
3. Hidden State Update (Split-\(\tanh _{\mathbb{C}}\)):
\(I_{h\rightarrow h}=(S_{h}+C_{\text{causal}})@W_{hh,\text{eff}}\)
\(S_{h}^{(k+1)}=\tanh _{\mathbb{C}}\left(I_{\text{in}}+I_{\text{pred}\rightarrow h}+I_{h\rightarrow h}+\text{bias}_{h}-\lambda S_{h}^{(k)}\right)\odot M_{\text{node}}\)
4. Hidden → Prediction Readout (All L Positions Simultaneously):
Decode complex hidden energy back into real next-byte activations across all L positions using conjugate phase \(\overline{\text{RoPE}}\):
\(S_{v,\text{pred}}^{(k+1)}=\tanh \left(\text{Re}\left((S_{h}^{(k+1)}\odot \overline{\text{RoPE}})@W_{vh,\text{eff}}^{H}\right)+\text{bias}_{v}-\lambda S_{v,\text{pred}}^{(k)}\right)\)
Save Free States: Store \(S_h^{\text{free}} = S_h^{(K_{\text{free}})}\) and \(S_{v,\text{pred}}^{\text{free}} = S_{v,\text{pred}}^{(K_{\text{free}})}\).

Step 3: Parallel Target Nudging & Clamped Relaxation (\(K_{\text{clamp}} = 8\) Steps)

1. Nudge \(S_{v,\text{pred}}\) across all B × L positions simultaneously toward the ground-truth next bytes \(X_{\text{tgt}}\) (β = 0.15):
\(S_{v,\text{pred}}^{\text{clamped}}=(1-\beta )S_{v,\text{pred}}^{\text{free}}+\beta \left(2\cdot \text{OneHot}(X_{\text{tgt}})-1\right)\)
2. Lock \(S_{v,\text{pred}} = S_{v,\text{pred}}^{\text{clamped}}\) and iterate Step 2 (sub-steps 1–3) for \(K_{\text{clamp}}\) steps to obtain \(S_{h}^{\text{clamped}}\).

Step 4: Frequency-Normalized Full-Sequence Hebbian Update

1. Update byte frequencies freq from \(X_{\text{tgt}}\) and compute per-token adaptive learning rates \(\eta_{b,p} = \frac{\eta}{\sqrt{\text{freq}[X_{\text{tgt}, b, p}] + 0.01}}\).
2. Flatten \((B, L) \to N_{\text{tok}} = B \cdot L\) and compute contrastive updates via batched GEMMs:
	• Visible-Hidden Update (Input + Prediction Channels):
Let \(\Delta S_h = \eta \odot (S_h^{\text{clamped}} - S_h^{\text{free}})\) and \(\Delta S_{v,\text{pred}} = \eta \odot (S_{v,\text{pred}}^{\text{clamped}} - S_{v,\text{pred}}^{\text{free}})\).
\(\Delta W_{vh}=\frac{1}{N_{\text{tok}}}\left[S_{v,\text{in}}^{\top }@(\Delta S_{h}\odot \overline{\text{RoPE}})+(S_{v,\text{pred}}^{\text{clamped}})^{\top }@(S_{h}^{\text{clamped}}\odot \overline{\text{RoPE}})-(S_{v,\text{pred}}^{\text{free}})^{\top }@(S_{h}^{\text{free}}\odot \overline{\text{RoPE}})\right]\)
	• Hidden-Hidden Update:
\(\Delta W_{hh}=\frac{1}{N_{\text{tok}}}\left[(\eta \odot S_{h}^{\text{clamped}})^{H}@S_{h}^{\text{clamped}}-(\eta \odot S_{h}^{\text{free}})^{H}@S_{h}^{\text{free}}\right]\)
3. Enforce Hermitian symmetry (\(W_{hh} \leftarrow \frac{1}{2}(W_{hh} + W_{hh}^H)\)) and apply masks \(M_{vh}, M_{hh}\).

4. Multi-Scale Mitosis & Pruning (Every M = 32 Batches)

1. Token-Averaged Dissonance:
\(D_{h}\leftarrow 0.95D_{h}+\frac{1}{N_{\text{tok}}}\sum _{b,p}\eta _{b,p}\left|S_{h,b,p,h}^{\text{clamped}}-S_{h,b,p,h}^{\text{free}}\right|\)
2. Frequency-Mutated Mitosis: Select top-\(K_{\text{split}}\) active hidden nodes where \(D_h > \theta_{\text{split}}\) and cooldown == 0. Partition their edges 50/50 onto newly activated hidden slots, mutate their rotary frequency \(\omega_{\text{child}} = \omega_{\text{parent}} \cdot \exp(\mathcal{N}(0, 0.25))\), and set cooldown = 400.
3. Synaptogenesis & Pruning: Periodically link uncoupled pairs with high clamped co-activation (\(\vert C_{ij}\vert > \theta_{\text{corr}}\)) and prune synapses whose magnitude stays below 0.005 for 200 evolution cycles.

5. Inference / Autoregressive UTF-8 Generation

During text generation with current prompt length t < L:
1. Place prompt bytes in S_v_in[0, 0:t].
2. Run causal free relaxation (\(K_{\text{free}}\) steps) and read logits from S_v_pred[0, t-1, :].
3. Apply UTF-8 continuation bitmask (0x80..0xBF if a multi-byte sequence is open) and sample byte \(x_{t}\).
4. (Optional Optimization): Because \(M_{\text{causal}}\) is strictly lower-triangular, previously settled hidden states \(S_h[:, 0:t-1, :]\) can be cached during generation, reducing per-token inference cost from O(L²) to O(L)—just like KV-caching in Transformers.

6. Recommended GPU Configuration (v5.1)

• Context Length (L): 512 or 1,024 bytes
• Batch Size (B): 64 (processes 32,768 to 65,536 UTF-8 tokens per step)
  **CLI-contract note (teen5 Rust/WebGPU port):** the teen5 CLI validator
  caps `batch·L ≤ 65535` (WebGPU compute-dispatch y-dimension limit), so
  B=64 with L=1,024 (batch·L = 65,536, one over the cap) is not
  constructible via the CLI at L=1,024 — B ≤ 63 there.
• Max Hidden Pairs (\(N_{\text{hid}}\)): 4,096 (N_init = 256)
• Precision: float32 for complex phase rotations (torch.complex64) + bfloat16 for real projections
• Hyperparameters: \(K_{\text{free}} = 16\), \(K_{\text{clamp}} = 8\), η = 0.02, β = 0.15, λ = 0.15, \(\theta_{\text{split}} = 3.5\)
