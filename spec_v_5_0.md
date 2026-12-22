Specification: TEEN-UTF8 v5.0 (Long-Context Rotary Energy Edition)

Version: 5.0 (Large-Context Scalable Tensor Architecture)
Target Hardware: GPU (CUDA / ROCm via PyTorch or JAX)
Core Paradigm: Space-free, self-growing, Hermitian-symmetric energy network with Rotary Phase Position Modulation.

1. How Large Context Works Without Parameter Explosion

• Shared 256-Byte Vocabulary: Regardless of whether your context window L is 64 or 4,096 bytes, the visible interface has only 256 anchor nodes (0x00 to 0xFF).
• Complex-Valued Hidden Pairs: Every hidden node \(h \in \{1 \dots N_{\text{hid}}\}\) is modeled as a 2D oscillatory pair \((s_h^{\text{re}}, s_h^{\text{im}}) \in \mathbb{R}^2\) (a complex number \(z_h = s_h^{\text{re}} + i s_h^{\text{im}}\)) with an assigned rotational frequency \(\omega _{h}\).
• Phase-Tagged Energy Flow:
	• When byte slot \(p \in \{0 \dots L-1\}\) sends energy to hidden node h, its signal is rotated by phase angle \(\theta_{p, h} = p \cdot \omega_h\).
	• When hidden node h sends energy back to slot p, the signal is rotated by the conjugate angle \(-\theta _{p,h}\).
	• Because the forward and backward operators are Hermitian transposes (\(W^H = W\)), total network energy is strictly conserved and Equilibrium Propagation remains mathematically valid.
• Translation Invariance: The interaction between slot p₁ and slot p₂ through hidden node h depends strictly on their relative distance \((p_1 - p_2) \cdot \omega_h\). Learning a pattern anywhere in the window automatically transfers it everywhere else.

2. Tensor Data Structures (VRAM-Constant Across Context Length L)

Let \(N_{\text{vis}} = 256\) and \(N_{\text{hid}}\) be maximum hidden capacity (e.g., 4,096 complex pairs = 8,192 real channels).

2.1 Global Graph Tensors (Independent of Window Length L)

• W_vh \(\in \mathbb{C}^{256\times N_{\text{hid}}}\): Complex coupling matrix between the 256 UTF-8 bytes and hidden pairs. (Backward coupling is automatically \(W_{vh}^{H}\), guaranteeing symmetry).
• W_hh \(\in \mathbb{C}^{N_{\text{hid}}\times N_{\text{hid}}}\): Hermitian symmetric hidden-to-hidden coupling (\(W_{hh} = \frac{1}{2}(W_{\text{raw}} + W_{\text{raw}}^H)\), \(\text{diag}(W_{hh}) = 0\)).
• M_vh \(\in \{0, 1\}^{256 \times N_{\text{hid}}}\), M_hh \(\in \{0, 1\}^{N_{\text{hid}} \times N_{\text{hid}}}\): Binary adjacency masks.
• M_node \(\in \{0, 1\}^{N_{\text{hid}}}\): Active hidden node mask (0 .. N_init-1 initialized to 1.0).
• omega \(\in \mathbb{R}^{N_{\text{hid}}}\): Rotational frequencies per hidden pair, initialized log-spaced from high frequency (local spelling/n-grams) to low frequency (long-range context):
\(\omega _{h}=10000^{-h/N_{\text{hid}}}\)
• bias_v \(\in \mathbb{R}^{256}\), bias_h \(\in \mathbb{C}^{N_{\text{hid}}}\): Resting potentials.
• dissonance \(\in \mathbb{R}^{N_{\text{hid}}}\), cooldown \(\in \mathbb{Z}^{N_{\text{hid}}}\), age_vh, age_hh: Structural plasticity trackers.

2.2 Batch Execution Tensors (Batch Size B, Context Length L)

• S_v \(\in \mathbb{R}^{B\times L\times 256}\): Visible byte activations across all L positions.
• S_h \(\in \mathbb{C}^{B\times L\times N_{\text{hid}}}\): Complex hidden activations at every sequence position \(p \in \{0 \dots L-1\}\).
• RoPE \(\in \mathbb{C}^{L\times N_{\text{hid}}}\): Precomputed phase tensor \(\text{RoPE}_{p, h} = e^{i \cdot p \cdot \omega_h}\).

3. Execution Loop (Per Batch of Long Windows \(X \in \{0 \dots 255\}^{B \times L}\))


Step 1: Setup & Rotary Phase Encoding

1. Reset S_v.zero_() and S_h.zero_().
2. Clamp context positions \(0 \dots L-2\) in S_v to +1.0 at their respective byte indices \(X_{:,0:L-1}\). Leave target position L-1 unclamped (0.0).
3. Apply masks: \(W_{vh,\text{eff}} = W_{vh} \odot M_{vh}\) and \(W_{hh,\text{eff}} = W_{hh} \odot M_{hh}\).

Step 2: Rotary Energy Relaxation (\(K_{\text{free}} = 16\) Steps)

To preserve Hermitian symmetry across positions while keeping compute fast, hidden nodes exchange energy both locally (within position p) and globally (pooled across context positions via rotary phase alignment):
Iterate \(k = 1 \dots K_{\text{free}}\):
1. Visible → Hidden (Phase-Encoded):
\(I_{v\rightarrow h}=(S_{v}@W_{vh,\text{eff}})\odot \text{RoPE}\)
2. Cross-Position Context Aggregation (Global Resonance):
Pool phase-aligned hidden states across all positions \(p \in \{0 \dots L-1\}\) (causal or bidirectional mask applied):
\(C_{\text{global}}=\frac{1}{\sqrt{L}}\sum _{p=0}^{L-1}S_{h,:,p,:}\)
Broadcast global context back to each position and mix with local hidden neighbors:
\(I_{h\rightarrow h}=(S_{h}+C_{\text{global}})@W_{hh,\text{eff}}\)
3. Complex Modulated Activation (modReLU / Split-\(\tanh \)):
\(S_{h}^{(k+1)}=\tanh _{\mathbb{C}}\left(I_{v\rightarrow h}+I_{h\rightarrow h}+\text{bias}_{h}-\lambda S_{h}^{(k)}\right)\odot M_{\text{node}}\)
(where \(\tanh_{\mathbb{C}}(z) = \tanh(\vert{}z\vert{}) \cdot \frac{z}{\vert{}z\vert{} + \epsilon}\) preserves phase angles while bounding magnitude).
4. Hidden → Visible (Conjugate Phase-Decoded):
Decode complex hidden energy back into real byte activations at position L-1 using \(\overline{\text{RoPE}}\):
\(S_{v,:,L-1,:}=\tanh \left(\text{Re}\left((S_{h,:,L-1,:}\odot \overline{\text{RoPE}_{L-1}})@W_{vh,\text{eff}}^{H}\right)+\text{bias}_{v}-\lambda S_{v,:,L-1,:}\right)\)
5. Enforce clamped context bytes on S_v[:, 0:L-1, :].

Step 3: Target Nudging & Clamped Relaxation (\(K_{\text{clamp}} = 8\) Steps)

1. Nudge S_v[:, L-1, :] toward +1.0 for the true byte \(X_{:,L-1}\) and -1.0 for false positives (β = 0.15).
2. Lock all visible positions 0 .. L-1 and run \(K_{\text{clamp}}\) iterations on S_h to get \(S_{h}^{\text{clamped}}\).

Step 4: Frequency-Normalized Hermitian Hebbian Update

Using adaptive learning rate \(\eta_b = \frac{\eta}{\sqrt{f[X_{b, L-1}] + 0.01}}\):
1. Visible-Hidden Update (Phase-Unrotated):
\(\Delta W_{vh}=\frac{1}{B\cdot L}\sum _{p=0}^{L-1}\left((\eta \odot S_{v,:,p})^{\top }@(S_{h,:,p}^{\text{clamped}}\odot \overline{\text{RoPE}_{p}})-(\eta \odot S_{v,:,p})^{\top }@(S_{h,:,p}^{\text{free}}\odot \overline{\text{RoPE}_{p}})\right)\)
2. Hidden-Hidden Update:
\(\Delta W_{hh}=\frac{1}{B\cdot L}\sum _{p=0}^{L-1}\left((\eta \odot S_{h,:,p}^{\text{clamped}})^{H}@S_{h,:,p}^{\text{clamped}}-(\eta \odot S_{h,:,p}^{\text{free}})^{H}@S_{h,:,p}^{\text{free}}\right)\)
3. Enforce Hermitian symmetry (\(W_{hh} \leftarrow \frac{1}{2}(W_{hh} + W_{hh}^H)\)) and apply masks \(M_{vh}, M_{hh}\).

4. Multi-Scale Mitosis (Frequency-Adaptive Growth)

Every M = 32 batches:
1. Dissonance Tracking: Accumulate magnitude tension \(D_h \leftarrow 0.95 D_h + \frac{1}{B \cdot L} \sum_{b, p} \eta_b \vert{}S_{h, b, p, h}^{\text{clamped}} - S_{h, b, p, h}^{\text{free}}\vert{}\).
2. Frequency-Mutated Splitting: When active node \(h_{p}\) splits into \(h_{c}\):
	• Partition edges of \(h_{p}\) 50/50 between \(h_{p}\) and \(h_{c}\).
	• Mutate Frequency (ω): Set \(\omega_{h_c} = \omega_{h_p} \cdot \exp(\mathcal{N}(0, 0.25))\). If the network struggles with long-range context, nodes with lower ω naturally survive and multiply; if it struggles with local spelling, high-ω nodes dominate.
	• Set cooldown = 400 and reset dissonance.

5. Scaling Profile (VRAM & Context Comparison)

Because \(W_{vh}\) and \(W_{hh}\) no longer depend on L, scaling context length is cheap:

Context Length (L)	v4.0 Visible Nodes	v5.0 Visible Nodes	VRAM Scaling Factor
32 bytes	8,192	256	1× (Baseline)
512 bytes	131,072 (OOM risk)	256	~1.2× (Activations only)
4,096 bytes	1,048,576 (Impossible)	256	~2.5× (Activations only)
