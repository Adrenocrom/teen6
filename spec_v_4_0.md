Specification: TEEN-UTF8 v4.0 (Context-Window & Pure Symmetric Edition)

Version: 4.0 (Stateless Parallel Tensor Architecture)
Target Hardware: GPU (CUDA / ROCm via PyTorch or JAX)
Core Paradigm: Space-free, self-growing, undirected energy network operating over fixed UTF-8 byte windows.

1. Architecture Overview

• Stateless Window Processing: Each training sample is an independent UTF-8 byte window of length L (e.g., L = 32 or 64 bytes). No hidden state carries over between windows.
• Purely Symmetric Graph: Every synapse in the network is strictly bidirectional and undirected (\(w_{ij} = w_{ji}\)). There is no temporal weight matrix (T).
• Slot-Anchored Interface: The visible interface consists of \(N_{\text{vis}} = L \times 256\) anchor nodes. Position is implicitly encoded by which slot (\(0 \dots L-1\)) an anchor belongs to, preserving the space-free nature of the hidden graph.
• Inpainting / Next-Byte Prediction: During next-byte prediction, slots \(0 \dots L-2\) are clamped to known bytes, while slot L-1 is left free to settle into the predicted byte distribution. (Note: Any arbitrary subset of slots can be left free for masked infilling).

2. Tensor Data Structures (Pre-Allocated in VRAM)

Let \(N_{\text{vis}} = L \times 256\), \(N_{\text{hid}}\) be the maximum hidden capacity (e.g., 8,192), and \(N_{\max} = N_{\text{vis}} + N_{\text{hid}}\).

2.1 Global Graph Tensors

• W \(\in \mathbb{R}^{N_{\max }\times N_{\max }}\): Purely symmetric weight matrix (bfloat16), enforcing \(W = \frac{1}{2}(W_{\text{raw}} + W_{\text{raw}}^\top)\) and diag(W) = 0.
• M_edge \(\in \{0, 1\}^{N_{\max} \times N_{\max}}\): Symmetric binary adjacency mask (\(M_{\text{edge}} = M_{\text{edge}}^\top\)).
• M_node \(\in \{0, 1\}^{N_{\max}}\): Active node mask (0 .. N_vis-1 permanently 1.0; N_vis .. N_vis+N_init-1 initialized to 1.0; remainder 0.0).
• bias \(\in \mathbb{R}^{N_{\max }}\): Node resting potentials.
• dissonance \(\in \mathbb{R}^{N_{\text{hid}}}\): Accumulated prediction tension per hidden node.
• cooldown \(\in \mathbb{Z}^{N_{\text{hid}}}\): Post-mitosis split lock timer.
• age \(\in \mathbb{Z}^{N_{\max }\times N_{\max }}\): Edge inactivity counter for pruning.

2.2 Batch Execution Tensors (Batch Size B)

• S \(\in \mathbb{R}^{B\times N_{\max }}\): Node activations across the batch, initialized to 0.0 at the start of every window.
• C_mask \(\in \{0, 1\}^{B \times N_{\max}}\): Clamping mask (1.0 for fixed context anchors, 0.0 for free target anchors and hidden nodes).

3. Initialization (Locality-Biased Sparse Wiring)

1. Nodes: Activate all L × 256 visible anchors and \(N_{\text{init}}\) (e.g., 256) hidden nodes.
2. Distance-Weighted Sparse Connectivity: Even though hidden nodes have no coordinates, initialize edge probabilities between visible slot \(p \in \{0 \dots L-1\}\) and initial hidden nodes using a recency bias so near-context forms faster:
\(P(\text{edge}_{p,h})=p_{\text{base}}\cdot \exp \left(-\frac{L-1-p}{\tau _{\text{init}}}\right)\)
Initialize active weights with \(w_{ij} \sim \mathcal{N}(0, 0.03)\) and enforce \(M_{\text{edge}}[0:N_{\text{vis}}, 0:N_{\text{vis}}] = 0\) (no direct visible-to-visible shortcuts; all associations must pass through self-organizing hidden nodes).

4. Execution Loop (Per Random Batch of Windows)

Given a batch of byte windows \(X \in \{0 \dots 255\}^{B \times L}\):

Step 1: Setup & Clamping

1. Reset S.zero_().
2. Convert context bytes \(X_{:,0:L-1}\) into one-hot indices within 0 .. (L-1)*256 - 1.
3. Set S to +1.0 at those clamped context indices and set C_mask to 1.0 for all nodes in slots \(0 \dots L-2\). Leave slot L-1 (target) and all hidden nodes unclamped (C_mask = 0.0).

Step 2: Free Relaxation (Inference Phase)

Pre-mask weights once per batch: \(W_{\text{eff}} = W \odot M_{\text{edge}}\).
Iterate \(k = 1 \dots K_{\text{free}}\) (e.g., 16 steps):
1. Symmetric Energy Propagation:
\(S_{\text{next}}=\tanh \left(S@W_{\text{eff}}+\text{bias}-\lambda \cdot S\right)\odot M_{\text{node}}\)
2. Enforce Clamps:
\(S=C_{\text{mask}}\odot S_{\text{clamped\_values}}+(1-C_{\text{mask}})\odot S_{\text{next}}\)
Readout: Extract logits from the target slot L-1 (S_free[:, (L-1)*256 : L*256]) and apply Softmax (plus UTF-8 continuation bitmask filtering during text generation).

Step 3: Target Nudging & Clamped Relaxation (Training Phase)

1. Compute target nudge on slot L-1 using true target byte \(X_{:,L-1}\) (nudge factor β ≈ 0.15):
	• Pull true byte anchor toward +1.0: \(s_{\text{true}} \leftarrow (1 - \beta)s_{\text{true}} + \beta(+1.0)\)
	• Push false positive anchors in slot L-1 toward -1.0: \(s_{\text{false}} \leftarrow (1 - \beta)s_{\text{false}} + \beta(-1.0)\)
2. Lock all visible anchors (C_mask[:, 0:N_vis] = 1.0) and relax only hidden nodes for \(K_{\text{clamp}} = 8\) steps to obtain \(S_{\text{clamped}}\).

Step 4: Frequency-Normalized Symmetric Hebbian Update

1. Update running byte frequency \(f \in (0, 1]^{256}\) on \(X_{:,L-1}\) and compute per-sample adaptive learning rate:
\(\eta _{b}=\frac{\eta }{\sqrt{f[X_{b,L-1}]+0.01}}\)
2. Compute batched contrastive Hebbian update via two GEMMs:
\(\Delta W_{\text{raw}}=\frac{1}{B}\left((\eta \odot S_{\text{clamped}})^{\top }@S_{\text{clamped}}-(\eta \odot S_{\text{free}})^{\top }@S_{\text{free}}\right)\)
3. Symmetrize, mask, and zero diagonal:
\(W\leftarrow W+\left(\frac{1}{2}(\Delta W_{\text{raw}}+\Delta W_{\text{raw}}^{\top })\odot M_{\text{edge}}\right),\quad \text{diag}(W)=0\)

5. Structural Plasticity (Every M = 32 Batches)


5.1 Frequency-Normalized Mitosis (Node Splitting)

1. Accumulate Dissonance:
\(D\leftarrow 0.95\cdot D+\frac{1}{B}\sum _{b=1}^{B}\eta _{b}\cdot |{}S_{\text{clamped},b,\text{hid}}-S_{\text{free},b,\text{hid}}|{}\)
2. Select & Split: Decrement cooldown. Select top-\(K_{\text{split}}\) (e.g., 8) active hidden nodes where \(D_i > \theta_{\text{split}}\) and cooldown == 0.
3. Exclusive Edge Partitioning: For each splitting parent node \(v_{p}\) and allocated inactive slot \(v_{c}\):
	• Randomly partition \(v_{p}\)'s active edges 50/50 between \(v_{p}\) and \(v_{c}\) (updating both rows and columns of W and \(M_{\text{edge}}\) to maintain strict symmetry).
	• Add a weak symmetric bridge between \(v_{p}\) and \(v_{c}\) (\(w_{pc} = w_{cp} = 0.05\)).
	• Set M_node[v_c] = 1.0, cooldown for both to 400, and reset \(D_p = D_c = 0\).

5.2 Symmetric Synaptogenesis & Pruning

• Synaptogenese: Compute clamped co-activation \(C = \frac{1}{B}(S_{\text{clamped}}^\top @ S_{\text{clamped}})\). For inactive pairs (\(M_{\text{edge}, ij} = 0\), excluding visible-to-visible pairs) where \(\vert{}C_{ij}\vert{} > \theta_{\text{corr}}\), stochastically activate a small fraction (e.g., 0.5%) with \(w_{ij} = w_{ji} = 0.01 \cdot \text{sign}(C_{ij})\).
• Pruning: Increment age where \(\vert{}W\vert{} < 0.005\) and \(M_{\text{edge}} = 1\). Delete edges (M_edge = 0, W = 0) where age > 200. Deactivate any hidden node (M_node = 0) whose total degree drops to 0.

6. Recommended Starting Configuration (GPU Prototype)

• Context Window (L): 32 bytes (\(N_{\text{vis}} = 8,192\))
• Max Hidden Nodes (\(N_{\text{hid}}\)): 8,192 (\(N_{\max} = 16,384\))
• Batch Size (B): 512 random windows
• Relaxation Steps: \(K_{\text{free}} = 16\), \(K_{\text{clamp}} = 8\)
• Hyperparameters: η = 0.02, β = 0.15, λ = 0.15, \(\theta_{\text{split}} = 3.5\)
