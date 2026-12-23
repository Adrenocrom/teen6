Spezifikation: TEEN-UTF8 v3.0 (GPU-Accelerated Tensor Edition)

Version: 3.0 (Massively Parallel GPU Scaling)
Ziel-Hardware: NVIDIA / AMD GPUs (CUDA / ROCm) via PyTorch (torch.compile) oder JAX (jax.jit)
Skalierungsziel: \(N_{\max} = 8.192 \text{ bis } 65.536\) Knoten, Batch-Parallelisierung B = 256 bis 2.048 parallele Text-Streams.

1. Architektur-Transformation (Vom Graph zum Tensor)

Um GPU-Speicher-Reallokationen und Kernel-Launch-Overheads komplett zu eliminieren, wird der Graph in fest vorallokierte (pre-allocated) Matrizen übersetzt:
• Pre-Allocated Capacity (\(N_{\max }\)): Alle Matrizen haben von Anfang an die feste Dimension \(N_{\max} \times N_{\max}\) (z. B. 8192 × 8192 im bfloat16 oder float16 Format für Tensor Cores).
• Virtual Growth via Masking: Knoten und Kanten werden nicht im Speicher erzeugt oder gelöscht, sondern über binäre Masken (0.0 oder 1.0) „aufgeweckt“ oder „schlafen gelegt“.
• Stream-Batching (B): Trainingsdaten werden in B gleich lange Text-Chunks zerschnitten und gleichzeitig durch das Netz geschoben. Alle B Streams teilen sich die Gewichte W und T, besitzen aber eigene Zustandsmatrizen \(S \in \mathbb{R}^{B \times N_{\max}}\).

2. Tensor-Datenstrukturen (Alle im VRAM)


2.1 Globale Graph-Tensoren (Geteilt über alle Streams)

• W \(\in \mathbb{R}^{N_{\max }\times N_{\max }}\): Symmetrische Gewichtsmatrix. Es gilt strikt: \(W = \frac{1}{2}(W_{\text{raw}} + W_{\text{raw}}^\top)\) und Diagonale diag(W) = 0.
• T \(\in \mathbb{R}^{N_{\max }\times N_{\max }}\): Gerichtete Zeit-Übergangsmatrix (von Zustand t-1 zu t).
• M_edge \(\in \{0, 1\}^{N_{\max} \times N_{\max}}\): Binäre Adjazenzmaske (welche Synapsen existieren).
• M_node \(\in \{0, 1\}^{N_{\max}}\): Binäre Knotenmaske (Indices 0..255 sind permanent 1.0 = BYTE_ANCHOR; 256..N_init sind 1.0, der Rest 0.0).
• bias \(\in \mathbb{R}^{N_{\max }}\): Ruhepotenziale.
• base_decay \(\in \mathbb{R}^{N_{\max }}\): Basis-Trägheit \(\alpha _{i}\).
• dissonance \(\in \mathbb{R}^{N_{\max }}\): Akkumulierte Dissonanz pro Knoten.
• cooldown \(\in \mathbb{Z}^{N_{\max }}\): Sperr-Zähler für Mitose.
• age \(\in \mathbb{Z}^{N_{\max }\times N_{\max }}\): Inaktivitäts-Matrix für Pruning.

2.2 Stream-Zustands-Tensoren (Pro Batch-Element \(b \in \{1 \dots B\}\))

• S \(\in \mathbb{R}^{B\times N_{\max }}\): Aktuelle Knoten-Aktivierungen aller B Text-Streams.
• S_old \(\in \mathbb{R}^{B\times N_{\max }}\): Aktivierungen aus dem vorherigen Byte-Schritt.
• R \(\in \mathbb{R}^{B\times 256}\): Refraktär-Spannung der Byte-Anker pro Stream.

3. GPU-Optimierter Ausführungs-Zyklus (Vektorisiert)

Ein kompletter Trainings-Schritt verarbeitet ein Byte pro Stream gleichzeitig (B Bytes parallel) in einem einzigen kompilierten GPU-Kernel (@torch.compile / @jax.jit):

Schritt 1: Vektorisierter Memory Shift

1. S_old = S.clone()
2. Gated Decay (nur auf HIDDEN-Spalten 256:):
\(\alpha _{\text{eff}}=\alpha +(1-\alpha )\odot (S_{\text{old}})^{2}\cdot 0.5\)
\(S_{:,256:}=(\alpha _{\text{eff}}\odot S_{\text{old},:,256:})\odot M_{\text{node},256:}\)
3. Refraktär-Update (nur auf BYTE_ANCHOR 0:256):
\(R=0.5\cdot R+0.4\cdot \text{OneHot}(b_{t-1})\)
\(S_{:,0:256}=0.0\)

Schritt 2: Fused Relaxation Loop (\(K_{\text{free}} = 12\) Schritte)

Um Speicherbandbreite zu sparen, werden effektive Gewichtsmatrizen vor der Schleife maskiert:
\(W_{\text{eff}}=W\odot M_{\text{edge}},\quad T_{\text{eff}}=T\odot M_{\text{edge}}\)
Vorberechnung des zeitlichen Inputs (konstant während der Relaxation!):
\(I_{\text{time}}=S_{\text{old}}@T_{\text{eff}}\)
Schleife \(k = 1 \dots K_{\text{free}}\):
1. Input-Clamping: S[:, 0:256] an den Stellen der aktuellen Bytes \(b_{t}\) auf 1.0 setzen (via scatter_).
2. Matrix-Multiplikation (Tensor Cores):
\(H=S@W_{\text{eff}}+I_{\text{time}}+\text{bias}-\lambda \cdot S\)
3. Asymmetrische Output-Dämpfung & Refraktär-Abzug:
	• Für BYTE_ANCHOR (0:256): \(S_{\text{new}, :, 0:256} = \tanh(0.3 \cdot (S @ W_{\text{eff}})_{:, 0:256} + I_{\text{time}, :, 0:256} + \text{bias}_{0:256} - R - \lambda S_{:, 0:256})\)
	• Für HIDDEN (256:): \(S_{\text{new}, :, 256:} = \tanh(H_{:, 256:}) \odot M_{\text{node}, 256:}\)
4. Clamping erhalten: \(b_{t}\) wieder auf 1.0 fixieren.

Schritt 3: Geklemmte Relaxation (\(K_{\text{clamp}} = 6\) Schritte)

1. Berechne Ziel-Nudging auf S_clamped[:, 0:256] für das echte nächste Byte \(b_{t+1}\) (+β) und aktive Fehlvorhersagen (-β).
2. Führe \(K_{\text{clamp}}\) Iterationen ausschließlich auf den HIDDEN-Knoten (256:) aus.

Schritt 4: Batched Hebbian Update (GEMM-Reduktion)

Statt für jeden Stream einzeln zu lernen, wird der gesamte Batch B über zwei einzige Matrix-Multiplikationen aktualisiert:
\(\Delta W=\frac{\eta _{\text{eff}}}{B}\left(S_{\text{clamped}}^{\top }@S_{\text{clamped}}-S_{\text{free}}^{\top }@S_{\text{free}}\right)\)
\(\Delta T=\frac{\eta _{\text{eff}}}{B}\left(S_{\text{old}}^{\top }@(S_{\text{clamped}}-S_{\text{free}})\right)\)
Symmetrisierung und Maskierung anwenden:
\(W\leftarrow \frac{1}{2}(\Delta W+\Delta W^{\top })\odot M_{\text{edge}}+W\)
\(T\leftarrow (\Delta T\odot M_{\text{edge}})+T\)

4. Topologische Evolution auf der GPU (Alle M = 64 Bytes)

Damit die CPU nicht eingreifen muss, läuft die Struktur-Anpassung komplett über Tensor-Indexierung im VRAM:

4.1 Vektorisierte Mitose (Top-K Zellteilung)

1. Batch-Dissonanz: Mittle den Fehler über alle B Streams:
\(D\leftarrow 0.95\cdot D+\frac{1}{B}\sum _{b=1}^{B}|{}S_{\text{clamped},b}-S_{\text{free},b}|{}\cdot \text{FreqNorm}\)
2. Kandidaten finden: Suche per torch.topk die \(K_{\text{split}}\) (z. B. 8) aktiven HIDDEN-Knoten mit dem höchsten \(D_{i}\), bei denen \(D_i > \theta_{\text{split}}\) und cooldown == 0 ist.
3. Freie Slots allokieren: Suche die ersten \(K_{\text{split}}\) Indices in M_node, die aktuell 0.0 sind.
4. Exklusiver Kanten-Split (Masken-Swap):
	• Erzeuge eine zufällige 50/50-Binärmaske split_mask für die Kanten der Eltern-Knoten.
	• Übertrage die ausgewählten Kanten-Gewichte (W, T) und Masken (M_edge) auf die neuen Knoten-Indices und nulle sie bei den Eltern-Knoten.
	• Setze M_node[new_idx] = 1.0, cooldown für Eltern & Kinder auf 500, D auf 0.0.

4.2 Vektorisierte Synaptogenese & Pruning

• Pruning:
\(\text{weak}=(|{}W|{}<0.005)\land (|{}T|{}<0.005)\land (M_{\text{edge}}==1)\)
\(\text{age}=(\text{age}+1)\odot \text{weak}\)
\(M_{\text{edge}}[\text{age}>250]=0.0\)
• Neue Brücken: Berechne die Batch-Korrelationsmatrix \(C = \frac{1}{B} (S_{\text{old}}^\top @ S_{\text{clamped}})\). Wo \(\vert{}C_{ij}\vert{} > \theta_{\text{corr}}\) und \(M_{\text{edge}, ij} == 0\) (und beide Knoten aktiv sind), aktiviere mit kleiner Wahrscheinlichkeit (z. B. 1 %) \(M_{\text{edge}, ij} = 1.0\) und \(T_{ij} = 0.01 \cdot \text{sign}(C_{ij})\).

5. Hardware-Skalierungs-Tipps für maximale Geschwindigkeit

1. Precision (bfloat16): Nutze zwingend bfloat16 (auf Ampere/Hopper/Blackwell GPUs wie RTX 3090, 4090, A100, H100). bfloat16 hat denselben Dynamikbereich wie float32 (verhindert Underflow bei kleinen Lernraten η), läuft aber auf Tensor Cores 2x bis 4x schneller und halbiert den VRAM-Verbrauch.
2. Sparsity-Schwelle (\(N_{\max} > 16.384\)): Bis \(N_{\max} = 8.192\) sind dichte Matrizen (torch.matmul) auf modernen GPUs schneller als Sparse-Kernels. Erst ab 16.384+ Knoten lohnt sich der Wechsel auf 2:4 Structured Sparsity (NVIDIA Ampere+ Hardware-Feature) oder Block-Sparse-Matrizen.
3. TBPTT (Truncated Backpropagation / State Reset): Setze S und S_old alle 2.048 Bytes für zufällige 10 % der Batch-Streams auf 0.0, damit das Netz lernt, auch aus dem Kaltstart (Satzanfang) heraus sauber einzuschwingen.
