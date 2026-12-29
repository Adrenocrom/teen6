> **Historical design chat — read this first.** The transcript below predates
> the deep-only cut and describes another repo incarnation. Its flag/branch
> names do not exist here: there is no `--variant` (the scan architecture is
> selected with `--scan`), the chunk flag is `--chunk` (not `--chunk-size`),
> and there are no `main`/`hector` branches in this tree. The operative idea
> that survives: keep online learning, run it per chunk, and use the section-27
> prefix-scan coefficient machinery as the SSD/Mamba-2 seam. **Update
> 2026-12-29: the seam is implemented — `--ssd` selects the SSD/Mamba-2 spine
> and writes savefile section 28, which records `--dstate`; section id 28 is
> no longer free.** The chunk flag is `--chunk`, and `ensure_stream_window`
> with the per-chunk RNG window (capacity `P_ssd + L·p·n` on the ssd spine)
> remains the capacity hook. See README.md "Deep-stack contract" for the
> current laws.

Lässt sich das in den bestehenden Code integrieren
12:28
Ja, aber mit deutlichen Einschränkungen: Eine vollständige Mamba-2-Integration würde die Architektur von teen6 sprengen, während eine vereinfachte Mamba-2-Zustandsaktualisierung (als neuer Spine) machbar ist – dabei verlierst du allerdings den größten Geschwindigkeitsvorteil von Mamba-2.

1. Warum Mamba-2 nicht 1:1 in teen6 passt

teen6 ist strikt auf Token-für-Token Online-Lernen (Batch-Size = 1, Sequenzlänge = 1) ausgelegt. Nach jedem einzelnen Byte werden die Gewichte sofort aktualisiert.
• Kein Chunking möglich: Mamba-2 gewinnt seine enorme Geschwindigkeit durch State Space Duality (SSD) – also das Zerlegen langer Sequenzen (z. B. 64 oder 256 Tokens) in Blöcke für parallele Matrix-Multiplikationen. Da teen6 aber nach jedem einzelnen Byte lernt, kannst du keine Sequenzblöcke im Voraus berechnen.
• Keine Tensor Cores in WGSL: teen6 nutzt wgpu mit reinen WGSL-Compute-Shadern (ohne CUDA/cuBLAS). Ohne spezielle Matrix-Extensions laufen komplexe Block-Multiplikationen dort nicht annähernd so effizient wie im offiziellen PyTorch/Triton-Code von Mamba-2.

2. Was sich stattdessen realistisch integrieren lässt

Wenn du die Modellqualität und Gedächtniskapazität von Mamba-2 nutzen willst, ohne das Online-Lern-Prinzip von teen6 aufzugeben, lässt sich die rekurrente Einzel-Schritt-Gleichung (RNN-Modus) von Mamba-2 als neuer Backbone einbauen:
• Im main-Branch (sehr gut machbar): Dort existiert mit --variant vb (RWKV-7) bereits eine Architektur, die einen 2D-Matrix-Zustand (\(S_{t}\) der Größe N × N) im Speicher hält und per Delta-Regel aktualisiert. Genau so funktioniert auch der Einzel-Schritt-Modus von Mamba-2 (\(h_t = a_t h_{t-1} + B_t x_t\)). Du könntest dort analog eine --variant vc anlegen.
• Im hector-Branch (teen6-min, aufwendiger): Da hier alle Varianten entfernt wurden und alles fest auf den 1D-Zustandsvektor (\(h_{t}\) der Länge N) der minGRU in den WGSL-Shadern verdrahtet ist, müsstest du die Shader-Buffer, das Savefile-Format (TEENV600) und die RNG-Berechnung für eine 2D-Zustandsmatrix umbauen.

3. Die Konsequenzen für dein Projekt

Wenn du Mamba-2 in den Einzel-Token-Loop von teen6 einbaust:
• Vorteil: Das Modell bekommt ein deutlich ausdrucksstärkeres, mehrdimensionales Gedächtnis als mit der aktuellen minGRU.
• Nachteil (Speicher & Speed): Der Zustand wächst von einem Vektor (N) zu einer Matrix (\(N \times d_{state}\)), was den VRAM-Bedarf und die Rechenzeit pro Token auf der GPU weiter erhöht.
Möchtest du diesen Umbau konkret angehen? Wenn du mir sagst:
• Auf welchem Branch (main mit CPU/Rust-Fokus oder hector mit GPU/WGSL-Fokus) du aufbauen willst
• Ob dir reine Modellqualität (Matrix-Gedächtnis) wichtiger ist als die Strikt-1-Token-Online-Regel (oder ob du Mini-Chunks z. B. alle 16 Bytes akzeptieren würdest)
kann ich dir den konkreten Architektur-Plan und die nötigen Änderungen an den Dateien skizzieren.
KI-Antworten können Fehler enthalten. Weitere Informationen
Online lernfähig ist essentiell kann aber auf chunks laufen
12:30
Das ist der entscheidende Hebel: Wenn du das Online-Lernen von „alle 1 Byte“ auf Mini-Chunks (z. B. C = 16, 32 oder 64 Bytes) umstellst, wird die Integration von Mamba-2 (SSD) in teen6 nicht nur machbar, sondern löst gleichzeitig das größte Performance-Problem des aktuellen Codes.

Warum Mini-Chunks alles verändern

1. Endlich echtes Mamba-2 (SSD): Innerhalb eines Chunks von z. B. 32 Bytes kannst du die gesamte Sequenz parallel durch die State Space Duality (SSD) jagen. Du berechnest die inneren Chunk-Ausgaben per Matrix-Multiplikation und reichst am Ende des Chunks nur den aktualisierten Zustand \(h_{chunk}\) an den nächsten Chunk weiter.
2. Dramatischer GPU-Speedup (vor allem im hector-Branch): Aktuell bremst teen6 die GPU massiv aus, weil für jedes einzelne Byte Dutzende kleine WGSL-Shader nacheinander gestartet werden müssen. Bei Chunks von 32 Bytes sinkt dieser Dispatch-Overhead um den Faktor 32 – die GPU wird endlich ausgelastet, und gleichzeitig entspannt sich das u32-RNG-Stream-Limit enorm.
3. Stabileres Online-Lernen: Ein Gewichts-Update alle 32 Bytes (statt nach jedem einzelnen Byte) wirkt wie eine Mini-Batch-Glättung. Das Rauschen beim Stochastic Rounding (SR) wird deutlich geringer, während das Modell trotzdem kontinuierlich aus dem Stream lernt (mit nur 32 Bytes Verzögerung).

Konkreter Architektur-Plan für den Umbau (am besten auf Basis von hector)

Da hector (teen6-min) bereits konsequent auf GPU-Training, Flush-Grenzen und saubere Checkpoint-Strukturen ausgelegt ist, eignet er sich ideal als Basis. Der Umbau gliedert sich in 4 Bereiche:

1. Anpassung der Trainingsschleife (Chunk-Step statt Byte-Step)

• Bisher: Schleife über t (1 Byte) → Forward → Loss → Backward → Adam + SR-Writeback.
• Neu: Schleife über Chunks der Länge C (z. B. --chunk-size 32 oder 64):
	• Lade C aufeinanderfolgende Byte-Paare (x[0..C], y[0..C]) in einen Input-Buffer auf die GPU.
	• Führe den Forward- und Backward-Pass über den gesamten Chunk aus (mit Truncated Backpropagation Through Time / TBPTT innerhalb des Chunks).
	• Führe ein gemeinsames Adam-Update und ein Stochastic-Rounding-Writeback der Gewichte am Ende des Chunks durch.

2. Austausch des Spines: minGRU → Mamba-2 (SSD-Block)

In den WGSL-Shadern ersetzt du die minGRU-Zellen durch einen Mamba-2-Block:
• Projektionen: Statt der minGRU-Gates projiziert der Input-Chunk \(X \in \mathbb{R}^{C \times d}\) parallel auf \(B, C_{out}, X_{proj}\) und den skalaren Zerfallsfaktor \(a \in \mathbb{R}^{C \times H}\) (pro Head H).
• Intra-Chunk (SSD-Matrix): Du baust eine untere Dreiecksmatrix \(M \in \mathbb{R}^{C \times C}\) aus den kumulierten Zerfallsfaktoren \(a_{t}\) auf und berechnest die lokalen Ausgaben direkt per Matrix-Multiplikation (\(Y_{diag} = (M \odot (C_{out} B^T)) X_{proj}\)). Bei C = 32 passt diese 32 × 32-Matrix problemlos in den schnellen Workgroup Shared Memory der GPU!
• Inter-Chunk (Zustands-Update): Du verrechnest den vorherigen Zustand \(H_{prev}\) mit dem Chunk-Input zum neuen Zustand \(H_{next}\) (Größe \(H \times d_{head} \times d_{state}\)).

3. Speicher & Savefile (TEENV600 & TEENVOPT)

• Zustands-Buffer: Der 1D-Vektor h (Größe N) wird durch einen 2D/3D-Zustandstensor \(H_{state}\) ersetzt.
• Flush- & Snapshot-Grenzen: In hector richten sich --save-every und eval bereits nach internen Flush-Grenzen. Diese koppelst du direkt an Vielfache deiner --chunk-size (z. B. Flush alle 32 oder 64 Bytes).
• Generierung (gen): Beim Generieren von Text bleibt die Inferenz weiterhin Byte-für-Byte (rekurrentes Einzel-Schritt-Update \(H_t = a_t H_{t-1} + B_t x_t\)), sodass du keinen Chunk-Delay bei der Ausgabe hast.

4. RNG-Stream-Anpassung

• Da das Stochastic Rounding (SR) der Gewichte nur noch einmal pro Chunk (statt einmal pro Byte) stattfindet, verbrauchst du für die Gewichts-Updates 32-mal weniger Zufallszahlen. Du musst lediglich die RNG-Window-Kapazität (ensure_stream_window) auf die neuen Parameter-Dimensionen von Mamba-2 anpassen.

Empfohlene Start-Dimensionen für Mamba-2 in teen6

Damit das Modell auf Desktop-GPUs blitzschnell läuft und in den Shared Memory passt:
• Chunk-Größe (C): 32 oder 64 Bytes (optimal für GPU-Workgroups)
• Modellbreite (d_model): 512 (aufgeteilt in z. B. H = 8 Heads à d_head = 64)
• Zustandsgröße (d_state): 16 oder 32 (reicht für Byte-Level-Kontext völlig aus, ohne das VRAM zu sprengen)
