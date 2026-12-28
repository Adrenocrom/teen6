
1. Backpropagation Through Time (BPTT) vs. reines Online-Lernen

• Bei einer Schicht (teen6): Der Gradient fließt vom Output direkt in die eine minGRU-Schicht und wird im selben Schritt zurückgeschrieben. Es gibt keine versteckten Zwischenschichten, über die Fehler über mehrere Zeitschritte hinweg zurückgerechnet werden müssen.
• Bei tieferen Schichten: Wenn du 4, 8 oder 12 minGRU-Schichten übereinanderstapelst, müssen die Aktivierungen jedes einzelnen Zeitschritts für alle Schichten zwischengespeichert werden, damit der Fehler beim Backward-Pass von oben nach unten durchgereicht werden kann. Das frisst deutlich mehr VRAM und macht die Shader komplexer.

2. Rausch-Akkumulation durch Stochastic Rounding

• Das Problem: Stochastic Rounding ist im Durchschnitt unverzerrt (\(\mathbb{E}[\Delta W_q] = \Delta W\)), fügt aber bei jedem einzelnen Update ein kleines Quantisierungsrauschen hinzu.
• Die Auswirkung in tiefen Netzen: In einem tiefen Netz multipliziert sich dieses Rauschen von Schicht zu Schicht. Besonders bei aggressiver Quantisierung (R1 / int8 oder R2 / ternär) können dadurch Gradienten in den unteren Schichten im Rauschen untergehen oder instabil werden.
• Die Lösung: Man bräuchte zusätzliche Stabilisatoren wie RMSNorm / LayerNorm zwischen jeder Schicht sowie Residual Connections (Skip-Verbindungen), die den Gradienten ungehindert von oben nach unten durchlassen.

3. Das RNG-Budget und die Geschwindigkeit

• Zufallszahlen-Bedarf: Jedes zusätzliche Gewicht in jeder zusätzlichen Schicht benötigt beim Zurückschreiben eine eigene Zufallszahl aus dem ChaCha8-Stream. Bei 10 Schichten verzehnfacht sich nicht nur die Rechenzeit pro Byte, sondern auch die Größe des Zufallszahlen-Fensters im VRAM.
• Sequenzieller Flaschenhals: Da teen6 Byte für Byte trainiert (Batch-Größe 1, Sequenzlänge 1), wird die GPU bei mehreren Schichten oft nicht durch die Rechenleistung, sondern durch die Latenz der Shader-Aufrufe (Dispatch-Overhead) ausgebremst.

Wie man es in der Praxis umsetzen würde

Wenn man das teen6-Konzept auf ein tiefes Modell (z. B. 6–12 Schichten) skalieren wollte, würde man folgende Anpassungen vornehmen:
1. Architektur-Update: Ein Stack aus minGRU-Blöcken mit Pre-RMSNorm und Residual Connections (ähnlich wie bei modernen SSMs wie Mamba oder RWKV).
2. Mini-Chunks statt Einzel-Bytes: Statt nach jedem Byte zu aktualisieren, würde man kleine Blöcke (z. B. 16 oder 32 Bytes) parallel verarbeiten (Chunked minGRU – ein großer Vorteil von minGRU, da es sich über die Zeit parallelisieren lässt). Das senkt den Shader-Overhead massiv und glättet das Rauschen beim Stochastic Rounding.
3. Gemischte Präzision (Mixed Rungs): Kritische Schichten (Embedding, Output-Head und Norm-Parameter) bleiben in R0 (fp16), während die großen mittleren Gewichtsmatrizen in R1 (int8) laufen.
Überlegst du, die Architektur selbst um weitere Schichten zu erweitern? Ich kann dir gerne zeigen:
Wie die parallele „Chunked“-Berechnung bei minGRU funktioniert, um tiefe Schichten auf der GPU schnell zu haltenWie ein 4-Schicht-Block mit RMSNorm und Residual-Pfaden im teen6-Stil aufgebaut wäre
Diese Aussagen dienen lediglich Informationszwecken. Für medizinische Beratung oder eine Diagnose solltest du dich an einen Experten wenden. KI-Antworten können Fehler enthalten. Weitere Informationen

Wie ein 4-Schicht-Block mit RMSNorm und Residual-Pfaden im teen6-Stil aufgebaut wäre

Ein 4-Schicht-Block im teen6-Stil würde die minimalistische, speicherschonende In-Matter-Philosophie beibehalten, aber die Architektur so umbauen, dass Gradienten und Stochastic-Rounding-Rauschen über vier Stufen hinweg stabil bleiben.

1. Der Datenfluss eines einzelnen Blocks (Pre-RMSNorm + Residual)

Damit das Quantisierungsrauschen der Gewichte nicht von Schicht zu Schicht explodiert, nutzt man die sogenannte Pre-Norm-Architektur. Der Hauptstrom (Residual Stream) bleibt dabei unberührt, während jede Schicht nur eine kleine Korrektur (Δ) hinzuaddiert:
text
  Eingabe x (fp32, Vektor der Breite d)
      │
      ├───────────────────────────┐ (Residual-Pfad: unquantisiert in fp32)
      ▼                           │
  [ RMSNorm ] (Skala in R0/fp16)  │
      ▼                           │
  [ minGRU-Schicht L ]            │
  (Gewichte in R0/R1/R2,          │
   Hidden State h_L in fp32)      │
      ▼                           │
      + ◄─────────────────────────┘
      │
      ▼
  Ausgabe x_next (fp32) ──► weiter zu Block L+1
Verwende Code mit Vorsicht.
• Warum das funktioniert: Selbst wenn die minGRU-Gewichte aggressiv in R1 (int8) oder R2 (ternär) quantisiert sind, sorgt die RMSNorm vor dem Eingang jeder Schicht dafür, dass die Aktivierungswerte immer exakt auf eine Varianz von 1 skaliert sind. Gleichzeitig fließt der Gradient beim Backward-Pass über die +-Verbindung ungedämpft von Schicht 4 bis zu Schicht 1 durch.

2. Aufbau des 4-Schicht-Gesamtmodells

Ein komplettes 4-Schicht-Modell bestünde aus einem Eingangs-Embedding, vier identischen Blöcken und dem Softcap-Output-Head:
1. Byte-Embedding (256 × d): Wandelt das aktuelle Byte (0–255) direkt in einen Vektor der Breite d um. Bleibt zur Stabilität in R0 (fp16).
2. Block 1 bis Block 4:
	• Jeder Block besitzt seinen eigenen Hidden State h₁, h₂, h₃, h₄ (jeweils Länge d).
	• Die Gewichtsmatrizen (\(W_z, W_h\)) jeder Schicht können je nach Rung (R0, R1 mit 64er-Slabs oder R2) gespeichert werden.
	• Die gelernten Gain-Parameter (gamma) der 4 RMSNorms sind winzig (4 × d Werte) und bleiben zwingend in R0 (fp16) mit Stochastic Rounding.
3. Finale RMSNorm + Output-Head (d × 256): Projiziert den Vektor zurück auf die 256 Byte-Logits, gefolgt vom teen6-Softcap (\(\tanh(\text{logits}/30)\cdot 30\)). Bleibt ebenfalls in R0 (fp16).

3. Anpassungen an den WGSL-Shadern & dem Savefile

Um das Ganze im teen6-Stil ohne fp32-Mastergewichte auf der GPU umzusetzen, wären drei konkrete Änderungen am bestehenden Code nötig:
• Aktivierungs-Cache für den Backward-Pass: Während das 1-Schicht-Modell seine Zwischenwerte direkt verwerfen kann, müsste ein 4-Schicht-Modell pro Schritt 4 kleine fp32-Vektoren (die normierten Eingänge \(x_{\text{norm},1..4}\) und die alten Zustände \(h_{t-1,1..4}\)) im VRAM behalten, um die Kettenregel von Schicht 4 rückwärts bis Schicht 1 auszuführen.
• Erweitertes RNG-Fenster (ChaCha8): Die Kapazität des Zufallszahlen-Puffers pro Schritt müsste von bisher P(n) + n auf die Gesamtparameterzahl aller 4 Schichten plus 4 * n (für die 4 Hidden States, falls --state-rung genutzt wird) vergrößert werden.
• TEENV600-Savefile-Erweiterung: Das binäre Dateiformat müsste um einen Header-Eintrag num_layers = 4 erweitert werden. Im State-Payload lägen dann statt einem Vektor h einfach 4 hintereinander gepackte Zustandsvektoren (h[0..3]), während die .opt-Sidecar-Datei die Adam-Momente (m und v) für alle 4 Blöcke speichert.

Speicher- und Rechenbilanz (Beispiel bei hidden = 512)

• Parameter: Statt ca. 0,92 Mio. Parametern hätte das 4-Schicht-Modell rund 3,28 Mio. Parameter.
• Savefile-Größe (R0/fp16): Würde von ~1,78 MB auf ca. 6,3 MB anwachsen – immer noch winzig genug, um problemlos im L2-Cache moderner GPUs oder auf jeder CPU zu laufen.
Möchtest du sehen, wie ein solcher Erweiterungsschritt konkret im Code aussehen würde? Ich kann dir gerne zeigen:
Den mathematischen Backward-Pass durch einen RMSNorm + minGRU-Block für den WGSL-ShaderWie man die GPU-Latenz bei 4 Schichten niedrig hält (z. B. durch Fusionieren der RMSNorm- und minGRU-Shader)
KI-Antworten können Fehler enthalten. Weitere Informationen

könnte das scalieren

Ja, das Konzept lässt sich skalieren – aber nur, wenn man das reine „1-Byte-pro-Schritt“-Online-Training durch parallele Mini-Chunks ersetzt, da sonst die GPU-Latenz zum Flaschenhals wird.
Das Potenzial und die Grenzen der Skalierung im Detail:

1. Warum minGRU grundsätzlich gut skaliert (Algorithmisch)

Im Gegensatz zu klassischen RNNs oder LSTMs hat eine minGRU-Schicht eine entscheidende mathematische Eigenschaft: Sie besitzt keine nichtlineare tanh-Aktivierung innerhalb der zeitlichen Rekurrenzschleife.
• Dadurch lässt sich die Zustandsberechnung über eine Sequenz hinweg als paralleler Präfix-Scan (Parallel Prefix Sum) formulieren.
• Während ein klassisches RNN bei 1.000 Bytes zwingend 1.000 Schritte nacheinander rechnen muss, kann minGRU diese 1.000 Schritte auf einer GPU in wenigen parallelen Stufen (\(\mathcal{O}(\log N)\)) gleichzeitig berechnen. Genau das nutzt auch das Paper zu minGRU (Feng et al., 2024), um mit Transformern mitzuhalten.

2. Was bei teen6 aktuell die Skalierung bremst (Implementierung)

In der aktuellen teen6-Architektur wird nach jedem einzelnen Byte ein vollständiger Forward-, Backward- und Weight-Update-Zyklus ausgeführt. Wenn du das Modell auf z. B. 12 Schichten und 100 Millionen Parameter hochskalierst, passieren zwei Dinge:
• Memory-Bandwidth-Wall: Bei jedem einzelnen Byte müssten alle 100 Millionen quantisierten Gewichte + 200 Millionen Adam-Momente (m und v in fp32) aus dem VRAM gelesen und wieder geschrieben werden. Selbst eine High-End-GPU (z. B. RTX 4090 mit ~1 TB/s Bandbreite) würde dadurch auf wenige hundert Bytes pro Sekunde einbrechen.
• Stochastic-Rounding-Varianz: Updates auf Basis eines einzelnen Bytes sind extrem verrauscht. In einem tiefen, großen Netz überlagert dieses Gradientenrauschen zusammen mit dem Rundungsrauschen das eigentliche Lernsignal.

3. Der Weg zur Skalierung (Chunked Online-Training)

Um das teen6-Prinzip (keine fp32-Mastergewichte, WGSL, Byte-Ebene) auf große Modelle (100M+ Parameter) zu skalieren, sind drei architektonische Schritte nötig:
1. Chunk-Größe statt Einzel-Byte (z. B. chunk = 64 oder 256 Bytes): Man liest die Gewichte und Adam-Momente nur einmal pro 256 Bytes aus dem VRAM, berechnet den Forward- und Backward-Pass per Parallel-Scan für den gesamten Block gleichzeitig und macht dann ein gemeinsames, rauscharmes Stochastic-Rounding-Update. Das steigert den Durchsatz um das 50- bis 100-fache, während das Modell trotzdem noch kontinuierlich im Stream lernt.
2. Quantisierte Optimizer-Zustände (8-Bit Adam): In teen6 frisst die .opt-Datei (Adam m und v in fp32) bereits 4-mal so viel Speicher wie das eigentliche fp16-Modell (bei 140M Parametern: 270 MB Modell vs. 1,05 GB Optimizer). Beim Skalieren würde man m und v ebenfalls per Stochastic Rounding in int8 oder fp8 speichern.
3. Gemischte Rungs (R1 / R2 mit Block-Skalierung): Große Matrizen laufen in R1 (int8), während LayerNorms, Embeddings und Residual-Pfade in R0 (fp16) oder fp32 bleiben.

Fazit

Auf Byte-für-Byte-Basis skaliert teen6 nicht über kleine bis mittlere Modelle hinaus, weil die Speicherbandbreite der GPU jedes einzelne Byte ausbremst. Als Chunked-minGRU mit Stochastic Rounding (Updates alle 64–512 Bytes) skaliert das Konzept jedoch hervorragend bis in den Bereich von mehreren hundert Millionen Parametern – bei einem Bruchteil des VRAM-Verbrauchs klassischer PyTorch/CUDA-Setups.

---

**Implementierungsstand (2026-12-28):** Zwei der oben genannten Skalierungspunkte sind umgesetzt:

- **Exakter paralleler Präfix-Scan pro Chunk** über `--scan` (Deep-Stack, `--layers ≥ 2`). Caveat: Exakt ist der Scan nur für die input-only-Variante, bei der Kandidat und Gate keine rekurrenten Matrizen besitzen; der historische rekurrente minGRU bleibt der Default (`--scan` aus).
- **8-Bit-Adam** über `--adam-state int8` (nur Deep-Stack): block-skaliert mit 64 Parametern pro Block, einer f32-Skala je Moment und Block, signed int8 `m` / unsigned u8 `v` und stochastischem Runden; Sidecar v2. `--adam-state fp32` bleibt der Default.
