
. Backpropagation Through Time (BPTT) vs. reines Online-Lernen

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
