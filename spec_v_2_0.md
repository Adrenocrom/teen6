Spezifikation: TEEN-UTF8 (Byte-Level Topological Energy-Equilibrium Network)

Version: 2.0 (UTF-8 Sequence Edition)
Ziel: Tokenizer-freie Vorhersage beliebiger UTF-8-Byteströme durch selbstorganisierendes, symmetrisches Graph-Wachstum.

1. Architektur-Überblick

Das TEEN-UTF8 ist ein raumloser, ungerichteter Graph \(G = (V, E)\), der ohne vordefinierte Schichten oder geometrische Koordinaten operiert.
• Interface: Exakt 256 Byte-Anker (0x00 bis 0xFF) dienen gleichzeitig als Input- und Output-Schnittstelle (Revolving-Door-Prinzip).
• Latenter Raum: Eine dynamische Anzahl an versteckten Knoten (HIDDEN), die sich selbstständig durch Zellteilung (Mitose) vermehren und spezialisieren.
• Zeitliches Gedächtnis: Statt eines starren Kontextfensters nutzen HIDDEN-Knoten individuelle Trägheits- und Zerfallsraten (Multi-Timescale Leaky Integration).

2. Datenmodell


2.1 Knoten (\(v_i \in V\))

• id (uint32): Eindeutige Knoten-ID (0–255 sind reserviert für Bytes).
• role (enum): BYTE_ANCHOR | HIDDEN
• state (\(s_i \in [-1, 1]\)): Aktuelle Aktivierung (Spannung).
• prev_state (\(s_i^{\text{old}} \in [-1, 1]\)): Aktivierung aus dem vorherigen Byte-Schritt \(t-1\) (für zeitliche Kopplung).
• decay (\(\alpha_i \in [0.05, 0.95]\)): Gedächtnis-Trägheit (nur für HIDDEN; nahe 0 = Kurzzeit/Zeichen-Ebene, nahe 1 = Langzeit/Satz-Ebene).
• bias (\(b_i \in \mathbb{R}\)): Ruhepotenzial.
• dissonance (\(D_i \in \mathbb{R}^+\)): Akkumulierter lokaler Vorhersagefehler.
• energy (\(B_i \in \mathbb{R}^+\)): Lebensbudget des Knotens.

2.2 Synapsen (\(e_{ij} \in E\))

Jede Kante verbindet zwei beliebige Knoten \(v_{i}\) und \(v_{j}\) (\(i \neq j\)):
• weight (\(w_{ij} \in \mathbb{R}\)): Symmetrisches, richtungsunabhängiges Gewicht (\(w_{ij} = w_{ji}\)).
• time_weight (\(\tau_{ij} \in \mathbb{R}\)): Optionale zeitliche Brücke (verbindet Zustand \(s_i(t-1)\) mit \(s_j(t)\)), um asymmetrische Byte-Reihenfolgen (z. B. q \(\rightarrow \) u) eindeutig zu kodieren.
• age (\(A_{ij} \in \mathbb{N}\)): Inaktivitätszähler für das Pruning.

3. Initialisierung

1. Erzeuge 256 BYTE_ANCHOR-Knoten (ID 0 bis 255), initialisiert mit state = 0.0, bias = 0.0.
2. Erzeuge \(N_{\text{init}}\) (z. B. 64) HIDDEN-Knoten. Verteile ihre decay-Werte logarithmisch zwischen 0.1 (schnell) und 0.9 (langsam).
3. Verbinde jeden BYTE_ANCHOR spärlich (z. B. mit 10 % Wahrscheinlichkeit) mit zufälligen HIDDEN-Knoten. Initialgewichte \(w_{ij} \sim \mathcal{N}(0, 0.05)\).

4. Ausführungs-Zyklus (Pro Byte-Schritt \(t\))

Gegeben sei ein UTF-8-Bytestrom \([b_1, b_2, \dots, b_T]\). Für den Übergang \(b_t \rightarrow b_{t+1}\) läuft folgender Zyklus ab:

Schritt 1: Kontext-Fortschreibung (Memory Shift)

• Speichere für alle Knoten den aktuellen Zustand als Vergangenheit: \(s_i^{\text{old}} \leftarrow s_i\).
• Wende den individuellen Gedächtniszerfall auf alle HIDDEN-Knoten an:
\(s_{i}\leftarrow \alpha _{i}\cdot s_{i}^{\text{old}}\)
• Setze alle BYTE_ANCHOR-Knoten auf 0.0.

Schritt 2: Freie Relaxation (Vorhersage / Inference)

1. Input klemmen: Fixiere den BYTE_ANCHOR mit der ID \(b_{t}\) auf \(s_{b_t} = +1.0\). Alle anderen 255 BYTE_ANCHOR- und alle HIDDEN-Knoten sind frei.
2. Einschwingen: Iteriere \(K_{\text{free}}\) Schritte (z. B. 15 Iterationen) über alle freien Knoten:
\(s_{i}^{(k+1)}=\tanh \left(b_{i}+\sum _{j\in \mathcal{N}(i)}\left(w_{ij}\cdot s_{j}^{(k)}+\tau _{ij}\cdot s_{j}^{\text{old}}\right)-\lambda \cdot s_{i}^{(k)}\right)\)
(wobei \(\lambda \approx 0.1\) die Dämpfung gegen Resonanz-Explosionen ist).
3. Wahrscheinlichkeits-Readout: Berechne Softmax über die finalen Zustände \(s^{\text{free}}\) aller 256 BYTE_ANCHOR-Knoten (mit Temperatur \(T\)):
\(P(\^{b}_{t+1}=c)=\frac{\exp (s_{c}^{\text{free}}/T)}{\sum _{m=0}^{255}\exp (s_{m}^{\text{free}}/T)}\)
(Im reinen Generierungs-Modus endet der Schritt hier: Ziehe \(b_{t+1} \sim P\), optional mit UTF-8-Bitmasken-Filter, und gehe zu Schritt 1).

Schritt 3: Geklemmte Relaxation (Target Nudging)

1. Lasse \(s_{b_t} = +1.0\) geklemmt.
2. Ziehe den BYTE_ANCHOR des tatsächlichen nächsten Bytes \(b_{t+1}\) leicht Richtung +1.0 und drücke falsche Vorhersagen leicht Richtung -1.0 (Nudging-Faktor \(\beta \approx 0.1\)):
\(s_{c}^{\text{clamped}}=\begin{cases}(1-\beta )s_{c}^{\text{free}}+\beta (+1.0)&\text{falls\ }c=b_{t+1}\\ (1-\beta )s_{c}^{\text{free}}+\beta (-1.0)&\text{falls\ }c\ne b_{t+1}\text{\ und\ }s_{c}^{\text{free}}>0\end{cases}\)
3. Lasse alle HIDDEN-Knoten für \(K_{\text{clamp}}\) Schritte (z. B. 8 Iterationen) erneut einschwingen \(\rightarrow s^{\text{clamped}}\).

Schritt 4: Lokale Synapsen-Plastizität

Aktualisiere für jede aktive Synapse \(e_{ij}\) beide Gewichte lokal (Lernrate \(\eta \approx 0.02\)):
• Symmetrische Kopplung: \(\Delta w_{ij} = \eta \cdot \left( s_i^{\text{clamped}} s_j^{\text{clamped}} - s_i^{\text{free}} s_j^{\text{free}} \right)\)
• Zeitliche Kopplung: \(\Delta \tau_{ij} = \eta \cdot \left( (s_i^{\text{clamped}} - s_i^{\text{free}}) \cdot s_j^{\text{old}} \right)\)

5. Topologische Evolution (Wachstum & Pruning)

Wird alle \(M\) Bytes (z. B. alle 32 Bytes) ausgeführt:

5.1 Multi-Timescale Mitose (Knoten-Teilung)

1. Akkumuliere nach jedem Trainingsschritt die Dissonanz für alle HIDDEN-Knoten:
\(D_{i}\leftarrow 0.95\cdot D_{i}+|{}s_{i}^{\text{clamped}}-s_{i}^{\text{free}}|{}\)
2. Überschreitet \(D_i > \theta_{\text{split}}\) (z. B. 3.0) und ist das globale Knoten-Limit nicht erreicht:
	• Erzeuge neuen HIDDEN-Knoten \(v_{\text{new}}\).
	• Zeitskalen-Mutation: Setze \(\alpha_{\text{new}} = \text{clip}(\alpha_i + \mathcal{N}(0, 0.15), 0.05, 0.95)\). So entstehen aus überlasteten Knoten automatisch spezialisierte Kurz- oder Langzeit-Detektoren.
	• Synapsen-Teilung: Kopiere die Kanten von \(v_{i}\) auf \(v_{\text{new}}\), halbiere deren Gewichte und füge leichtes Rauschen (\(\pm 0.02\)) hinzu, um Symmetrie zu brechen.
	• Setze \(D_i = 0\) und \(D_{\text{new}} = 0\).

5.2 Synaptogenese & Pruning

• Neue Brücken: Wähle zufällig zwei unverbundene Knoten \((v_i, v_j)\), deren Produkt \(\vert{}s_i^{\text{clamped}} \cdot s_j^{\text{clamped}}\vert{} > 0.6\) ist, und verbinde sie mit \(w_{ij} = 0.01\).
• Pruning: Kanten mit \(\vert{}w_{ij}\vert{} < 0.005\) und \(\vert{}\tau_{ij}\vert{} < 0.005\) altern (\(A_{ij} \leftarrow A_{ij} + 1\)). Ab \(A_{ij} > 200\) wird die Kante gelöscht. Isolierte HIDDEN-Knoten ohne Kanten werden entfernt.

6. UTF-8 Validierungs-Schicht (Nur Inferenz)

Da UTF-8 ein Multi-Byte-Format ist (1 bis 4 Bytes pro Zeichen), verhindert ein deterministischer Bitmasken-Filter beim Generieren von Text ungültige Byte-Sequenzen:
• Erkennt der Decoder ein Start-Byte (110xxxxx = 2 Bytes, 1110xxxx = 3 Bytes, 11110xxx = 4 Bytes), werden für die nächsten 1 bis 3 Schritte im Softmax-Readout alle Knoten maskiert (Logit = -inf), deren ID nicht dem Fortsetzungs-Muster 10xxxxxx (0x80 bis 0xBF) entspricht.
