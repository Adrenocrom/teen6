Spezifikation: TEEN-UTF8 v2.1 (Hardened Byte-Level Architecture)

Version: 2.1 (Production-Ready Blueprint)
Ziel: Stabiler, tokenizer-freier UTF-8 Token Predictor mit selbstorganisierender Topologie und zeitlicher Konsistenz.

1. Architektur-Überblick & Leitprinzipien

Das TEEN-UTF8 v2.1 ist ein raumloser, selbstorganisierender Graph \(G = (V, E)\) für kontinuierliche Byteströme:
• Hybride Kopplung: Symmetrische Gewichte (\(w_{ij}\)) formen stabile Konzept-Attraktoren im latenten Raum; asymmetrische Zeit-Traces (\(\tau _{ij}\)) steuern den gerichteten Übergang zum nächsten Byte.
• Homöostase: Frequenz-Normalisierung und Refraktärzeiten verhindern unkontrolliertes Wuchern und Endlosschleifen.
• Gated Memory: Versteckte Knoten steuern ihren eigenen Gedächtniszerfall dynamisch nach Informationsgehalt.

2. Datenmodell


2.1 Knoten (\(v_i \in V\))

• id (uint32): Eindeutige Knoten-ID (0–255 = BYTE_ANCHOR, >= 256 = HIDDEN).
• role (enum): BYTE_ANCHOR | HIDDEN
• state (\(s_i \in [-1, 1]\)): Aktuelle Aktivierung.
• prev_state (\(s_i^{\text{old}} \in [-1, 1]\)): Zustand im vorherigen Zeitschritt \(t-1\).
• base_decay (\(\alpha_i \in [0.1, 0.98]\)): Basis-Trägheit des Gedächtnisses (nur HIDDEN).
• refractory (\(R_i \in \mathbb{R}^+\)): NEU – Kurzzeit-Ermüdung gegen Self-Echo (nur BYTE_ANCHOR).
• freq (\(f_i \in (0, 1]\)): NEU – Gleitender Durchschnitt der Auftrittshäufigkeit (gegen Zipf-Dominanz).
• dissonance (\(D_i \in \mathbb{R}^+\)): Normalisierter lokaler Vorhersagefehler.
• cooldown (\(C_i \in \mathbb{N}\)): NEU – Sperrfrist nach einer Mitose (verhindert Klon-Explosionen).

2.2 Synapsen (\(e_{ij} \in E\))

• weight (\(w_{ij} \in \mathbb{R}\)): Symmetrisches Gewicht (\(w_{ij} = w_{ji}\)). Wird primär zwischen HIDDEN–HIDDEN und aktuellem Input–HIDDEN genutzt.
• time_weight (\(\tau_{ij} \in \mathbb{R}\)): Gerichtetes Zeit-Gewicht (von \(s_i(t-1)\) zu \(s_j(t)\)). Trägt den Zeitpfeil für Sequenzen.
• age (\(A_{ij} \in \mathbb{N}\)): Inaktivitätszähler für Pruning.

3. Ausführungs-Zyklus (Pro Byte-Schritt \(t\))

Für den Übergang \(b_t \rightarrow b_{t+1}\) läuft folgender 5-stufiger Zyklus ab:

Schritt 1: Gedächtnis-Fortschreibung (Gated Memory & Refraktär-Update)

1. Speichere Vergangenheitszustand: \(s_i^{\text{old}} \leftarrow s_i\) für alle Knoten.
2. Gated Decay für HIDDEN-Knoten (Fix #5): Ein Knoten behält sein Gedächtnis umso länger, je stärker er im letzten Schritt aktiviert war (Attraktor-Stabilität):
\(\alpha _{\text{eff}}=\alpha _{i}+(1-\alpha _{i})\cdot (s_{i}^{\text{old}})^{2}\cdot 0.5\)
\(s_{i}\leftarrow \alpha _{\text{eff}}\cdot s_{i}^{\text{old}}\)
3. Refraktär-Update für BYTE_ANCHOR-Knoten (Fix #1): Reduziere alte Ermüdung und belege das gerade gesehene Byte \(b_{t-1}\) mit einer Selbsthemmung:
\(R_{c}\leftarrow 0.5\cdot R_{c}+\begin{cases}0.4&\text{falls\ }c=b_{t-1}\\ 0&\text{sonst}\end{cases}\)
Setze alle BYTE_ANCHOR-Zustände auf 0.0.

Schritt 2: Freie Relaxation (Vorhersage / Inference)

1. Input klemmen: Fixiere BYTE_ANCHOR \(b_{t}\) auf \(s_{b_t} = +1.0\). Alle anderen Knoten sind frei.
2. Einschwingen (\(K_{\text{free}} = 15\) Schritte):
	• Für HIDDEN-Knoten (symmetrische Resonanz + Zeitkontext):
\(s_{i}^{(k+1)}=\tanh \left(b_{i}+\sum _{j\in \mathcal{N}(i)}\left(w_{ij}s_{j}^{(k)}+\tau _{ji}s_{j}^{\text{old}}\right)-\lambda s_{i}^{(k)}\right)\)
	• Für freie BYTE_ANCHOR-Knoten (Fix #1 & #3: Refraktär-Hemmung + Fokus auf zeitliche Projektion \(\tau \)):
\(s_{c}^{(k+1)}=\tanh \left(b_{c}-R_{c}+\sum _{j\in \mathcal{N}_{\text{hidden}}(c)}\left(0.3\cdot w_{cj}s_{j}^{(k)}+\tau _{jc}s_{j}^{\text{old}}\right)-\lambda s_{c}^{(k)}\right)\)
(Der Faktor 0.3 dämpft die symmetrische Rückkopplung auf Outputs, sodass der gerichtete Zeitpfeil \(\tau _{jc}\) dominiert).
3. Readout: Softmax über alle 256 BYTE_ANCHOR-Knoten (inklusive UTF-8-Bitmasken-Filter bei der Generierung).

Schritt 3: Geklemmte Relaxation (Target Nudging)

1. Lasse \(s_{b_t} = +1.0\) geklemmt.
2. Ziehe das echte nächste Byte \(b_{t+1}\) leicht hoch (\(+\beta \)) und drücke fälschlich aktive Bytes leicht runter (\(-\beta \), mit \(\beta = 0.1\)).
3. Lasse ausschließlich die HIDDEN-Knoten für \(K_{\text{clamp}} = 8\) Schritte einschwingen \(\rightarrow s^{\text{clamped}}\).

Schritt 4: Frequenz-normalisiertes Lernen (Fix #2)

1. Aktualisiere die Byte-Frequenz: \(f_{b_{t+1}} \leftarrow 0.999 \cdot f_{b_{t+1}} + 0.001\).
2. Berechne eine adaptive Lernrate \(\eta_{\text{eff}} = \frac{\eta}{\sqrt{f_{b_{t+1}} + 0.01}}\), damit häufige Bytes (wie Leerzeichen) seltene Zeichen nicht übertönen.
3. Aktualisiere Synapsen lokal:
	• Symmetrisch: \(\Delta w_{ij} = \eta_{\text{eff}} \cdot \left( s_i^{\text{clamped}} s_j^{\text{clamped}} - s_i^{\text{free}} s_j^{\text{free}} \right)\)
	• Gerichtet (Zeit): \(\Delta \tau_{ji} = \eta_{\text{eff}} \cdot \left( (s_i^{\text{clamped}} - s_i^{\text{free}}) \cdot s_j^{\text{old}} \right)\)

4. Topologische Evolution (Alle \(M = 32\) Bytes)


4.1 Kontrollierte Mitose (Fix #2 & #4)

1. Normalisierte Dissonanz: Gewichte den Fehler mit dem Kehrwert der Byte-Frequenz:
\(D_{i}\leftarrow 0.95\cdot D_{i}+\frac{|{}s_{i}^{\text{clamped}}-s_{i}^{\text{free}}|{}}{\sqrt{f_{b_{t+1}}+0.05}}\)
2. Reduziere Cooldown: \(C_i \leftarrow \max(0, C_i - 32)\).
3. Zellteilung: Wenn \(D_i > \theta_{\text{split}}\) und \(C_i == 0\):
	• Erzeuge neuen HIDDEN-Knoten \(v_{\text{new}}\).
	• Exklusive Kanten-Aufteilung (Fix #4): Teile die bestehenden Synapsen von \(v_{i}\) zufällig 50/50 auf \(v_{i}\) und \(v_{\text{new}}\) auf (statt sie zu klonen). Verbinde \(v_{i}\) und \(v_{\text{new}}\) mit einer schwachen Brücke (\(w = 0.05\)).
	• Zeitskalen-Mutation: \(\alpha_{\text{new}} = \text{clip}(\alpha_i + \mathcal{N}(0, 0.2), 0.1, 0.98)\).
	• Cooldown setzen: \(C_i = 500\), \(C_{\text{new}} = 500\), \(D_i = 0\), \(D_{\text{new}} = 0\).

4.2 Synaptogenese & Pruning

• Neue Brücken: Verbinde periodisch zwei unverbundene Knoten mit hoher zeitlicher Korrelation (\(\vert{}s_j^{\text{old}} \cdot s_i^{\text{clamped}}\vert{} > 0.5\)) mit kleinem Startgewicht (\(\tau_{ji} = 0.01\)).
• Pruning: Kanten mit \(\vert{}w_{ij}\vert{} < 0.005\) und \(\vert{}\tau_{ij}\vert{} < 0.005\) altern; ab \(A_{ij} > 250\) werden sie gelöscht. Isolierte HIDDEN-Knoten sterben ab.

5. Empfohlene Start-Parameter (Prototyp)

• N_init (HIDDEN): 64 (Max-Limit für ersten Test: 512)
• eta (Basis-Lernrate): 0.015
• beta (Nudging): 0.1
• lambda (Dämpfung): 0.15
• theta_split (Mitose-Schwelle): 4.0
• cooldown (Sperrfrist): 500 Bytes
