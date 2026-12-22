Architektur-Spezifikation: Topological Energy-Equilibrium Network (TEEN)

Version: 1.0 (Draft)
Paradigma: Raumloses, dynamisch wachsendes, bidirektionales Assoziativ-Netzwerk
Lernprinzip: Lokales Energie-Gleichgewicht (Equilibrium Propagation) & Topologische Mitose

1. System-Übersicht & Grundprinzipien

Das TEEN-Modell ist ein selbstorganisierender, ungerichteter Graph G = (V, E), der ohne geometrische Koordinaten (raumlos) arbeitet. Informationen werden nicht durch Vorwärts-Propagierung verarbeitet, sondern durch das Einschwingen eines physikalischen Spannungszustands (Relaxation).
• Raumlosigkeit: Knoten besitzen keine Koordinaten. Nähe existiert ausschließlich als Pfadlänge und Leitfähigkeit (Kantengewicht).
• Symmetrie: Alle Synapsen \(e_{ij} \in E\) sind richtungsunabhängig (\(w_{ij} = w_{ji}\)).
• Plastizität: Die Topologie ist nicht fix. Kanten entstehen, verstärken sich oder verfallen; Knoten teilen sich bei Informationsstau (Mitose).

2. Datenstrukturen


2.1 Knoten (\(v_i \in V\))

Jeder Knoten repräsentiert eine funktionale Einheit und verwaltet ausschließlich lokale Zustände:
• id: Eindeutiger Identifikator.
• type: INPUT | OUTPUT | HIDDEN
• activation (\(s_i \in [-1, 1]\)): Aktueller Aktivierungszustand (Spannung).
• bias (\(b_i \in \mathbb{R}\)): Ruhepotenzial / Grundschwelle.
• dissonance (\(D_i \in \mathbb{R}^+\)): Akkumulierter lokaler Vorhersagefehler (Trigger für Zellteilung).
• energy_budget (\(B_i \in \mathbb{R}^+\)): Lebensenergie des Knotens (verhindert unkontrolliertes Wuchern).

2.2 Synapsen (\(e_{ij} \in E\))

Ungerichtete Verbindung zwischen Knoten \(v_{i}\) und \(v_{j}\):
• weight (\(w_{ij} \in \mathbb{R}\)): Symmetrische Kopplungsstärke (\(w_{ij} = w_{ji}\)).
• trace (\(T_{ij} \in \mathbb{R}\)): Kurzzeitgedächtnis für zeitliche Korrelationen (optional für Sequenzen).
• age (\(A_{ij} \in \mathbb{N}\)): Zähler seit der letzten signifikanten Aktivierung (Trigger für Pruning).

3. Betriebsphasen (Execution Loop)

Für jedes Trainings- oder Inferenz-Sample durchläuft das Netz drei Phasen:

Phase 1: Freie Relaxation (Prediction / Inference)

1. Input klemmen: Alle INPUT-Knoten werden auf die Werte des Eingabevektors X fixiert (\(s_i = x_i\)). HIDDEN- und OUTPUT-Knoten sind frei.
2. Einschwingen: Über K diskrete Zeitschritte (oder bis Δ s < ε) aktualisieren alle freien Knoten asynchron oder synchron ihren Zustand:
\(s_{i}(t+1)=\tanh \left(b_{i}+\sum _{j\in \mathcal{N}(i)}w_{ij}\cdot s_{j}(t)-\lambda \cdot s_{i}(t)\right)\)
(wobei \(\mathcal{N}(i)\) die Nachbarn von i sind und λ ein Dämpfungsfaktor gegen Endlos-Resonanz ist).
3. Readout: Nach dem Einschwingen entsprechen die Zustände der OUTPUT-Knoten der Vorhersage \(\hat{Y} = s^{\text{free}}_{\text{OUTPUT}}\).
(Hinweis: Für reine Inferenz/Vorhersage endet der Prozess hier. Für Training folgen Phase 2 und 3).

Phase 2: Geklemmte Relaxation (Target Clamping)

1. Output klemmen: Zusätzlich zu den INPUT-Knoten werden nun auch die OUTPUT-Knoten mit dem Zielwert Y leicht in Richtung der Wahrheit „gezogen“ (Nudging mit Faktor \(\beta \ll 1\)):
\(s_{i}^{\text{target}}=(1-\beta )s_{i}^{\text{free}}+\beta y_{i}\)
2. Zweites Einschwingen: Das Netz schwingt erneut ein, bis sich ein neuer Gleichgewichtszustand \(s^{\text{clamped}}\) im gesamten Graphen einstellt.

Phase 3: Lokales Lernen (Weight Update)

Jede Synapse aktualisiert ihr Gewicht rein lokal anhand der Differenz zwischen freiem und geklemmtem Zustand (Kontrastives Hebb'sches Lernen / Equilibrium Propagation):
\(\Delta w_{ij}=\eta \cdot \left(s_{i}^{\text{clamped}}s_{j}^{\text{clamped}}-s_{i}^{\text{free}}s_{j}^{\text{free}}\right)\)
(wobei η die Lernrate ist).

4. Topologische Dynamik (Wachstum & Zerfall)

Nach jedem Trainingsschritt (oder alle N Schritte) passt das Netz seine Struktur an:

4.1 Dissonanz-Akkumulation & Knoten-Mitose (Wachstum)

• Fehler messen: Für jeden HIDDEN-Knoten wird die Spannung zwischen freiem und geklemmtem Zustand als lokale Dissonanz gespeichert:
\(D_{i}\leftarrow \gamma D_{i}+|{}s_{i}^{\text{clamped}}-s_{i}^{\text{free}}|{}\)
• Zellteilung: Überschreitet \(D_{i}\) einen Schwellenwert \(\theta _{\text{split}}\) (und ist genug globales Energie-Budget vorhanden):
	1. Erzeuge einen neuen HIDDEN-Knoten \(v_{\text{new}}\).
	2. Verbinde \(v_{i}\) und \(v_{\text{new}}\) mit einer starken Synapse.
	3. Kanten-Aufteilung: Verteile die bestehenden Synapsen von \(v_{i}\) nach dem Zufallsprinzip (oder nach Korrelations-Vorzeichen) auf \(v_{i}\) und \(v_{\text{new}}\) mit leichtem Rauschen (± δ), um Symmetrie zu brechen.
	4. Setze \(D_i = 0\) und \(D_{\text{new}} = 0\).

4.2 Synaptogenese (Neue Brücken)

• Wähle periodisch zwei nicht verbundene Knoten \((v_i, v_j)\), die im geklemmten Zustand eine hohe gemeinsame Aktivität (\(\vert{}s_i^{\text{clamped}} \cdot s_j^{\text{clamped}}\vert{} > \theta_{\text{corr}}\)) aufweisen, aber weit voneinander entfernt sind.
• Erzeuge eine neue Synapse \(e_{ij}\) mit kleinem Initialgewicht \(w_{ij} \approx 0.01\).

4.3 Pruning (Vergessen & Ressourcen-Kontrolle)

• Kanten-Alterung: Wenn \(\vert{}w_{ij}\vert{} < \theta_{\text{min}}\), erhöhe age (\(A_{ij} \leftarrow A_{ij} + 1\)), sonst setze \(A_{ij} = 0\). Überschreitet \(A_{ij} > A_{\text{max}}\), lösche die Kante \(e_{ij}\).
• Knoten-Tod: Verliert ein HIDDEN-Knoten alle seine Kanten (isoliert) oder sinkt sein energy_budget auf 0, wird er aus dem Graphen entfernt.

5. Empfohlene Start-Hyperparameter (für ersten Prototyp)

• Relaxations-Schritte (K): 20 (Inference) / 10 (Clamped)
• Dämpfung (λ): 0.1
• Nudging-Faktor (β): 0.1
• Lernrate (η): 0.05
• Mitose-Schwelle (\(\theta _{\text{split}}\)): 2.5 (bei Zerfallsrate γ = 0.9)
• Max. Kantenalter (\(A_{\text{max}}\)): 50 Epochen
