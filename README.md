# Schranke und Schrittweite – das Lagrange-Dual – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-lagrange-schranke-demo.streamlit.app/)** (App-Adresse nach dem Deploy; das Repository gehört zu `github.com/sebastianhanisch-net/lagrange-schranke-demo`)

Stück 1 der Linie **lagrange-zerlegung** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Vehikel: Fahrten werden auf Fahrzeuge verteilt (verallgemeinerte Zuordnung, GAP, Minimierung); alle Daten sind erfunden. Die Demo misst zwei Dinge: Wie viel der LP-Lücke schließt das Lagrange-Dual der Zuordnungsbedingung, und wie viele Auswertungen der Schranke braucht das Subgradientenverfahren je nach Schrittregel, Schwelle, Zählregel und Startpunkt, verglichen mit der Spaltengenerierung. Es ist ein Anwendungsbeispiel, keine Empfehlung für einen Betrieb.

Namensgleichheit: Die Demo [lagrange-kkt-demo](https://sebastianhanisch-lagrange-kkt-demo.streamlit.app/) behandelt die Lagrange-Multiplikatoren der KKT-Bedingungen glatter Probleme, nicht die Lagrange-Relaxation; hier geht es um die Relaxation einer Gleichungsbedingung einer ganzzahligen Aufgabe. Verwandte, veröffentlichte Demos: [Kapazitierte Standortplanung](https://sebastianhanisch-kapazitierte-standortplanung-demo.streamlit.app/), [Untere Schranke für die Tour](https://sebastianhanisch-untere-schranke-tour-demo.streamlit.app/), [Spaltengenerierung im Mehrgüterfluss](https://sebastianhanisch-mcf-column-generation-demo.streamlit.app/), [Dualpreise](https://sebastianhanisch-pricing-dualpreise-demo.streamlit.app/), [Beschränkter Spannbaum](https://sebastianhanisch-constrained-mst-demo.streamlit.app/). Weitere Stücke der Linie: Integralitätseigenschaft, Lagrange-Heuristik, Dual Decomposition (hier nur genannt).

## Warum dieses Problem

Jede Fahrt muss auf genau ein Fahrzeug, jedes Fahrzeug hat eine Kapazität. Bepreist man die Bedingung „genau ein Fahrzeug“ mit Multiplikatoren, zerfällt die Aufgabe in ein Rucksack-Problem je Fahrzeug, und die Summe ist eine untere Schranke. Die Kernfrage: Wie nah liegt das beste λ an der ganzzahligen Lösung, und wie viele Schritte kostet es, es zu finden? Die Antwort hängt an Schritten, die man wählt, aber auch an Zählregel und Schwelle: Dieselbe Messung ordnet die Regeln je nach Schwelle und Zählregel verschieden.

## Modell

* **Aufgabe (GAP, Minimierung).** n Fahrten, m = 3 Fahrzeuge, Kosten $c_{ij}$, Bedarf $a_{ij}$, Kapazität $b_i$; jede Fahrt auf genau ein Fahrzeug. Ganzzahliges Optimum **IP**.
* **Lagrange-Schranke.** $L(\lambda) = \sum_j \lambda_j + \sum_i \min_S \sum_{j \in S}(c_{ij} - \lambda_j)$ über die Mengen S, die in Fahrzeug i passen (ein Rucksack je Fahrzeug). Schwache Dualität: $L(\lambda) \le \mathrm{IP}$ für jedes λ. **Dual-Optimum** $D^* = \max_\lambda L(\lambda)$.
* **Supergradient und Subgradient.** L ist konkav; $g_j = 1 - (\text{Zahl der Fahrzeuge, die Fahrt } j \text{ wählen})$ ist ein Supergradient. Die Literatur sagt auch für die Maximierung der konkaven Funktion „Subgradientenverfahren“ (für $-L$ ist g ein Subgradient); die Demo schreibt Supergradient, wo es um g geht, und Subgradientenverfahren für das Verfahren.
* **Was das Dual schließt (Geoffrion).** $D^*$ ist der Wert der Relaxation über die konvexe Hülle der Lösungen, die die **nicht relaxierten** Nebenbedingungen (die Kapazitäten, ganzzahlig) erfüllen, geschnitten mit den **relaxierten** Nebenbedingungen (Zuordnung). Deshalb gilt LP ≤ D* ≤ IP. „Das Dual trifft das Optimum“ heißt: der Dual-Wert ist gleich dem ganzzahligen Optimalwert (keine zulässige Lösung ist damit gefunden).
* **Schrittregeln.** Schrittweite α (Faktor vor g), Schrittlänge α‖g‖. Konstante Schrittweite (nur Handbeispiel), konstante Schrittlänge, h/k, geometrisch (die Summe aller Längen ist höchstens h/(1 − r)), Polyak $\alpha = \gamma (T - L)/\lVert g \rVert^2$. Der Beweis verlangt als Ziel T genau D*; jedes andere Ziel ist ein Näherungsverfahren, hier mit Halbierung von γ nach p Schritten ohne Verbesserung.
* **Notation.** λ Multiplikatoren, D* Dual-Optimum (Bezugswert in den Messungen, im Betrieb unbekannt), IP ganzzahliges Optimum. Schwellen sind Anteile von D*, nie von IP oder LP.
* Formeln und die Notation stehen auch im 📐-Expander der App.

## Methodik

* **Instanzfamilie** (aus dem Gedächtnis nachgebaut, **nicht gegen die OR-Library-Dateien geprüft**): Typ C: Bedarf $a_{ij} \in U\{5, \dots, 25\}$, Kosten $c_{ij} \in U\{10, \dots, 50\}$. Typ D: $a_{ij} \in U\{1, \dots, 100\}$, $c_{ij} = 111 - a_{ij} + U\{-10, \dots, 10\}$. Kapazität $b_i = \lfloor \kappa \sum_j a_{ij} / m \rfloor$ mit dem Regler „Kapazität in % der mittleren Last“ κ (größer = lockerer). Zufallsquelle SplitMix64 (eigene Kopie, Kopier-Test).
* **Messung.** n = 12, m = 3; vier Zellen (Typ C und D, κ = 90 % und 110 %); 50 Instanzen je Zelle (200 Messinstanzen), 10 je Zelle zum Abstimmen (40 Abstimm-Instanzen), mit getrennten Zufalls-Seeds. Budget 1000 Auswertungen von L je Lauf. „Nie“ heißt: Schwelle im Budget nicht erreicht.
* **Wahrheit je Instanz, unabhängig vom Verfahren:** IP mit HiGHS (`milp`, `mip_rel_gap = 0`) **und** durch Aufzählung aller 3¹² Zuordnungen; LP mit `linprog`; D* durch Spaltengenerierung **und** durch LP über alle aufgezählten Rucksack-Mengen, beide mit Zertifikatspaar (eine zulässige Konvexkombination und ein λ*, die denselben Wert ergeben). Gleichstand im Rucksack: kleinste Bitmaske.
* **Zähleinheit:** Auswertungen von L = Schritte des Subgradientenverfahrens = Runden der Spaltengenerierung = Master-LPs. Sekunden werden nicht gemessen.
* **Zählregeln, immer zusammen genannt:** der Anteil der Läufe, die die Schwelle erreichen, und der Median der Auswertungen **nur dieser Läufe**; als zusätzliche, so benannte Regel das Mittel mit „nie“ = 1000.
* **Abstimmung** (Rolle 1) auf den 40 Abstimm-Instanzen, einmal auf 99 % und einmal auf 99,9 % (Kriterium: Mittel mit „nie“ = 1000, nur zum Abstimmen), für beide Startpunkte getrennt. Gitter werden erweitert, bis kein Optimum am Rand liegt; die Ausnahme ist Polyak mit Ziel D*, wo γ < 2 die Grenze des Beweises ist. Die Längen sind Vielfache von „mittlere Kosten · √n“ der Instanz. Gemessen (Rolle 2) wird auf den 200 anderen Instanzen.
* **Startpunkt:** λ = 0 (Standardstart; die Spaltengenerierung startet mit Big-M, λ = 10 · größte Kosten) oder $\lambda_j = \min_i c_{ij}$ (Start für alle Verfahren). Beide Starts sind getrennt abgestimmt und gemessen.
* **Greedy.** Wo ein Greedy vorkommt, ist es der **einfache Greedy in Zufallsreihenfolge** (je Fahrt das billigste Fahrzeug mit Restkapazität, 20 Starts, keine Reparatur, nicht abgestimmt). Als Ziel für Polyak dient in den Messungen das ganzzahlige Optimum, nicht der Greedy.
* **Frozen:** Alle Tabellen stehen in `data/lgs_tables.json`; Erzeuger `tools/lgs_make_tables.py` (Entscheidungskriterien K1 bis K8 stehen im Kopf des Skripts und wurden vor dem Lauf festgelegt). `--check` prüft die Datei und rechnet eine Stichprobe neu, `--check --full` rechnet alles neu.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: erfundene Familie Typ C und D, n = 12, m = 3, 200 Messinstanzen, Budget 1000 Auswertungen, Standardstart, auf 99 % abgestimmt, wenn nicht anders gesagt. Jede Zahl wird in `tests/test_claims.py` aus der gespeicherten Tabelle neu berechnet und gegen den Text dieser README geprüft.

**Handbeispiel** (6 Fahrten, 3 Fahrzeuge, Kapazität 8; von Hand nachrechenbar): IP = 47, LP = 674/21 ≈ 32,10, D* = 43, damit sind 229/313 ≈ 73,2 % der LP-Lücke geschlossen. Mit der konstanten Schrittweite 4 lautet die Folge der Schranke 0, 15, 14, 17, 25, 28, 28, 28: Auswertung 3 liegt unter Auswertung 2, obwohl der Schritt entlang des Supergradienten ging; nur das laufende Maximum fällt nie. (Test: `tests/test_handbeispiel.py`.)

### 1. Wie viel der LP-Lücke schließt das Dual?

Das Lagrange-Dual schließt im Mittel **88,5 %** der LP-Lücke (Zähler D* − LP, Nenner IP − LP; 194 der 200 Instanzen haben eine Lücke; Median 100,0 %, Minimum 50,7 %). In **106 von 200** Instanzen ist D* gleich IP (der Dual-Wert gleicht dem ganzzahligen Optimalwert; damit ist noch keine zulässige Lösung gefunden). Der einfache Greedy in Zufallsreihenfolge findet bei **61 von 200** Instanzen keine zulässige Lösung.

| Typ | Kapazität in % der mittleren Last | Instanzen mit LP-Lücke | D* = IP | Lücke geschlossen: Mittel | Median | Minimum | Greedy ohne zulässige Lösung |
|---|---|---|---|---|---|---|---|
| Typ C | 90 % | 50 von 50 | 35 von 50 | 95,0 % | 100,0 % | 64,5 % | 18 von 50 |
| Typ C | 110 % | 44 von 50 | 43 von 50 | 97,5 % | 100,0 % | 62,6 % | 1 von 50 |
| Typ D | 90 % | 50 von 50 | 11 von 50 | 78,4 % | 76,4 % | 50,7 % | 36 von 50 |
| Typ D | 110 % | 50 von 50 | 17 von 50 | 84,3 % | 86,2 % | 54,4 % | 6 von 50 |

### 2. Auswertungen bis zur Schwelle (Anteil von D*)

Standardstart, auf 99 % abgestimmt, 200 Instanzen. Jede Zelle: Anteil der Läufe, die die Schwelle erreichen / Median der Auswertungen nur dieser Läufe.

| Regel | 95 % | 99 % | 99,9 % | 99,99 % |
|---|---|---|---|---|
| Konstante Schrittlänge | 100,0 % / 107,5 | 100,0 % / 150,5 | 40,0 % / 95,5 | 33,5 % / 97 |
| h/k | 100,0 % / 10 | 98,5 % / 26 | 97,5 % / 119 | 55,5 % / 48 |
| Geometrisch | 100,0 % / 19 | 99,0 % / 32 | 92,0 % / 51 | 72,0 % / 49 |
| Polyak (Ziel D*, Bezugswert) | 100,0 % / 5 | 100,0 % / 12 | 100,0 % / 31,5 | 100,0 % / 55,5 |
| Polyak (Ziel ganzzahliges Optimum, γ halbiert) | 100,0 % / 7 | 99,5 % / 16 | 94,0 % / 31,5 | 77,0 % / 25,5 |
| Spaltengenerierung (Runden) | 100,0 % / 16 | 100,0 % / 20 | 100,0 % / 22 | 100,0 % / 22 |

* **Spreizung** (größter durch kleinsten Median der erreichenden Läufe) bei 95 / 99 / 99,9 / 99,99 %: über die vier nicht konstanten Regeln (zwei davon mit Bezugswert) **3,8 / 2,7 / 3,8 / 2,2**; nur h/k gegen geometrisch (beide ohne Bezugswert) **1,9 / 1,2 / 2,3 / 1,0**. Die Spreizung der Mediane der Erreichenden wächst nicht mit der Schwelle; nach dem Mittel mit „nie“ = 1000 steigt sie über die vier Regeln bei 99,99 % auf 5,6 (dort geht in den Median nur ein Teil der Läufe ein, bei h/k und geometrisch 55,5 % und 72,0 %).
* **Rangfolge nach Median der Erreichenden:** vorn liegt bei 95 / 99 / 99,9 / 99,99 % je Polyak (Ziel D*, Bezugswert) / Polyak (Ziel D*, Bezugswert) / Polyak (Ziel D*, Bezugswert) / Polyak (Ziel ganzzahliges Optimum, γ halbiert). **Nach dem Mittel mit „nie“ = 1000** liegt vorn je Polyak (Ziel D*, Bezugswert) / Polyak (Ziel D*, Bezugswert) / Polyak (Ziel D*, Bezugswert) / Polyak (Ziel D*, Bezugswert). Bei 99,99 % steht Polyak (Ziel D*) nach dem Median der Erreichenden hinten (55,5), nach dem Mittel vorn (96,2): Es erreicht 100,0 % der Läufe, die anderen drei 55,5 %, 72,0 % und 77,0 %.
* **h/k gegen geometrisch kippt:** bei 99 % liegt h/k vorn (Median 26 gegen 32), bei 99,9 % geometrisch (Median 51 gegen 119), bei 99,99 % praktisch gleichauf (48 gegen 49, aber nur 55,5 % gegen 72,0 % der Läufe erreichen die Schwelle; nach dem Mittel mit „nie“ = 1000 liegt geometrisch vorn).

### 3. Der Startpunkt ist ein Regler

Median der Auswertungen (erreichende Läufe), Standardstart → Start $\lambda_j = \min_i c_{ij}$ (jeweils eigene Abstimmung auf 99 %): bis 95 %: Konstante Schrittlänge 107,5 → 76; h/k 10 → 8; Geometrisch 19 → 19; Polyak (Ziel D*, Bezugswert) 5 → 9; Polyak (Ziel ganzzahliges Optimum, γ halbiert) 7 → 10 | bis 99,9 %: Konstante Schrittlänge 95,5 → 57; h/k 119 → 131; Geometrisch 51 → 50; Polyak (Ziel D*, Bezugswert) 31,5 → 40; Polyak (Ziel ganzzahliges Optimum, γ halbiert) 31,5 → 37,5. Bei 95 % liegt mit dem Standardstart Polyak (Ziel D*, Bezugswert) vorn, mit dem zweiten Start h/k. Die Mediane stammen aus verschieden besetzten Läufen (bei der konstanten Schrittlänge bis 99,9 %: 40,0 % gegen 40,5 % erreichende Läufe). Beim zweiten Start hängen vor allem die Zahlen der konstanten Schrittlänge an der Gleichstandsbehandlung im Rucksack: eine unabhängige Neu-Implementierung mit Aufzählung kam bis 99,9 % auf 38,5 % erreichende Läufe und Median 61 (hier 40,5 % und 57); bei h/k, geometrisch und Polyak (Ziel D*) wich der Median höchstens um 1 ab, die Aussage zur Spitze bei 95 % blieb.

### 4. Überträgt sich die Abstimmung auf die nächste Schwelle? (je Regel einzeln, Schwelle 99,9 %)

Anteil der Läufe, die 99,9 % erreichen / Median der erreichenden, mit der auf 99 % und der auf 99,9 % abgestimmten Einstellung.

| Start | Regel | auf 99 % abgestimmt | auf 99,9 % abgestimmt | gleiche Parameter |
|---|---|---|---|---|
| Standard | Konstante Schrittlänge | 40,0 % / 95,5 | 40,0 % / 95,5 | ja |
| Standard | h/k | 97,5 % / 119 | 97,5 % / 119 | ja |
| Standard | Geometrisch | 92,0 % / 51 | 97,5 % / 85 | nein |
| Standard | Polyak (Ziel D*, Bezugswert) | 100,0 % / 31,5 | 100,0 % / 31,5 | ja |
| Standard | Polyak (Ziel ganzzahliges Optimum, γ halbiert) | 94,0 % / 31,5 | 99,0 % / 45,5 | nein |
| min c | Konstante Schrittlänge | 40,5 % / 57 | 83,5 % / 523 | nein |
| min c | h/k | 98,5 % / 131 | 98,5 % / 131 | ja |
| min c | Geometrisch | 93,5 % / 50 | 99,0 % / 97 | nein |
| min c | Polyak (Ziel D*, Bezugswert) | 100,0 % / 40 | 100,0 % / 40 | ja |
| min c | Polyak (Ziel ganzzahliges Optimum, γ halbiert) | 86,0 % / 37,5 | 97,5 % / 49 | nein |

Die Zeilen „min c, Konstante Schrittlänge“ schwanken mit der Gleichstandsbehandlung (Neu-Implementierung: 38,5 % / 61 und 80,0 % / 521,5); die Zeilen des Standardstarts bestätigte sie.

### 5. Spaltengenerierung gegen jede einzelne Regel

Standardstart (Big-M), 200 Instanzen: Median 16 / 20 / 22 / 22 Runden bis 95 / 99 / 99,9 / 99,99 %; bis zum Abbruch 15 bis 35 Runden. Je Gegner (auf 99 % abgestimmt) die Zahl der Läufe, in denen die Spaltengenerierung weniger / gleich viele / mehr Auswertungen braucht (nie = 1001):

| Schwelle | Gegner | Median Gegner / Anteil erreichend | Median Spaltengenerierung | weniger / gleich / mehr |
|---|---|---|---|---|
| 95 % | Konstante Schrittlänge | 107,5 / 100,0 % | 16 | 200 / 0 / 0 |
| 95 % | h/k | 10 / 100,0 % | 16 | 31 / 6 / 163 |
| 95 % | Geometrisch | 19 / 100,0 % | 16 | 145 / 7 / 48 |
| 95 % | Polyak (Ziel D*, Bezugswert) | 5 / 100,0 % | 16 | 6 / 1 / 193 |
| 95 % | Polyak (Ziel ganzzahliges Optimum, γ halbiert) | 7 / 100,0 % | 16 | 15 / 4 / 181 |
| 99 % | Konstante Schrittlänge | 150,5 / 100,0 % | 20 | 200 / 0 / 0 |
| 99 % | h/k | 26 / 98,5 % | 20 | 138 / 3 / 59 |
| 99 % | Geometrisch | 32 / 99,0 % | 20 | 181 / 4 / 15 |
| 99 % | Polyak (Ziel D*, Bezugswert) | 12 / 100,0 % | 20 | 44 / 5 / 151 |
| 99 % | Polyak (Ziel ganzzahliges Optimum, γ halbiert) | 16 / 99,5 % | 20 | 68 / 7 / 125 |
| 99,9 % | Konstante Schrittlänge | 95,5 / 40,0 % | 22 | 200 / 0 / 0 |
| 99,9 % | h/k | 119 / 97,5 % | 22 | 168 / 1 / 31 |
| 99,9 % | Geometrisch | 51 / 92,0 % | 22 | 187 / 1 / 12 |
| 99,9 % | Polyak (Ziel D*, Bezugswert) | 31,5 / 100,0 % | 22 | 120 / 2 / 78 |
| 99,9 % | Polyak (Ziel ganzzahliges Optimum, γ halbiert) | 31,5 / 94,0 % | 22 | 121 / 0 / 79 |
| 99,99 % | Konstante Schrittlänge | 97 / 33,5 % | 22 | 200 / 0 / 0 |
| 99,99 % | h/k | 48 / 55,5 % | 22 | 171 / 1 / 28 |
| 99,99 % | Geometrisch | 49 / 72,0 % | 22 | 188 / 1 / 11 |
| 99,99 % | Polyak (Ziel D*, Bezugswert) | 55,5 / 100,0 % | 22 | 128 / 1 / 71 |
| 99,99 % | Polyak (Ziel ganzzahliges Optimum, γ halbiert) | 25,5 / 77,0 % | 22 | 126 / 2 / 72 |

Bei 99,9 % ist der Median-Vorsprung der Spaltengenerierung gegen h/k 5,4-fach, gegen geometrisch 2,3-fach, gegen Polyak (Ziel D*) 1,4-fach, gegen Polyak (Ziel ganzzahliges Optimum) 1,4-fach (Verhältnis der Mediane der erreichenden Läufe; die Anteile stehen in der Tabelle). Bei 95 % ist die Spaltengenerierung dagegen gegen h/k, Polyak (Ziel D*) und Polyak (Ziel ganzzahliges Optimum) im Median langsamer.

### 6. L sinkt in Schritten

Anteil der Schritte bis zur Schwelle 99,9 %, in denen L gegenüber dem Vorgänger sinkt (Mittel über die Läufe, die 99,9 % erreichen und dafür mindestens 3 Auswertungen brauchen, Standardstart, auf 99 % abgestimmt): Konstante Schrittlänge 17,2 %; h/k 43,6 %; Geometrisch 40,0 %; Polyak (Ziel D*, Bezugswert) 27,6 %; Polyak (Ziel ganzzahliges Optimum, γ halbiert) 27,1 %. Das laufende Maximum sinkt nie. Die Läufe sind je Regel verschieden (Zahl je Regel: 80 / 195 / 184 / 200 / 188); der niedrige Wert der konstanten Schrittlänge stammt von den leichten Läufen, die die Schwelle erreichen, nicht von einem Vergleich über dieselben Instanzen.


## Befunde und Korrekturen

Abweichungen von `PLAN-01-schranke.md` (das Muster der Familie und der Größen ist neu, alle Zahlen sind neu gemessen):

1. **Familie und Größen.** Der Plan maß mit einer anderen Familie und 120 Messinstanzen. Hier gelten die Familien Typ C und Typ D aus ZUSCHNITT §8.2 (Typ D: Bedarf 1 bis 100, Kosten 111 − Bedarf ± 10, aus dem Gedächtnis nachgebaut, nicht gegen die OR-Library-Dateien geprüft; Kapazität Boden(κ · Summe der Bedarfe / m), Regler „Kapazität in % der mittleren Last“), 200 Messinstanzen und 40 Abstimm-Instanzen. **Alle Zahlen des Plans sind neu gemessen; keine ist übernommen.** Das Handbeispiel (IP 47, LP 674/21, D* 43, 229/313) stimmt mit dem Plan überein.
2. **Der Startpunkt ist ein Regler, die Aussage „alle Regeln erreichen 95 % in der ersten Auswertung“ entfällt.** Der Plan nahm an, mit dem Start λ_j = min_i c_ij erreichten alle Regeln 95 % schon in der ersten Auswertung und 99 % und 99,9 % seien startfest. Das gilt in dieser Familie nicht: Befund 3 zeigt die Mediane beider Starts (bis 95 % von 8 bis 76 Auswertungen), und die Spitze bei 95 % wechselt mit dem Start. Die 95-%-Aussagen nennen den Startpunkt jeweils.
3. **Spreizung.** Der Plan sprach von einer Spreizung von 2,1 bis 2,3 bei 95 und 99 % und 3,3 bei 99,9 %, wachsend mit der Schwelle. Die Plan-Zahlen enthielten zwei Regeln mit Bezugswert. Neu (Befund 2): über die vier nicht konstanten Regeln 3,8 / 2,7 / 3,8 / 2,2, nur h/k gegen geometrisch 1,9 / 1,2 / 2,3 / 1,0; **nach dem Median der Erreichenden nicht monoton in der Schwelle**; nach dem Mittel mit „nie“ = 1000 steigt die Spreizung über die vier Regeln bei 99,99 % auf 5,6.
4. **Rangfolge.** Der Plan sagte, die Rangfolge kippe schon zwischen 95 und 99 %. Mit dem Standardstart gilt das nach dem Median nicht (Polyak mit Ziel D* führt bis 99,9 %); h/k gegen geometrisch kippt nach dem Median bei 99,9 %, nach dem Mittel mit „nie“ = 1000 schon bei 99 %. Mit dem zweiten Start wechselt die Spitze zwischen 95 und 99 %. Die Rangfolge steht immer mit Schwelle, Zählregel und Startpunkt.
5. **Spaltengenerierung gegen alle Gegner.** Der Plan nannte einen Vorsprung von rund dem Vierfachen. Neu (Befund 5): bei 99,9 % je Gegner 5,4 / 2,3 / 1,4 / 1,4-fach (h/k, geometrisch, Polyak mit Ziel D*, Polyak mit Ziel ganzzahliges Optimum), nicht in jedem Lauf; bei 95 % ist sie gegen drei der vier Regeln im Median langsamer. Jeder Gegner steht einzeln in der Tabelle.
6. **Übertragung der Abstimmung je Regel.** Der Plan sagte „überträgt sich nicht“ für alle. Neu (Befund 4): Für drei Regeln gibt es beim Standardstart keinen Unterschied, weil beide Abstimmungen dieselben Parameter wählen; bei den anderen ändern sich Anteil und Median, und beim zweiten Start überträgt sich die konstante Schrittlänge besonders schlecht.
7. **Polyak mit Ziel D*.** Bei beiden Starts und beiden Schwellen liegt das beste γ bei 1,9, der Grenze der Beweisbedingung γ < 2; das Gitter wurde dort nicht weiter erweitert. Das Gitter der übrigen Regeln wurde erweitert, bis kein Optimum am Rand lag.
8. **Kapazitätsregler.** Der Regler läuft von 80 bis 130 %, gemessen wird bei 90 und 110 %. Bei 80 % und wenigen Fahrten sind viele Instanzen unzulässig (Typ C, n = 6: 56 von 100 Zufalls-Seeds, `tests/test_edge_cases.py`); die App meldet das, statt zu rechnen.
9. **Gleichstände.** Im Rucksack gilt die feste Regel „kleinste Bitmaske“ (Rückverfolgung nimmt eine Fahrt nur bei strenger Verbesserung). Sie stimmt für ganzzahlige λ exakt mit der Aufzählung überein (Orakel-Test); die Handbeispiel-Zahlen des Plans (Folge 0, 15, 14, 17, 25, 28, 28, 28; Auswertungen bis 95 / 99 / 99,9 %: h/k mit h = 40 12 / 68 / nie, geometrisch mit h = 15 und r = 0,9 23 / 43 / nie, Polyak mit Ziel IP, γ = 1 und Halbierung nach 5 Schritten 23 / 47 / 70) werden damit reproduziert.
10. **Beim Bau gefunden und behoben.** Das Zertifikat der Spaltengenerierung nahm zuerst die letzten Master-Preise (noch nicht bepreist) statt des λ der Runde mit dem größten L; es fiel durch die Prüfung des Zertifikatspaars und wurde korrigiert (`best_lam`). Außerdem hatte eine Prüfung der Tabelle die Reihenfolge von „gröbere und feinere Schwelle“ falsch gefasst und meldete 18 Fehler; Daten waren in Ordnung, die Prüfung wurde berichtigt.


## Ehrliche Grenzen

* Die Rangfolge der Schrittregeln gilt für diese erfundene Familie, n = 12, drei Fahrzeuge und die genannten Abstimmungsgitter. Andere Größen und Familien können sie ändern; gezeigt wird nur, dass sie schon an Schwelle, Zählregel und Startpunkt hängt.
* Polyak mit Ziel D* braucht den Bezugswert D*, der im Betrieb unbekannt ist; Polyak mit dem ganzzahligen Optimum als Ziel braucht eine Lösung, die man erst hat, wenn man die Aufgabe gelöst hat. Beide dienen als Vergleichsmaß, nicht als Verfahren für den Betrieb.
* Die Spaltengenerierung wird ohne Stabilisierung und mit Big-M-Start (oder dem zweiten Start) gezählt; Rechenzeiten sind nicht gemessen. Eine Runde der Spaltengenerierung ist ein Master-LP und kostet mehr als eine Auswertung von L im Subgradientenverfahren; verglichen wird die Zahl der Auswertungen, nicht die Zeit.
* Die Zahlen der Regeln mit Zielwert (beide Polyak-Regeln) und der konstanten Schrittlänge, besonders beim Start min c, reagieren auf Rundungsunterschiede (Gleichstände im Rucksack bei nicht ganzzahligem λ); bei geometrisch zeigte es sich vereinzelt. Die gespeicherten Zahlen sind auf der Plattform des Baus exakt reproduzierbar; die Tests auf anderen Plattformen prüfen Bänder.
* Auch die Rundenzahl der Spaltengenerierung hängt von den Dualwerten ab, die der Löser des Master-LP zurückgibt: bei einer Neu-Implementierung (Master mit HiGHS-Simplex) blieben die Mediane 16 / 20 / 22 / 22, aber in 57 bis 123 von 200 Läufen wich die Rundenzahl ab; mit HiGHS-IPM lagen die Mediane bei 15 / 20,5 / 23 / 23,5. Die Mediane ändern sich damit um höchstens 1,5 Auswertungen; einzelne Läufe und die Spalte „gleich“ in Befund 5 sind empfindlicher.
* Greedy und Polyak mit Greedy-Ziel sind nicht gemessen: der einfache Greedy in Zufallsreihenfolge findet bei einem Teil der Instanzen keine zulässige Lösung (Zahl siehe Befunde).
* Die Literaturangaben sind „aus der Literatur, Zusammenfassung gelesen“; die Instanzfamilien sind nachgebaut, nicht geprüft.

## Verifikation

**404 Tests**, alle grün (`pytest tests -q`, `OMP_NUM_THREADS=1`). Die Zahl steht in jedem Lauf von `pytest --collect-only` und wird mit `tools/readme_test_counts.py` geprüft.

* **Handbeispiel** (`tests/test_handbeispiel.py`, 15 Tests): Zulässige Mengen je Fahrzeug, IP 47 (Aufzählung aller 729 Zuordnungen und `milp`), LP 674/21, D* = 43 auf drei Rechenwegen mit Zertifikatspaar, 229/313, Folge der Schranke von Hand, Gleichstände, die Zählregeln auf einer Hand-Tabelle, Spaltengenerierung, und Fehlerfinder (Kapazität um 1 zu groß, Vorzeichenfehler im Schritt, falscher Zielwert im Zertifikat).
* **Orakel** (`tests/test_oracle_lagrange_schranke.py`, 224 Tests): 220 Mini-Instanzen (n = 4 bis 8, m = 3): Rucksack-Tabelle gegen Aufzählung aller Teilmengen (Wert, und bei ganzzahligem λ auch die gewählte Menge, damit die Gleichstandsregel), ganzzahliges Optimum durch Aufzählung gegen `milp`, D* auf drei Wegen (Aufzählung aller Rucksack-Mengen, Spaltengenerierung, LP im Multiplikatorraum), Kette LP ≤ D* ≤ IP, geschlossener Anteil gegen die Definition.
* **Eigenschaften** (`tests/test_properties.py`, 27 Tests): schwache Dualität, Konkavität, Supergradient-Ungleichung, Polyak-Beweisungleichung und laufendes Maximum, Master-Werte der Spaltengenerierung fallen nie, Abbruchzertifikat, jede Regel liefert eine andere Folge, Halbierung nur bei p > 0.
* **Randfälle** (`tests/test_edge_cases.py`, 11 Tests): n = 1, n = 2, Supergradient null, unzulässige Instanz (Status 2, kein Dual), Status 1 mit und ohne Lösung (nicht „unzulässig“, nicht bewiesen), Gleichstände, sehr große Kapazität, Kapazität 0, Instanzen ohne zulässige Zuordnung bei 80 %.
* **Einheiten** (`tests/test_units.py`, 8 Tests): Schrittregeln von Hand, Rucksack von Hand, Bereiche der Familien, SplitMix64 gegen den Referenzwert, Kopier-Test der Zufallsquelle (gespeicherter Hash und Vergleich mit der Vorlage).
* **Zahlen der README** (`tests/test_claims.py`, 16 Tests, `tests/claims_text.py`): Der Abschnitt „Befunde“ wird aus `data/lgs_tables.json` mit reinem Python berechnet und muss wörtlich in dieser README stehen; die App-Funktionen liefern dieselben Zahlen; Aussagen zu Rangfolge, Zählregel, Startpunkt, Spreizung, Spaltengenerierung und Übertragung als einzelne Behauptungen.
* **Tabellen** (`tests/test_tables.py`, 7 Tests): innere Stimmigkeit, ein eingebauter Fehler wird vom Erzeuger gefunden, Metadaten, Stichprobe neu gerechnet (Band, nicht bitgleich: die CI läuft mit Python 3.12 unter Linux; die beiden Polyak-Regeln nur auf der 95-%-Schwelle), Wahrheit der Stichprobe.
* **Verdikte** (`tests/test_verdicts.py`, 18 Tests): jeder Zweig und jede im Text genannte Zahl von Hand.
* **Presets, Oberfläche, Layout** (`tests/test_presets.py` mit 12 Fällen, `tests/test_views.py` mit 23, `tests/test_layout.py` mit 21, `tests/test_app.py` mit 3, `tests/test_footer.py` mit 2): jedes Preset zeigt, was sein Name sagt (live nachgerechnet); Standardlauf, jede Auswahl der Experimente, jede Regel mit jedem Startpunkt, jedes Polyak-Ziel, die Ränder der Regler, unzulässige Instanz, Permalink; Schnellstart oben in der Seitenleiste, jede Reglerwahl hebt die Markierung auf.
* **Modul-Frische und Laufzeit-Importe** (`tests/test_modul_frisch.py`, 16 Tests; `tests/test_runtime_imports.py`, 1 Test).
* Keine Rechenzeit in einem Test (nur ein Band von 60 Sekunden für den Lauf von n = 14); keine Mutationstests.


## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Ergebnis, Kernfrage, sechs Experimente, Grenzen, Mathematik |
| `data/lgs_tables.json` | eingefrorene Messtabellen (200 Mess-, 40 Abstimm-Instanzen, beide Starts) |
| `lgs_constants.py` | Regler-Grenzen, Messprotokoll, Regelnamen, Farben, Presets |
| `lgs_dw.py` | Spaltengenerierung (Master-LP, Pricing mit der Rucksack-Tabelle, Zertifikat) |
| `lgs_evaluation.py` | Einstellungen, Live-Läufe, Tabellen für die App, Verdikte |
| `lgs_instance.py` | Instanzfamilien Typ C und D, Handbeispiel, Prüfer |
| `lgs_knapsack.py` | Rucksack je Fahrzeug (Tabelle, Gleichstand: kleinste Bitmaske) |
| `lgs_lagrange.py` | Schranke L(λ) und Supergradient |
| `lgs_layout.py` | Fester Kopf (Stylesheet) |
| `lgs_measure.py` | Messbausteine: Regeln mit Parametern, Gitter, Greedy, Zählregeln |
| `lgs_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `lgs_rng.py` | SplitMix64 (eigene Kopie der gemeinsamen Vorlage, Kopier-Test) |
| `lgs_steps.py` | Schrittregeln, je eine Funktion |
| `lgs_subgradient.py` | Subgradientenverfahren, Startpunkte, Erreichen einer Schwelle |
| `lgs_tables.py` | Auswertung der eingefrorenen Tabellen (Anteil, Median, Mittel, Rang, Spreizung) |
| `lgs_truth.py` | Wahrheit je Instanz: IP, LP, D* mit Zertifikatspaar |
| `lgs_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/lgs_make_tables.py` | Erzeuger und Prüfer der Messtabellen (`--check`, `--check --full`) |
| `tests/` | Handbeispiel, Orakel, Eigenschaften, Randfälle, Einheiten, Zahlen der README, Tabellen, Verdikte, Presets, Oberfläche, Layout, Footer, Modul-Frische, Laufzeit-Importe |


## Bewusst nicht umgesetzt

* Primale Heuristiken aus den Multiplikatoren, Zerlegung in Blöcke und Variablenkopien (andere Stücke der Linie).
* Stabilisierung der Spaltengenerierung, gebündelte Verfahren (Bundle), Messung von Rechenzeit.
* Instanzen der OR-Library selbst (die Familien sind nachgebaut, die Dateien nicht geprüft).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und SciPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
