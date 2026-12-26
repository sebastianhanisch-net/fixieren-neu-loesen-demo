# Festhalten und neu lösen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-fixieren-neu-loesen-demo.streamlit.app/)**

Stück 1 der Linie **Matheuristiken** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Eine **Matheuristik** ruft einen exakten Löser (hier HiGHS) auf kleinen Teilproblemen auf, statt das ganze Modell auf einmal zu lösen; sie liefert gute Lösungen, aber **keinen Optimalitätsbeweis**. Dieses Stück ist die Grundform: Teile der Lösung **festhalten** und den Rest **neu lösen**. Weitere Stücke der Linie behandeln einen Pool statt einer Nachbarschaft, eine Vorauswahl von Variablen (Kernel Search: ein kleiner „Kern“ von Variablen wird zuerst gelöst und dann erweitert) und die Verfahrenswahl; hier werden sie nur benannt. Die Heuristiken Runden, Guided Diving (schrittweise Fixieren entlang der LP-Lösung) und Feasibility Pump stehen in [`primalheuristiken-demo`](https://github.com/sebastian-hanisch/primalheuristiken-demo), die Zerstören-und-Reparieren-Suche ohne Löser in [`alns-demo`](https://github.com/sebastian-hanisch/alns-demo).

Alle Daten sind **erfunden** (Anwendungsbeispiel, keine Beratung).

## Warum dieses Problem

Wer mit einem Löser eine gute Lösung sucht und nach einiger Zeit stagniert, greift gern zu „Teil festhalten, Rest neu lösen“. Die Frage der Demo: **Schlägt das Fixieren den Löser allein, bei gleicher Zeit, gleicher Hilfe und auf mehr als den ersten vier Instanzen?** Gemessen auf erfundenen Standortaufgaben (CFLP 40×200: 14, CFLP 25×120: 13 Instanzen, 10 s, `highspy` 1.16.1) lautet die Antwort gegen den Löser ohne Warmstart **nein, nicht belastbar**; gegen den Löser mit Warmstart (derselbe Vorlauf) war das Fixieren auf CFLP 40×200 in 12 von 14 Instanzen besser (Tabelle „Der Löser mit Warmstart als Gegner“). Für Zuordnung (3 Instanzen) und den mehrdimensionalen Rucksack (2) liegt keine Aussage vor; Losgrößenaufgaben wurden nur mit Fix-and-Optimize gemessen. Der erste Eindruck („4 von 4 Instanzen besser“) hielt bei 14 Instanzen nicht; gemessen zeigen sich zwei andere Dinge: eine kleine Stichprobe täuscht leicht (hier 4 von 4 in den ersten vier Instanzen, den Zufalls-Seeds 1 bis 4, die nicht zufällig gezogen wurden, gegen 7 von 14 in allen Instanzen), und auf CFLP 40×200 bei 10 s ist **zufällig** festgehaltenes Fixieren viel schlechter als das nach dem LP gewählte.

## Modell

Alle Daten sind **erfunden** (Anwendungsbeispiel, keine Beratung). Vier Aufgabenfamilien, jeweils mit einem eigenen Erzeuger (`fnl_generate.py`, Zufallsgenerator SplitMix64 aus `fnl_rng.py`, ein Zufalls-Seed je Instanz):

* **CFLP** (kapazitierte Standortplanung): Standorte öffnen und jeden Kunden genau einem offenen Standort zuordnen; Kosten für Öffnen und Zuordnen; hier 40 Standorte × 200 Kunden und 25 × 120.
* **GAP** (Zuordnung von Aufträgen auf Maschinen mit Kapazität), hier 10 Maschinen × 150 Aufträge.
* **MKP** (mehrdimensionaler Rucksack, englisch Multidimensional Knapsack Problem: ein Rucksack mit mehreren Kapazitätszeilen; intern als Minimierung des negativen Gewinns), hier 100 Gegenstände × 5 Nebenbedingungen.
* **CLSP** (Losgrößenplanung mit Rüstzeiten) nur für Fix-and-Optimize, hier 60 Produkte × 24 Perioden.

Alles ist ein gemischt-ganzzahliges Programm $\min c^\top x$ mit Zeilen- und Spaltengrenzen und Binären; die Formeln stehen im 📐-Expander der App. Der Löser ist `highspy` 1.16.1 (HiGHS), ein Thread, `mip_rel_gap = 0`. Jede Lösung geht durch einen **unabhängigen Prüfer auf den Rohdaten der Aufgabe** (Zulässigkeit nachgerechnet, Zielwert neu summiert); der angezeigte Zielwert ist der des Prüfers, nicht der des Lösers.

**Lücke** = (Wert − Bezug)/|Bezug|; der Bezug ist das bewiesene Optimum (`highspy` und `scipy.milp` nennen denselben Wert; beide rufen HiGHS auf, das ist ein Test der Anbindung, keine unabhängige Bestätigung), sonst der beste bekannte Wert über alle Läufe. Differenzen zwischen Verfahren stehen in **Prozentpunkten der Lücke**, der Standardfehler ist die Standardabweichung der gepaarten Differenzen je Instanz geteilt durch √n; das „±“ hinter einer Differenz ist dieser Standardfehler, das Wilson-Intervall für Anteile ist das 95-%-Intervall. **Vorzeichen:** Differenz = Lücke des genannten Verfahrens minus Lücke des Gegners, **negativ heißt: das Verfahren ist besser** (so in „Fixieren gegen den Löser allein“, „Löser mit Warmstart“, Abstimmung, Heuristik-Aufwand 0,5, Zeitgrenze 5 s). **Einzige Ausnahme:** beim zufälligen gegen das RINS-artige Fixieren steht die Differenz Zufall minus RINS-artig, **positiv heißt: RINS-artig ist besser**. Gezählt wird je Instanz das Mittel der Lücke über die Wiederholungen: besser/gleich/schlechter heißt kleiner/gleich/größer, wobei Differenzen vom Betrag höchstens 0,0005 Prozentpunkte als gleich gelten. Die **Spanne** ist (größter − kleinster Zielwert)/Mittel des **Zielwerts** über die Wiederholungen, je Instanz; in den Befunden steht das Mittel der Spannen über die Instanzen einer Familie.

## Methodik

* **Löser allein**, immer in mehreren Zeilen: ohne Warmstart (`alone`), mit Heuristik-Aufwand 0,5 (`alone_e05`; `mip_heuristic_effort`, Standard des Lösers 0,05) und mit Warmstart (`alone_ws`: derselbe Vorlauf wie beim Fixieren, mit gleicher Zeit und gleichem Zufalls-Seed, danach Neustart mit `setSolution`; der Startwert kann sich wegen der Zeitgrenze von Lauf zu Lauf unterscheiden). Das Fixieren bekommt keine Hilfe, die der Löser nicht auch bekommt.
* **Fixieren (RINS-artig)** (nach Danna, Rothberg, Le Pape 2005; hier nur nach der Beschreibung bei Berthold, Diplomarbeit TU Berlin 2006, Abschnitt 4.2, zitiert): Vorlauf mit dem Löser allein (30 % der Zeit), Wurzel-LP, danach Teil-MIPs (je höchstens 20 % der Zeit, Warmstart aus dem Inkumbenten), in denen Binäre auf ihren Wert im Inkumbenten festgehalten sind, zuerst die, bei denen der Inkumbent des Vorlaufs und die Wurzel-LP übereinstimmen (einmal nach dem Vorlauf bestimmt). Die Quote der Festgehaltenen wird angepasst (Teil-MIP bewiesen ohne Verbesserung: mal 0,8; Zeitablauf ohne Verbesserung: mal 1,2 plus 0,02). Bezugsmenge der Quote sind **alle Binären**: Quote = Zahl der festgehaltenen Binären geteilt durch Zahl aller Binären; die Startquote ist der Anteil der Binären, in denen Inkumbent und Wurzel-LP übereinstimmen; je Teil-MIP werden so viele Binäre festgehalten, wie die Quote verlangt, zuerst die übereinstimmenden (in zufälliger Reihenfolge), danach die übrigen; die Quote bleibt bei einer Verbesserung unverändert und liegt zwischen 0,01 und 0,995. **Es kann das Optimum abschneiden.** Abstand zu RINS: Bei Berthold stammt die LP-Lösung vom jeweiligen Knoten des Branch-and-Bound-Baums und das Teil-MIP bekommt eine Zielwertschranke (Cutoff) und eine Knotengrenze; hier gibt es nur die Wurzel-LP, keinen Cutoff, eine Zeitgrenze (in der zählenden Fassung eine Knotengrenze), die eigene Quotenregel und eine äußere Schleife. Die exakte Fixierung nach reduzierten Kosten ist ein anderes Verfahren und gehört zu einem anderen Stück der Linie.
* **Zufälliges Fixieren:** dieselbe Startquote (Zahl) Binärer, zufällig gewählt, auf die Werte des Inkumbenten; sonst dieselbe Schleife, die Quote wird danach nach der gleichen Regel getrennt angepasst.
* **Local Branching** (Fischetti, Lodi 2003; die Zeile hier nach Fischetti, Lodi, Salvagnin, Just MIP it!, Abschnitt 3.1): eine Zeile „Hamming-Abstand der Binären zum Inkumbenten ≤ k“, mit und ohne Warmstart. Der Inkumbent ist absichtlich schwach (die erste zulässige Lösung des Lösers, `mip_max_improving_sols = 1`).
* **Fix-and-Optimize** (Idee nach Helber, Sahling 2010; gelesen ist die Vorfassung, Diskussionspapier 393 der Universität Hannover, 2008, Abschnitt 3): ein Fenster aus w Perioden gleitet mit Schritt w/2 über den Horizont, die Rüst-Binären außerhalb sind festgehalten. Gezählt werden Fenster, vollständige Durchgänge und das „lokale Optimum bezüglich der Fenster“. Bei einer Maschine entspricht w = 4 mit Schritt 2 der ressourcenorientierten Zerlegung der Vorfassung (vier Perioden, zwei Perioden Überlappung); w = 6 ist eigene Festlegung, und die produktorientierte Zerlegung, mit der die Arbeit in allen Varianten beginnt, fehlt hier. Die Arbeit behandelt den mehrstufigen Fall, die Demo den einstufigen.
* **Abstimmung** von Vorlaufanteil fa und Teil-MIP-Anteil sub auf den 8 **Abstimmungsinstanzen** (Zufalls-Seeds 101 und 102 jeder der vier Familien, nie auf den Messinstanzen); gewählt wird die beste von 9 Rasterzellen mit je einem Lauf auf diesen 8 Instanzen, bei Gleichstand gewinnt der Standard (fa 0,3, sub 0,2). Gewählt wurde fa 0,5, sub 0,4. „Getrennt“ heißt also: getrennt von den Messinstanzen, nicht von den Abstimmungsinstanzen selbst, auf denen die Wahl getroffen und die 0,13 % gemessen wurden.
* **Wiederholbarkeit:** Zeitgrenzen sind nicht wiederholbar. Der Einzelaufruf mit `mip_max_nodes`, gleichem `random_seed` und einem Thread ist bitgleich; für die ganze Schleife gibt es eine **zählende Fassung** (Knotengrenzen, feste Zahl Teil-MIPs, keine Wanduhr in einer Entscheidung).
* **Entscheidungsregeln vorab:** Die Kriterien K0 bis K7 stehen im Kopf von `tools/fnl_make_tables.py` und wurden vor den Hauptmessläufen festgelegt (Dateistand 17:37 am 6.12.; die Referenzläufe waren da schon fertig; kein Commit, der es belegt). Die Zahlen des Plans waren Erwartungen, keine Ergebnisse.

## Befunde und Korrekturen gegenüber dem Plan

Der Plan (Vormessung auf einem durch andere Sitzungen belasteten Rechner) erwartete die Zahlen in der mittleren Spalte; im Bau wurde alles neu gemessen (10 s je Lauf, 3 Wiederholungen, ein Thread, eine Messkette nacheinander). Wo die Messung abweicht, gilt die Messung.

| Aussage | Plan erwartete | Im Bau gemessen | Folge |
|---|---|---|---|
| Fixieren gegen Löser allein, CFLP 40×200 (14 Instanzen) | 8/0/6, −0,8 ± 0,4 | **7/0/7, −0,35 ± 0,34** | Regel K1 „nicht bestätigt“ (im Skriptkopf heißt die Stufe „widerlegt“); die Schlagzeile heißt: kein belastbarer Vorsprung, ein Vorsprung von bis zu etwa einem Prozentpunkt ist mit den 14 Instanzen verträglich |
| … CFLP 25×120 (13 Instanzen) | 6/2/5, −0,1 | **6/2/5, +0,06 ± 0,14** | nicht unterscheidbar |
| „4 von 4“ der ersten Instanzen | 4 von 4, neue 4 von 10 | **4/0/0 in den ersten vier, 3/0/7 in den zehn neueren** | die benannte Falle ist stärker als erwartet |
| Zufall gegen RINS-artig, CFLP 40×200 | 13 von 14 | **13/0/1, +11,2 ± 2,1** | bestätigt |
| … CFLP 25×120 | gleich gut | **7/2/4, +0,6 ± 0,4** | nicht unterscheidbar (Differenz unter 2 Standardfehlern, keine belegte Gleichheit) |
| Streuung des Fixierens, CFLP 40×200 | 0,27 bis 0,30 gegen 1,6 bis 2,0 % | **Löser allein 1,89 %, Fixieren 0,70 %** | Richtung bestätigt, Streuung des Fixierens größer als erwartet |
| … CFLP 25×120 | Standardfassung streut nicht weniger | **Löser allein 0,40 %, Fixieren 0,79 %** | bestätigt |
| Abgestimmter Satz (fa, sub) | 0,2 / 0,1, nicht besser als Standard | **fa 0,5 / sub 0,4** | eigenes Verfahren „abgestimmt“ (nicht der Plan-Satz) |
| Fix-and-Optimize, Fenster 6 (8 Instanzen, 60 s) | 4/3/1, −0,026 ± 0,012 %, Kriterium verfehlt | **5/3/0, −0,033 ± 0,012 %** | Kriterium K6 **erfüllt**, aber nur klein und nur, wenn 5 von 32 Läufen ohne Lösung im Vorlauf ausgeschlossen werden (siehe unten); gepaart je Wiederholung nur 3/4/1 (−0,022 ± 0,012), dann ist K6 nicht erfüllt |
| Fix-and-Optimize, Fenster 4 | 3/2/3, −0,018 ± 0,012 % | **4/2/2, −0,027 ± 0,012 %** | Kriterium nicht erfüllt |
| Local Branching, Radius 10 und 40 | 24 % und 69 % der Lücke geschlossen | **k = 10: 16 %, k = 40: 62 %** | Kurve ähnlich, Zahlen kleiner |
| Wiederholbarkeit der Schleife | zählende Fassung bitgleich, Zeit-Fassung nicht | **3 von 3 Instanzen bitgleich, Zeit-Fassung 0 von 3** | bestätigt |

Weitere Abweichungen vom Plan, ohne Auswirkung auf die Schlagzeile:

* Der schwache Inkumbent für Local Branching ist die erste zulässige Lösung des Lösers (`mip_max_improving_sols = 1`), damit er deterministisch ist.
* Fix-and-Optimize-Instanzen werden vorab mit einer Prüfung von 10 s auf Zulässigkeit gesiebt (CLSP-Zufalls-Seeds 1 bis 14: 8 zulässig, 6 unzulässig); bei 3 der 8 fand der Vorlauf von 12 s in einer Wiederholung trotzdem keine Lösung (nächster Punkt).
* **Fix-and-Optimize, Läufe ohne Lösung im Vorlauf:** In 5 von 32 Läufen (CLSP-Zufalls-Seeds 9, 10 und 12, Wiederholung 2; Fenster 6: 3 Läufe, Fenster 4: 2 Läufe) fand der Vorlauf von 12 s keine zulässige Lösung. `fnl_fo.py` beendet den Lauf dann nach rund 12 s ohne Zielwert (Notiz „kein Inkumbent im Vorlauf“); `fo_summary` in `fnl_report.py` lässt diese Läufe weg, sodass je Instanz das Mittel des Fixierens über weniger Wiederholungen gegen das Mittel des Lösers allein über beide verglichen wird. Der Löser allein fand in denselben Läufen in 60 s Lösungen, und `fixing` in `fnl_fix.py` löst in derselben Lage mit der Restzeit weiter. Das ist ein Behandlungsfehler, keine falsche Rechnung; **der Code wurde nicht geändert, die Messung nicht wiederholt.** Folge: K6 für Fenster 6 ist nur ohne diese Läufe erfüllt. Gepaart je Wiederholung (nur Wiederholung 1, ohne Ausfälle) ergibt Fenster 6 3/4/1 (−0,022 ± 0,012 %): rund 1,8 Standardfehler, K6 verlangt mehr als 2. Je Lauf (ohne Ausfälle) sind es 5/7/1. Zählt man die 5 Ausfälle als Läufe ohne vollständigen Durchgang, sind es 18 von 24 Läufen (75 %, die Grenze von K6).
* Das abgestimmte zufällige Fixieren (`rand_abg` im Plan) wurde nicht neu gemessen.
* Zusätzlich gebaut: ein Live-Lauf für einen Local-Branching-Schritt (nicht im Plan).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten nur für `highspy` 1.16.1, einen Thread, T = 10 s je Lauf (Fix-and-Optimize 60 s), 3 Wiederholungen je Instanz, die erfundenen Instanzen dieser Demo. Jede Zahl wird in `tests/test_claims.py` aus den eingefrorenen Rohläufen (`data/raw_*.jsonl`) mit einer zweiten, unabhängigen Rechnung nachgerechnet; die Auswahl der Läufe (etwa der Ausschluss von Läufen ohne Lösung bei Fix-and-Optimize) prüft diese Rechnung nicht, sie übernimmt sie.

| Frage | Befund | Test |
|---|---|---|
| Fixieren (RINS-artig, Standard) besser als der Löser allein? | CFLP 40×200: besser/gleich/schlechter **7/0/7 von 14 Instanzen (−0,35 ± 0,34 Prozentpunkte)**; CFLP 25×120: **6/2/5 von 13 Instanzen (+0,06 ± 0,14 Prozentpunkte)**; GAP 10×150: **0/1/2**; MKP 100×5: **0/2/0**. Gegen den Löser ohne Warmstart: kein belastbarer Vorsprung auf CFLP; bei GAP und MKP keine Aussage (zu wenige Instanzen). | `test_e1_gleich_eigener_rechnung` |
| Warum der erste Eindruck täuscht | CFLP 40×200: erste vier Instanzen **4/0/0**, die zehn neueren **3/0/7**, alle 14 **7/0/7** (Wilson-Intervall des Anteils „besser“: **0,27 bis 0,73**); die ersten vier Instanzen sind die Zufalls-Seeds 1 bis 4 und wurden nicht zufällig gezogen, die zehn neueren die Zufalls-Seeds 21 bis 30; warum gerade die ersten vier günstig ausfielen, zeigt die Messung nicht | `test_e3_erste_und_neuere_instanzen` |
| Je einzelner Lauf statt je Instanz | CFLP 40×200: **besser/gleich/schlechter 22/0/20** (42 Paare); CFLP 25×120: **besser/gleich/schlechter 17/11/11** (39 Paare) | `test_je_wiederholung_zaehlung_gleich_eigener_rechnung` |
| Der Löser mit Warmstart als Gegner | CFLP 40×200: der Löser mit Warmstart war gegen den ohne Warmstart **in 2 Instanzen besser, in 0 gleich, in 12 schlechter (+1,33 ± 0,46)**; das Fixieren gegen den Löser mit Warmstart **in 12 besser, in 0 gleich, in 2 schlechter (−1,67 ± 0,49)**. Der Gegner ohne Warmstart ist der, gegen den die Schlagzeile gerechnet ist. Warum der Löser mit Warmstart hinter dem ohne liegt, ist nicht untersucht (denkbar: der Neustart nach dem Vorlauf beginnt ohne dessen Wurzelarbeit und Schnitte); gemessen ist nur der Befund bei dieser Zeitgrenze | `test_e1_gleich_eigener_rechnung` |
| Heuristik-Aufwand 0,5 | CFLP 40×200: gegen den Löser allein **3/11/0 (−0,001 ± 0,001)**, also praktisch kein Unterschied: in 3 von 14 (CFLP 40×200) und 4 von 13 (CFLP 25×120) Instanzen ist der Wert verschieden, jeweils minimal; der Löser allein bleibt bei CFLP 40×200 in 20 von 42 Läufen bei 0 Knoten (die Wurzelphase füllt die 10 s). Gilt für diese Zeitgrenze | `test_e1_gleich_eigener_rechnung` |
| Zufälliges gegen RINS-artiges Fixieren (gleiche Startquote) | CFLP 40×200: RINS-artig besser/gleich/schlechter **13/0/1 von 14 Instanzen (+11,2 ± 2,1 Prozentpunkte)**; je Lauf **RINS-artig in 37 von 42 Läufen besser**; CFLP 25×120: **7/2/4 von 13 Instanzen (+0,6 ± 0,4 Prozentpunkte)** (nicht unterscheidbar: Differenz unter 2 Standardfehlern). Rangkorrelation zwischen der Lücke der Startlösung (aus den Läufen des RINS-artigen Fixierens; 14 Instanzen) und dem Rückstand des Zufalls: **0,71** (nachträglich, Korrelation, kein Ursachenbeweis) | `test_e2_gleich_eigener_rechnung` |
| Streuung des Zielwerts über die 3 Wiederholungen | CFLP 40×200: Löser allein **1,89** %, Fixieren **0,70** %, zufälliges Fixieren **9,52** %; CFLP 25×120: **0,40** %, **0,79** %, **1,36** % | `test_e1_gleich_eigener_rechnung` |
| Abstimmung von fa und sub | Auf den Abstimmungsinstanzen (8) mittlere Lücke **0,13 % (abgestimmt: fa 0,5, sub 0,4) gegen 0,39 % (Standard) und 0,19 % (Löser allein)**; auf den Messinstanzen gegen den Löser allein: CFLP 40×200 **7/0/7 (−0,53 ± 0,34)**, CFLP 25×120 **8/3/2 (−0,06 ± 0,04)**. Die 0,13 % sind das beste von 9 Rasterzellen mit je einem Lauf, auf denselben 8 Abstimmungsinstanzen gewählt, auf denen auch die 0,13 % gemessen wurden, also optimistisch; auf den Messinstanzen liegt der abgestimmte Satz gegen den Standard im Mittel vorn (CFLP 40×200 −0,18 ± 0,20, CFLP 25×120 −0,12 ± 0,12 Prozentpunkte), nicht von null zu trennen | `test_abstimmung_gleich_eigener_rechnung` |
| Zeitgrenze 5 s statt 10 s | CFLP 40×200, 10 neue Instanzen (Zufalls-Seeds 21 bis 30, dieselben wie „die zehn neueren“): bei 5 s (ein Lauf) **6/0/4**, bei 10 s (drei Läufe, Mittel) **3/0/7**; in der Zählung wechselt die Richtung (mittlere Differenz bei 5 s −5,9 ± 4,0, bei 10 s +0,07 ± 0,38 Prozentpunkte der Lücke), mit je einem Lauf bei 5 s ein Hinweis, kein Beleg (die Zeile vermischt Zeitgrenze und Zahl der Wiederholungen: ein Lauf gegen das Mittel aus drei) | `test_live5_gleich_eigener_rechnung` |
| Local Branching, Radius k | 7 Instanzen (CFLP 25×120 und GAP 10×120, das sind eigene, kleinere GAP-Instanzen nur für Local Branching, nicht die GAP 10×150 der Hauptmessung; Zeitgrenze 10 s je Teil-MIP, bewiesenes Optimum): geschlossene Lücke im Mittel **k = 10: 16 %, k = 40: 62 %, k = 80: 84 %, k = 160: 96 %**; Warmstart ändert die gemessenen Zellen nicht (**k = 10: 16 % ohne gegen 16 % mit Warmstart, k = 40: 62 % ohne gegen 62 % mit Warmstart, k = 80: 84 % ohne gegen 84 % mit Warmstart**); je Aufgabenart verlaufen die Kurven verschieden (CFLP 25×120, 3 Instanzen: k = 10: 8,5 %, k = 40: 42 %, k = 80: 64 %, k = 160: 92 %; GAP 10×120, 4 Instanzen: 22 %, 77 %, 99 %, 100 %). Die gefundene Optimallösung liegt nie im Teil-MIP, wenn k < d (0 Gegenfälle in allen **62** Zeilen mit k < d) | `test_lb_mittel_gleich_eigener_rechnung`, `test_local_branching_k_kleiner_d_hat_keinen_gegenfall` |
| Fix-and-Optimize, Fenster w | CLSP 60×24, 60 s, 8 Instanzen × 2 Läufe: Fenster 6 **5/3/0 von 8 Instanzen (−0,033 ± 0,012 % des Zielwerts)**; Fenster 4 **4/2/2 von 8 Instanzen (−0,027 ± 0,012 % des Zielwerts)**; **18 von 19** Läufe mit mindestens einem vollständigen Durchgang; in 5 von 32 Läufen fand der Vorlauf keine Lösung (nicht in den Mitteln, siehe „Befunde und Korrekturen“); gepaart je Wiederholung (nur Wiederholung 1) Fenster 6 **3/4/1 (−0,022 ± 0,012 % des Zielwerts)** | `test_fo_gleich_eigener_rechnung` |
| Wiederholbarkeit | zählende Fassung: **3 von 3 Instanzen in zwei getrennten Prozessen bitgleich**; Zeit-Fassung: **0 von 3 Instanzen mit gleichen Werten, Knoten und Iterationen** | `test_wiederholbarkeit_aus_den_rohlaeufen`, `tests/test_determinism.py` |

Die Entscheidung über die Kernaussage folgt der Regel K1 (vorab festgelegt): „bestätigt“ bei besser in mindestens zwei Dritteln der Instanzen **und** mittlerer Differenz unter −2 Standardfehlern, „nicht bestätigt“ (im Skriptkopf „widerlegt“ genannt; gleiche Schwellen) bei besser in höchstens der Hälfte **oder** mittlerer Differenz über −1 Standardfehlern; trifft keine der beiden Bedingungen zu, heißt die Stufe im Skriptkopf „nicht entschieden“. Die Stufe behauptet nicht mehr als „nicht bestätigt“: auf CFLP 40×200 liegt sie an der Kante (mit einer Instanz mehr „besser“ bei gleichem Mittel und Standardfehler wäre keine der beiden Bedingungen erfüllt).

## Ehrliche Grenzen

* **Kein Optimalitätsbeweis.** Fixieren und Local Branching können das Optimum abschneiden; der Wert des Teil-MIPs gilt nur im Teilraum. Das Handbeispiel (Standortplanung 3×4: Optimum 29, Teil-MIP 30) und der Rucksack zeigen es.
* **Bezug nicht überall das Optimum:** Das bewiesene Optimum liegt bei 13 von 13 Instanzen CFLP 25×120, 3 von 3 GAP, 2 von 2 MKP, aber nur bei 4 von 14 Instanzen CFLP 40×200. Bei den übrigen Instanzen ist der Bezug der beste bekannte Wert über alle Läufe; die Lücken sind dort Lücken zum besten bekannten Wert und können das wahre Optimum verfehlen.
* **Eine Löserversion** (`highspy` 1.16.1), **ein Budget je Aufgabe** (10 s; Fix-and-Optimize 60 s; 5 s nur als Zusatz mit einem Lauf), **ein Thread**, ein Rechner. Andere Löser (Gurobi, CPLEX, SCIP) und andere HiGHS-Versionen haben andere Heuristiken und können anders ausgehen. Das Vorzeichen des Vergleichs kann am Budget hängen.
* **Wenige Instanzen:** GAP (3) und MKP (2) erlauben keine Aussage über ihre Familie; die Wilson-Intervalle sind breit. Mittel über Familien oder alle Instanzen werden bewusst nicht gebildet.
* **Abstimmung: Übertragung nicht belegt:** abgestimmt auf 8 Instanzen mit anderen Zufalls-Seeds; auf den Messinstanzen liegt der abgestimmte Satz bei CFLP 25×120 etwas vorn, erfüllt aber das Kriterium „bestätigt“ nicht, und gegen den Standard ist der Vorsprung klein und nicht von null zu trennen. Abgestimmt wurde nur (fa, sub), nicht andere Löseroptionen.
* **Fix-and-Optimize:** kleiner Effekt (rund 0,03 % des Zielwerts) auf 8 Instanzen, davon 3, auf denen der Löser allein das Optimum beweist (dort ist kein Raum). Das Ergebnis liegt dicht an der Grenze der vorab festgelegten Regel und hängt daran, dass 5 von 32 Läufen ohne Lösung im Vorlauf nicht in die Mittel eingehen (gepaart je Wiederholung ist der Unterschied nicht von null zu trennen).
* **Local Branching:** 7 Instanzen aus zwei Familien, ein schwacher Inkumbent je Instanz, keine Schleife mit gleichem Budget. Es gibt keine Regel für einen günstigen Radius k.
* **Belasteter Messrechner:** Während der Messung liefen auf demselben Rechner zeitweise andere Rechnungen; Zeitgrenzen und damit alle Zahlen hängen davon ab. Die Rohläufe sind eine Messung, kein Mittel über mehrere Tage.
* **Zufalls-Seeds der Löser** 1 bis 3 sind die Wiederholungen; die Streuung über andere Zufalls-Seeds ist nicht gemessen.
* **Kein Zufallskern gegen reduzierte Kosten** (primal gegen dual) gemessen. Nicht gemessen sind außerdem RENS, Fix-and-Relax, Proximity Search und Polishing (die Nachbearbeitung von Lösungen durch einen Löser-eigenen Schritt).
* **Der Löser allein ist nicht „heuristikfrei“:** HiGHS bringt eigene Heuristiken mit, darunter RINS und RENS (`mip_heuristic_run_rins`, `mip_heuristic_run_rens`, im Quelltext von HiGHS 1.16.1 standardmäßig an; die Demo schaltet sie nicht ab); auf CFLP ändert die Zeile mit Heuristik-Aufwand 0,5 praktisch nichts (siehe Tabelle; bei 10 s kommt der Löser oft nicht über den Wurzelknoten hinaus), auf GAP und MKP sind es zu wenige Instanzen für eine Aussage.
* **Keine Neuheit behauptet.** Die Verfahren stammen aus der Literatur; die Demo misst sie unter eigenen, hier festgehaltenen Bedingungen. Idee, Modelle, Code und Erklärtexte sind KI-gestützt entstanden; geprüft wird automatisiert (Orakel-, Claims- und Eigenschaftstests) und in Stichproben.
* **Live-Läufe** in der App hängen an der Wanduhr und sind nicht wiederholbar; Cloud-Rechner können langsamer sein.

## Verifikation

Die Suite hat **219 Tests**; kein Test hängt an einer Laufzeit (nur Eigenschaften, Zählungen und Bänder).

- **Kern gegen Handrechnung** (`tests/test_algorithm.py`, 19 Tests): Rucksack-Beispiele (Zufalls-Seeds 1, 3, 8), Kugelgrößen 13/79/299/1 586, Erreichbarkeit des Optimums bei zufälliger Auswahl (1/792, 9/495, 1/220), Standortplanung 3×4 (Optimum 29, Teil-MIP 30), Anpassung der Quote, Fenster, Statistik, die Sparse-Matrix gegen `scipy`.
- **Orakel** (`tests/test_oracle_fixieren_neu_loesen.py`, 31 Tests): Optimum kleiner Instanzen durch Aufzählung (GAP, CFLP, MKP, CLSP) gegen den Löser und `scipy.milp`; Eigenschaften der Teil-MIPs (Warmstart nie schlechter, festgehaltene Werte bleiben); Local Branching mit k < d trifft die gefundene Optimallösung nicht; Hamming-Zeile.
- **Randfälle** (`tests/test_edge_cases.py`, 16 Tests): Inkumbent schon optimal (Nenner null), nichts festzuhalten, alles festgehalten, unzulässige CLSP-Instanzen, zweiter Aufruf mit anderer Thread-Zahl im selben Prozess.
- **Verdikte** (`tests/test_verdicts.py`, 29 Tests): jede Verdikt-Funktion an jedem Zweig, Entscheidungsregeln K1 bis K6 an den Grenzfällen.
- **Aussagen nachgerechnet** (`tests/test_claims.py`, 32 Tests): jede Zahl der README aus den Rohläufen mit einer zweiten Rechnung (`tests/claims_own.py`; die Auswahl der Läufe prüft sie nicht), Entscheidungsregeln, Texte von README und App, die zählende Schleife als Band.
- **Eingefrorene Tabellen** (`tests/test_frozen_tables.py`, 5 Tests): die Datei folgt aus den Rohläufen (`--check`), Aufbau der Tabellen, Widersprüche zwischen Löser und `scipy`.
- **Wiederholbarkeit** (`tests/test_determinism.py`, 4 Tests): Einzelaufruf mit Knotengrenze bitgleich, zählende Schleife über zwei getrennte Prozesse bitgleich, Zeit-Fassung nur als Band.
- **Live** (`tests/test_live.py`, 4 Tests): Live-Vergleich und Local-Branching-Schritt auf kleinen Instanzen.
- **Presets und Layout** (`tests/test_presets.py` 21, `tests/test_layout.py` 24 Tests): Presets vollständig und innerhalb der Grenzen, Standard-Preset gleich Standardeinstellung, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben, jede Änderung eines Reglers hebt die Markierung auf.
- **Oberfläche** (`tests/test_app.py`, 12 Tests): AppTest-Rauchtest (jeder Button, jeder Regler am Minimum und Maximum), jede Ziehung, jeder Radius, Live-Läufe; dazu `tests/test_footer.py` (2), `tests/test_runtime_imports.py` (1: jede importierte Bibliothek steht in `requirements.txt`), `tests/test_copies.py` (3: Kopien von `fnl_rng.py` und `modul_frisch.py`), `tests/test_modul_frisch.py` (16).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (Kopf, Kernaussage, drei Reiter, Wiederholbarkeit, Grenzen, Formeln) |
| `fnl_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `fnl_evaluation.py` | Verdikt-Logik (reine Funktionen), Entscheidungsregeln K1 bis K6, Beschriftungen |
| `fnl_example.py` | Handbeispiele: Rucksack mit 12 Gegenständen, Standortplanung 3×4 |
| `fnl_fix.py` | Fixieren: Löser allein, Vorlauf, RINS-artige und zufällige Auswahl, Anpassung der Quote, zählende Fassung |
| `fnl_fo.py` | Fix-and-Optimize (Fenster) |
| `fnl_generate.py` | Erzeuger der erfundenen Instanzen (CFLP, GAP, MKP, CLSP) |
| `fnl_highs.py` | Hülle um `highspy` (ein Thread, Status geprüft, Warmstart, Knotengrenze) |
| `fnl_layout.py` | Fester Kopf (Stylesheet) |
| `fnl_lb.py` | Local Branching (Hamming-Zeile, schwacher Inkumbent, Kugelgröße) |
| `fnl_live.py` | Live-Läufe in der App (Vergleich auf einer Instanz, ein Local-Branching-Schritt) |
| `fnl_model.py` | Modell (Zeilen, Spalten, Binäre), schlanke Sparse-Matrix mit NumPy, Prüfer |
| `fnl_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `fnl_report.py` | Auswertungen aus den Tabellen für Kernaussage und Reiter |
| `fnl_rng.py` | SplitMix64 (Kopie, per Test gegen die Vorlage gesichert) |
| `fnl_stats.py` | Statistik: Lücke, Standardfehler, Wilson-Intervall, Rangkorrelation, Zählung besser/gleich/schlechter |
| `fnl_tables.py` | Laden der Rohläufe und Aufbau der Tabellen |
| `fnl_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `modul_frisch.py` | Neuladen geänderter Hilfsmodule auf der Streamlit Community Cloud |
| `data/raw_*.jsonl` | Rohläufe der Messung (eine Zeile je Lauf) |
| `data/fnl_tables.json` | eingefrorene Tabellen, erzeugt aus den Rohläufen |
| `tools/fnl_make_tables.py` | Erzeuger: misst (`measure`), bildet die Tabellen (`build`), prüft (`--check`); im Kopf die Entscheidungsregeln |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (scipy nur für Tests und die Messung) |
| `requirements.txt` | Laufzeit-Bibliotheken: streamlit, numpy, plotly, `highspy` (gepinnt) |
| `tests/` | Handwerte, Orakel, Randfälle, Verdikte, Claims, Wiederholbarkeit, eingefrorene Tabellen, Presets, Layout, AppTest, Footer, Laufzeit-Importe |

Repository: `github.com/sebastianhanisch-net/fixieren-neu-loesen-demo`

## Bewusst nicht umgesetzt

* **RENS und Fix-and-Relax:** nicht gemessen.
* **Zufallskern gegen reduzierte Kosten** (der Vergleich primal gegen dual gehört in ein anderes Stück der Linie).
* **Polishing** (Löser-eigene Nachbearbeitung), **Proximity Search**, **Kernel Search** (Variablenvorauswahl, anderes Stück der Linie): nicht Gegenstand dieses Stücks.
* **Eine zweite Löserversion** und andere Löser: die Demo bleibt bei `highspy` 1.16.1.
* **PDF- oder CSV-Export:** nicht gebaut; die Rohläufe liegen als JSON-Zeilen in `data/`.
* **Abgestimmtes zufälliges Fixieren** und Wiederholung der Abstimmung auf anderen Raster: nicht neu gemessen.
* **Linux-Wiederholbarkeit der zählenden Schleife** als Messung: nur als Band im Test, nicht als zweite Messung auf einem anderen Betriebssystem.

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

Neu messen (auf dem Messrechner rund 2 h 50 min, ein Rechenprozess, ein Thread):

```bash
pip install -r requirements-dev.txt
python tools/fnl_make_tables.py measure ref      # danach: tune, main, live5, lb, fo, det --tag a, det --tag b
python tools/fnl_make_tables.py build
python tools/fnl_make_tables.py --check
```

Gebaut mit Streamlit, Plotly, NumPy und highspy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Matheuristiken: Löser als Baustein erklärt](https://sebastianhanisch.net/konzepte-matheuristiken.html).
