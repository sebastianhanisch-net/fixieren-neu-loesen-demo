"""Auswertung und Verdikte. Jedes Verdikt ist eine reine Funktion `verdict_*(...) -> (Art, Text)`: die App ruft `getattr(st, Art)(Text)`,
`tests/test_verdicts.py` prüft Schwellen und jede Zahl im Text an handgesetzten Zeilen. Jeder Satz nennt Familie, Zeitgrenze und Zahl der Instanzen;
keine Aussage reicht über die gemessenen Zellen hinaus. Zeitablauf heißt „keine Aussage“, nie „nicht gefunden“. Matheuristiken beweisen nichts."""

from __future__ import annotations

import math

import fnl_fix as F
import fnl_stats as S
from fnl_generate import split_name
from fnl_rng import SplitMix64

MINUS = "−"


def de(x: float, nd: int = 1) -> str:
    """Zahl mit Dezimalkomma (und echtem Minuszeichen)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:.{nd}f}".replace(".", ",")
    return s.replace("-", MINUS)


def sgn(x: float, nd: int = 1) -> str:
    """Vorzeichenbehaftet: „+0,3“ oder „−0,8“."""
    return ("+" if x > 0 else "") + de(x, nd)


def family_label(spec: str) -> str:
    """'CFLP40x200' -> 'CFLP 40×200'."""
    kind = spec.rstrip("0123456789x")
    return f"{kind} {spec[len(kind):].replace('x', '×')}"


def inst_label(name: str) -> str:
    spec, seed = split_name(name)
    return f"{family_label(spec)}, Zufalls-Seed {seed}"


# ---------------------------------------------------------------- Entscheidungsregeln (vorab festgelegt, Kopf von tools/fnl_make_tables.py)

def decide_k1(c: dict) -> str:
    """K1 „Fixieren (RINS-artig) schlägt den Löser allein“ auf den Instanzen einer Familie: bestätigt / nicht bestätigt / nicht entschieden.
    „Nicht bestätigt“ ist die Stufe, die im Kopf von tools/fnl_make_tables.py „widerlegt“ heißt (gleiche Schwellen); mehr als „nicht bestätigt“ sagt die Messung nicht."""
    n, se = c["n"], c["se"]
    if n == 0 or math.isnan(se):
        return "nicht entschieden"
    if c["better"] / n >= 2 / 3 and c["mean"] < -2 * se:
        return "bestätigt"
    if c["better"] <= n / 2 or c["mean"] > -1 * se:
        return "nicht bestätigt"
    return "nicht entschieden"


def decide_k2(c: dict) -> str:
    """K2 „Zufall schlechter als RINS-artig“; `c` = Vergleich mit Basis rins und Verfahren rand (Differenz rand − rins, positiv = rins besser).
    „Nicht unterscheidbar“ ist die Stufe, die im Kopf von tools/fnl_make_tables.py „gleich gut“ heißt: Betrag der mittleren Differenz unter 2 Standardfehlern, keine belegte Gleichheit."""
    n, se = c["n"], c["se"]
    if n == 0 or math.isnan(se):
        return "nicht entschieden"
    rins_better = c["worse"]
    if rins_better / n >= 2 / 3 and c["mean"] > 2 * se:
        return "klar schlechter"
    if abs(c["mean"]) < 2 * se:
        return "nicht unterscheidbar"
    return "nicht entschieden"


def decide_k6(budget_ok: bool, c: dict) -> str:
    """K6 Fix-and-Optimize: „bringt etwas“ nur mit Budget, Differenz unter −2 Standardfehlern UND mehr als der Hälfte der Instanzen besser;
    „schlechter“ bei Differenz über +2 Standardfehlern; sonst „nicht von null zu trennen“."""
    n, se = c["n"], c["se"]
    if n == 0 or math.isnan(se) or not budget_ok:
        return "nicht von null zu trennen"
    if c["mean"] < -2 * se and c["better"] > n / 2:
        return "bringt etwas"
    if c["mean"] > 2 * se:
        return "schlechter"
    return "nicht von null zu trennen"


def draw_subset(names: list[str], n: int, seed: int) -> list[str]:
    """Zufällige Teilmenge von n der `names` (Teilmischen mit SplitMix64, Zufalls-Seed `seed`); die Reihenfolge der Namen bleibt die der Eingabe."""
    rng = SplitMix64(seed)
    idx = list(range(len(names)))
    n = max(0, min(n, len(names)))
    for i in range(n):
        j = i + rng.below(len(names) - i)
        idx[i], idx[j] = idx[j], idx[i]
    return [names[k] for k in sorted(idx[:n])]


# ---------------------------------------------------------------- Verdikte

def verdict_knapsack(case) -> tuple[str, str]:
    """Verdikt des wachsenden Beispiels (Rucksack, 12 Gegenstände): vier Arten nach dem Ausgang des Festhaltens."""
    q, n = len(case.fixed), 12
    if case.art == "optimal":
        return "info", (f"Der Inkumbent (Gewinn {case.inc_value}) ist hier schon optimal: Es gibt keine Verbesserung zu finden, und die Lücke des Inkumbenten hat "
                        f"den Nenner null. Das Festhalten von {q} von {n} Gegenständen ändert nichts.")
    if case.art == "trifft":
        return "success", (f"Die Nachbarschaft enthält das Optimum: nach dem Festhalten von {q} von {n} Gegenständen findet das Teil-MIP den Gewinn {case.nb_value} "
                           f"(Inkumbent {case.inc_value}, Optimum {case.opt}). Das gilt für dieses Beispiel, nicht für jeden Rucksack.")
    if case.art == "schneidet ab":
        return "warning", (f"Das Teil-MIP verbessert den Inkumbenten von {case.inc_value} auf {case.nb_value}, **schneidet das Optimum {case.opt} aber ab**: "
                           f"Es ist nur im Teilraum der {q} festgehaltenen Gegenstände optimal.")
    return "warning", (f"Die Nachbarschaft ist erschöpft: mit {q} festgehaltenen Gegenständen findet das Teil-MIP keinen besseren Wert als den Inkumbenten "
                       f"({case.inc_value}); das Optimum {case.opt} liegt außerhalb.")


def verdict_e1(inst: str, rep: dict, fam: dict, k1: str, T: float, reps: int) -> tuple[str, str]:
    """E1: Löser allein oder Fixieren? `rep` = {'alone': Lücke, 'rins': Lücke, 'b','g','s': Zählung je Lauf auf dieser Instanz},
    `fam` = Vergleich über die Familie (besser/gleich/schlechter, mittlere Differenz, Standardfehler, n), `k1` = Entscheidung der Regel K1."""
    spec, _ = split_name(inst)
    head = (f"{inst_label(inst)}: Lücke im Mittel von {reps} Läufen bei {de(T, 0)} s: Löser allein {de(rep['alone'], 2)} %, Fixieren {de(rep['rins'], 2)} %. ")
    if abs(rep["alone"]) <= S.TOL_GLEICH and abs(rep["rins"]) <= S.TOL_GLEICH:
        return "info", head + ("Kein Effekt zu sehen: beide erreichen hier den Bezugswert (kein Raum für das Fixieren). "
                               f"Über die {fam['n']} gemessenen Instanzen derselben Familie war das Fixieren in {fam['better']} besser, in {fam['same']} gleich, "
                               f"in {fam['worse']} schlechter.")
    per = f"Auf dieser Instanz war das Fixieren in {rep['b']} von {rep['b'] + rep['g'] + rep['s']} Läufen besser, in {rep['g']} gleich, in {rep['s']} schlechter. "
    tail = (f"Über die {fam['n']} gemessenen Instanzen derselben Familie: besser in {fam['better']}, gleich in {fam['same']}, schlechter in {fam['worse']}; "
            f"mittlere Differenz {sgn(fam['mean'], 2)} ± {de(fam['se'], 2)} Prozentpunkte der Lücke ({k1}).")
    kind = {"bestätigt": "success", "nicht bestätigt": "warning"}.get(k1, "info")
    return kind, head + per + tail


def verdict_e2_formula(n: int, d: int, q: int) -> tuple[str, str]:
    """E2, Formel: Anteil der zufälligen Mengen von q festgehaltenen Binären, die eine Optimallösung im Abstand d frei lassen (C(n−d, q)/C(n, q))."""
    lg = F.log10_p_free(n, d, q)
    if lg == -math.inf:
        return "warning", (f"Bei n = {n} Binären, Abstand d = {d} und q = {q} festgehaltenen bleibt keine Menge übrig: mit q > n − d trifft jede Menge mindestens "
                           "eine der abweichenden Binären, die gefundene Optimallösung liegt nie im Teilproblem.")
    share = q / n * 100
    p = 10 ** lg
    if lg > -1.0:
        ptxt = f"{de(100 * p, 1)} %"
    elif lg > -3:
        ptxt = f"{de(100 * p, 2)} %"
    else:
        ptxt = f"10^{de(lg, 1)}"
    kind = "info" if lg > -2 else "warning"
    return kind, (f"Bei n = {n} Binären, Abstand d = {d} zur gefundenen Optimallösung und zufälligem Festhalten von q = {q} ({de(share, 0)} % der Binären) "
                  f"bleibt diese Optimallösung mit Wahrscheinlichkeit {ptxt} im Teilproblem frei. Das RINS-artige Festhalten schneidet nach Konstruktion ebenfalls ab, "
                  "sobald eine abweichende Binäre mit LP und Inkumbent übereinstimmt.")


def verdict_e2_frozen(fam_label: str, cmp: dict, k2: str, T: float) -> tuple[str, str]:
    """E2, eingefroren: Zufall gleicher Menge gegen RINS-artig auf einer Familie (Differenz rand − rins, positiv = RINS-artig besser)."""
    n = cmp["n"]
    phr = {"klar schlechter": "Zufälliges Fixieren ist hier klar schlechter als das RINS-artige",
           "nicht unterscheidbar": "Zufälliges Fixieren ist hier nicht von dem RINS-artigen zu unterscheiden (Differenz unter 2 Standardfehlern, keine belegte Gleichheit)",
           "nicht entschieden": "Zufälliges Fixieren gegenüber dem RINS-artigen ist hier nicht entschieden"}[k2]
    return ("success" if k2 == "klar schlechter" else "info"), (
        f"{phr} ({fam_label}, {de(T, 0)} s, {n} Instanzen): das RINS-artige war in {cmp['worse']} Instanzen besser, in {cmp['same']} gleich, in {cmp['better']} schlechter; "
        f"mittlere Differenz Zufall minus RINS-artig (positiv heißt RINS-artig besser) {sgn(cmp['mean'], 1)} ± {de(cmp['se'], 1)} Prozentpunkte der Lücke.")


def verdict_e3(sample_better: int, n_sample: int, all_cmp: dict, first: tuple, new: tuple, first_n: int = 4) -> tuple[str, str]:
    """E3, Stichprobenfalle: in der gezogenen Teilmenge sah das RINS-artige Fixieren in `sample_better` von `n_sample` Instanzen besser aus; über alle Instanzen
    der Familie gilt `all_cmp`. `first`/`new` sind die Zählungen (besser, gleich, schlechter) der ersten `first_n` Instanzen und der neueren (ab Zufalls-Seed 21)."""
    n = all_cmp["n"]
    lo, hi = S.wilson(all_cmp["better"], n)
    share = f"{sample_better} von {n_sample}"
    base = (f"In der gezogenen Teilmenge sah das Fixieren in {share} Instanzen besser aus; über alle {n} Instanzen der Familie war es in {all_cmp['better']} besser, "
            f"in {all_cmp['same']} gleich, in {all_cmp['worse']} schlechter (Anteil besser {de(all_cmp['better'] / n, 2)}, Wilson-Intervall {de(lo, 2)} bis {de(hi, 2)}).")
    if sum(new) > 0:
        base += (f" Die ersten {first_n} Instanzen (Zufalls-Seeds 1 bis {first_n}, nicht zufällig gezogen): {first[0]}/{first[1]}/{first[2]}; die {sum(new)} neueren (ab Zufalls-Seed 21): "
                 f"{new[0]}/{new[1]}/{new[2]}.")
    kind = "warning" if (n_sample <= 5 and sample_better / max(n_sample, 1) >= 0.75 and all_cmp["better"] / n < 2 / 3) else "info"
    return kind, base


def verdict_e4(tuned_is_std: bool, tuned: dict, std_cmp: dict, abg_cmp: dict | None, tune_mean: dict) -> tuple[str, str]:
    """E4, Quote und Zeitanteil: abgestimmter Satz gegen Standard auf den Messinstanzen (je Differenz zum Löser allein, Punkte der Lücke)."""
    if tuned_is_std or abg_cmp is None:
        return "info", (f"Die Abstimmung auf den getrennten Abstimmungsinstanzen wählte den Standard (fa {de(tuned['fa'], 1)}, sub {de(tuned['sub'], 1)}): "
                        f"Es gibt hier kein eigenes Verfahren „abgestimmt“. Mittlere Lücke des Standards auf den Abstimmungsinstanzen {de(tune_mean['std'], 2)} %.")
    better = abg_cmp["mean"] < std_cmp["mean"] - 2 * max(abg_cmp["se"], std_cmp["se"])
    kind = "success" if better else "info"
    return kind, (f"Der auf getrennten Abstimmungsinstanzen abgestimmte Satz (fa {de(tuned['fa'], 1)}, sub {de(tuned['sub'], 1)}) liegt auf den Messinstanzen gegen den Löser allein bei "
                  f"{sgn(abg_cmp['mean'], 2)} ± {de(abg_cmp['se'], 2)} Prozentpunkten, der Standard (fa 0,3, sub 0,2) bei {sgn(std_cmp['mean'], 2)} ± {de(std_cmp['se'], 2)} "
                  f"({'abgestimmt besser' if better else 'kein belastbarer Unterschied'}). "
                  "Der abgestimmte Satz ist die beste von 9 Rasterzellen mit je einem Lauf, gewählt auf denselben Abstimmungsinstanzen, also optimistisch ausgewählt.")


def verdict_e5(row: dict, k: int) -> tuple[str, str]:
    """E5, Local Branching auf einer Instanz mit Radius k: `row` aus der Tabelle (opt, inc, dist, ks)."""
    if row["inc_optimal"]:
        return "info", "Der Inkumbent ist hier schon optimal: es gibt keine Lücke zu schließen (Nenner null), der Radius ändert nichts."
    e = row["ks"].get(str(k))
    if e is None:
        return "info", "Für diesen Radius liegt keine Messung vor."
    reach = "ja" if k >= row["dist"] else "nein"
    head = f"Radius k = {k}: Abstand des Inkumbenten zur gefundenen Optimallösung d = {row['dist']}; liegt diese im Teil-MIP? {reach} (k {'≥' if k >= row['dist'] else '<'} d). "
    if e["obj"] is None:
        return "info", head + "Keine Aussage: das Teil-MIP lieferte in der Zeit keine Lösung."
    closed = "keine Lücke zu schließen" if e["closed"] is None else f"{de(e['closed'], 0)} % der Lücke geschlossen"
    st = "im Teilraum bewiesen" if e["proven_sub"] else "nicht bewiesen (Zeitgrenze)"
    kind = "warning" if k < row["dist"] else "info"
    return kind, head + f"Das Teil-MIP erreicht {de(e['obj'], 0)} (Inkumbent {de(row['inc'], 0)}, Optimum {de(row['opt'], 0)}): {closed}, {st}."


def verdict_e6(agg: dict) -> tuple[str, str]:
    """E6, Fix-and-Optimize: `agg` mit Fensterzahl w, Zahl der Instanzen, Differenz zu `alone` (% des Zielwerts, Mittel ± Standardfehler),
    besser/gleich/schlechter, Anteil Läufe mit vollständigem Durchgang, Entscheidung K6."""
    c = agg["cmp"]
    state = agg["decision"]
    head = (f"Fenster w = {agg['w']}, CLSP 60×24, T = {de(agg['T'], 0)} s, {c['n']} Instanzen × {agg['reps']} Wiederholungen: Differenz zum Löser allein "
            f"{sgn(c['mean'], 3)} ± {de(c['se'], 3)} % des Zielwerts, besser/gleich/schlechter {c['better']}/{c['same']}/{c['worse']}; "
            f"{agg['passes_full']} von {agg['runs_with_windows']} Läufen mit Fenstern machten mindestens einen vollständigen Durchgang. ")
    n_no, n_runs, r1 = agg.get("n_no_sol", 0), agg.get("n_runs", 0), agg.get("rep1")
    if n_no:
        head += (f"In {n_no} von {n_runs} Läufen fand der Vorlauf keine zulässige Lösung; diese Läufe fehlen in den Mitteln, die Instanzen werden dann mit weniger Wiederholungen verglichen. ")
    if r1 and r1.get("n"):
        head += (f"Gepaart nur für Wiederholung 1 (ohne Ausfälle): {r1['better']}/{r1['same']}/{r1['worse']}, {sgn(r1['mean'], 3)} ± {de(r1['se'], 3)} % des Zielwerts, "
                 f"nach derselben Regel: {decide_k6(agg.get('budget_ok', True), r1)}. ")
    if state == "bringt etwas":
        return "success", head + ("Das vorab festgelegte Kriterium ist erfüllt" + (", aber nur ohne die Läufe ohne Lösung." if n_no else "."))
    if state == "schlechter":
        return "warning", head + "Das Fixieren in Fenstern ist hier schlechter als der Löser allein."
    return "info", head + "Nicht von null zu trennen; selbst als Punktschätzung ist der Unterschied klein (Promille des Zielwerts)."
