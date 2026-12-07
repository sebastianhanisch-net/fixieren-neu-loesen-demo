"""Verdikte und Entscheidungsregeln an von Hand gesetzten Zeilen (DEMO-PLAYBOOK §12): jede Schwelle an ihrer Grenze, jede genannte Zahl im Text, jeder Zweig.
Ein Verdikt ist eine reine Funktion (Art, Text); die App ruft `getattr(st, Art)(Text)`."""

import math

import pytest

import fnl_evaluation as ev
import fnl_example as X
import fnl_report as R

KINDS = {"success", "info", "warning", "error"}


def cmp_(better, same, worse, mean, se, n=None):
    return {"better": better, "same": same, "worse": worse, "mean": mean, "se": se, "n": n if n is not None else better + same + worse}


# ------------------------------------------------------------------------- Regeln K1, K2, K6, K3


@pytest.mark.parametrize("c, expect", [
    (cmp_(10, 0, 4, -3.0, 1.0), "bestätigt"),            # 10/14 ≥ 2/3 und Mittel −3 < −2 SE
    (cmp_(10, 0, 4, -2.0, 1.0), "nicht entschieden"),    # Mittel genau −2 SE: nicht darunter; auch nicht die Stufe „nicht bestätigt“ (−2 < −1)
    (cmp_(9, 0, 5, -3.0, 1.0), "nicht entschieden"),     # 9/14 < 2/3
    (cmp_(7, 0, 7, -3.0, 1.0), "nicht bestätigt"),             # höchstens die Hälfte besser
    (cmp_(10, 0, 4, -0.9, 1.0), "nicht bestätigt"),            # Mittel nicht unter −1 SE
    (cmp_(10, 0, 4, -1.0, 1.0), "nicht entschieden"),    # genau −1 SE: noch nicht die Stufe „nicht bestätigt“
    (cmp_(10, 0, 4, -1.5, 1.0), "nicht entschieden"),
    (cmp_(0, 0, 0, math.nan, math.nan, n=0), "nicht entschieden"),
    (cmp_(2, 0, 0, -1.0, math.nan, n=2), "nicht entschieden"),
])
def test_k1(c, expect):
    assert ev.decide_k1(c) == expect


@pytest.mark.parametrize("c, expect", [
    (cmp_(0, 1, 13, 10.0, 2.0, n=14), "klar schlechter"),   # RINS-artig (worse in der Differenz rand − rins) in 13 von 14, +10 > 2 SE
    (cmp_(0, 0, 9, 10.0, 2.0, n=14), "nicht entschieden"),  # nur 9/14 < 2/3, Betrag über 2 SE
    (cmp_(5, 2, 6, 0.1, 0.15, n=13), "nicht unterscheidbar"),
    (cmp_(0, 0, 13, 0.29, 0.15, n=13), "nicht unterscheidbar"),       # unter 2 SE
])
def test_k2(c, expect):
    assert ev.decide_k2(c) == expect


def test_k6_budget_und_schwellen():
    assert ev.decide_k6(True, cmp_(5, 1, 2, -0.03, 0.01)) == "bringt etwas"
    assert ev.decide_k6(True, cmp_(4, 3, 1, -0.026, 0.012)) == "nicht von null zu trennen"      # genau die Plan-Zahlen: nur 4 von 8, nicht mehr als die Hälfte
    assert ev.decide_k6(False, cmp_(8, 0, 0, -1.0, 0.1)) == "nicht von null zu trennen"         # ohne Budget nie „bringt etwas“
    assert ev.decide_k6(True, cmp_(1, 1, 6, 0.1, 0.03)) == "schlechter"
    assert ev.decide_k6(True, cmp_(0, 0, 0, math.nan, math.nan, n=0)) == "nicht von null zu trennen"


def test_k3_haelfte():
    assert R.decide_k3(2.0, 0.99) is True
    assert R.decide_k3(2.0, 1.0) is False and R.decide_k3(2.0, 1.5) is False


# ------------------------------------------------------------------------- Rucksack-Verdikt in allen vier Arten


def _case_of(art):
    for s in range(1, 400):
        c = X.analyse_knapsack(s)
        if c.art == art:
            return c
    pytest.skip(f"keine Instanz der Art {art} in 400 Seeds")


@pytest.mark.parametrize("art, kind, marker", [("trifft", "success", "enthält das Optimum"), ("schneidet ab", "warning", "schneidet das Optimum"),
                                                ("erschöpft", "warning", "erschöpft"), ("optimal", "info", "schon optimal")])
def test_verdict_knapsack(art, kind, marker):
    c = _case_of(art)
    k, text = ev.verdict_knapsack(c)
    assert k == kind and marker in text and str(c.inc_value) in text and str(len(c.fixed)) in text
    if art != "optimal":
        assert str(c.opt) in text


# ------------------------------------------------------------------------- E1


def test_e1_zweige_und_zahlen():
    fam = cmp_(8, 0, 6, -0.81, 0.40)
    rep = {"alone": 1.50, "rins": 0.25, "b": 2, "g": 0, "s": 1}
    k, t = ev.verdict_e1("CFLP40x200-s21", rep, fam, "nicht bestätigt", 10.0, 3)
    assert k == "warning" and "CFLP 40×200, Zufalls-Seed 21" in t
    assert "1,50 %" in t and "0,25 %" in t and "2 von 3 Läufen besser" in t and "in 1 schlechter" in t
    assert "besser in 8" in t and "schlechter in 6" in t and "−0,81 ± 0,40" in t and "(nicht bestätigt)" in t
    assert ev.verdict_e1("CFLP40x200-s21", rep, fam, "bestätigt", 10.0, 3)[0] == "success"
    assert ev.verdict_e1("CFLP40x200-s21", rep, fam, "nicht entschieden", 10.0, 3)[0] == "info"
    k, t = ev.verdict_e1("GAP10x150-s1", {"alone": 0.0, "rins": 0.0, "b": 0, "g": 3, "s": 0}, fam, "nicht bestätigt", 10.0, 3)
    assert k == "info" and "kein Raum" in t and "Bezugswert" in t
    # genau an der Grenze „gleich“: 0,0005 Punkte zählt noch als kein Effekt, 0,0006 nicht
    assert "kein Raum" in ev.verdict_e1("X-s1", {"alone": 0.0005, "rins": 0.0, "b": 0, "g": 3, "s": 0}, fam, "nicht bestätigt", 10.0, 3)[1]
    assert "kein Raum" not in ev.verdict_e1("X-s1", {"alone": 0.0006, "rins": 0.0, "b": 0, "g": 3, "s": 0}, fam, "nicht bestätigt", 10.0, 3)[1]


# ------------------------------------------------------------------------- E2


def test_e2_formel_zweige():
    k, t = ev.verdict_e2_formula(1200, 34, 120)
    assert k == "info" and "2,6" in t and " %" in t and "q = 120" in t and "(10 % der Binären)" in t
    k, t = ev.verdict_e2_formula(1200, 34, 600)
    assert k == "warning" and "10^−10,4" in t and "schneidet nach Konstruktion ebenfalls ab" in t
    k, t = ev.verdict_e2_formula(1200, 34, 1167)
    assert k == "warning" and "keine Menge übrig" in t
    k, t = ev.verdict_e2_formula(1200, 0, 600)                     # d = 0: der Inkumbent ist optimal, jede Menge lässt es frei
    assert "100,0 %" in t


def test_e2_eingefroren_drei_saetze():
    c = cmp_(0, 1, 13, 10.8, 2.1, n=14)                            # Differenz rand − rins: „worse“ = RINS-artig besser
    k, t = ev.verdict_e2_frozen("CFLP 40×200", c, "klar schlechter", 10.0)
    assert k == "success" and "klar schlechter" in t and "in 13 Instanzen besser" in t and "in 0 schlechter" in t and "+10,8 ± 2,1" in t and "14 Instanzen" in t
    k, t = ev.verdict_e2_frozen("CFLP 25×120", cmp_(5, 2, 6, 0.12, 0.15, n=13), "nicht unterscheidbar", 10.0)
    assert k == "info" and "nicht von dem RINS-artigen zu unterscheiden" in t
    assert ev.verdict_e2_frozen("X", c, "nicht entschieden", 10.0)[0] == "info"


# ------------------------------------------------------------------------- E3


def test_e3_warnung_nur_bei_kleiner_guenstiger_stichprobe():
    allc = cmp_(8, 0, 6, -0.8, 0.4, n=14)
    k, t = ev.verdict_e3(4, 4, allc, (4, 0, 0), (4, 0, 6), 4)
    assert k == "warning" and "4 von 4" in t and "8 besser" in t and "Wilson-Intervall 0,33 bis 0,79" in t
    assert "4/0/0" in t and "4/0/6" in t and "10 neueren" in t and "Zufalls-Seeds 1 bis 4" in t
    assert ev.verdict_e3(3, 4, allc, (4, 0, 0), (4, 0, 6), 4)[0] == "warning"        # 3/4 = 0,75: Grenze erreicht
    assert ev.verdict_e3(2, 4, allc, (4, 0, 0), (4, 0, 6), 4)[0] == "info"           # 2/4 = 0,5: unter der Grenze
    assert ev.verdict_e3(6, 6, allc, (4, 0, 0), (4, 0, 6), 4)[0] == "info"           # 6 Instanzen: keine Stichprobe von höchstens 5
    assert ev.verdict_e3(4, 4, cmp_(10, 0, 4, -3.0, 1.0, n=14), (4, 0, 0), (6, 0, 4), 4)[0] == "info"   # über alle 14: 10/14 ≥ 2/3: keine Falle
    k, t = ev.verdict_e3(2, 3, cmp_(2, 0, 0, -1.0, 0.1, n=2), (2, 0, 0), (0, 0, 0), 4)
    assert "neueren" not in t                                                         # GAP und MKP haben keine neueren Instanzen


# ------------------------------------------------------------------------- E4


def test_e4_standard_und_abgestimmt():
    k, t = ev.verdict_e4(True, {"fa": 0.3, "sub": 0.2}, cmp_(8, 0, 6, -0.8, 0.4), None, {"std": 0.67})
    assert k == "info" and "kein eigenes Verfahren" in t and "0,67 %" in t and "fa 0,3, sub 0,2" in t
    std, abg = cmp_(8, 0, 6, -0.8, 0.4), cmp_(9, 0, 5, -3.0, 0.4)
    k, t = ev.verdict_e4(False, {"fa": 0.2, "sub": 0.1}, std, abg, {"std": 0.67})
    assert k == "success" and "abgestimmt besser" in t and "−3,00 ± 0,40" in t and "−0,80 ± 0,40" in t
    k, t = ev.verdict_e4(False, {"fa": 0.2, "sub": 0.1}, std, cmp_(8, 0, 6, -0.9, 0.4), {"std": 0.67})
    assert k == "info" and "kein belastbarer Unterschied" in t


# ------------------------------------------------------------------------- E5


def _row(inc=100.0, opt=90.0, dist=30):
    return {"inc_optimal": False, "inc": inc, "opt": opt, "dist": dist,
            "ks": {"20": {"obj": 95.0, "closed": 50.0, "hit": False, "proven_sub": True, "seconds": 1.0, "nodes": 5},
                   "40": {"obj": 90.0, "closed": 100.0, "hit": True, "proven_sub": False, "seconds": 3.0, "nodes": 9},
                   "5": {"obj": None, "closed": None, "hit": False, "proven_sub": False, "seconds": 3.0, "nodes": 0}}}


def test_e5_k_kleiner_gleich_und_groesser_d():
    k, t = ev.verdict_e5(_row(), 20)
    assert k == "warning" and "k < d" in t and "d = 30" in t and "nein" in t and "50 % der Lücke geschlossen" in t and "im Teilraum bewiesen" in t
    k, t = ev.verdict_e5(_row(), 40)
    assert k == "info" and "k ≥ d" in t and "ja" in t and "100 %" in t and "nicht bewiesen (Zeitgrenze)" in t
    k, t = ev.verdict_e5(_row(dist=40), 40)                       # k = d: erreichbar
    assert "k ≥ d" in t and k == "info"
    k, t = ev.verdict_e5(_row(), 5)
    assert "Keine Aussage" in t and "nicht gefunden" not in t     # Zeitablauf heißt „keine Aussage“
    assert "keine Messung" in ev.verdict_e5(_row(), 160)[1]


# ------------------------------------------------------------------------- E6


def _agg(decision, mean=-0.026, se=0.012, better=4, same=3, worse=1):
    return {"w": 6, "T": 60.0, "reps": 2, "cmp": cmp_(better, same, worse, mean, se), "passes_full": 14, "runs_with_windows": 14, "decision": decision}


def test_e6_drei_zweige():
    k, t = ev.verdict_e6(_agg("nicht von null zu trennen"))
    assert k == "info" and "−0,026 ± 0,012" in t and "4/3/1" in t and "14 von 14" in t and "Fenster w = 6" in t and "60 s" in t and "8 Instanzen × 2" in t
    assert ev.verdict_e6(_agg("bringt etwas"))[0] == "success"
    assert ev.verdict_e6(_agg("schlechter", mean=0.2, better=1, same=0, worse=7))[0] == "warning"


def test_e6_nennt_laeufe_ohne_loesung_und_die_gepaarte_wiederholung():
    agg = _agg("bringt etwas", mean=-0.033, better=5, same=3, worse=0)
    agg.update({"n_no_sol": 3, "n_runs": 16, "budget_ok": True, "rep1": cmp_(3, 4, 1, -0.0217, 0.0118, n=8)})
    k, t = ev.verdict_e6(agg)
    assert k == "success" and "In 3 von 16 Läufen fand der Vorlauf keine zulässige Lösung" in t
    assert "Gepaart nur für Wiederholung 1 (ohne Ausfälle): 3/4/1, −0,022 ± 0,012 %" in t and "nach derselben Regel: nicht von null zu trennen" in t
    assert t.endswith("erfüllt, aber nur ohne die Läufe ohne Lösung.")
    agg.update({"n_no_sol": 0, "rep1": cmp_(5, 3, 0, -0.04, 0.012, n=8)})
    assert ev.verdict_e6(agg)[1].endswith("Das vorab festgelegte Kriterium ist erfüllt.") and "nach derselben Regel: bringt etwas" in ev.verdict_e6(agg)[1]


def test_e4_nennt_die_optimistische_auswahl_aus_neun_zellen():
    import fnl_constants as C

    assert len(C.FA_OPTIONS) * len(C.SUB_OPTIONS) == 9
    k, t = ev.verdict_e4(False, {"fa": 0.2, "sub": 0.1}, cmp_(8, 0, 6, -0.8, 0.4), cmp_(8, 0, 6, -0.9, 0.4), {"std": 0.67})
    assert "beste von 9 Rasterzellen mit je einem Lauf" in t and "optimistisch" in t


# ------------------------------------------------------------------------- Zahlen und Formate


def test_dezimalkomma_und_minuszeichen():
    assert ev.de(1.5) == "1,5" and ev.de(-0.8, 2) == "−0,80" and ev.de(float("nan")) == "–" and ev.de(None) == "–"
    assert ev.sgn(0.3) == "+0,3" and ev.sgn(-0.3) == "−0,3" and ev.sgn(0.0) == "0,0"
    assert ev.family_label("CFLP40x200") == "CFLP 40×200"
    assert ev.inst_label("MKP100x5-s2") == "MKP 100×5, Zufalls-Seed 2"
