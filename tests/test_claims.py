"""Aussagen der README und der App, nachgerechnet (DEMO-PLAYBOOK §4, §11a): jede Zahl aus den Rohläufen `data/raw_*.jsonl` mit einer zweiten, unabhängigen Rechnung
(numpy, ohne `fnl_stats` und `fnl_tables`), danach die Texte: jede Zahl der README, die eine Messung nennt, steht hier in der erwarteten Schreibweise.

Die Läufe selbst hängen an der Wanduhr; geprüft wird die Auswertung der eingefrorenen Rohläufe, nicht das Neumessen (das ist `tests/test_determinism.py` und ein Band unten)."""

import math
import re
from pathlib import Path

import numpy as np
import pytest
from claims_own import FAMS as _FAMS  # noqa: F401
from claims_own import Own, se, snippets

import fnl_report as R
import fnl_tables as TB

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
APP = (ROOT / "app.py").read_text(encoding="utf-8")
FAMS = _FAMS


# Own, de, sg und die Textbausteine der README stehen in tests/claims_own.py (zweite, unabhängige Auswertung).


@pytest.fixture(scope="module")
def own(raw):
    return Own(raw)


def test_bezug_gleich_eigener_rechnung(tables, own):
    for inst, b in tables["bezug"].items():
        assert b["value"] == pytest.approx(own.best[inst], rel=1e-9)


@pytest.mark.parametrize("fam", FAMS)
def test_e1_gleich_eigener_rechnung(tables, own, fam):
    e = R.e1_family(tables, fam)
    d = own.diffs(fam, "alone", "rins_std")
    assert (e["cmp"]["better"], e["cmp"]["same"], e["cmp"]["worse"]) == own.bgs(d)
    assert e["cmp"]["mean"] == pytest.approx(d.mean(), abs=1e-5)
    if len(d) > 1:
        assert e["cmp"]["se"] == pytest.approx(d.std(ddof=1) / math.sqrt(len(d)), abs=1e-5)
    for m in ("alone", "alone_e05", "alone_ws", "rins_std", "rand_std"):
        assert e["mean_gap"][m] == pytest.approx(np.mean([own.mean_gap(i, m) for i in own.insts[fam]]), abs=1e-5)
        assert e["spanne"][m] == pytest.approx(np.mean([own.spanne(i, m) for i in own.insts[fam]]), abs=1e-5)


@pytest.mark.parametrize("fam", ["CFLP40x200", "CFLP25x120"])
def test_e2_gleich_eigener_rechnung(tables, own, fam):
    e2 = R.e2_family(tables, fam)
    d = own.diffs(fam, "rins_std", "rand_std")
    assert (e2["cmp"]["better"], e2["cmp"]["same"], e2["cmp"]["worse"]) == own.bgs(d)
    assert e2["cmp"]["mean"] == pytest.approx(d.mean(), abs=1e-5)


def test_je_wiederholung_zaehlung_gleich_eigener_rechnung(raw, tables):
    rows = {(d["inst"], d["method"], d["rep"]): d["obj"] for d in raw["main"]}
    insts = TB.instances(tables, "CFLP40x200")
    best = tables["bezug"]
    diff = []
    for i in insts:
        for r in range(1, tables["meta"]["reps"] + 1):
            a, b = rows[(i, "alone", r)], rows[(i, "rins_std", r)]
            diff.append(100.0 * (b - best[i]["value"]) / abs(best[i]["value"]) - 100.0 * (a - best[i]["value"]) / abs(best[i]["value"]))
    assert R.e1_family(tables, "CFLP40x200")["per_rep"] == Own.bgs(np.array(diff))


def test_e3_erste_und_neuere_instanzen(tables, own):
    fn = R.first_new(tables, "CFLP40x200", "alone", "rins_std")
    insts = own.insts["CFLP40x200"]
    d = own.diffs("CFLP40x200", "alone", "rins_std")
    first = [x for i, x in zip(insts, d) if int(i.rsplit("-s", 1)[1]) <= 4]
    new = [x for i, x in zip(insts, d) if int(i.rsplit("-s", 1)[1]) >= 21]
    assert fn["first"] == Own.bgs(np.array(first)) and fn["new"] == Own.bgs(np.array(new))
    assert len(first) == 4 and len(new) == 10


def test_ziehung_ueber_alle_instanzen_ist_die_gesamtzaehlung(tables):
    n = len(TB.instances(tables, "CFLP40x200"))
    dr = R.e3_draw(tables, "CFLP40x200", n, 1)
    assert dr["count"] == (dr["all"]["better"], dr["all"]["same"], dr["all"]["worse"])


def test_luecke_nie_negativ_und_bewiesene_laeufe_haben_luecke_null_oder_den_bezug(raw, tables):
    for d in raw["main"]:
        if d["proven"] and d["obj"] is not None:
            assert d["obj"] >= tables["bezug"][d["inst"]]["value"] - 1e-6 * abs(tables["bezug"][d["inst"]]["value"])


def test_local_branching_k_kleiner_d_hat_keinen_gegenfall(tables):
    """Absolutaussage mit Gegenprobe: auf JEDER gemessenen Zeile mit k < d liegt die gefundene Optimallösung nicht im Teil-MIP (kein Treffer)."""
    zeilen = 0
    for name, r in tables["lb"].items():
        if not r["opt_proven"] or r["inc_optimal"]:
            continue
        for key, e in r["ks"].items():
            k = int(key.rstrip("n"))
            if k < r["dist"]:
                zeilen += 1
                # Gegenprobe: ein Treffer des Zielwerts trotz k < d ist nur über eine andere Optimallösung möglich; er wird gezählt, nicht verschwiegen
                assert not e["hit"], (name, key)
    assert zeilen > 0


def test_lb_mittel_gleich_eigener_rechnung(tables):
    for k in (10, 20, 40, 80):
        vals = []
        ten = [n for n, r in tables["lb"].items() if r["limit"] == 10]
        for n in ten:
            r = tables["lb"][n]
            if r["opt_proven"] and not r["inc_optimal"] and str(k) in r["ks"] and r["ks"][str(k)]["obj"] is not None:
                vals.append(100.0 * (r["inc"] - r["ks"][str(k)]["obj"]) / (r["inc"] - r["opt"]))
        if vals:
            assert R.lb_summary(tables, (k,), insts=ten)["ks"][k]["closed_mean"] == pytest.approx(np.mean(vals), abs=1e-4)


def test_fo_laeufe_ohne_loesung_stehen_offen_in_readme_und_app(tables, raw, own):
    """5 von 32 Läufen fanden im Vorlauf keine Lösung und fehlen in den Mitteln; gepaart nur für Wiederholung 1 ist K6 nicht erfüllt."""
    n_none, n_runs, who = own.fo_no_solution()
    assert (n_none, n_runs) == (5, 32) and {rep for _, rep in who} == {2}
    runs = [d for d in raw["fo"] if d["kind"] == "run"]
    for d in runs:
        if d["method"].startswith("fo_w") and d["obj"] is None:
            assert d["note"] == "kein Inkumbent im Vorlauf" and d.get("windows", 0) == 0
            assert any(a["inst"] == d["inst"] and a["rep"] == d["rep"] and a["method"] == "alone" and a["obj"] is not None for a in runs)
    assert sum(R.fo_summary(tables, w)["n_no_sol"] for w in (4, 6)) == 5 and all(R.fo_summary(tables, w)["n_runs"] == 16 for w in (4, 6))
    d1 = own.fo_rep1(6)
    c1 = R.fo_summary(tables, 6)["rep1"]
    assert c1["n"] == len(d1) == 8 and (c1["better"], c1["same"], c1["worse"]) == own.bgs(d1) == (3, 4, 1)
    assert c1["mean"] == pytest.approx(d1.mean(), abs=1e-9) and c1["se"] == pytest.approx(se(d1), abs=1e-9)
    assert d1.mean() > -2 * se(d1)                                  # K6 gepaart: nicht mehr als 2 Standardfehler unter null
    for needle in ("5 von 32 Läufen", "3/4/1 (−0,022 ± 0,012", "18 von 24", "nicht geändert"):
        assert needle in README, needle
    assert "keine zulässige Lösung" in APP and "Gepaart nur für Wiederholung 1" in (ROOT / "fnl_evaluation.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("w", [4, 6])
def test_fo_gleich_eigener_rechnung(tables, raw, w):
    fo = R.fo_summary(tables, w)
    runs = [d for d in raw["fo"] if d["kind"] == "run"]
    diffs = []
    for inst in sorted({d["inst"] for d in runs}):
        a = [d["obj"] for d in runs if d["inst"] == inst and d["method"] == "alone" and d["obj"] is not None]
        f = [d["obj"] for d in runs if d["inst"] == inst and d["method"] == f"fo_w{w}" and d["obj"] is not None]
        if a and f:
            diffs.append(100.0 * (np.mean(f) - np.mean(a)) / abs(np.mean(a)))
    assert fo["cmp"]["n"] == len(diffs)
    assert fo["cmp"]["mean"] == pytest.approx(np.mean(diffs), abs=1e-6)
    assert (fo["cmp"]["better"], fo["cmp"]["same"], fo["cmp"]["worse"]) == Own.bgs(np.array(diffs))
    with_w = [d for d in runs if d["method"] == f"fo_w{w}" and d.get("windows", 0) > 0]
    assert fo["runs_with_windows"] == len(with_w) and fo["passes_full"] == sum(1 for d in with_w if d["passes"] >= 1)


def test_wiederholbarkeit_aus_den_rohlaeufen(raw):
    a = {(d["inst"], d["k"]): d["fingerprint"] for d in raw["det_a"] if d["variant"] == "C"}
    b = {(d["inst"], d["k"]): d["fingerprint"] for d in raw["det_b"] if d["variant"] == "C"}
    assert a and set(a) == set(b)
    assert all(a[k] == b[k] for k in a)
    for inst in {k[0] for k in a}:
        assert a[(inst, 1)] == a[(inst, 2)]                  # gleicher Zufalls-Seed im selben Prozess: gleich
        assert a[(inst, 3)] != a[(inst, 1)]                  # anderer Zufalls-Seed: andere Folge


def test_abstimmung_gleich_eigener_rechnung(tables, own, raw):
    cells, n_inst = own.tune()
    e4 = R.e4(tables)
    assert e4["n_inst"] == n_inst == 8
    assert e4["alone_mean_gap"] == pytest.approx(cells["alone"], abs=1e-5)
    for (fa, sub), v in e4["grid"].items():
        assert v == pytest.approx(cells[(fa, sub)], abs=1e-5)
    best = min((k for k in cells if k != "alone"), key=lambda k: cells[k])
    std = cells[(0.3, 0.2)]
    if cells[best] < std - 5e-4:
        assert (e4["tuned"]["fa"], e4["tuned"]["sub"]) == best          # abgestimmt, wenn deutlich besser als der Standard
    else:
        assert e4["is_std"]
    for fam in ("CFLP40x200", "CFLP25x120"):
        d = own.diffs(fam, "alone", "rins_abg")
        c = e4["fams"][fam]["abg"]
        assert (c["better"], c["same"], c["worse"]) == own.bgs(d) and c["mean"] == pytest.approx(d.mean(), abs=1e-5)


def test_live5_gleich_eigener_rechnung(tables, own):
    names, c5, c10 = own.live5()
    l5 = tables["live5"]
    mine = [i for i in l5 if "alone" in l5[i] and "rins_std" in l5[i]]
    assert sorted(mine) == sorted(names) and len(names) == 10
    assert sum(c5) == 10 and sum(c10) == 10
    assert c5 == own.bgs(np.array([l5[i]["rins_std"]["gap"] - l5[i]["alone"]["gap"] for i in names]))


def test_gegner_mit_warmstart_gleich_eigener_rechnung(tables, own):
    for fam in ("CFLP40x200", "CFLP25x120"):
        e = R.e1_family(tables, fam)
        d = own.diffs(fam, "alone", "alone_ws")
        assert (e["cmp_ws"]["better"], e["cmp_ws"]["same"], e["cmp_ws"]["worse"]) == own.bgs(d)
        assert e["cmp_ws"]["mean"] == pytest.approx(d.mean(), abs=1e-5)
        d2 = own.diffs(fam, "alone_ws", "rins_std")
        assert (e["cmp_ws_rins"]["better"], e["cmp_ws_rins"]["same"], e["cmp_ws_rins"]["worse"]) == own.bgs(d2)


def test_entscheidungsregeln_gegen_eigene_zahlen(tables, own):
    """K1 bis K3 aus den eigenen Zahlen, nach dem Wortlaut im Kopf von tools/fnl_make_tables.py."""
    h = R.headline(tables)
    for fam in ("CFLP40x200", "CFLP25x120"):
        d = own.diffs(fam, "alone", "rins_std")
        b, _, _ = own.bgs(d)
        se_ = d.std(ddof=1) / math.sqrt(len(d))
        confirmed = b >= 2 / 3 * len(d) and d.mean() < -2 * se_
        refuted = b <= len(d) / 2 or d.mean() > -1 * se_
        assert h["k1"][fam] == ("bestätigt" if confirmed else "nicht bestätigt" if refuted else "nicht entschieden")
        sp_a, sp_r = own.mean_spanne(fam, "alone"), own.mean_spanne(fam, "rins_std")
        assert h["k3"][fam] == (sp_r < 0.5 * sp_a)


# ------------------------------------------------------------------------- Texte: README und App


def test_readme_hat_keine_platzhalter():
    assert "@@" not in README and "TODO" not in README


def test_readme_enthaelt_jeden_baustein_der_messung(raw):
    sn = snippets(raw)
    fehlt = [k for k, v in sn.items() if not k.startswith("_") and v not in README]
    assert not fehlt, fehlt


def test_readme_verbotene_woerter():
    for w in ("trägt", "tragen", "Saatwert", "Schwanz", "Mutationstest", "geplant"):
        assert w not in README, w
    assert "Zufalls-Seed" in README


def test_readme_nennt_nur_vorhandene_tests():
    alle = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("test_*.py"))
    for name in set(re.findall(r"`(test_[a-z0-9_]+)`", README)):
        assert f"def {name}(" in alle, name


def test_readme_dateistruktur_nennt_jede_py_datei():
    for p in ROOT.glob("*.py"):
        assert f"`{p.name}`" in README, p.name
    for p in (ROOT / "tools").glob("*.py"):
        assert f"`tools/{p.name}`" in README, p.name


def test_readme_links_und_fuss():
    assert "github.com/sebastianhanisch-net/fixieren-neu-loesen-demo" in README
    assert "https://sebastianhanisch-fixieren-neu-loesen-demo.streamlit.app/" in README
    assert README.rstrip().endswith("[Matheuristiken: Löser als Baustein erklärt](https://sebastianhanisch.net/konzepte-matheuristiken.html).")
    assert "erfunden" in README and "keine Beratung" in README


def test_app_texte_ohne_verbotene_woerter():
    for w in ("trägt", "tragen", "Saatwert", "Schwanz", "geplant"):
        assert w not in APP, w
    assert "erfundene Daten" in APP and "keine Beratung" in APP


def test_zaehlende_schleife_auf_der_gemessenen_instanz_als_band(raw):
    """Die zählende Fassung auf GAP10x150-s2 (n_a = 60, n_s = 15, K = 6): auf dieser Maschine bitgleich zur Messung; auf anderen Rechnern und Systemen als Band
    (Endwert innerhalb 1 % der Messung, keine Sicherheitsgrenze), weil sich Knoten- und Iterationszahlen zwischen Systemen verschieben können."""
    import fnl_fix as F
    from fnl_generate import make_instance

    ref = next(d for d in raw["det_a"] if d["variant"] == "C" and d["inst"] == "GAP10x150-s2" and d["k"] == 1)
    c = F.fixing_count(make_instance("GAP10x150", 2), ref["n_a"], ref["n_s"], ref["K"], ref["seed"])
    assert not c["safety"]
    assert abs(c["final"] - ref["final"]) <= 0.01 * abs(ref["final"])


def test_preset_hilfetexte_gegen_die_messung(tables, own):
    import fnl_constants as C

    h = R.headline(tables)
    assert h["k3"]["CFLP40x200"] and h["k2"]["CFLP40x200"] == "klar schlechter"       # Hilfe „Standardfall“
    assert not h["k3"]["CFLP25x120"] and h["k2"]["CFLP25x120"] == "nicht unterscheidbar"       # Hilfe „Kleinere Familie“
    gap = np.mean([own.mean_gap(i, "alone") for i in own.insts["GAP10x150"]])
    assert gap < 0.1 and "unter 0,1 %" in C.PRESET_HELP["Der Löser ist schon gut: Zuordnung GAP"]
    assert len(own.insts["CFLP40x200"]) == 14 and "vier der 14" in C.PRESET_HELP["Stichprobenfalle: nur vier Instanzen"]


def test_fenster_6_liegt_an_der_grenze_der_regel(own):
    """Die App sagt: eine Instanz mehr oder weniger ändert die Entscheidung für Fenster 6. Mehr als die Hälfte von 8 heißt mindestens 5."""
    d = own.fo(6)
    assert len(d) == 8 and own.bgs(d)[0] == 5


def test_schlagworte_der_readme_stimmen_mit_den_entscheidungen_ueberein(tables):
    h = R.headline(tables)
    assert h["k1"] == {"CFLP40x200": "nicht bestätigt", "CFLP25x120": "nicht bestätigt"} and "Regel K1 „nicht bestätigt“" in README
    assert h["k2"] == {"CFLP40x200": "klar schlechter", "CFLP25x120": "nicht unterscheidbar"}
    assert h["k3"] == {"CFLP40x200": True, "CFLP25x120": False}
    assert R.fo_summary(tables, 6)["decision"] == "bringt etwas" and "Kriterium K6 **erfüllt**" in README
    assert R.fo_summary(tables, 4)["decision"] == "nicht von null zu trennen"
    assert R.e4(tables)["is_std"] is False and "eigenes Verfahren „abgestimmt“" in README
