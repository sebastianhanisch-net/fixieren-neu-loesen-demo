"""Live-Lauf (E1): Zählung je Wiederholung gegen den Löser allein, Zusammenfassung, ein echter Lauf auf einer kleinen Instanz."""

import fnl_live as LV
import fnl_stats as S


def _row(method, rep, obj, proven=False):
    return {"method": method, "label": method, "rep": rep, "obj": obj, "seconds": 1.0, "gap": None if obj is None else S.gap_pct(obj, 100.0), "n_sub": 0, "proven": proven, "note": ""}


def test_zaehlung_je_wiederholung_mit_toleranz_und_fehlenden_loesungen():
    rows = [
        _row("alone", 1, 105.0), _row("rins_std", 1, 103.0),      # besser
        _row("alone", 2, 105.0), _row("rins_std", 2, 105.0),      # gleich
        _row("alone", 3, 105.0), _row("rins_std", 3, 106.0),      # schlechter
        _row("alone", 4, None), _row("rins_std", 4, 120.0),       # alone ohne Lösung: besser
        _row("alone", 5, 100.0), _row("rins_std", 5, None),       # rins ohne Lösung: schlechter
        _row("alone", 6, None), _row("rins_std", 6, None),        # beide ohne Lösung: gleich
        _row("alone", 7, 100000.0), _row("rins_std", 7, 100000.0 * (1 + 5e-6)),   # Differenz 0,0005 Punkte: noch gleich
    ]
    assert LV.count_vs_alone(rows) == (2, 3, 2)


def test_zusammenfassung_mittel_und_zahl_ohne_loesung():
    rows = [_row("alone", 1, 102.0), _row("alone", 2, None), _row("alone_ws", 1, 101.0), _row("rins_std", 1, 100.0, True), _row("rins_std", 2, 104.0)]
    sm = LV.summarize(rows)
    assert sm["alone"]["mean_gap"] == 2.0 and sm["alone"]["n"] == 2 and sm["alone"]["n_none"] == 1
    assert sm["rins_std"]["mean_gap"] == 2.0 and sm["rins_std"]["n_proven"] == 1


def test_echter_lauf_auf_kleiner_instanz():
    rows = LV.live_compare("MKP30x2", 1, 0.5, 1, None)
    assert [r["method"] for r in rows] == ["alone", "alone_ws", "rins_std"]
    assert all(r["gap"] is None for r in rows)                  # ohne Bezug keine Lücke
    assert all(r["obj"] is not None for r in rows)
    rows = LV.live_compare("MKP30x2", 1, 0.5, 2, rows[0]["obj"])
    assert len(rows) == 6 and all(r["gap"] is not None for r in rows)


def test_live_local_branching_schliesst_luecke_gegen_das_optimum():
    import fnl_generate as G
    import fnl_highs as H

    m = G.make_gap(2, 6, 40)
    opt = H.solve(m, 30.0)
    assert opt.proven
    r = LV.live_lb("GAP6x40-s2", 6, True, 10.0, opt.obj)
    assert r["inc"] is not None and r["obj"] is not None and r["obj"] <= r["inc"] + 1e-9 and r["dist"] <= 6
    assert r["closed"] is None or 0.0 <= r["closed"] <= 100.0 + 1e-6
    r2 = LV.live_lb("GAP6x40-s2", 6, True, 10.0, None)
    assert r2["closed"] is None and r2["obj"] == r["obj"]       # ohne Optimum keine Lücke; gleiche Rechnung gleicher Wert (Knoten wenig, Zeit reicht)
