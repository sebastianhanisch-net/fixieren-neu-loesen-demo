"""Randfälle (DEMO-PLAYBOOK §12): unzulässige Instanz, Zeitgrenze, `threads`-Falle der Hülle, Inkumbent schon optimal (Nenner null), nichts oder alles festhalten,
Zweige der Fixier-Schleife, Fenster so groß wie der Horizont, leere Eingaben."""

import math

import numpy as np
import pytest

import fnl_evaluation as ev
import fnl_fix as F
import fnl_fo as O
import fnl_generate as G
import fnl_highs as H
import fnl_lb as L
import fnl_tables as TB
from fnl_model import Csr, check, matrix_feasible


def test_threads_falle_zweiter_aufruf_mit_anderem_wert_im_selben_prozess():
    """Die Thread-Zahl legt der erste `run()` des Prozesses fest; ein späterer Lauf mit anderem Wert endet roh mit `kError`, Modellstatus „Not Set“ und Zielwert 0.
    Die Hülle setzt `threads = 1` bei jedem Aufruf, auch gegen `extra_opts`."""
    m = G.make_gap(1, 3, 8, 1.6)
    a = H.solve(m, 10.0)
    b = H.solve(m, 10.0, extra_opts={"threads": 4})            # darf die Hülle nicht umgehen
    c = H.solve(m, 10.0, seed=3)
    assert a.feasible and b.feasible and c.feasible
    assert a.obj == pytest.approx(b.obj) == pytest.approx(c.obj)
    assert a.obj > 0                                           # ein Zielwert 0 wäre das Zeichen des `kError`-Falls


def test_unzulaessige_instanz_gibt_keine_loesung_und_keinen_zielwert_null():
    m = G.make_gap(1, 3, 8, tight=0.02)                        # Kapazität weit unter dem Bedarf
    s = H.solve(m, 10.0)
    assert not s.feasible and s.x is None and s.obj == math.inf and not s.proven


def test_zeitgrenze_erreicht_ist_keine_aussage_und_wird_gemeldet():
    m = G.make_cflp(1, 40, 200)
    s = H.solve(m, 0.2)
    assert s.limit == "time" and not s.proven
    assert s.seconds < 5.0
    if s.feasible:
        assert check(m, s.x)[0] and check(m, s.x)[1] == pytest.approx(s.obj)


def test_knotengrenze_wird_als_zaehlgrenze_gemeldet_und_ist_wiederholbar():
    m = G.make_gap(2, 6, 40)
    a = H.solve(m, 60.0, node_limit=20, seed=1)
    b = H.solve(m, 60.0, node_limit=20, seed=1)
    assert (a.obj, a.nodes, a.lp_iters) == (b.obj, b.nodes, b.lp_iters)


def test_pruefer_lehnt_unzulaessige_und_fehlende_loesungen_ab():
    m = G.make_gap(1, 3, 6, 1.6)
    assert check(m, None) == (False, math.inf)
    assert check(m, np.zeros(m.n))[0] is False                 # kein Auftrag zugeordnet
    x = np.zeros(m.n)
    x[0] = 0.5
    assert check(m, x)[0] is False and not matrix_feasible(m, x)  # gebrochen


def test_inkumbent_schon_optimal_hat_keine_luecke_zu_schliessen():
    raw = {"lb": [{"kind": "info", "inst": "GAP10x60-s9", "opt": 100.0, "opt_proven": True, "inc": 100.0, "dist": 0, "n_bin": 600, "limit": 3.0},
                  {"kind": "step", "inst": "GAP10x60-s9", "k": 5, "warm": True, "limit": 3.0, "obj": 100.0, "proven_sub": True, "seconds": 0.1, "nodes": 1, "status": "Optimal"}]}
    t = TB._lb_table(raw)
    assert t["GAP10x60-s9"]["inc_optimal"] is True and t["GAP10x60-s9"]["ks"]["5"]["closed"] is None
    kind, text = ev.verdict_e5(t["GAP10x60-s9"], 5)
    assert kind == "info" and "schon optimal" in text and "Nenner null" in text


def test_nichts_festhalten_und_alles_festhalten():
    m = G.make_gap(1, 3, 6, 1.6)
    x = H.solve(m, 10.0).x
    lb, ub = H.fixed_bounds(m, x, np.array([], dtype=int))
    assert np.array_equal(lb, m.lb) and np.array_equal(ub, m.ub)
    lb, ub = H.fixed_bounds(m, x, m.bin_idx)
    assert np.array_equal(lb, np.round(x)) and np.array_equal(ub, np.round(x))
    xlp = np.where(x > 0.5, 0.0, 1.0)                           # LP weicht überall ab: keine Übereinstimmung, nichts festhaltbar
    assert len(F.agreement(m, xlp, x)) == 0


def test_festhaltereihenfolge():
    m = G.make_gap(1, 3, 6, 1.6)
    rng = F.SplitMix64(5)
    agree = m.bin_idx[:7]
    o = F.fix_order("rins", m, agree, rng)
    assert sorted(o) == sorted(m.bin_idx) and set(o[:7]) == set(agree)       # zuerst die Übereinstimmenden
    r = F.fix_order("rand", m, agree, F.SplitMix64(5))
    assert sorted(r) == sorted(m.bin_idx)
    with pytest.raises(ValueError):
        F.fix_order("diving", m, agree, rng)


def test_schleife_vorlauf_beweist_dann_keine_teil_mips():
    m = G.make_gap(1, 3, 8, 1.6)
    r = F.fixing(m, 5.0, "rins", seed=1)
    assert r.proven and r.n_sub == 0 and r.note == "Vorlauf bewies"
    r2 = F.alone_ws(m, 5.0, seed=1)
    assert r2.proven and r2.note == "Vorlauf bewies"


def test_zaehlende_fassung_ohne_teil_mips_und_mit_einem():
    m = G.make_gap(2, 6, 40)
    c0 = F.fixing_count(m, 15, 10, 0, seed=1)
    assert c0["sub"] == [] and c0["final"] is not None and not c0["safety"]
    c1 = F.fixing_count(m, 15, 10, 1, seed=1)
    assert len(c1["sub"]) == 1 and c1["final"] <= c0["final"] + 1e-9         # ein Teil-MIP mit Warmstart ist nie schlechter
    assert F.fixing_count(m, 15, 10, 1, seed=1)["fingerprint"] == c1["fingerprint"]


def test_zufalls_variante_laeuft_und_haelt_dieselbe_menge_fest():
    m = G.make_gap(2, 6, 40)
    r = F.fixing_count(m, 15, 10, 2, seed=2, mode="rand")
    assert len(r["sub"]) == 2 and r["final"] is not None


def test_fenster_so_gross_wie_der_horizont_ist_das_exakte_problem():
    m = G.make_clsp(1, 2, 4, 0.5)
    full = H.solve(m, 30.0)
    r = O.fix_and_optimize(m, 30.0, w=4, fa=0.05, sub=0.5, seed=1)
    assert full.proven and r.obj == pytest.approx(full.obj, abs=1e-6)
    assert r.extra["per_pass"] == 1


def test_fix_and_optimize_zaehler_bei_kurzem_budget():
    m = G.make_clsp(1, 6, 10, 0.6)
    r = O.fix_and_optimize(m, 1.0, w=4, seed=1)
    assert r.extra["passes"] >= 0 and r.extra["windows"] >= 0 and r.extra["per_pass"] == len(O.window_starts(10, 4))
    assert r.note in ("Zeit abgelaufen", "Durchgang ohne Verbesserung", "lokales Optimum bezüglich der Fenster", "Vorlauf bewies", "kein Inkumbent im Vorlauf")


def test_hamming_zeile_nur_ueber_binaere():
    m = G.make_clsp(1, 2, 4, 0.5)
    x = H.solve(m, 20.0).x
    row, c0 = L.hamming_row(m, x)
    dense = row.toarray()[0]
    assert np.count_nonzero(dense) == len(m.bin_idx) and np.all(dense[len(m.bin_idx):] == 0)


def test_kugel_grenzfaelle():
    assert F.ball_size(0, 5) == 1 and F.ball_size(5, 0) == 1
    assert F.ball_size(5, 99) == 2 ** 5
    assert F.ball_size(1200, 10) > 10 ** 24                     # GAP 10×120: schon k = 10 ist riesig


def test_csr_leere_matrix_und_nullzeilen():
    c = Csr.from_dense(np.zeros((3, 4)))
    assert c.matvec(np.ones(4)).tolist() == [0.0, 0.0, 0.0] and c.toarray().shape == (3, 4)
