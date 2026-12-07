"""Kerneinheiten gegen Handrechnung (handbeispiele_01.py der Planung): Rucksack mit 12 Gegenständen, Standortplanung 3 × 4, Zählformeln, Statistik, Anpassung der Quote,
Fenster, Ziehung. Jede Zahl steht hier von Hand, nicht aus dem Code der Demo."""

import math

import numpy as np
import pytest

import fnl_evaluation as ev
import fnl_example as X
import fnl_fix as F
import fnl_fo as O
import fnl_generate as G
import fnl_stats as S
from fnl_model import Csr

# ------------------------------------------------------------------------- Rucksack (Handbeispiel 1)


@pytest.mark.parametrize("seed, opt, inc, nfix, art, nb, dist", [
    (1, 150, 144, 7, "trifft", 150, 5),
    (3, 145, None, None, "schneidet ab", 142, 3),
    (8, 131, 127, None, "erschöpft", 127, 3),
])
def test_rucksack_drei_arten_von_hand(seed, opt, inc, nfix, art, nb, dist):
    c = X.analyse_knapsack(seed)
    assert (c.opt, c.art, c.nb_value, c.dist) == (opt, art, nb, dist)
    if inc is not None:
        assert c.inc_value == inc
    if nfix is not None:
        assert len(c.fixed) == nfix


def test_rucksack_optimum_noch_erreichbar_fuer_beide_auswahlen():
    """Handbeispiel E2: RINS-artig erreicht das Optimum in 1 von 3 Rucksäcken; Zufall bei gleicher Zahl q lässt es in 1/792, 9/495, 1/220 Mengen frei."""
    got = {s: X.reach_by_fixing(X.analyse_knapsack(s)) for s in (1, 3, 8)}
    assert [got[s]["rins_reaches"] for s in (1, 3, 8)] == [True, False, False]
    assert [(got[s]["rand_sets_opt"], got[s]["rand_sets"]) for s in (1, 3, 8)] == [(1, 792), (9, 495), (1, 220)]


def test_zufallsanteil_gleich_formel_bei_einer_optimallosung():
    """Aufzählung gegen C(n−d, q)/C(n, q) auf den drei Rucksäcken, deren Optimallösung eindeutig ist."""
    for s in (1, 3, 8):
        c = X.analyse_knapsack(s)
        assert c.n_opt == 1
        n_opt, _, n_all = X.random_fix_reach(c, len(c.fixed))
        assert n_opt / n_all == pytest.approx(F.p_free(12, c.dist, len(c.fixed)), abs=1e-12)


def test_kugelgroesse_ist_summe_der_binomialkoeffizienten_und_kleinstes_k_ist_der_abstand():
    assert [F.ball_size(12, k) for k in (1, 2, 3, 5)] == [13, 79, 299, 1586]
    for s in (1, 3, 8):
        c = X.analyse_knapsack(s)
        size, best = X.lb_ball(c, c.dist)
        assert best == c.opt
        assert X.lb_ball(c, c.dist - 1)[1] < c.opt          # mit k = Abstand − 1 liegt das Optimum nicht in der Kugel
        assert size == F.ball_size(12, c.dist)


# ------------------------------------------------------------------------- Standortplanung 3 × 4 (Handbeispiel 2)


def test_cflp_3x4_optimum_inkumbent_lp_und_abgeschnittenes_optimum():
    d = X.cflp3x4_demo()
    assert (d["opt"], d["inc"], d["n_fixed"], d["n_bin"], d["sub"]) == (29.0, 30.0, 8, 15, 30.0)
    assert d["lp"] == pytest.approx(27.0, abs=1e-6)
    assert d["cut_off"] is True and d["sub_proven"] is True


# ------------------------------------------------------------------------- Zählformeln


def test_p_frei_bei_n_1200_d_34():
    assert F.p_free(1200, 34, 120) == pytest.approx(0.0264, abs=5e-4)
    assert F.log10_p_free(1200, 34, 600) == pytest.approx(-10.4, abs=0.1)
    assert F.log10_p_free(1200, 34, 1080) == pytest.approx(-36.0, abs=0.5)
    assert F.log10_p_free(1200, 34, 1167) == -math.inf     # q > n − d: jede Menge trifft eine abweichende Binäre
    assert F.log10_p_free(1200, 34, 1166) > -math.inf
    assert F.log10_p_free(10, 0, 5) == pytest.approx(0.0)  # d = 0: der Inkumbent ist die Optimallösung


def test_anpassung_der_quote():
    assert F._adapt(0.5, True, False) == (0.5, "improve")
    phi, art = F._adapt(0.5, False, True)
    assert (phi, art) == (pytest.approx(0.4), "exhausted")
    phi, art = F._adapt(0.5, False, False)
    assert (phi, art) == (pytest.approx(0.62), "timeout")
    assert F._adapt(0.99, False, False)[0] == F.MAX_PHI            # nie mehr als 99,5 % festhalten
    assert F._adapt(0.001, False, True)[0] == 0.01                 # nie weniger als 1 %


def test_fenster_je_durchgang():
    assert O.window_starts(24, 6) == [0, 3, 6, 9, 12, 15, 18]      # 7 Fenster (Plan N3)
    assert len(O.window_starts(24, 4)) == 11                        # 11 Fenster (Plan N3)
    assert O.window_starts(5, 6) == [0]                             # Fenster größer als der Horizont
    assert O.window_starts(7, 4) == [0, 2, 3]                       # das letzte Fenster reicht bis zum Horizontende


# ------------------------------------------------------------------------- Statistik von Hand


def test_wilson_intervall_8_von_14():
    lo, hi = S.wilson(8, 14)
    assert (round(lo, 2), round(hi, 2)) == (0.33, 0.79)
    assert all(math.isnan(v) for v in S.wilson(0, 0))


def test_zaehlung_mit_toleranz_an_der_grenze():
    tol = S.TOL_GLEICH
    assert S.count_bgs([-tol - 1e-9, -tol, 0.0, tol, tol + 1e-9]) == (1, 3, 1)
    assert S.count_bgs([]) == (0, 0, 0)


def test_gepaarter_vergleich_hand():
    a = {"i1": 2.0, "i2": 1.0, "i3": 3.0}
    b = {"i1": 1.0, "i2": 1.0, "i3": 5.0}
    r = S.paired(a, b, ["i1", "i2", "i3"])
    assert (r["better"], r["same"], r["worse"], r["n"]) == (1, 1, 1, 3)
    assert r["mean"] == pytest.approx(1 / 3)
    assert r["se"] == pytest.approx(math.sqrt(((-1 - 1 / 3) ** 2 + (0 - 1 / 3) ** 2 + (2 - 1 / 3) ** 2) / 2) / math.sqrt(3))


def test_luecke_spanne_und_rangkorrelation():
    assert S.gap_pct(102.0, 100.0) == pytest.approx(2.0)
    assert S.gap_pct(-98.0, -100.0) == pytest.approx(2.0)          # Maximierung als negative Minimierung: Betrag des Bezugs
    assert S.gap_pct(0.0, 0.0) == 0.0 and S.gap_pct(1.0, 0.0) == math.inf
    assert S.spanne_pct([100.0, 102.0, 101.0]) == pytest.approx(100 * 2 / 101)
    assert S.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert S.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert S.spearman([1, 1, 1], [1, 2, 3]) != S.spearman([1, 1, 1], [1, 2, 3])   # NaN: ohne Streuung keine Korrelation


# ------------------------------------------------------------------------- Ziehung


def test_ziehung_ist_wiederholbar_ohne_zuruecklegen_und_in_eingabereihenfolge():
    names = [f"X-s{i}" for i in range(14)]
    a = ev.draw_subset(names, 5, 7)
    assert a == ev.draw_subset(names, 5, 7)
    assert len(a) == len(set(a)) == 5 and a == sorted(a, key=names.index)
    assert ev.draw_subset(names, 5, 8) != a
    assert ev.draw_subset(names, 14, 3) == names and ev.draw_subset(names, 0, 3) == []
    assert ev.draw_subset(names, 99, 3) == names


# ------------------------------------------------------------------------- Dünne Matrix gegen scipy


def test_csr_gegen_scipy():
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(3)
    a = rng.integers(-2, 3, (7, 9)).astype(float)
    c = Csr.from_dense(a)
    ref = sp.csr_matrix(a)
    assert np.array_equal(c.indptr, ref.indptr) and np.array_equal(c.indices, ref.indices) and np.array_equal(c.data, ref.data)
    x = rng.random(9)
    assert np.allclose(c @ x, ref @ x)
    v = Csr.vstack([c, Csr.from_dense(a[:2])])
    assert np.allclose(v.toarray(), sp.vstack([ref, sp.csr_matrix(a[:2])]).toarray())
    assert np.array_equal(v.indptr, sp.vstack([ref, sp.csr_matrix(a[:2])], format="csr").indptr)


def test_csr_aus_eintraegen_summiert_doppelte_und_sortiert_spalten():
    sp = pytest.importorskip("scipy.sparse")
    rows, cols, vals = [1, 0, 1, 1, 0], [2, 3, 2, 0, 1], [1.0, 2.0, 3.0, 4.0, 5.0]
    c = Csr.from_triplets(rows, cols, vals, (3, 4))
    ref = sp.csr_matrix((vals, (rows, cols)), shape=(3, 4))
    assert np.array_equal(c.toarray(), ref.toarray())
    assert np.array_equal(c.indices, ref.indices) and np.array_equal(c.indptr, ref.indptr)


# ------------------------------------------------------------------------- Erzeuger


def test_erzeuger_sind_wiederholbar_und_zufalls_seed_aendert_die_instanz():
    for spec in ("CFLP6x10", "GAP3x8", "MKP10x2", "CLSP3x5"):
        a, b, c = G.make_instance(spec, 3), G.make_instance(spec, 3), G.make_instance(spec, 4)
        assert np.array_equal(a.c, b.c) and np.array_equal(a.A.data, b.A.data) and np.array_equal(a.rhi, b.rhi)
        assert a.name == b.name == G.instance_name(spec, 3)
        assert not (np.array_equal(a.c, c.c) and np.array_equal(a.rhi, c.rhi))
    assert G.split_name("CFLP40x200-s21") == ("CFLP40x200", 21)
    with pytest.raises(ValueError):
        G.make_instance("ABC3x3", 1)


def test_erzeugergroessen():
    assert len(G.make_cflp(1, 40, 200).bin_idx) == 40 + 40 * 200
    assert len(G.make_gap(1, 10, 150).bin_idx) == 1500
    assert len(G.make_mkp(1, 100, 5).bin_idx) == 100
    m = G.make_clsp(1, 60, 24)
    assert len(m.bin_idx) == 60 * 24 and m.meta["ny"] == 60 * 24 and m.granularity == 0.0
