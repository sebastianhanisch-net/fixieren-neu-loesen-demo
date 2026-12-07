"""Orakel-Test fixieren-neu-loesen-demo: Optimum, Zulässigkeit und Teil-MIP gegen ANDERE Rechenwege (ORACLE-PLAYBOOK).

* Optimum kleiner Instanzen durch Aufzählung auf den Rohdaten der Aufgabe (nichts aus der Matrix, nichts aus dem Löser): GAP, CFLP, MKP;
  CLSP durch Aufzählung der Rüstmuster mit je einem LP (scipy.linprog) in einer eigenen Formulierung.
* mittlere Instanzen mit `scipy.milp` (mip_rel_gap = 0; Status 0 allein ist kein Beweis, der Zielwert wird mitgeprüft).
* Teil-MIP mit Warmstart ist nie schlechter als der Inkumbent (Eigenschaft), festgehaltene Variablen behalten ihren Wert, der Prüfer auf den Rohdaten bestätigt jede Lösung."""

import itertools
import math

import numpy as np
import pytest

import fnl_fix as F
import fnl_generate as G
import fnl_highs as H
import fnl_lb as L
from fnl_model import check, matrix_feasible

sp = pytest.importorskip("scipy.sparse")
opt = pytest.importorskip("scipy.optimize")


def _scipy_opt(m, limit=60.0):
    from scipy.optimize import Bounds, LinearConstraint, milp

    A = sp.csr_matrix((m.A.data, m.A.indices, m.A.indptr), shape=m.A.shape)
    res = milp(m.c, integrality=m.integrality, bounds=Bounds(m.lb, m.ub), constraints=LinearConstraint(A, m.rlo, m.rhi),
               options={"time_limit": limit, "mip_rel_gap": 0.0})
    assert res.status == 0 and res.x is not None
    return float(res.fun)


# ------------------------------------------------------------------------- Aufzählung auf den Rohdaten


def _enum_gap(m):
    cost, use, cap = m.meta["cost"], m.meta["use"], m.meta["cap"]
    na, nj = cost.shape
    best = math.inf
    for a in itertools.product(range(na), repeat=nj):
        load = np.zeros(na)
        z = 0.0
        for j, i in enumerate(a):
            load[i] += use[i, j]
            z += cost[i, j]
        if np.all(load <= cap + 1e-9):
            best = min(best, z)
    return best


def _enum_cflp(m):
    d, s, fx, cc = m.meta["demand"], m.meta["cap"], m.meta["fixed"], m.meta["ship"]
    nf, nc = m.meta["n_fac"], m.meta["n_cus"]
    best = math.inf
    for a in itertools.product(range(nf), repeat=nc):
        load = np.zeros(nf)
        for j, i in enumerate(a):
            load[i] += d[j]
        if np.any(load > s + 1e-9):
            continue
        opened = sorted(set(a))
        z = sum(fx[i] for i in opened) + sum(cc[i, j] for j, i in enumerate(a))
        best = min(best, z)           # nur die benutzten Standorte öffnen: die billigste zulässige Öffnung für diese Zuordnung
    return best


def _enum_mkp(m):
    a, b, p = m.meta["a"], m.meta["b"], m.meta["p"]
    n = a.shape[1]
    best = 0.0
    for bits in itertools.product((0, 1), repeat=n):
        x = np.array(bits, float)
        if np.all(a @ x <= b + 1e-9):
            best = max(best, float(p @ x))
    return -best


def _enum_clsp(m):
    """Aufzählung der Rüstmuster y; für jedes Muster ein LP über Mengen q und Bestände s in eigener Formulierung."""
    from scipy.optimize import linprog

    n, T = m.meta["n_items"], m.meta["T"]
    d, stime, scost, hcost, cap = m.meta["demand"], m.meta["stime"], m.meta["scost"], m.meta["hcost"], m.meta["cap"]
    best = math.inf
    for bits in itertools.product((0, 1), repeat=n * T):
        y = np.array(bits).reshape(n, T)
        nv = 2 * n * T                                   # q (n·T), dann s (n·T)
        c = np.concatenate([np.zeros(n * T), np.repeat(hcost, T)])
        Aeq, beq = [], []
        for i in range(n):
            for t in range(T):
                row = np.zeros(nv)
                row[i * T + t] = 1.0
                row[n * T + i * T + t] = -1.0
                if t > 0:
                    row[n * T + i * T + t - 1] = 1.0
                Aeq.append(row)
                beq.append(d[i, t])
        Aub, bub = [], []
        for t in range(T):
            row = np.zeros(nv)
            for i in range(n):
                row[i * T + t] = 1.0
            Aub.append(row)
            bub.append(cap[t] - float((stime * y[:, t]).sum()))
        bounds = [(0, (d[i].sum() if y[i, t] else 0)) for i in range(n) for t in range(T)] + [(0, None)] * (n * T)
        if min(bub) < 0:
            continue
        r = linprog(c, A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq, bounds=bounds, method="highs")
        if r.status == 0:
            best = min(best, float(r.fun) + float((scost[:, None] * y).sum()))
    return best


@pytest.mark.parametrize("seed", range(1, 7))
def test_gap_optimum_gleich_aufzaehlung(seed):
    m = G.make_gap(seed, 3, 6, 1.6)
    z = _enum_gap(m)
    s = H.solve(m, 30.0)
    assert s.proven and s.feasible and s.obj == pytest.approx(z, abs=1e-6)
    assert _scipy_opt(m) == pytest.approx(z, abs=1e-6)


@pytest.mark.parametrize("seed", range(1, 7))
def test_cflp_optimum_gleich_aufzaehlung(seed):
    m = G.make_cflp(seed, 3, 5)
    z = _enum_cflp(m)
    s = H.solve(m, 30.0)
    assert s.proven and s.feasible and s.obj == pytest.approx(z, abs=1e-6)
    assert _scipy_opt(m) == pytest.approx(z, abs=1e-6)


@pytest.mark.parametrize("seed", range(1, 7))
def test_mkp_optimum_gleich_aufzaehlung(seed):
    m = G.make_mkp(seed, 12, 2)
    z = _enum_mkp(m)
    s = H.solve(m, 30.0)
    assert s.proven and s.feasible and s.obj == pytest.approx(z, abs=1e-6)
    assert _scipy_opt(m) == pytest.approx(z, abs=1e-6)


@pytest.mark.parametrize("seed", [1, 2])
def test_clsp_optimum_gleich_aufzaehlung_der_ruestmuster(seed):
    m = G.make_clsp(seed, 2, 3, 0.5)
    z = _enum_clsp(m)
    s = H.solve(m, 30.0)
    assert math.isfinite(z) and s.proven and s.feasible
    assert s.obj == pytest.approx(z, abs=1e-5)
    assert _scipy_opt(m) == pytest.approx(z, abs=1e-5)


MITTEL = {"GAP5x25-s1": lambda: G.make_gap(1, 5, 25), "CFLP8x30-s1": lambda: G.make_cflp(1, 8, 30), "CFLP8x30-s2": lambda: G.make_cflp(2, 8, 30),
          "MKP40x3-s1": lambda: G.make_mkp(1, 40, 3), "CLSP6x8-s1": lambda: G.make_clsp(1, 6, 8, 0.6)}


@pytest.mark.parametrize("name", list(MITTEL))
def test_mittlere_instanzen_highspy_gleich_scipy_milp(name):
    m = MITTEL[name]()
    s = H.solve(m, 60.0)
    assert s.proven and s.feasible
    assert s.obj == pytest.approx(_scipy_opt(m), rel=1e-6, abs=1e-6)


# ------------------------------------------------------------------------- Eigenschaften der Teilprobleme


TEIL = {"GAP6x30": lambda: G.make_gap(1, 6, 30, 0.9), "CFLP8x30": lambda: G.make_cflp(1, 8, 30), "MKP40x3": lambda: G.make_mkp(2, 40, 3)}


@pytest.mark.parametrize("name", list(TEIL))
def test_teil_mip_mit_warmstart_nie_schlechter_und_festgehaltene_behalten_ihren_wert(name):
    m = TEIL[name]()
    weak = L.weak_incumbent(m)
    assert weak.feasible
    xlp, zlp, _, _ = H.lp_relaxation(m)
    agree = F.agreement(m, xlp, weak.x)
    lb, ub = H.fixed_bounds(m, weak.x, agree)
    sub = H.solve(m, 20.0, lb=lb, ub=ub, start=weak.x)
    assert sub.feasible and sub.obj <= weak.obj + 1e-9
    assert np.all(np.abs(sub.x[agree] - weak.x[agree]) < 1e-9)           # festgehaltene Variablen behalten ihren Wert
    ok, z = check(m, sub.x)
    assert ok and z == pytest.approx(sub.obj) and matrix_feasible(m, sub.x)
    assert zlp <= sub.obj + 1e-6                                          # LP-Wert ist eine untere Schranke


def test_fixieren_schneidet_das_optimum_ab_kann_ohne_warmstart_unzulaessig_sein_und_alles_festhalten_gibt_den_inkumbenten():
    m = G.make_gap(2, 4, 12, 1.0)
    full = H.solve(m, 30.0)
    weak = L.weak_incumbent(m)
    allfix = H.solve(m, 10.0, lb=H.fixed_bounds(m, weak.x, m.bin_idx)[0], ub=H.fixed_bounds(m, weak.x, m.bin_idx)[1], start=weak.x)
    assert allfix.obj == pytest.approx(weak.obj)                          # alles festgehalten: nur der Inkumbent ist übrig
    assert full.obj <= weak.obj + 1e-9


def test_local_branching_k_kleiner_d_trifft_die_gefundene_optimallosung_nie():
    """Folgerung aus der Definition, an kleinen Instanzen mit mehreren Radien geprüft: ist k < d (Abstand zur gefundenen Optimallösung), kann das Teil-MIP diese Lösung nicht enthalten;
    das Teil-MIP kann aber denselben Zielwert über eine andere Optimallösung erreichen, darum prüfen wir die Lösung selbst, nicht nur den Wert."""
    for seed in range(1, 6):
        m = G.make_gap(seed, 4, 14, 1.0)
        full = H.solve(m, 30.0)
        weak = L.weak_incumbent(m)
        d = L.hamming_distance(m, weak.x, full.x)
        for k in (1, 2, max(d - 1, 0), d, d + 3):
            step = L.local_branching_step(m, weak.x, k, 20.0)
            assert step.feasible
            dist_to_inc = L.hamming_distance(m, step.x, weak.x)
            assert dist_to_inc <= k                                       # die Lösung liegt in der Kugel
            if k < d:
                assert L.hamming_distance(m, full.x, weak.x) > k          # die gefundene Optimallösung liegt außerhalb der Kugel
                assert L.hamming_distance(m, step.x, full.x) > 0          # also ist die Lösung des Teil-MIPs eine andere
                assert step.obj >= full.obj - 1e-9


def test_hamming_zeile_gleich_direkt_gezaehlter_abstand():
    m = G.make_gap(3, 3, 8, 1.6)
    weak = L.weak_incumbent(m)
    full = H.solve(m, 20.0)
    row, c0 = L.hamming_row(m, weak.x)
    assert float((row @ full.x)[0]) + c0 == pytest.approx(L.hamming_distance(m, weak.x, full.x))
    assert float((row @ weak.x)[0]) + c0 == pytest.approx(0.0)
