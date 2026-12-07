"""Erfundene Beispielaufgaben aus der Logistik, erzeugt mit SplitMix64 (`fnl_rng.py`):

* CFLP  kapazitierte Standortplanung: Standorte öffnen (binär), Kunden genau einem offenen Standort zuordnen;
* GAP   verallgemeinerte Zuordnung: Aufträge auf Maschinen mit Kapazität;
* MKP   mehrdimensionaler Rucksack: Gegenstände in mehrere Kapazitätszeilen packen (Gewinn maximieren, intern als negativer Gewinn);
* CLSP  Losgrößenplanung mit Rüstkosten (Fix-and-Optimize).

Die Zufallsfolge ist je Zufalls-Seed fest; alle Zahlen sind erfunden (kein Kunde, kein echtes Netz). Ganzzahlige Kosten, so dass
Zielwerte der Familien CFLP, GAP und MKP ganzzahlig sind (Körnung 1)."""

from __future__ import annotations

import math

import numpy as np

from fnl_model import Csr, Model
from fnl_rng import SplitMix64


class _Strom:
    """SplitMix64 mit den beiden Zugriffen, die die Erzeuger brauchen (ganze Zahl im Bereich, Gleichverteilung)."""

    def __init__(self, seed: int):
        self.r = SplitMix64(seed)

    def uniform(self) -> float:
        return self.r.random()

    def randint(self, lo: int, hi: int) -> int:
        return lo + int(self.r.random() * (hi - lo + 1))

    def permutation(self, n: int) -> np.ndarray:
        return permutation(self.r, n)


def permutation(rng: SplitMix64, n: int) -> np.ndarray:
    """Zufällige Reihenfolge von 0..n-1 (Fisher-Yates mit dem Strom `rng`)."""
    a = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return np.array(a, dtype=int)


def make_gap(seed: int, m_agents: int, n_jobs: int, tight: float = 0.7) -> Model:
    rng = _Strom(seed)
    cost = np.array([[10 + rng.randint(0, 40) for _ in range(n_jobs)] for _ in range(m_agents)], dtype=float)
    use = np.array([[5 + rng.randint(0, 20) for _ in range(n_jobs)] for _ in range(m_agents)], dtype=float)
    cap = np.floor(tight * use.sum(axis=1) / m_agents)
    nv = m_agents * n_jobs
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for j in range(n_jobs):
        for i in range(m_agents):
            rows.append(r); cols.append(i * n_jobs + j); vals.append(1.0)
        lo.append(1.0); hi.append(1.0); r += 1
    for i in range(m_agents):
        for j in range(n_jobs):
            rows.append(r); cols.append(i * n_jobs + j); vals.append(use[i, j])
        lo.append(-math.inf); hi.append(cap[i]); r += 1
    A = Csr.from_triplets(rows, cols, vals, (r, nv))

    def checker(x):
        xr = np.round(x).reshape(m_agents, n_jobs)
        if np.max(np.abs(x - np.round(x))) > 1e-5:
            return False, math.inf
        if not np.all(xr.sum(axis=0) == 1):
            return False, math.inf
        if np.any((use * xr).sum(axis=1) > cap + 1e-9):
            return False, math.inf
        return True, float((cost * xr).sum())

    return Model(f"GAP{m_agents}x{n_jobs}-s{seed}", cost.reshape(-1), A, np.array(lo), np.array(hi),
                 np.zeros(nv), np.ones(nv), np.ones(nv), np.arange(nv), 1.0, checker,
                 {"type": "GAP", "cost": cost, "use": use, "cap": cap})


def make_cflp(seed: int, m_fac: int, n_cus: int, ratio: float = 3.0) -> Model:
    rng = _Strom(seed)
    d = np.array([5 + rng.randint(0, 30) for _ in range(n_cus)], dtype=float)
    raw = np.array([10 + rng.randint(0, 150) for _ in range(m_fac)], dtype=float)
    s = np.ceil(raw * ratio * d.sum() / raw.sum())
    fx = np.array([rng.randint(0, 90) + rng.randint(100, 110) * math.sqrt(s[i]) for i in range(m_fac)])
    fx = np.round(fx * 10)
    fp = np.array([[rng.uniform(), rng.uniform()] for _ in range(m_fac)])
    cp = np.array([[rng.uniform(), rng.uniform()] for _ in range(n_cus)])
    dist = np.sqrt(((fp[:, None, :] - cp[None, :, :]) ** 2).sum(axis=2))
    cc = np.round(dist * d[None, :] * 10)
    nv = m_fac + m_fac * n_cus

    def xi(i, j):
        return m_fac + i * n_cus + j

    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for j in range(n_cus):
        for i in range(m_fac):
            rows.append(r); cols.append(xi(i, j)); vals.append(1.0)
        lo.append(1.0); hi.append(1.0); r += 1
    for i in range(m_fac):
        for j in range(n_cus):
            rows.append(r); cols.append(xi(i, j)); vals.append(d[j])
        rows.append(r); cols.append(i); vals.append(-s[i])
        lo.append(-math.inf); hi.append(0.0); r += 1
    for i in range(m_fac):
        for j in range(n_cus):
            rows.append(r); cols.append(xi(i, j)); vals.append(1.0)
            rows.append(r); cols.append(i); vals.append(-1.0)
            lo.append(-math.inf); hi.append(0.0); r += 1
    A = Csr.from_triplets(rows, cols, vals, (r, nv))
    c = np.concatenate([fx, cc.reshape(-1)])

    def checker(x):
        if np.max(np.abs(x - np.round(x))) > 1e-5:
            return False, math.inf
        y = np.round(x[:m_fac])
        xr = np.round(x[m_fac:]).reshape(m_fac, n_cus)
        if not np.all(xr.sum(axis=0) == 1):
            return False, math.inf
        if np.any((xr * d[None, :]).sum(axis=1) > s * y + 1e-9):
            return False, math.inf
        return True, float((fx * y).sum() + (cc * xr).sum())

    return Model(f"CFLP{m_fac}x{n_cus}-s{seed}", c, A, np.array(lo), np.array(hi), np.zeros(nv), np.ones(nv),
                 np.ones(nv), np.arange(nv), 1.0, checker,
                 {"type": "CFLP", "demand": d, "cap": s, "fixed": fx, "ship": cc, "n_fac": m_fac, "n_cus": n_cus})


def make_mkp(seed: int, n_items: int, m_rows: int, tight: float = 0.5) -> Model:
    rng = _Strom(seed)
    a = np.array([[rng.randint(0, 999) for _ in range(n_items)] for _ in range(m_rows)], dtype=float)
    b = np.floor(tight * a.sum(axis=1))
    p = np.array([round(a[:, j].sum() / m_rows + 500 * rng.uniform()) for j in range(n_items)], dtype=float)
    A = Csr.from_dense(a)

    def checker(x):
        if np.max(np.abs(x - np.round(x))) > 1e-5:
            return False, math.inf
        xr = np.round(x)
        if np.any(a @ xr > b + 1e-9):
            return False, math.inf
        return True, float(-(p * xr).sum())

    return Model(f"MKP{n_items}x{m_rows}-s{seed}", -p, A, np.full(m_rows, -math.inf), b, np.zeros(n_items),
                 np.ones(n_items), np.ones(n_items), np.arange(n_items), 1.0, checker, {"type": "MKP", "a": a, "b": b, "p": p})


def make_clsp(seed: int, n_items: int, n_per: int, load: float = 0.92) -> Model:
    rng = _Strom(seed)
    T = n_per
    d = np.array([[rng.randint(0, 100) if rng.uniform() > 0.2 else 0 for _ in range(T)] for _ in range(n_items)], dtype=float)
    a = np.ones(n_items)
    stime = np.array([10 + rng.randint(0, 20) for _ in range(n_items)], dtype=float)
    scost = np.array([100 + rng.randint(0, 300) for _ in range(n_items)], dtype=float)
    hcost = np.array([1 + rng.randint(0, 4) for _ in range(n_items)], dtype=float)
    cum = np.cumsum(d.sum(axis=0)) / (np.arange(T) + 1)
    need = cum.max() + 0.5 * stime.sum()
    C = np.full(T, math.ceil(need / load))
    ny = n_items * T

    def yi(i, t):
        return i * T + t

    def xi(i, t):
        return ny + i * T + t

    def si(i, t):
        return 2 * ny + i * T + t

    nv = 3 * ny
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for i in range(n_items):
        for t in range(T):
            if t > 0:
                rows.append(r); cols.append(si(i, t - 1)); vals.append(1.0)
            rows.append(r); cols.append(xi(i, t)); vals.append(1.0)
            rows.append(r); cols.append(si(i, t)); vals.append(-1.0)
            lo.append(d[i, t]); hi.append(d[i, t]); r += 1
    for i in range(n_items):
        for t in range(T):
            M = min(d[i, t:].sum(), C[t] - stime[i])
            rows.append(r); cols.append(xi(i, t)); vals.append(1.0)
            rows.append(r); cols.append(yi(i, t)); vals.append(-max(M, 0.0))
            lo.append(-math.inf); hi.append(0.0); r += 1
    for t in range(T):
        for i in range(n_items):
            rows.append(r); cols.append(xi(i, t)); vals.append(a[i])
            rows.append(r); cols.append(yi(i, t)); vals.append(stime[i])
        lo.append(-math.inf); hi.append(C[t]); r += 1
    A = Csr.from_triplets(rows, cols, vals, (r, nv))
    c = np.zeros(nv)
    for i in range(n_items):
        for t in range(T):
            c[yi(i, t)] = scost[i]
            c[si(i, t)] = hcost[i]
    lb = np.zeros(nv)
    ub = np.concatenate([np.ones(ny), np.full(2 * ny, 1e6)])
    integ = np.concatenate([np.ones(ny), np.zeros(2 * ny)])

    def checker(x):
        y = x[:ny].reshape(n_items, T)
        if np.max(np.abs(y - np.round(y))) > 1e-5:
            return False, math.inf
        y = np.round(y)
        q = x[ny:2 * ny].reshape(n_items, T)
        s = x[2 * ny:].reshape(n_items, T)
        if q.min() < -1e-6 or s.min() < -1e-6:
            return False, math.inf
        prev = np.concatenate([np.zeros((n_items, 1)), s[:, :-1]], axis=1)
        if np.max(np.abs(prev + q - s - d)) > 1e-5:
            return False, math.inf
        if np.any((y < 0.5) & (q > 1e-6)):
            return False, math.inf
        if np.any((a[:, None] * q + stime[:, None] * y).sum(axis=0) > C + 1e-5):
            return False, math.inf
        return True, float((scost[:, None] * y).sum() + (hcost[:, None] * s).sum())

    return Model(f"CLSP{n_items}x{T}-s{seed}", c, A, np.array(lo), np.array(hi), lb, ub, integ, np.arange(ny),
                 0.0, checker, {"type": "CLSP", "n_items": n_items, "T": T, "ny": ny, "demand": d, "stime": stime, "scost": scost,
                                "hcost": hcost, "cap": C})


def make_instance(spec: str, seed: int) -> Model:
    """spec: 'CFLP40x200', 'GAP10x150', 'MKP100x5', 'CLSP60x24' (Familie, Größe)."""
    kind = spec.rstrip("0123456789x")
    a, b = spec[len(kind):].split("x")
    a, b = int(a), int(b)
    if kind == "CFLP":
        return make_cflp(seed, a, b)
    if kind == "GAP":
        return make_gap(seed, a, b)
    if kind == "MKP":
        return make_mkp(seed, a, b)
    if kind == "CLSP":
        return make_clsp(seed, a, b)
    raise ValueError(f"unbekannte Familie: {spec}")


def instance_name(spec: str, seed: int) -> str:
    """Name wie `Model.name`, ohne das Modell zu bauen: 'CFLP40x200-s21'."""
    return f"{spec}-s{seed}"


def split_name(name: str) -> tuple[str, int]:
    """'CFLP40x200-s21' -> ('CFLP40x200', 21)."""
    spec, _, s = name.rpartition("-s")
    return spec, int(s)
