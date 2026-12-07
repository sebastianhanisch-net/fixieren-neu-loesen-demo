"""Das wachsende Beispiel der Seite: ein Rucksack mit 12 Gegenständen (4096 Belegungen, alle per Aufzählung prüfbar) und eine Standortplanung 3 × 4.

Beide zeigen, was „Festhalten und neu lösen“ im Kleinen tut und was es nicht kann:
* Fixieren (RINS-artig): festgehalten werden die Binären, in denen Inkumbent und Wurzel-LP übereinstimmen; das Teil-MIP kann das Optimum **treffen**,
  eine Verbesserung liefern und das Optimum doch **abschneiden**, oder **erschöpft** sein (kein besserer Wert).
* Zufälliges Fixieren gleicher Menge: Anteil der Mengen, die das Optimum frei lassen, = C(n−d, q)/C(n, q) bei eindeutigem Optimum (d = Abstand Inkumbent–Optimum).
* Local Branching: kleinstes k, bei dem die Kugel um den Inkumbenten das Optimum enthält, = Abstand d.

Die Daten sind erfunden (SplitMix64 mit festem Zufalls-Seed oder von Hand gesetzt). Der Rucksack wird maximiert."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

import fnl_highs as H
from fnl_fix import agreement, ball_size
from fnl_generate import _Strom
from fnl_model import Csr, Model

N_ITEMS = 12


def knapsack(seed: int):
    """Gewinne p, Gewichte w und Kapazität b: w_j = 5 bis 25, p_j = w_j + 0 bis 12, b = ⌊halbe Gewichtssumme⌋."""
    r = _Strom(seed)
    w = np.array([5 + r.randint(0, 20) for _ in range(N_ITEMS)])
    p = np.array([int(w[j]) + r.randint(0, 12) for j in range(N_ITEMS)])
    return p, w, int(0.5 * w.sum())


def dantzig(p, w, b):
    """LP-Lösung des Rucksacks (geschlossene Formel): nach p/w absteigend füllen, das kritische Teil bruchteilig."""
    order = np.argsort(-(p / w), kind="stable")
    x = np.zeros(len(p))
    rest = b
    for j in order:
        if w[j] <= rest:
            x[j] = 1.0
            rest -= w[j]
        else:
            x[j] = rest / w[j]
            break
    return x


def greedy_incumbent(p, w, b):
    """Inkumbent (bewusst schwach): nach Gewinn absteigend einpacken, was noch passt."""
    x = np.zeros(len(p), dtype=int)
    rest = b
    for j in np.argsort(-p, kind="stable"):
        if w[j] <= rest:
            x[j] = 1
            rest -= w[j]
    return x


@dataclass
class KnapsackCase:
    seed: int
    p: np.ndarray
    w: np.ndarray
    b: int
    opt: int                 # Optimum (Aufzählung aller 2^12 Belegungen)
    opt_masks: list          # alle Optimallösungen (Bitmasken)
    lp_x: np.ndarray
    lp_value: float
    inc_x: np.ndarray
    inc_value: int
    fixed: list              # festgehaltene Gegenstände (LP und Inkumbent stimmen überein)
    nb_value: int            # bester Wert in der Nachbarschaft des Festhaltens
    art: str                 # 'optimal' (Inkumbent schon optimal), 'trifft', 'schneidet ab', 'erschöpft'
    dist: int                # Abstand des Inkumbenten zur NÄCHSTEN Optimallösung
    n_opt: int               # Zahl der Optimallösungen

    def masks_and_values(self):
        return _all_solutions(self.p, self.w, self.b)


def _all_solutions(p, w, b):
    masks = np.arange(1 << N_ITEMS)
    bits = ((masks[:, None] >> np.arange(N_ITEMS)[None, :]) & 1).astype(int)
    feas = bits @ w <= b
    val = bits @ p
    return masks, bits, np.where(feas, val, -1)


def _popcount(a):
    a = np.asarray(a)
    out = np.zeros(a.shape, dtype=int)
    for i in range(N_ITEMS):
        out += (a >> i) & 1
    return out


def best_with(case_or_arrays, inv: int, fixed) -> int:
    """Bester zulässiger Gewinn unter allen Belegungen, die auf `fixed` mit dem Inkumbenten (Bitmaske `inv`) übereinstimmen."""
    masks, fv = case_or_arrays
    smask = sum(1 << j for j in fixed)
    return int(fv[((masks ^ inv) & smask) == 0].max())


def analyse_knapsack(seed: int) -> KnapsackCase:
    p, w, b = knapsack(seed)
    masks, _, fv = _all_solutions(p, w, b)
    opt = int(fv.max())
    opt_masks = [int(m) for m in np.flatnonzero(fv == opt)]
    xl, xh = dantzig(p, w, b), greedy_incumbent(p, w, b)
    zh = int(p @ xh)
    inv = int(sum(1 << j for j in range(N_ITEMS) if xh[j]))
    fixed = [j for j in range(N_ITEMS) if abs(xl[j] - xh[j]) < 1e-9]
    nb = best_with((masks, fv), inv, fixed)
    if zh >= opt:
        art = "optimal"
    elif nb == opt:
        art = "trifft"
    elif nb > zh:
        art = "schneidet ab"
    else:
        art = "erschöpft"
    dist = min(bin(inv ^ m).count("1") for m in opt_masks)
    return KnapsackCase(seed, p, w, b, opt, opt_masks, xl, float(p @ xl), xh, zh, fixed, nb, art, dist, len(opt_masks))


def random_fix_reach(case: KnapsackCase, q: int) -> tuple[int, int, int]:
    """Zufälliges Festhalten von q der 12 Gegenstände auf die Werte des Inkumbenten, alle C(12, q) Mengen durch Aufzählung:
    (Mengen, die das Optimum frei lassen, Mengen mit Verbesserung des Inkumbenten, alle Mengen)."""
    masks, _, fv = _all_solutions(case.p, case.w, case.b)
    inv = int(sum(1 << j for j in range(N_ITEMS) if case.inc_x[j]))
    n_opt = n_impr = n_all = 0
    for s in combinations(range(N_ITEMS), q):
        v = best_with((masks, fv), inv, s)
        n_all += 1
        n_opt += v == case.opt
        n_impr += v > case.inc_value
    return n_opt, n_impr, n_all


def lb_ball(case: KnapsackCase, k: int) -> tuple[int, int]:
    """Local Branching im Rucksack: (Belegungen in der Kugel vom Radius k um den Inkumbenten, bester Gewinn darin; −1 wenn keine zulässig)."""
    masks, _, fv = _all_solutions(case.p, case.w, case.b)
    inv = int(sum(1 << j for j in range(N_ITEMS) if case.inc_x[j]))
    dist = _popcount(masks ^ inv)
    sel = dist <= k
    return int(sel.sum()), int(fv[sel].max())


def reach_by_fixing(case: KnapsackCase) -> dict:
    """„Optimum noch erreichbar“ für beide Auswahlen bei gleicher Zahl q festgehaltener Gegenstände: RINS-artig (0 oder 1 Rucksack) und Zufall (Anteil der Mengen)."""
    q = len(case.fixed)
    n_opt, n_impr, n_all = random_fix_reach(case, q)
    return {"q": q, "rins_reaches": case.art == "trifft", "rand_sets_opt": n_opt, "rand_sets_impr": n_impr, "rand_sets": n_all}


# ---------------------------------------------------------------- Standortplanung 3 × 4 (von Hand gesetzt)

CF_DEMAND = np.array([4, 3, 5, 2])
CF_CAP = np.array([8, 7, 9])
CF_FIXED = np.array([10, 12, 9])
CF_SHIP = np.array([[2, 5, 4, 7], [6, 1, 3, 2], [4, 4, 1, 3]])
CF_F, CF_C = 3, 4


def cflp3x4_model() -> Model:
    """3 Standorte (offen/zu), 4 Kunden; Variablen: y_0..y_2, dann x_ij (i Standort, j Kunde) zeilenweise."""
    nf, nc = CF_F, CF_C
    nv = nf + nf * nc
    cost = np.concatenate([CF_FIXED, CF_SHIP.reshape(-1)]).astype(float)
    rows, lo, hi = [], [], []
    for j in range(nc):
        row = np.zeros(nv)
        for i in range(nf):
            row[nf + i * nc + j] = 1
        rows.append(row); lo.append(1.0); hi.append(1.0)
    for i in range(nf):
        row = np.zeros(nv)
        for j in range(nc):
            row[nf + i * nc + j] = CF_DEMAND[j]
        row[i] = -CF_CAP[i]
        rows.append(row); lo.append(-math.inf); hi.append(0.0)
    for i in range(nf):
        for j in range(nc):
            row = np.zeros(nv)
            row[nf + i * nc + j] = 1
            row[i] = -1
            rows.append(row); lo.append(-math.inf); hi.append(0.0)

    def checker(x):
        if np.max(np.abs(x - np.round(x))) > 1e-5:
            return False, math.inf
        y = np.round(x[:nf])
        xr = np.round(x[nf:]).reshape(nf, nc)
        if not np.all(xr.sum(axis=0) == 1) or np.any((xr * CF_DEMAND[None, :]).sum(axis=1) > CF_CAP * y):
            return False, math.inf
        return True, float((CF_FIXED * y).sum() + (CF_SHIP * xr).sum())

    return Model("CFLP3x4", cost, Csr.from_dense(np.array(rows)), np.array(lo), np.array(hi), np.zeros(nv), np.ones(nv), np.ones(nv),
                 np.arange(nv), 1.0, checker, {"type": "CFLP"})


def cflp3x4_enumerate(y_fixed=None):
    """Aufzählung aller 2³ Öffnungsmuster × 3⁴ Zuordnungen: (bester Wert, (Muster, Zuordnung)); `y_fixed`: Tupel mit None/0/1 je Standort."""
    best = (math.inf, None)
    for y in product((0, 1), repeat=CF_F):
        if y_fixed is not None and any(y_fixed[i] is not None and y[i] != y_fixed[i] for i in range(CF_F)):
            continue
        for a in product(range(CF_F), repeat=CF_C):
            if any(y[a[j]] == 0 for j in range(CF_C)):
                continue
            if any(sum(CF_DEMAND[j] for j in range(CF_C) if a[j] == i) > CF_CAP[i] for i in range(CF_F)):
                continue
            z = sum(CF_FIXED[i] * y[i] for i in range(CF_F)) + sum(CF_SHIP[a[j], j] for j in range(CF_C))
            if z < best[0]:
                best = (z, (y, a))
    return best


def cflp3x4_demo() -> dict:
    """Optimum (Aufzählung), Inkumbent (der mittlere der drei Standorte geschlossen), LP-Wert, Zahl festgehaltener Variablen und Wert des Teil-MIPs (Löser mit Warmstart)."""
    m = cflp3x4_model()
    zopt, _ = cflp3x4_enumerate()
    zinc, (yinc, ainc) = cflp3x4_enumerate(y_fixed=(None, 0, None))
    xinc = np.zeros(m.n)
    xinc[:CF_F] = yinc
    for j in range(CF_C):
        xinc[CF_F + ainc[j] * CF_C + j] = 1
    xlp, zlp, _, _ = H.lp_relaxation(m)
    agree = agreement(m, xlp, xinc)
    lb, ub = H.fixed_bounds(m, xinc, agree)
    sub = H.solve(m, 10.0, lb=lb, ub=ub, start=xinc, node_limit=None)
    return {"opt": float(zopt), "inc": float(zinc), "lp": zlp, "n_fixed": int(len(agree)), "n_bin": int(len(m.bin_idx)), "sub": sub.obj, "sub_proven": sub.proven,
            "cut_off": bool(sub.obj > zopt + 1e-9), "y_inc": tuple(int(v) for v in yinc)}


def ball_size_text(n: int, k: int) -> str:
    """Größe der Kugel als lesbare Zahl (große Werte als Zehnerpotenz)."""
    s = ball_size(n, k)
    return f"{s:,}".replace(",", ".") if s < 10 ** 9 else f"10^{math.log10(s):.1f}"
