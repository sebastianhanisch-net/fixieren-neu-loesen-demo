"""Fix-and-Optimize (Idee nach Helber, Sahling; w = 4 mit Schritt 2 entspricht ihrer ressourcenorientierten Zerlegung bei einer Maschine, w = 6 ist eigene Festlegung) für die Losgrößenplanung (CLSP): ein Zeitfenster aus w Perioden gleitet über den Horizont (Schritt w/2),
die Rüst-Binären außerhalb des Fensters sind auf den Inkumbenten fixiert, die stetigen Variablen bleiben frei; jedes Fenster ist ein Teil-MIP mit Warmstart.

Gezählt wird, ob das Budget für **mindestens einen vollständigen Durchgang** reicht (alle Fenster der Folge einmal bearbeitet); ein erster Test mit 10 s
Gesamtzeit lief in jeden Zeitablauf und war ein Budgetbefund, kein Nullbefund. Endet ein Durchgang ohne Verbesserung, und alle Fenster wurden bewiesen,
steht der Lauf in einem **lokalen Optimum bezüglich der Fenster**: mehr Zeit hilft dort nicht."""

from __future__ import annotations

import time

import numpy as np

import fnl_highs as H
from fnl_fix import Run, _take
from fnl_model import Model

FA, SUB = 0.2, 0.1     # Vorlauf 20 % der Zeit, Teil-MIP-Grenze 10 % je Fenster (bei T = 60 s: 12 s und 6 s)


def window_starts(n_per: int, w: int) -> list[int]:
    """Anfangsperioden der Fenster: Schritt w/2, das letzte Fenster reicht bis zum Horizontende."""
    step = max(1, w // 2)
    starts = list(range(0, max(1, n_per - w + 1), step))
    if starts[-1] + w < n_per:
        starts.append(n_per - w)
    return starts


def fix_and_optimize(m: Model, T: float, w: int = 6, fa: float = FA, sub: float = SUB, seed: int = 0) -> Run:
    """Fix-and-Optimize mit Zählern: Fenster, vollständige Durchgänge, Durchgänge mit nur bewiesenen Fenstern (`extra`)."""
    t0 = time.perf_counter()
    r = Run()
    n_items, tn, ny = m.meta["n_items"], m.meta["T"], m.meta["ny"]
    A = H.solve(m, fa * T, seed=seed)
    _take(r, A, True)
    zero = {"windows": 0, "passes": 0, "passes_exh": 0, "per_pass": len(window_starts(tn, w)), "w": w}
    if not A.feasible or A.proven:
        r.extra.update(zero)
        if A.feasible:
            r.obj, r.x, r.proven, r.first_obj = A.obj, A.x, True, A.obj
        r.seconds = time.perf_counter() - t0
        r.note = "Vorlauf bewies" if A.feasible else "kein Inkumbent im Vorlauf"
        return r
    xinc, zinc = A.x, A.obj
    r.first_obj = zinc
    ids = np.arange(ny).reshape(n_items, tn)
    starts = window_starts(tn, w)
    windows = passes = passes_exh = 0
    improved_pass, stop = True, False
    while improved_pass and not stop:
        improved_pass, done_all, all_opt = False, True, True
        for s0 in starts:
            rem = T - (time.perf_counter() - t0)
            if rem < 0.3:
                done_all, stop = False, True
                break
            free = ids[:, s0:s0 + w].reshape(-1)
            fix_idx = np.setdiff1d(m.bin_idx, free)
            lb, ub = H.fixed_bounds(m, xinc, fix_idx)
            S = H.solve(m, min(rem, sub * T), lb=lb, ub=ub, start=xinc, seed=seed + 7 * (r.n_sub + 1))
            r.n_sub += 1
            windows += 1
            _take(r, S)
            if S.proven:
                r.n_exhausted += 1
            else:
                all_opt = False
                r.n_timeout += 1
            if S.feasible and S.obj < zinc - 1e-6 * abs(zinc):
                xinc, zinc = S.x, S.obj
                r.n_improve += 1
                improved_pass = True
        if done_all:
            passes += 1
            if all_opt:
                passes_exh += 1
    r.x, r.obj = xinc, zinc
    r.seconds = time.perf_counter() - t0
    r.extra.update({"windows": windows, "passes": passes, "passes_exh": passes_exh, "per_pass": len(starts), "w": w})
    r.note = ("lokales Optimum bezüglich der Fenster" if (not improved_pass and passes_exh > 0)
              else ("Zeit abgelaufen" if stop else "Durchgang ohne Verbesserung"))
    return r
