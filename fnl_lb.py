"""Local Branching (Fischetti, Lodi 2003) als Teil-MIP: eine Zeile „Hamming-Abstand der Binären zum Inkumbenten ≤ k“, Warmstart, ohne Verbesserungsbedingung.

Die Zeile ist für das Gesamtproblem ungültig: sie schneidet alles außerhalb der Kugel um den Inkumbenten ab. Ein Teil-MIP „optimal“ gilt nur in der Kugel.
Der Radius k wirkt über den Abstand d zur gefundenen Optimallösung: ist k < d, kann **diese** Optimallösung nicht im Teil-MIP liegen (bei mehreren
Optimallösungen kann eine andere näher liegen)."""

from __future__ import annotations

import math

import numpy as np

import fnl_highs as H
from fnl_fix import ball_size
from fnl_model import Csr, Model


def hamming_row(m: Model, xbar: np.ndarray):
    """Zeile r und Konstante c0 mit Hamming-Abstand der Binären zu xbar = r·x + c0 (für Binäre auf 0/1)."""
    r = np.zeros(m.n)
    c0 = 0.0
    for j in m.bin_idx:
        if xbar[j] > 0.5:
            r[j] = -1.0
            c0 += 1.0
        else:
            r[j] = 1.0
    return Csr.from_dense(r.reshape(1, -1)), c0


def hamming_distance(m: Model, x, y) -> int:
    """Hamming-Abstand der Binären zweier Lösungen (direkt gezählt, unabhängig von der Zeile)."""
    return int(sum(1 for j in m.bin_idx if round(float(x[j])) != round(float(y[j]))))


def local_branching_step(m: Model, xbar: np.ndarray, k: int, limit: float, seed: int = 0, warm: bool = True, node_limit: int | None = None) -> H.Sol:
    """Teil-MIP: Hamming-Abstand der Binären zu `xbar` ≤ k. Mit Warmstart `xbar` (im Teil-MIP zulässig: Abstand 0)."""
    row, const = hamming_row(m, xbar)
    return H.solve(m, limit, start=xbar if warm else None, seed=seed, extra_rows=[(row, -math.inf, k - const)], node_limit=node_limit)


def weak_incumbent(m: Model, seed: int = 0) -> H.Sol:
    """Schwacher Inkumbent, deterministisch: die erste zulässige Lösung, die der Löser findet (`mip_max_improving_sols = 1`); keine Wanduhr in der Entscheidung."""
    return H.solve(m, 60.0, seed=seed, extra_opts={"mip_max_improving_sols": 1})


def ball_info(m: Model, k: int) -> int:
    """Größe der Kugel (Zahl der Belegungen der Binären mit Abstand ≤ k), die meisten davon unzulässig."""
    return ball_size(len(m.bin_idx), k)
