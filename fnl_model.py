"""Das Modell als Daten: Zielfunktion, dünne Matrix, Zeilen- und Spaltengrenzen, Ganzzahligkeit und ein unabhängiger Prüfer.

Ein `Model` beschreibt  min c·x  mit  rlo ≤ A x ≤ rhi,  lb ≤ x ≤ ub,  x_j ganzzahlig, wo `integrality[j] = 1`.
Der Prüfer `checker(x)` arbeitet auf den Rohdaten der Aufgabe (Bedarf, Kapazität, Kosten), nicht auf der Matrix: Er rechnet die
Zulässigkeit nach der Definition der Aufgabe und summiert den Zielwert neu (DEMO-PLAYBOOK §1d: Ergebnis vor der Anzeige validieren).
Die Matrix ist eine kleine eigene CSR-Struktur (nur numpy): die Demo braucht kein scipy zur Laufzeit."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class Csr:
    """Dünne Matrix im Zeilenformat (CSR): `data`, `indices` (Spalten), `indptr` (Zeilenanfänge)."""

    def __init__(self, data, indices, indptr, shape):
        self.data = np.asarray(data, float)
        self.indices = np.asarray(indices, np.int32)
        self.indptr = np.asarray(indptr, np.int32)
        self.shape = (int(shape[0]), int(shape[1]))
        self._row_of = np.repeat(np.arange(self.shape[0]), np.diff(self.indptr))

    @classmethod
    def from_triplets(cls, rows, cols, vals, shape) -> "Csr":
        """Aus Einträgen (Zeile, Spalte, Wert); Spalten je Zeile aufsteigend, doppelte Einträge werden addiert (wie bei scipy)."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        vals = np.asarray(vals, float)
        order = np.lexsort((cols, rows))
        rows, cols, vals = rows[order], cols[order], vals[order]
        if len(rows):
            new = np.ones(len(rows), dtype=bool)
            new[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
            grp = np.cumsum(new) - 1
            vals = np.bincount(grp, weights=vals)
            rows, cols = rows[new], cols[new]
        indptr = np.zeros(shape[0] + 1, dtype=np.int64)
        np.add.at(indptr, rows + 1, 1)
        return cls(vals, cols, np.cumsum(indptr), shape)

    @classmethod
    def from_dense(cls, a) -> "Csr":
        a = np.asarray(a, float)
        r, c = np.nonzero(a)
        return cls.from_triplets(r, c, a[r, c], a.shape)

    def matvec(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        return np.bincount(self._row_of, weights=self.data * x[self.indices], minlength=self.shape[0])

    __matmul__ = matvec

    def toarray(self) -> np.ndarray:
        out = np.zeros(self.shape)
        np.add.at(out, (self._row_of, self.indices), self.data)
        return out

    @classmethod
    def vstack(cls, parts) -> "Csr":
        parts = list(parts)
        ptr = [0]
        for p in parts:
            off = ptr[-1]
            ptr.extend(int(v) + off for v in p.indptr[1:])
        return cls(np.concatenate([p.data for p in parts]), np.concatenate([p.indices for p in parts]), ptr,
                   (sum(p.shape[0] for p in parts), parts[0].shape[1]))


@dataclass
class Model:
    name: str
    c: np.ndarray
    A: Csr
    rlo: np.ndarray
    rhi: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    integrality: np.ndarray
    bin_idx: np.ndarray        # Indizes der binären Entscheidungsvariablen (nur sie werden fixiert)
    granularity: float         # kleinster Unterschied zweier Zielwerte bei ganzzahligen Kosten (0: stetig)
    checker: object = None     # x -> (zulässig, Zielwert); unabhängig von der Matrix
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.c)


def check(m: Model, x) -> tuple[bool, float]:
    """(zulässig, Zielwert) nach der Definition der Aufgabe; ohne Lösung (None) ist das Ergebnis (False, inf)."""
    if x is None:
        return False, math.inf
    return m.checker(np.asarray(x, float)) if m.checker else (True, float(m.c @ x))


def matrix_feasible(m: Model, x, tol: float = 1e-6) -> bool:
    """Zweite Zulässigkeitsprüfung gegen die Matrix (Zeilen, Spaltengrenzen, Ganzzahligkeit); Gegenprobe zum Prüfer auf den Rohdaten."""
    x = np.asarray(x, float)
    ax = m.A @ x
    if np.any(ax < m.rlo - tol) or np.any(ax > m.rhi + tol) or np.any(x < m.lb - tol) or np.any(x > m.ub + tol):
        return False
    isint = m.integrality > 0.5
    return not np.any(np.abs(x[isint] - np.round(x[isint])) > 1e-5)
