"""Festhalten und neu lösen: der Löser allein, der Löser allein mit Warmstart, Fixieren (heuristisch, RINS-artig) und Fixieren zufälliger Menge.

Begriffe (die Namen sind Fallen, darum hier einmal festgelegt):
* **Fixieren (heuristisch, RINS-artig)** nach Danna, Rothberg, Le Pape (2005): Binäre, in denen der Inkumbent (beste bekannte zulässige Lösung)
  und die Wurzel-LP übereinstimmen, werden zuerst auf ihren Wert im Inkumbenten festgehalten (Übereinstimmung einmal nach dem Vorlauf bestimmt; die Quote
  kann mehr verlangen); der Rest bleibt als Teil-MIP. Abweichungen von RINS: nur Wurzel-LP, kein Cutoff, eigene Quotenregel, äußere Schleife. Das kann das Optimum abschneiden:
  es ist eine Heuristik, ein „optimal“ des Teil-MIPs gilt nur im Teilraum. Die **Fixierung (exakt, mit Cutoff)** nach reduzierten Kosten ist etwas
  anderes und steht nicht in dieser Demo.
* **Zufälliges Fixieren:** dieselbe Zahl Binärer, zufällig gewählt, auf die Werte des Inkumbenten.
* **Löser allein** gibt es in zwei Zeilen: `alone` ohne Warmstart über die volle Zeit und `alone_ws` mit Warmstart (Vorlauf, dann Neustart mit
  `setSolution`, dieselbe Startlösung wie beim Fixieren). Dazu `alone` mit `mip_heuristic_effort = 0,5`.

Zwei Fassungen der Schleife: die **Zeit-Fassung** (Zeitgrenzen, wie sie die App zeigt) und die **zählende Fassung** (`fixing_count`: Knotengrenzen,
feste Zahl Teil-MIPs, keine Wanduhr in einer Entscheidung); nur die zählende ist wiederholbar."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

import fnl_highs as H
from fnl_generate import permutation
from fnl_model import Model
from fnl_rng import SplitMix64

STD_FA, STD_SUB = 0.3, 0.2       # Standardfassung: Vorlaufanteil, Teil-MIP-Zeitanteil
SHRINK, GROW, GROW_ADD = 0.8, 1.2, 0.02   # Fixierquote: Teil-MIP bewiesen · 0,8; Zeitablauf · 1,2 + 0,02
MAX_PHI = 0.995


@dataclass
class Run:
    obj: float = math.inf
    x: np.ndarray | None = None
    seconds: float = 0.0
    proven: bool = False        # nur wahr, wenn ein Lauf über das GANZE Modell „optimal“ meldete
    dual: float = -math.inf     # untere Schranke aus Läufen über das Gesamtmodell (nie aus Teil-MIPs)
    n_sub: int = 0
    n_improve: int = 0
    n_exhausted: int = 0        # Teil-MIP bewiesen (ohne Verbesserung)
    n_timeout: int = 0          # Teil-MIP mit Zeit- oder Knotengrenze ohne Verbesserung
    nodes: int = 0
    iters: int = 0
    first_obj: float = math.inf  # Wert des Inkumbenten nach dem Vorlauf
    note: str = ""
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        def f(v):
            return v if math.isfinite(v) else None

        return {"obj": f(self.obj), "seconds": round(self.seconds, 3), "proven": self.proven, "dual": f(self.dual), "n_sub": self.n_sub,
                "n_improve": self.n_improve, "n_exhausted": self.n_exhausted, "n_timeout": self.n_timeout, "nodes": self.nodes,
                "iters": self.iters, "first_obj": f(self.first_obj), "note": self.note, **self.extra}


def _take(run: Run, s: H.Sol, full_model: bool = False) -> None:
    run.nodes += s.nodes
    run.iters += s.lp_iters
    if full_model:
        run.dual = max(run.dual, s.dual)


def alone(m: Model, T: float, seed: int = 0, effort: float | None = None) -> Run:
    """Der Löser allein, ohne Warmstart, volle Zeit T (`effort`: `mip_heuristic_effort`, Standard des Lösers 0,05)."""
    r = Run()
    s = H.solve(m, T, seed=seed, effort=effort)
    _take(r, s, True)
    if s.feasible:
        r.obj, r.x, r.first_obj = s.obj, s.x, s.obj
    r.proven = s.proven
    r.seconds = s.seconds
    r.note = s.status
    return r


def alone_ws(m: Model, T: float, seed: int = 0, fa: float = STD_FA) -> Run:
    """Der Löser allein mit denselben Hilfen wie das Fixieren: Vorlauf fa·T, dann Neustart mit Warmstart aus dem Inkumbenten für die Restzeit."""
    t0 = time.perf_counter()
    r = Run()
    A = H.solve(m, fa * T, seed=seed)
    _take(r, A, True)
    if A.feasible:
        r.obj, r.x, r.first_obj = A.obj, A.x, A.obj
        if A.proven:
            r.proven, r.seconds, r.note = True, time.perf_counter() - t0, "Vorlauf bewies"
            return r
    rem = T - (time.perf_counter() - t0)
    B = H.solve(m, max(rem, 0.1), start=A.x if A.feasible else None, seed=seed + 1)
    _take(r, B, True)
    if B.feasible and B.obj < r.obj:
        r.obj, r.x = B.obj, B.x
    r.proven = B.proven
    r.seconds = time.perf_counter() - t0
    r.note = B.status
    return r


def agreement(m: Model, xlp: np.ndarray, xinc: np.ndarray) -> np.ndarray:
    """Indizes der Binären, in denen Wurzel-LP und Inkumbent übereinstimmen (RINS-Menge)."""
    return np.array([j for j in m.bin_idx if abs(xlp[j] - xinc[j]) < 1e-6], dtype=int)


def fix_order(mode: str, m: Model, agree: np.ndarray, rng: SplitMix64) -> np.ndarray:
    """Reihenfolge, in der Binäre festgehalten werden: 'rins' zuerst die Übereinstimmenden (gemischt), dann der Rest (gemischt);
    'rand' alle Binären in zufälliger Reihenfolge."""
    if mode == "rins":
        other = np.setdiff1d(m.bin_idx, agree)
        return np.concatenate([agree[permutation(rng, len(agree))], other[permutation(rng, len(other))]])
    if mode == "rand":
        return m.bin_idx[permutation(rng, len(m.bin_idx))]
    raise ValueError(mode)


def _abs_gap(m: Model):
    return 0.99 * m.granularity if m.granularity > 0 else None


def _improves(m: Model, z: float, zinc: float) -> bool:
    return z < zinc - (0.5 * m.granularity if m.granularity > 0 else 1e-9)


def _adapt(phi: float, improved: bool, proven: bool) -> tuple[float, str]:
    """Quote φ nach einem Teil-MIP: bewiesen ohne Verbesserung → ·0,8 („erschöpft“); Zeitablauf ohne Verbesserung → ·1,2 + 0,02; bei Verbesserung bleibt φ."""
    if improved:
        return max(phi, 0.01), "improve"
    if proven:
        return max(phi * SHRINK, 0.01), "exhausted"
    return max(min(MAX_PHI, phi * GROW + GROW_ADD), 0.01), "timeout"


def fixing(m: Model, T: float, mode: str = "rins", fa: float = STD_FA, sub: float = STD_SUB, seed: int = 0) -> Run:
    """Zeit-Fassung: Vorlauf (Löser allein, Zeit fa·T) liefert den Inkumbenten; Wurzel-LP; dann Teil-MIPs (Zeitgrenze sub·T, Warmstart aus dem
    Inkumbenten, Rest fixiert), bis die Zeit T aufgebraucht ist. `mode`: 'rins' oder 'rand' (gleiche Startquote, zufällig gewählt; die Quote wird danach getrennt angepasst)."""
    t0 = time.perf_counter()
    rng = SplitMix64(1000 + seed)
    r = Run()
    A = H.solve(m, fa * T, seed=seed)
    _take(r, A, True)
    if A.proven:
        r.obj, r.x, r.first_obj, r.proven = A.obj, A.x, A.obj, True
        r.seconds, r.note = time.perf_counter() - t0, "Vorlauf bewies"
        return r
    if not A.feasible:
        B = H.solve(m, max(T - (time.perf_counter() - t0), 0.1), seed=seed + 1)
        _take(r, B, True)
        if B.feasible:
            r.obj, r.x = B.obj, B.x
        r.proven = B.proven
        r.seconds, r.note = time.perf_counter() - t0, "kein Inkumbent im Vorlauf"
        return r
    xinc, zinc = A.x, A.obj
    r.first_obj = zinc
    xlp, _, _, itlp = H.lp_relaxation(m, seed)
    r.iters += itlp
    nb = len(m.bin_idx)
    agree = agreement(m, xlp, xinc)
    phi = len(agree) / nb
    r.extra["phi_start"] = round(phi, 4)
    while True:
        rem = T - (time.perf_counter() - t0)
        if rem < 0.25:
            break
        nfix = int(round(min(MAX_PHI, max(phi, 0.0)) * nb))
        fix_idx = fix_order(mode, m, agree, rng)[:nfix]
        lb, ub = H.fixed_bounds(m, xinc, fix_idx)
        S = H.solve(m, min(rem, sub * T), lb=lb, ub=ub, start=xinc, seed=seed + 7 * (r.n_sub + 1), abs_gap=_abs_gap(m))
        r.n_sub += 1
        _take(r, S)
        improved = S.feasible and _improves(m, S.obj, zinc)
        phi, art = _adapt(phi, improved, S.status.lower().startswith("optimal"))
        if improved:
            xinc, zinc = S.x, S.obj
            r.n_improve += 1
        elif art == "exhausted":
            r.n_exhausted += 1
        else:
            r.n_timeout += 1
    r.x, r.obj = xinc, zinc
    r.seconds = time.perf_counter() - t0
    r.extra["phi_end"] = round(phi, 4)
    return r


def fixing_count(m: Model, n_a: int, n_s: int, k: int, seed: int, mode: str = "rins") -> dict:
    """Zählende Fassung (wiederholbar): Vorlauf mit Knotengrenze `n_a`, Wurzel-LP, genau `k` Teil-MIPs mit Knotengrenze `n_s`, keine Wanduhr in einer
    Entscheidung (die Sicherheitsgrenze von 120 s je Aufruf zählt als Abbruch und wird gemeldet). Rückgabe mit Fingerabdruck über Zielwerte, Status,
    Knoten und Simplex-Iterationen: gleiche Eingabe und gleicher Zufalls-Seed, gleicher Fingerabdruck."""
    rng = SplitMix64(1000 + seed)
    out: dict = {"sub": [], "nodes": 0, "iters": 0, "safety": False}
    A = H.solve(m, 120.0, node_limit=n_a, seed=seed)
    out["nodes"] += A.nodes
    out["iters"] += A.lp_iters
    out["A"] = (A.obj if A.feasible else None, A.status, A.nodes, A.lp_iters)
    out["safety"] |= A.limit == "time"
    if not A.feasible:
        out["final"], out["fingerprint"] = None, _fp(out)
        return out
    xinc, zinc = A.x, A.obj
    xlp, _, _, itlp = H.lp_relaxation(m, seed)
    out["iters"] += itlp
    nb = len(m.bin_idx)
    agree = agreement(m, xlp, xinc)
    phi = len(agree) / nb
    out["phi0"] = phi
    for _ in range(k):
        nfix = int(round(min(MAX_PHI, max(phi, 0.0)) * nb))
        fix_idx = fix_order(mode, m, agree, rng)[:nfix]
        lb, ub = H.fixed_bounds(m, xinc, fix_idx)
        S = H.solve(m, 120.0, lb=lb, ub=ub, start=xinc, seed=seed + 7 * (len(out["sub"]) + 1), abs_gap=_abs_gap(m), node_limit=n_s)
        out["nodes"] += S.nodes
        out["iters"] += S.lp_iters
        out["safety"] |= S.limit == "time"
        out["sub"].append((S.obj if S.feasible else None, S.status, S.nodes, S.lp_iters))
        improved = S.feasible and _improves(m, S.obj, zinc)
        phi, _ = _adapt(phi, improved, S.status.lower().startswith("optimal"))
        if improved:
            xinc, zinc = S.x, S.obj
    out["final"], out["phi_end"] = zinc, phi
    out["fingerprint"] = _fp(out)
    return out


def _fp(out: dict) -> str:
    key = [out["A"] if "A" in out else None, out["sub"], out.get("final"), out["nodes"], out["iters"]]
    return hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- Zählformeln (Zufall gegen RINS-artig, Local Branching)

def log10_p_free(n: int, d: int, q: int) -> float:
    """log10 von C(n−d, q)/C(n, q): Wahrscheinlichkeit, dass bei q zufällig festgehaltenen von n Binären keine der d Binären getroffen wird, in denen
    der Inkumbent von der (gefundenen) Optimallösung abweicht; nur dann liegt diese Optimallösung noch im Teilproblem. −inf, wenn q > n − d."""
    if q > n - d:
        return -math.inf
    lg = (math.lgamma(n - d + 1) - math.lgamma(q + 1) - math.lgamma(n - d - q + 1)) - (math.lgamma(n + 1) - math.lgamma(q + 1) - math.lgamma(n - q + 1))
    return lg / math.log(10)


def p_free(n: int, d: int, q: int) -> float:
    """C(n−d, q)/C(n, q) als Zahl (kann für große q unterlaufen: dann `log10_p_free`)."""
    return math.comb(n - d, q) / math.comb(n, q) if q <= n - d else 0.0


def ball_size(n: int, k: int) -> int:
    """Zahl der Belegungen von n Binären mit Hamming-Abstand höchstens k zu einer festen Belegung: Summe der Binomialkoeffizienten."""
    return sum(math.comb(n, i) for i in range(min(k, n) + 1))
