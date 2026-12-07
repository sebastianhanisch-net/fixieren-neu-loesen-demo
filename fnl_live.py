"""Live-Lauf für E1: dieselbe Instanz, dieselbe Zeitgrenze, dieselben Löser-Zufalls-Seeds für drei Verfahren. Die Läufe hängen an der Wanduhr und sind nicht wiederholbar;
die Lücke wird gegen den eingefrorenen Bezug der Instanz gerechnet (kleinster bekannter Wert, Optimum nur wo bewiesen)."""

from __future__ import annotations

import fnl_fix as F
import fnl_lb as L
import fnl_stats as S
from fnl_generate import make_instance, split_name

LIVE_METHODS = (("alone", "Löser allein (ohne Warmstart)"), ("alone_ws", "Löser allein mit Warmstart"), ("rins_std", "Fixieren RINS-artig (Standard)"))


def estimated_seconds(T: float, reps: int) -> float:
    """So viel Rechenzeit belegt ein Live-Lauf höchstens (drei Verfahren, `reps` Wiederholungen, Zeitgrenze `T`), ohne den Aufbau der Instanz."""
    return float(len(LIVE_METHODS) * reps * T)


def run_method(m, method: str, T: float, rep: int) -> F.Run:
    if method == "alone":
        return F.alone(m, T, seed=rep)
    if method == "alone_ws":
        return F.alone_ws(m, T, seed=rep)
    if method == "rins_std":
        return F.fixing(m, T, "rins", F.STD_FA, F.STD_SUB, seed=rep)
    raise ValueError(method)


def live_compare(spec: str, seed: int, T: float, reps: int, bezug: float | None) -> list[dict]:
    """Zeilen: Verfahren, Wiederholung, Zielwert, Lücke gegen den Bezug (None ohne Lösung oder Bezug), Zahl der Teil-MIPs, bewiesen."""
    m = make_instance(spec, seed)
    rows = []
    for rep in range(1, reps + 1):
        for method, label in LIVE_METHODS:
            r = run_method(m, method, T, rep)
            ok = r.x is not None
            rows.append({"method": method, "label": label, "rep": rep, "obj": r.obj if ok else None, "seconds": r.seconds,
                         "gap": S.gap_pct(r.obj, bezug) if (ok and bezug is not None) else None, "n_sub": r.n_sub, "proven": r.proven, "note": r.note})
    return rows


def summarize(rows: list[dict]) -> dict:
    """Je Verfahren: mittlere Lücke über die Wiederholungen mit Lösung und Zahl der Läufe ohne Lösung."""
    out = {}
    for method, label in LIVE_METHODS:
        mine = [r for r in rows if r["method"] == method]
        gaps = [r["gap"] for r in mine if r["gap"] is not None]
        out[method] = {"label": label, "mean_gap": S.mean(gaps) if gaps else None, "n": len(mine), "n_none": sum(1 for r in mine if r["obj"] is None),
                       "n_proven": sum(1 for r in mine if r["proven"])}
    return out


def count_vs_alone(rows: list[dict], method: str = "rins_std") -> tuple[int, int, int]:
    """Besser/gleich/schlechter des Verfahrens gegen `alone` je Wiederholung (gleicher Löser-Zufalls-Seed); Läufe ohne Lösung zählen als schlechter, außer beide haben keine."""
    b = g = s = 0
    for rep in sorted({r["rep"] for r in rows}):
        a = next(r for r in rows if r["rep"] == rep and r["method"] == "alone")
        o = next(r for r in rows if r["rep"] == rep and r["method"] == method)
        if a["obj"] is None and o["obj"] is None:
            g += 1
        elif o["obj"] is None:
            s += 1
        elif a["obj"] is None:
            b += 1
        else:
            d = 100.0 * (o["obj"] - a["obj"]) / abs(a["obj"])
            if d < -S.TOL_GLEICH:
                b += 1
            elif d > S.TOL_GLEICH:
                s += 1
            else:
                g += 1
    return b, g, s


def live_lb(name: str, k: int, warm: bool, limit: float, opt: float | None) -> dict:
    """Ein Local-Branching-Schritt live: schwacher Inkumbent (erste zulässige Lösung des Lösers), Teil-MIP mit Radius `k` und Zeitgrenze `limit`.
    `closed` ist der Anteil der Lücke zwischen Inkumbent und dem eingefrorenen Optimum, den das Teil-MIP schließt (None ohne Optimum, ohne Lücke oder ohne Lösung)."""
    spec, seed = split_name(name)
    m = make_instance(spec, seed)
    weak = L.weak_incumbent(m)
    if not weak.feasible:
        return {"inc": None, "obj": None, "closed": None, "proven_sub": False, "seconds": weak.seconds, "dist": None}
    step = L.local_branching_step(m, weak.x, int(k), float(limit), seed=0, warm=warm)
    closed = None
    if opt is not None and step.feasible and weak.obj > opt + 1e-6 * max(1.0, abs(opt)):
        closed = 100.0 * (weak.obj - step.obj) / (weak.obj - opt)
    return {"inc": weak.obj, "obj": step.obj if step.feasible else None, "closed": closed, "proven_sub": bool(step.proven), "seconds": step.seconds,
            "dist": L.hamming_distance(m, step.x, weak.x) if step.feasible else None}
