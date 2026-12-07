"""Die Hülle um `highspy`: jeder Löseraufruf der Demo geht durch `solve`.

Regeln der Hülle (Plan, Gegenlesen B11, C3, P8-6; `highspy` 1.16.1):
* `threads = 1` bei **jedem** Aufruf. Die Thread-Zahl legt der erste `run()` im Prozess fest; ein späterer Lauf mit anderem Wert
  endet mit `kError`, Modellstatus „Not Set“ und Zielwert 0, auch wenn der erste Lauf ohne `threads` lief.
* Nach jedem Lauf: Rückgabestatus von `run()`, Modellstatus und `primal_solution_status == 2` prüfen; ein Zielwert 0 wird nie ungeprüft gelesen.
  Der angezeigte Zielwert ist der **neu summierte** des unabhängigen Prüfers (`fnl_model.check`), nicht der des Lösers.
* `mip_rel_gap = 0` (Standard der Hülle). In Teil-MIPs mit ganzzahligem Ziel `mip_abs_gap = 0,99 · Körnung`: das darf ein Teil-MIP vorzeitig
  beenden und wirkt auf die Anpassung der Fixierquote, nicht auf den Endwert.
* Optionen heißen `mip_max_nodes` (nicht `node_limit`), `mip_heuristic_effort`, `random_seed`, `time_limit`. Der Rückruf für verbessernde Lösungen wird nicht gebraucht.
* Eine Matheuristik beweist nichts: `proven` ist nur wahr, wenn der Löser über das Modell **dieses Aufrufs** `optimal` meldet; bei einem Teil-MIP gilt das nur im Teilraum."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

import highspy

from fnl_model import Csr, Model, check

INF = highspy.kHighsInf
_MS = highspy.HighsModelStatus


class HighsFehler(RuntimeError):
    """Der Löser meldete einen Fehler (`kError`) oder gar keinen Modellstatus: das Ergebnis wird nie gelesen."""


@dataclass
class Sol:
    x: np.ndarray | None      # Lösung des Lösers, nur wenn er eine zulässige meldet
    obj: float                # Zielwert, neu summiert vom Prüfer (inf ohne zulässige Lösung)
    feasible: bool            # Löser meldet eine Lösung UND der Prüfer auf den Rohdaten bestätigt sie
    dual: float               # untere Schranke des Lösers über das Modell dieses Aufrufs (bei Teil-MIPs keine globale Schranke)
    gap: float
    status: str               # Klartext des Modellstatus
    proven: bool              # Modellstatus „optimal“ (im Modell dieses Aufrufs)
    limit: str                # 'none', 'time' oder 'count' (Zeitgrenze, Knoten- bzw. Lösungsgrenze erreicht)
    seconds: float
    nodes: int
    lp_iters: int
    mismatch: bool = False    # Löser meldet zulässig, Prüfer widerspricht (darf nie vorkommen)


def build_highs(m: Model, lb=None, ub=None, extra_rows=None, opts=None, c=None, integer=True) -> highspy.Highs:
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)           # bei jedem Aufruf, vor dem ersten run()
    A = m.A
    rlo, rhi = m.rlo, m.rhi
    if extra_rows:
        A = Csr.vstack([A] + [r for r, _, _ in extra_rows])
        rlo = np.concatenate([rlo, [lo for _, lo, _ in extra_rows]])
        rhi = np.concatenate([rhi, [hi for _, _, hi in extra_rows]])
    lp = highspy.HighsLp()
    lp.num_col_ = m.n
    lp.num_row_ = A.shape[0]
    lp.col_cost_ = np.asarray(m.c if c is None else c, float)
    lbv = m.lb if lb is None else lb
    ubv = m.ub if ub is None else ub
    lp.col_lower_ = np.where(np.isfinite(lbv), lbv, -INF)
    lp.col_upper_ = np.where(np.isfinite(ubv), ubv, INF)
    lp.row_lower_ = np.where(np.isfinite(rlo), rlo, -INF)
    lp.row_upper_ = np.where(np.isfinite(rhi), rhi, INF)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32)
    lp.a_matrix_.index_ = A.indices.astype(np.int32)
    lp.a_matrix_.value_ = A.data.astype(float)
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger if v > 0.5 else highspy.HighsVarType.kContinuous for v in m.integrality]
    h.passModel(lp)
    for k, v in (opts or {}).items():
        h.setOptionValue(k, v)
    return h


def solve(m: Model, time_limit: float | None = 10.0, *, node_limit: int | None = None, seed: int = 0, effort: float | None = None,
          lb=None, ub=None, start=None, rel_gap: float = 0.0, abs_gap: float | None = None, extra_rows=None,
          extra_opts: dict | None = None) -> Sol:
    """Ein Löserlauf über die Hülle. `start`: voller Spaltenvektor als Warmstart (`setSolution`, im Teilmodell zulässig).
    `time_limit=None` heißt: keine Zeitgrenze (nur mit `node_limit`, damit der Lauf wiederholbar ist)."""
    opts: dict = {"random_seed": int(seed), "mip_rel_gap": float(rel_gap)}
    if time_limit is not None:
        opts["time_limit"] = float(max(time_limit, 0.05))
    if abs_gap is not None:
        opts["mip_abs_gap"] = float(abs_gap)
    if effort is not None:
        opts["mip_heuristic_effort"] = float(effort)
    if node_limit is not None:
        opts["mip_max_nodes"] = int(node_limit)
    opts.update(extra_opts or {})
    opts["threads"] = 1                       # auch `extra_opts` darf das nicht ändern
    h = build_highs(m, lb, ub, extra_rows, opts)
    if start is not None:
        s = highspy.HighsSolution()
        s.col_value = [float(v) for v in start]
        h.setSolution(s)
    t0 = time.perf_counter()
    rs = h.run()
    dt = time.perf_counter() - t0
    ms = h.getModelStatus()
    if rs == highspy.HighsStatus.kError or ms == _MS.kNotset:
        raise HighsFehler(f"run() meldete {rs}, Modellstatus {h.modelStatusToString(ms)}")
    info = h.getInfo()
    has_x = info.primal_solution_status == 2
    x = np.array(h.getSolution().col_value) if has_x and len(h.getSolution().col_value) == m.n else None
    ok, z = check(m, x)
    mismatch = bool(x is not None and not ok and ms == _MS.kOptimal)
    limit = "time" if ms == _MS.kTimeLimit else ("count" if ms == _MS.kSolutionLimit else "none")
    return Sol(x if ok else None, z if ok else math.inf, ok, float(info.mip_dual_bound), float(info.mip_gap) if has_x else math.inf,
               h.modelStatusToString(ms), ms == _MS.kOptimal and ok, limit, dt, int(info.mip_node_count),
               int(info.simplex_iteration_count), mismatch)


def lp_relaxation(m: Model, seed: int = 0):
    """LP-Relaxation (alle Variablen stetig). Rückgabe: (x, Zielwert, Sekunden, Simplex-Iterationen)."""
    t0 = time.perf_counter()
    h = build_highs(m, opts={"random_seed": int(seed), "solver": "simplex"}, integer=False)
    rs = h.run()
    if rs == highspy.HighsStatus.kError or h.getModelStatus() != _MS.kOptimal:
        raise HighsFehler(f"LP-Relaxation: {rs}, {h.modelStatusToString(h.getModelStatus())}")
    info = h.getInfo()
    return np.array(h.getSolution().col_value), float(info.objective_function_value), time.perf_counter() - t0, int(info.simplex_iteration_count)


def fixed_bounds(m: Model, xinc, fix_idx):
    """Spaltengrenzen mit den Variablen `fix_idx` auf ihren Wert im Inkumbenten `xinc` festgeklemmt (gerundet)."""
    lb = m.lb.copy()
    ub = m.ub.copy()
    v = np.round(np.asarray(xinc)[fix_idx])
    lb[fix_idx] = v
    ub[fix_idx] = v
    return lb, ub
