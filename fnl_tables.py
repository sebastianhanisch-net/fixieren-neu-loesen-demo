"""Eingefrorene Messtabellen: aus den Rohläufen (`data/raw_*.jsonl`) werden die Tabellen (`data/fnl_tables.json`) gebildet.

Die Läufe selbst (Zeitgrenzen, Wanduhr) sind nicht wiederholbar; darum liegen die Rohläufe im Repository, `tools/fnl_make_tables.py` misst sie,
`build_tables` bildet daraus die Tabellen, und `tools/fnl_make_tables.py --check` prüft, dass die Datei der Tabellen genau aus den Rohläufen folgt.
Die App liest nur die Tabellen. Zahlenwerte sind auf 6 Stellen gerundet, damit der Vergleich der Datei stabil ist."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import fnl_stats as S
from fnl_generate import split_name

DATA = Path(__file__).resolve().parent / "data"
TABLES_PATH = DATA / "fnl_tables.json"
RAW_FILES = {"ref": "raw_ref.jsonl", "tune": "raw_tune.jsonl", "main": "raw_main.jsonl", "live5": "raw_live5.jsonl", "lb": "raw_lb.jsonl",
             "fo": "raw_fo.jsonl", "det_a": "raw_det_a.jsonl", "det_b": "raw_det_b.jsonl"}

# Verfahren der Hauptmessung: Name -> Anzeige. Die Einstellungen (fa, sub) der Fixier-Verfahren stehen in den Rohzeilen.
METHOD_LABEL = {
    "alone": "Löser allein (ohne Warmstart)",
    "alone_e05": "Löser allein, Heuristik-Aufwand 0,5",
    "alone_ws": "Löser allein mit Warmstart",
    "rins_std": "Fixieren RINS-artig (Standard)",
    "rins_abg": "Fixieren RINS-artig (abgestimmt)",
    "rand_std": "Fixieren zufällig gleicher Menge (Standard)",
}
MAIN_METHODS = tuple(METHOD_LABEL)
TOL_OPT = 1e-6


def _r(v, nd=6):
    return None if v is None else (round(v, nd) if isinstance(v, float) else v)


def load_raw(directory: Path = DATA) -> dict[str, list[dict]]:
    raw: dict[str, list[dict]] = {}
    for key, fname in RAW_FILES.items():
        p = directory / fname
        raw[key] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.exists() else []
    return raw


def _bezug(raw: dict) -> tuple[dict, list]:
    """Bezug je Instanz: kleinster Wert über Referenzläufe und alle Läufe der Hauptmessung/Live-Messung; „Optimum“ nur, wenn der Referenzlauf bewies,
    das zweite Verfahren (scipy.milp) denselben Wert nannte und kein Lauf darunter liegt. Gibt (Bezug, Widersprüche) zurück."""
    best: dict[str, float] = {}
    ref = {d["inst"]: d for d in raw["ref"]}
    for d in raw["ref"]:
        if d["obj"] is not None:
            best[d["inst"]] = d["obj"]
    for key in ("main", "live5"):
        for d in raw[key]:
            if d.get("obj") is not None:
                best[d["inst"]] = min(best.get(d["inst"], math.inf), d["obj"])
    out, conflicts = {}, []
    for inst, v in best.items():
        r = ref.get(inst)
        art = "bester bekannter Wert"
        if r and r["proven"] and r.get("scipy_agree") and r["obj"] is not None:
            if v < r["obj"] - TOL_OPT * max(1.0, abs(r["obj"])):
                conflicts.append((inst, v, r["obj"]))
            else:
                art = "Optimum"
        out[inst] = {"value": _r(v), "art": art}
    return out, conflicts


def tuned_setting(tune_rows: list[dict]) -> tuple[dict, dict]:
    """Abstimmung auf getrennten Instanzen (vorab festgelegtes Kriterium): kleinste mittlere Lücke über die Abstimmungsinstanzen, je Instanz gegen den
    besten bekannten Wert aller Abstimmungsläufe; bei Gleichstand (unter TOL_GLEICH Punkten) gewinnt der Standard. Rückgabe: (Satz, Tabelle)."""
    best: dict[str, float] = {}
    for d in tune_rows:
        if d.get("obj") is not None:
            best[d["inst"]] = min(best.get(d["inst"], math.inf), d["obj"])
    grid: dict[tuple, list] = {}
    alone_gaps = []
    for d in tune_rows:
        if d["obj"] is None:
            continue
        g = S.gap_pct(d["obj"], best[d["inst"]])
        if d["method"] == "alone":
            alone_gaps.append(g)
        else:
            grid.setdefault((d["fa"], d["sub"]), []).append(g)
    table = [{"fa": fa, "sub": sub, "mean_gap": _r(S.mean(v)), "n": len(v)} for (fa, sub), v in sorted(grid.items())]
    std = next((t for t in table if (t["fa"], t["sub"]) == (0.3, 0.2)), None)
    pick = min(table, key=lambda t: t["mean_gap"]) if table else None
    if pick and std and std["mean_gap"] - pick["mean_gap"] <= S.TOL_GLEICH:
        pick = std
    info = {"grid": table, "alone_mean_gap": _r(S.mean(alone_gaps)) if alone_gaps else None, "n_inst": len({d["inst"] for d in tune_rows})}
    return ({"fa": pick["fa"], "sub": pick["sub"]} if pick else {"fa": 0.3, "sub": 0.2}), info


def _main_table(raw: dict, bezug: dict) -> dict:
    table: dict = {}
    for d in raw["main"]:
        if d["inst"] not in bezug:
            continue
        b = bezug[d["inst"]]["value"]
        e = table.setdefault(d["inst"], {}).setdefault(d["method"], {"rep": [], "obj": [], "gap": [], "proven": [], "nodes": [], "n_sub": [],
                                                                       "n_improve": [], "n_exhausted": [], "n_timeout": [], "first_gap": [], "seconds": [],
                                                                       "bound_gap": []})
        e["rep"].append(d["rep"])
        e["obj"].append(d["obj"])
        e["gap"].append(None if d["obj"] is None else _r(S.gap_pct(d["obj"], b)))
        e["proven"].append(bool(d["proven"]))
        e["nodes"].append(d["nodes"])
        e["n_sub"].append(d["n_sub"])
        e["n_improve"].append(d["n_improve"])
        e["n_exhausted"].append(d["n_exhausted"])
        e["n_timeout"].append(d["n_timeout"])
        e["first_gap"].append(None if d.get("first_obj") is None else _r(S.gap_pct(d["first_obj"], b)))
        e["seconds"].append(_r(d["seconds"], 3))
        # Schrankenlücke nur aus Läufen über das Gesamtmodell ohne Vorlauf: `alone`
        e["bound_gap"].append(None if (d["method"] != "alone" or d.get("dual") is None or d["obj"] is None or d["obj"] == 0)
                              else _r(100.0 * (d["obj"] - d["dual"]) / abs(d["obj"])))
    for per_inst in table.values():
        for e in per_inst.values():
            order = sorted(range(len(e["rep"])), key=lambda i: e["rep"][i])
            for k in list(e):
                e[k] = [e[k][i] for i in order]
            gaps = [g for g in e["gap"] if g is not None]
            e["mean_gap"] = _r(S.mean(gaps)) if gaps else None
            objs = [o for o in e["obj"] if o is not None]
            e["spanne"] = _r(S.spanne_pct(objs)) if objs else None
    return table


def _live5_table(raw: dict, bezug: dict) -> dict:
    out: dict = {}
    for d in raw["live5"]:
        if d["inst"] in bezug and d["obj"] is not None:
            out.setdefault(d["inst"], {})[d["method"]] = {"gap": _r(S.gap_pct(d["obj"], bezug[d["inst"]]["value"])), "proven": bool(d["proven"]),
                                                          "nodes": d["nodes"], "n_sub": d["n_sub"]}
    return out


def _lb_table(raw: dict) -> dict:
    info = {d["inst"]: d for d in raw["lb"] if d["kind"] == "info"}
    out: dict = {}
    for inst, i in info.items():
        out[inst] = {"opt": i["opt"], "opt_proven": i["opt_proven"], "inc": i["inc"], "dist": i["dist"], "n_bin": i["n_bin"], "limit": i["limit"],
                     "inc_optimal": bool(i["inc"] <= i["opt"] + TOL_OPT * max(1.0, abs(i["opt"]))), "ks": {}}
    for d in raw["lb"]:
        if d["kind"] != "step" or d["inst"] not in out:
            continue
        i = out[d["inst"]]
        closed = None
        if d["obj"] is not None and i["inc"] > i["opt"] + TOL_OPT * max(1.0, abs(i["opt"])):
            closed = _r(100.0 * (i["inc"] - d["obj"]) / (i["inc"] - i["opt"]))
        i["ks"][f"{d['k']}{'' if d['warm'] else 'n'}"] = {
            "obj": d["obj"], "closed": closed, "hit": bool(d["obj"] is not None and d["obj"] <= i["opt"] + TOL_OPT * max(1.0, abs(i["opt"]))),
            "proven_sub": bool(d["proven_sub"]), "seconds": _r(d["seconds"], 3), "nodes": d["nodes"]}
    return out


def _fo_table(raw: dict) -> dict:
    out: dict = {}
    for d in raw["fo"]:
        if d["kind"] == "screen":
            out.setdefault("screen", {})[d["inst"]] = {"feasible": d["feasible"], "status": d["status"]}
        elif d["kind"] == "run":
            e = out.setdefault("runs", {}).setdefault(d["inst"], {}).setdefault(d["method"], [])
            e.append({"rep": d["rep"], "obj": d["obj"], "proven": bool(d["proven"]), "windows": d.get("windows", 0), "passes": d.get("passes", 0),
                      "passes_exh": d.get("passes_exh", 0), "per_pass": d.get("per_pass", 0), "n_improve": d["n_improve"], "note": d["note"],
                      "seconds": _r(d["seconds"], 2), "dual": _r(d.get("dual"))})
    for per in out.get("runs", {}).values():
        for lst in per.values():
            lst.sort(key=lambda r: r["rep"])
    return out


def _det_table(raw: dict) -> dict:
    out: dict = {}
    for tag in ("det_a", "det_b"):
        for d in raw[tag]:
            if d["variant"] == "C":
                out.setdefault(d["inst"], {}).setdefault(tag, []).append({"k": d["k"], "seed": d["seed"], "fingerprint": d["fingerprint"], "final": d["final"],
                                                                         "nodes": d["nodes"], "iters": d["iters"]})
            else:
                out.setdefault(d["inst"], {}).setdefault(tag + "_Z", []).append({"k": d["k"], "obj": d["obj"], "n_sub": d["n_sub"], "nodes": d["nodes"],
                                                                                "iters": d["iters"], "phi_end": d.get("phi_end")})
    return out


def build_tables(raw: dict) -> dict:
    bezug, conflicts = _bezug(raw)
    tuned, tune_info = tuned_setting(raw["tune"])
    return {"meta": {"highspy": "1.16.1", "T": 10, "reps": 3, "tuned": tuned, "conflicts": conflicts, "n_runs": {k: len(v) for k, v in raw.items()}},
            "bezug": bezug, "tuning": tune_info, "main": _main_table(raw, bezug), "live5": _live5_table(raw, bezug), "lb": _lb_table(raw),
            "fo": _fo_table(raw), "det": _det_table(raw)}


def dumps(tables: dict) -> str:
    return json.dumps(tables, ensure_ascii=False, indent=1, sort_keys=True)


@lru_cache(maxsize=1)
def load_tables() -> dict:
    """Die eingefrorenen Tabellen für die App (einmal je Prozess gelesen)."""
    return json.loads(TABLES_PATH.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ Zugriffe für App und Tests

def instances(tables: dict, spec: str | None = None) -> list[str]:
    """Namen der Instanzen der Hauptmessung, sortiert nach Familie und Zufalls-Seed; mit `spec` nur diese Familie (z. B. 'CFLP40x200')."""
    names = [n for n in tables["main"] if spec is None or split_name(n)[0] == spec]
    return sorted(names, key=lambda n: (split_name(n)[0], split_name(n)[1]))


def method_gaps(tables: dict, method: str, insts) -> dict:
    """Instanzname -> mittlere Lücke (in %) des Verfahrens über die Wiederholungen."""
    return {i: tables["main"][i][method]["mean_gap"] for i in insts}


def compare(tables: dict, base: str, other: str, insts) -> dict:
    """Gepaarter Vergleich `other` gegen `base` auf `insts`: besser/gleich/schlechter (Differenz other − base, negativ = besser), Mittel, Standardfehler."""
    return S.paired(method_gaps(tables, base, insts), method_gaps(tables, other, insts), list(insts))


def compare_per_rep(tables: dict, base: str, other: str, insts) -> tuple[int, int, int]:
    """Wie `compare`, aber je Wiederholung (gleicher Zufalls-Seed des Lösers): besser/gleich/schlechter über alle (Instanz, Wiederholung)-Paare."""
    d = []
    for i in insts:
        a, b = tables["main"][i][base]["gap"], tables["main"][i][other]["gap"]
        d += [y - x for x, y in zip(a, b) if x is not None and y is not None]
    return S.count_bgs(d)
