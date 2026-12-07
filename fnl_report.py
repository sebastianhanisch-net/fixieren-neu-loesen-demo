"""Zusammenfassungen der eingefrorenen Tabellen für App, README und `tests/test_claims.py`: reine Funktionen über `data/fnl_tables.json`.

Jede Zahl, die die App oder die README nennt, kommt aus einer Funktion dieses Moduls und wird in `tests/test_claims.py` aus den Rohläufen neu gerechnet."""

from __future__ import annotations

import math

import fnl_evaluation as ev
import fnl_stats as S
import fnl_tables as TB
from fnl_generate import split_name

FIRST = {"CFLP40x200": 4, "CFLP25x120": 3}     # die „ersten“ Instanzen der Familie: Zufalls-Seeds 1 bis FIRST (Rest: die neueren ab Seed 21)
NEW_FROM = 21
STD = (0.3, 0.2)


def seeds_of(insts) -> list[int]:
    return [split_name(i)[1] for i in insts]


def e1_family(t: dict, spec: str) -> dict:
    """Fixieren (RINS-artig, Standard) gegen den Löser allein auf allen gemessenen Instanzen einer Familie."""
    insts = TB.instances(t, spec)
    cmp_ = TB.compare(t, "alone", "rins_std", insts)
    per_rep = TB.compare_per_rep(t, "alone", "rins_std", insts)
    cmp_ws = TB.compare(t, "alone", "alone_ws", insts)
    cmp_ws_rins = TB.compare(t, "alone_ws", "rins_std", insts)
    cmp_e05 = TB.compare(t, "alone", "alone_e05", insts)
    gaps = {m: S.mean([x for x in TB.method_gaps(t, m, insts).values()]) for m in TB.MAIN_METHODS if all(m in t["main"][i] for i in insts)}
    spanne = {m: S.mean([t["main"][i][m]["spanne"] for i in insts]) for m in gaps}
    lo, hi = S.wilson(cmp_["better"], cmp_["n"]) if cmp_["n"] else (math.nan, math.nan)
    return {"spec": spec, "insts": insts, "n": len(insts), "cmp": cmp_, "per_rep": per_rep, "k1": ev.decide_k1(cmp_), "cmp_ws": cmp_ws, "cmp_ws_rins": cmp_ws_rins,
            "cmp_e05": cmp_e05, "mean_gap": gaps, "spanne": spanne, "wilson": (lo, hi), "first": first_new(t, spec, "alone", "rins_std")}


def first_new(t: dict, spec: str, base: str, other: str) -> dict:
    """Zählung besser/gleich/schlechter (other gegen base) für die ersten Instanzen (Zufalls-Seeds bis FIRST) und die neueren (ab Seed 21) einer Familie."""
    out = {}
    for label, sel in (("first", lambda s: s <= FIRST.get(spec, 10 ** 9)), ("new", lambda s: s >= NEW_FROM)):
        insts = [i for i in TB.instances(t, spec) if sel(split_name(i)[1])]
        d = [TB.method_gaps(t, other, insts)[i] - TB.method_gaps(t, base, insts)[i] for i in insts]
        out[label] = S.count_bgs(d)
    return out


def e2_family(t: dict, spec: str) -> dict:
    """Zufälliges Fixieren gleicher Menge gegen RINS-artiges: Differenz rand − rins (positiv: RINS-artig besser)."""
    insts = TB.instances(t, spec)
    c = TB.compare(t, "rins_std", "rand_std", insts)
    corr = None
    if all("first_gap" in t["main"][i]["rins_std"] for i in insts):
        start = [S.mean([g for g in t["main"][i]["rins_std"]["first_gap"] if g is not None]) for i in insts]
        diff = [t["main"][i]["rand_std"]["mean_gap"] - t["main"][i]["rins_std"]["mean_gap"] for i in insts]
        corr = S.spearman(start, diff)
    return {"spec": spec, "n": len(insts), "cmp": c, "k2": ev.decide_k2(c), "corr_start": corr,
            "per_rep": TB.compare_per_rep(t, "rins_std", "rand_std", insts)}


def e3_pairs(t: dict, spec: str) -> dict:
    """Differenz (RINS-artig − Löser allein, Punkte der Lücke) je Instanz einer Familie: Grundlage der Stichprobenfalle."""
    insts = TB.instances(t, spec)
    ga, gr = TB.method_gaps(t, "alone", insts), TB.method_gaps(t, "rins_std", insts)
    diffs = {i: gr[i] - ga[i] for i in insts}
    return {"insts": insts, "diffs": diffs, "better": {i: diffs[i] < -S.TOL_GLEICH for i in insts}}


def e3_draw(t: dict, spec: str, n: int, seed: int) -> dict:
    """Zufällige Teilmenge von n Instanzen der Familie; Zählung in der Teilmenge gegen alle."""
    p = e3_pairs(t, spec)
    sub = ev.draw_subset(p["insts"], n, seed)
    cnt = S.count_bgs([p["diffs"][i] for i in sub])
    allc = TB.compare(t, "alone", "rins_std", p["insts"])
    return {"sample": sub, "count": cnt, "all": allc, "pairs": p, "fn": first_new(t, spec, "alone", "rins_std")}


def e4(t: dict, spec_list=("CFLP40x200", "CFLP25x120")) -> dict:
    """Abstimmung (Raster fa × sub) und Vergleich Standard gegen abgestimmt auf den Messinstanzen."""
    tuned = t["meta"]["tuned"]
    is_std = (tuned["fa"], tuned["sub"]) == STD
    tune = t["tuning"]
    grid = {(g["fa"], g["sub"]): g["mean_gap"] for g in tune["grid"]}
    out = {"tuned": tuned, "is_std": is_std, "grid": grid, "alone_mean_gap": tune["alone_mean_gap"], "n_inst": tune["n_inst"], "fams": {}}
    for spec in spec_list:
        insts = TB.instances(t, spec)
        if not insts:
            continue
        std = TB.compare(t, "alone", "rins_std", insts)
        abg = None if is_std or not all("rins_abg" in t["main"][i] for i in insts) else TB.compare(t, "alone", "rins_abg", insts)
        out["fams"][spec] = {"std": std, "abg": abg}
    return out


def lb_summary(t: dict, ks: tuple, insts=None, warm: bool = True) -> dict:
    """Local Branching über die Instanzen mit Lücke und bewiesenem Optimum: je Radius Mittel der geschlossenen Lücke, Treffer, k < d, Gegenfälle, bewiesene Teil-MIPs."""
    rows = {n: r for n, r in t["lb"].items() if r["opt_proven"] and not r["inc_optimal"] and (insts is None or n in insts)}
    out = {"insts": sorted(rows), "ks": {}}
    for k in ks:
        key = f"{k}" if warm else f"{k}n"
        have = [(n, r["ks"][key], r["dist"]) for n, r in rows.items() if key in r["ks"]]
        if not have:
            continue
        closed = [e["closed"] for _, e, _ in have if e["closed"] is not None]
        hits = sum(1 for _, e, _ in have if e["hit"])
        below = [(n, e) for n, e, d in have if k < d]
        out["ks"][k] = {"n": len(have), "closed_mean": S.mean(closed) if closed else None, "hits": hits, "k_lt_d": len(below),
                        "counter": sum(1 for _, e in below if e["hit"]), "proven": sum(1 for _, e, _ in have if e["proven_sub"])}
    return out


def fo_summary(t: dict, w: int) -> dict:
    """Fix-and-Optimize mit Fenstern w gegen den Löser allein auf CLSP 60×24: Differenz je Instanz in % des Zielwerts (Mittel der Wiederholungen)."""
    runs = t["fo"].get("runs", {})
    meth = f"fo_w{w}"
    diffs, budget_runs, full_runs, exh, rep_pairs = {}, 0, 0, 0, []
    alone_proven = []
    n_runs, n_no_sol, rep1 = 0, 0, []     # Läufe, Läufe ohne Lösung im Vorlauf (fehlen in den Mitteln), gepaarte Differenzen nur der Wiederholung 1
    for inst, per in runs.items():
        if meth not in per or "alone" not in per:
            continue
        n_runs += len(per[meth])
        n_no_sol += sum(1 for r in per[meth] if r["obj"] is None)
        a = [r["obj"] for r in per["alone"] if r["obj"] is not None]
        f = [r["obj"] for r in per[meth] if r["obj"] is not None]
        if not a or not f:
            continue
        diffs[inst] = 100.0 * (S.mean(f) - S.mean(a)) / abs(S.mean(a))
        if all(r["proven"] for r in per["alone"]):
            alone_proven.append(inst)
        for r in per[meth]:
            if r["windows"] > 0:
                budget_runs += 1
                full_runs += r["passes"] >= 1
                exh += r["passes_exh"] >= 1 and r["note"].startswith("lokales Optimum")
        ra = {r["rep"]: r["obj"] for r in per["alone"]}
        rep_pairs += [100.0 * (r["obj"] - ra[r["rep"]]) / abs(ra[r["rep"]]) for r in per[meth] if r["rep"] in ra and r["obj"] is not None and ra[r["rep"]]]
        rep1 += [100.0 * (r["obj"] - ra[1]) / abs(ra[1]) for r in per[meth] if r["rep"] == 1 and 1 in ra and r["obj"] is not None and ra[1]]
    names = sorted(diffs)
    d = [diffs[n] for n in names]
    c = {"better": S.count_bgs(d)[0], "same": S.count_bgs(d)[1], "worse": S.count_bgs(d)[2], "mean": S.mean(d) if d else math.nan,
         "se": S.se_mean(d) if len(d) > 1 else math.nan, "n": len(d)}
    c1 = {"better": S.count_bgs(rep1)[0], "same": S.count_bgs(rep1)[1], "worse": S.count_bgs(rep1)[2], "mean": S.mean(rep1) if rep1 else math.nan,
          "se": S.se_mean(rep1) if len(rep1) > 1 else math.nan, "n": len(rep1)}
    budget_ok = budget_runs > 0 and full_runs / budget_runs >= 0.75
    reps = max((len(per.get(meth, [])) for per in runs.values()), default=0)
    return {"w": w, "T": 60.0, "reps": reps, "cmp": c, "names": names, "diffs": diffs, "runs_with_windows": budget_runs, "passes_full": full_runs, "local_opt": exh,
            "budget_ok": budget_ok, "decision": ev.decide_k6(budget_ok, c), "alone_proven": sorted(alone_proven), "per_rep": S.count_bgs(rep_pairs) if rep_pairs else (0, 0, 0),
            "n_runs": n_runs, "n_no_sol": n_no_sol, "rep1": c1}


def det_summary(t: dict) -> dict:
    """Wiederholbarkeit: zählende Fassung (Fingerabdruck in zwei getrennten Prozessen a, b) und Zeit-Fassung (Knoten, Iterationen)."""
    out = {}
    for inst, per in t["det"].items():
        ca, cb = per.get("det_a", []), per.get("det_b", [])
        fa = {(r["k"], r["seed"]): r["fingerprint"] for r in ca}
        fb = {(r["k"], r["seed"]): r["fingerprint"] for r in cb}
        same = [fa[k] == fb[k] for k in fa if k in fb]
        seeds = {}
        for (k, sd), fp in fa.items():
            seeds.setdefault(sd, set()).add(fp)
        za = per.get("det_a_Z", []) + per.get("det_b_Z", [])
        out[inst] = {"count_same": all(same) and bool(same), "n_pairs": len(same), "seeds_differ": len(seeds) > 1 and len({next(iter(v)) for v in seeds.values()}) > 1,
                     "time_values_equal": len({r["obj"] for r in za}) == 1 if za else None, "time_nodes": sorted({r["nodes"] for r in za}), "time_iters": sorted({r["iters"] for r in za}),
                     "time_n": len(za)}
    return out


def decide_k3(span_alone: float, span_rins: float) -> bool:
    """K3 „Fixieren streut weniger“: gilt nur, wenn die mittlere Spanne des Fixierens unter der Hälfte der des Lösers allein liegt."""
    return span_rins < 0.5 * span_alone


def headline(t: dict) -> dict:
    """Kernaussagen aus den Tabellen, nach den vorab festgelegten Regeln K1 bis K3 (Kopf von tools/fnl_make_tables.py). Rückgabe: Sätze je Aussage und die Entscheidungen."""
    T, reps = t["meta"]["T"], t["meta"]["reps"]
    out: dict = {"k1": {}, "k2": {}, "k3": {}, "lines": [], "lines_k2": [], "lines_k3": []}
    for spec in ("CFLP40x200", "CFLP25x120", "GAP10x150", "MKP100x5"):
        if not TB.instances(t, spec):
            continue
        e = e1_family(t, spec)
        c = e["cmp"]
        fl = ev.family_label(spec)
        tail = ""
        if spec.startswith("CFLP"):
            out["k1"][spec] = e["k1"]
            tail = f"; mittlere Differenz {ev.sgn(c['mean'], 2)} ± {ev.de(c['se'], 2)} Prozentpunkte der Lücke ({e['k1']})"
            sa, sr, sz = e["spanne"].get("alone"), e["spanne"].get("rins_std"), e["spanne"].get("rand_std")
            if sa is not None and sr is not None:
                out["k3"][spec] = decide_k3(sa, sr)
                out["lines_k3"].append(f"**{fl}:** Spanne des Zielwerts über die {reps} Wiederholungen (Mittel über die Instanzen): Löser allein {ev.de(sa, 2)} %, Fixieren {ev.de(sr, 2)} %"
                                       + (f", zufälliges Fixieren {ev.de(sz, 2)} %" if sz is not None else "")
                                       + f"; das Fixieren streut {'weniger' if out['k3'][spec] else 'nicht klar weniger'} (Regel: unter der Hälfte der Spanne des Lösers allein).")
        out["lines"].append(f"**{fl}** ({c['n']} Instanzen): Fixieren besser in {c['better']}, gleich in {c['same']}, schlechter in {c['worse']}{tail}.")
    for spec in ("CFLP40x200", "CFLP25x120"):
        if TB.instances(t, spec):
            e2 = e2_family(t, spec)
            c = e2["cmp"]
            out["k2"][spec] = e2["k2"]
            out["lines_k2"].append(f"**{ev.family_label(spec)}:** zufälliges Fixieren mit derselben Startquote gegen RINS-artiges: RINS-artig besser in {c['worse']}, gleich in {c['same']}, schlechter in {c['better']} "
                                   f"von {c['n']} Instanzen; mittlere Differenz {ev.sgn(c['mean'], 1)} ± {ev.de(c['se'], 1)} Prozentpunkte der Lücke ({e2['k2']}).")
    out["T"], out["reps"] = T, reps
    return out
