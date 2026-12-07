"""Erzeuger der eingefrorenen Messtabellen von „Festhalten und neu lösen“ (`data/raw_*.jsonl` → `data/fnl_tables.json`).

Aufruf (Test-venv, immer `OMP_NUM_THREADS=1`, `< /dev/null`; höchstens ein Rechenprozess zur Zeit):
  fnl_make_tables.py measure <block> [--max-seconds S] [--tag a|b]   misst einen Block und hängt Zeilen an (setzt nach Abbruch fort)
      Blöcke: ref, tune, main, live5, lb, fo, det (mit --tag a oder b, zwei getrennte Prozesse)
  fnl_make_tables.py build                                            bildet die Tabellen aus den Rohläufen und schreibt `data/fnl_tables.json`
  fnl_make_tables.py --check                                          prüft, dass die Datei der Tabellen genau aus den Rohläufen folgt (Exit-Code 1 sonst)

Die Läufe laufen auf Zeitgrenzen und sind nicht wiederholbar; die Rohläufe im Repository sind die Messung, die Tabellen folgen aus ihnen.

======================================================================================================================================
ENTSCHEIDUNGSKRITERIEN, VOR DEN LÄUFEN FESTGELEGT (2026-12-06; die Zahlen des Plans sind Erwartungen, keine Ergebnisse)
======================================================================================================================================
Gleiche Bedingungen für alle Verfahren: ein Thread, T = 10 s Gesamtzeit je Lauf (Live-Voreinstellung 5 s), 3 Wiederholungen (Zufalls-Seed des Lösers 1 bis 3),
gleiche Instanzen. Der Löser allein läuft in DREI Zeilen: ohne Warmstart (`alone`), mit Heuristik-Aufwand 0,5 (`alone_e05`) und mit Warmstart (`alone_ws`,
Vorlauf 0,3·T wie beim Fixieren, dann Neustart mit `setSolution`). Das Fixieren bekommt keine Hilfe, die der Löser nicht auch bekommt: derselbe Vorlauf.
Abgestimmt wird auf getrennten Instanzen (Zufalls-Seeds 101 und 102 jeder Familie, nie auf den Messinstanzen); die Abstimmung ändert nur (fa, sub).
Bezug je Instanz: bewiesenes Optimum (Löser UND scipy.milp mit mip_rel_gap = 0 nennen denselben Wert), sonst bester bekannter Wert über alle Läufe.

K0 Abstimmung: Raster fa in {0,2; 0,3; 0,5} × sub in {0,1; 0,2; 0,4}, 8 Instanzen (CFLP 40×200, CFLP 25×120, GAP 10×150, MKP 100×5, je Seeds 101 und 102),
   1 Lauf je Zelle. Gewählt: kleinste mittlere Lücke (gegen den besten Wert aller Abstimmungsläufe der Instanz); bei Abstand unter 0,0005 Punkten
   zum Standard (0,3; 0,2) gewinnt der Standard (dann gibt es kein eigenes Verfahren „abgestimmt“, und der Text sagt es).
K1 „Fixieren (RINS-artig, Standard) schlägt den Löser allein“, je Familie (CFLP 40×200, CFLP 25×120) auf allen gemessenen Instanzen:
   bestätigt: besser in mindestens 2/3 der Instanzen UND mittlere Differenz der Lücke unter −2 Standardfehlern;
   widerlegt: besser in höchstens der Hälfte der Instanzen ODER mittlere Differenz über −1 Standardfehler; sonst „nicht entschieden“.
   Eine Schlagzeile über beide Familien oder über alle Instanzen wird nicht gebildet, wenn K1 in einer Familie widerlegt ist.
K2 „Zufälliges Fixieren gleicher Menge ist schlechter als RINS-artiges“, je Familie: klar, wenn RINS-artig in mindestens 2/3 der Instanzen besser ist UND die
   mittlere Differenz (rand − rins) über +2 Standardfehlern liegt; „gleich gut“, wenn der Betrag der mittleren Differenz unter 2 Standardfehlern bleibt.
K3 „Fixieren streut weniger“: Spanne des Zielwerts (max − min über die 3 Wiederholungen, in % des Mittels) je Familie, Mittel über die Instanzen; gilt
   nur, wenn die mittlere Spanne des Fixierens unter der Hälfte der des Lösers allein liegt.
K4 Stichprobenfalle: Zählung „besser“ des Fixierens für die ersten vier Seeds (1 bis 4) gegen die Zählung über alle 14 Instanzen der Familie.
K5 Local Branching: „k < d ⇒ die gefundene Optimallösung liegt nicht im Teil-MIP“ gilt, wenn es keinen Gegenfall gibt (Treffer trotz k < d).
K6 Fix-and-Optimize (CLSP 60×24, T = 60 s, Vorlauf 0,2·T, Fenster-Teil-MIP 0,1·T, Seeds mit zulässiger Lösung im 10-s-Prüflauf, 2 Wiederholungen):
   Budget reicht, wenn in mindestens 75 % der Läufe mit Fenstern mindestens ein vollständiger Durchgang fertig wird. „F&O bringt etwas“ nur, wenn das Budget
   reicht UND die mittlere gepaarte Differenz zu `alone` (Prozent des Zielwerts) mehr als 2 Standardfehler unter null liegt UND mehr als die Hälfte der Instanzen
   besser ist; sonst „nicht von null zu trennen“ (bei Differenz über +2 Standardfehlern „schlechter“).
K7 Wiederholbarkeit: Hypothese vorab: die zählende Fassung ist über zwei getrennte Prozesse bitgleich (Fingerabdruck über Zielwerte, Status, Knoten, Iterationen),
   die Zeit-Fassung nicht (Knoten und Iterationen weichen ab).
Zahlen des Plans (für den Vergleich in der README, nicht für die Entscheidung): CFLP 40×200 8/0/6 von 14, CFLP 25×120 6/2/5 von 13, rand schlechter in 13 von 14.
======================================================================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fnl_fix as F  # noqa: E402
import fnl_fo as O  # noqa: E402
import fnl_highs as H  # noqa: E402
import fnl_lb as L  # noqa: E402
import fnl_tables as TB  # noqa: E402
from fnl_generate import make_instance  # noqa: E402

DATA = TB.DATA

MAIN = [("CFLP40x200", [1, 2, 3, 4] + list(range(21, 31))), ("CFLP25x120", [1, 2, 3] + list(range(21, 31))), ("GAP10x150", [1, 2, 3]), ("MKP100x5", [1, 2])]
TUNE = [("CFLP40x200", [101, 102]), ("CFLP25x120", [101, 102]), ("GAP10x150", [101, 102]), ("MKP100x5", [101, 102])]
GRID_FA, GRID_SUB = (0.2, 0.3, 0.5), (0.1, 0.2, 0.4)
LB_SETS = [("CFLP25x120", [1, 2, 3], 10.0, [2, 5, 10, 20, 40, 80, 160]), ("GAP10x120", [1, 2, 3, 4], 10.0, [2, 5, 10, 20, 40, 80, 160]),
           ("GAP10x60", [1, 2, 3, 4], 3.0, [5, 10, 20, 40]), ("GAP10x80", [1, 2, 3, 4], 3.0, [5, 10, 20, 40])]
LB_NOWARM = (10, 40, 80)
FO_SEEDS_SCREEN = list(range(1, 15))
FO_T, FO_REPS = 60.0, 2
DET = [("GAP10x150", 2, 60, 15, 6), ("CFLP25x120", 1, 30, 20, 6), ("CFLP40x200", 21, 1, 20, 4)]
T_MAIN = 10.0
REPS = 3


def seeds_of(sets):
    return [(spec, s) for spec, ss in sets for s in ss]


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()] if os.path.exists(path) else []


class Sink:
    def __init__(self, name, key):
        self.path = DATA / name
        DATA.mkdir(exist_ok=True)
        self.key = key
        self.done = {key(d) for d in read(self.path)}
        self.fh = open(self.path, "a", encoding="utf-8")

    def write(self, d):
        self.fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        self.fh.flush()
        self.done.add(self.key(d))

    def close(self):
        self.fh.close()


def scipy_optimum(m, time_limit=120.0):
    """Zweites Verfahren für Optima: scipy.milp (HiGHS in der Fassung von scipy, nicht 1.16.1), mip_rel_gap = 0; Status 0 allein ist kein Beweis, der Wert wird verglichen."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix
    res = milp(m.c, integrality=m.integrality, bounds=Bounds(m.lb, m.ub), constraints=LinearConstraint(csr_matrix((m.A.data, m.A.indices, m.A.indptr), shape=m.A.shape), m.rlo, m.rhi),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    return (float(res.fun) if (res.x is not None and res.status == 0) else None), int(res.status)


def reference(m, limit):
    s = H.solve(m, limit, seed=0)
    d = {"inst": m.name, "T": limit, "obj": s.obj if s.feasible else None, "proven": s.proven, "dual": s.dual, "seconds": round(s.seconds, 2),
         "nodes": s.nodes, "status": s.status}
    if s.proven:
        sc, st = scipy_optimum(m)
        d["scipy"], d["scipy_status"] = sc, st
        d["scipy_agree"] = bool(sc is not None and abs(sc - s.obj) <= 1e-6 * max(1.0, abs(s.obj)))
    return d, s


def run_method(m, method, T, rep, tuned):
    if method == "alone":
        return F.alone(m, T, seed=rep)
    if method == "alone_e05":
        return F.alone(m, T, seed=rep, effort=0.5)
    if method == "alone_ws":
        return F.alone_ws(m, T, seed=rep, fa=F.STD_FA)
    if method == "rins_std":
        return F.fixing(m, T, "rins", F.STD_FA, F.STD_SUB, seed=rep)
    if method == "rins_abg":
        return F.fixing(m, T, "rins", tuned["fa"], tuned["sub"], seed=rep)
    if method == "rand_std":
        return F.fixing(m, T, "rand", F.STD_FA, F.STD_SUB, seed=rep)
    raise ValueError(method)


def block_ref(a):
    sink = Sink("raw_ref.jsonl", lambda d: d["inst"])
    t0 = time.time()
    todo = [(spec, s, 40.0 if spec == "CFLP40x200" else 60.0) for spec, s in seeds_of(MAIN)]
    for spec, s, limit in todo:
        m = make_instance(spec, s)
        if m.name in sink.done:
            continue
        if time.time() - t0 > a.max_seconds:
            print("Zeit aufgebraucht", flush=True)
            break
        d, _ = reference(m, limit)
        sink.write(d)
        print("REF", d["inst"], d["obj"], d["proven"], d.get("scipy"), d.get("scipy_agree"), d["seconds"], flush=True)
    sink.close()


def block_tune(a):
    sink = Sink("raw_tune.jsonl", lambda d: (d["inst"], d["method"], d.get("fa"), d.get("sub")))
    t0 = time.time()
    for spec, s in seeds_of(TUNE):
        m = make_instance(spec, s)
        jobs = [("alone", None, None)] + [("rins", fa, sub) for fa in GRID_FA for sub in GRID_SUB]
        for method, fa, sub in jobs:
            if (m.name, method, fa, sub) in sink.done:
                continue
            if time.time() - t0 > a.max_seconds:
                print("Zeit aufgebraucht", flush=True)
                sink.close()
                return
            r = F.alone(m, T_MAIN, seed=1) if method == "alone" else F.fixing(m, T_MAIN, "rins", fa, sub, seed=1)
            d = r.as_dict()
            d.update({"inst": m.name, "method": method, "fa": fa, "sub": sub, "T": T_MAIN})
            sink.write(d)
            print("TUNE", m.name, method, fa, sub, d["obj"], d["seconds"], flush=True)
    sink.close()


def tuned_from_raw():
    tuned, _ = TB.tuned_setting(read(DATA / "raw_tune.jsonl"))
    return tuned


def block_main(a):
    tuned = tuned_from_raw()
    tuned_is_std = (tuned["fa"], tuned["sub"]) == (F.STD_FA, F.STD_SUB)
    methods = [m for m in TB.MAIN_METHODS if not (m == "rins_abg" and tuned_is_std)]
    print("abgestimmt:", tuned, "= Standard" if tuned_is_std else "", "Verfahren:", methods, flush=True)
    sink = Sink("raw_main.jsonl", lambda d: (d["inst"], d["method"], d["rep"]))
    t0 = time.time()
    for spec, s in seeds_of(MAIN):
        m = make_instance(spec, s)
        for rep in range(1, REPS + 1):
            for method in methods:
                if (m.name, method, rep) in sink.done:
                    continue
                if time.time() - t0 > a.max_seconds:
                    print("Zeit aufgebraucht", flush=True)
                    sink.close()
                    return
                r = run_method(m, method, T_MAIN, rep, tuned)
                d = r.as_dict()
                d.update({"inst": m.name, "spec": spec, "seed": s, "method": method, "rep": rep, "T": T_MAIN,
                          "fa": tuned["fa"] if method == "rins_abg" else F.STD_FA, "sub": tuned["sub"] if method == "rins_abg" else F.STD_SUB})
                sink.write(d)
                print(f"{m.name:16s} {method:10s} rep{rep} obj={d['obj']} t={d['seconds']:.1f} sub={d['n_sub']} proven={d['proven']}", flush=True)
    sink.close()


def block_live5(a):
    sink = Sink("raw_live5.jsonl", lambda d: (d["inst"], d["method"]))
    for s in range(21, 31):
        m = make_instance("CFLP40x200", s)
        for method in ("alone", "rins_std"):
            if (m.name, method) in sink.done:
                continue
            r = F.alone(m, 5.0, seed=1) if method == "alone" else F.fixing(m, 5.0, "rins", F.STD_FA, F.STD_SUB, seed=1)
            d = r.as_dict()
            d.update({"inst": m.name, "method": method, "T": 5.0, "rep": 1})
            sink.write(d)
            print("LIVE5", m.name, method, d["obj"], flush=True)
    sink.close()


def block_lb(a):
    sink = Sink("raw_lb.jsonl", lambda d: (d["kind"], d["inst"], d.get("k"), d.get("warm")))
    t0 = time.time()
    for spec, seeds, limit, ks in LB_SETS:
        for s in seeds:
            m = make_instance(spec, s)
            info = next((d for d in read(sink.path) if d["kind"] == "info" and d["inst"] == m.name), None)
            if info is None:
                if time.time() - t0 > a.max_seconds:
                    print("Zeit aufgebraucht", flush=True)
                    sink.close()
                    return
                ref, rs = reference(m, 90.0)
                weak = L.weak_incumbent(m)
                info = {"kind": "info", "inst": m.name, "opt": ref["obj"], "opt_proven": bool(ref["proven"] and ref.get("scipy_agree")),
                        "inc": weak.obj if weak.feasible else None, "weak_status": weak.status, "n_bin": int(len(m.bin_idx)),
                        "dist": L.hamming_distance(m, weak.x, rs.x) if (weak.feasible and rs.feasible) else None, "limit": limit,
                        "scipy": ref.get("scipy"), "ref_seconds": ref["seconds"]}
                sink.write(info)
                print("LBINFO", {k: v for k, v in info.items()}, flush=True)
            else:
                weak = L.weak_incumbent(m)
            if not info["opt_proven"] or info["inc"] is None or info["inc"] <= info["opt"] + 1e-6 * max(1.0, abs(info["opt"])):
                continue   # kein bewiesenes Optimum oder Inkumbent schon optimal: nichts zu schließen
            for k in ks:
                for warm in (True, False):
                    if not warm and (k not in LB_NOWARM or limit != 10.0):
                        continue
                    if ("step", m.name, k, warm) in sink.done:
                        continue
                    if time.time() - t0 > a.max_seconds:
                        print("Zeit aufgebraucht", flush=True)
                        sink.close()
                        return
                    st = L.local_branching_step(m, weak.x, k, limit, seed=0, warm=warm)
                    d = {"kind": "step", "inst": m.name, "k": k, "warm": warm, "limit": limit, "obj": st.obj if st.feasible else None,
                         "proven_sub": bool(st.proven), "seconds": round(st.seconds, 3), "nodes": st.nodes, "status": st.status}
                    sink.write(d)
                    print("LB", m.name, "k", k, "warm", warm, d["obj"], "opt", info["opt"], "inc", info["inc"], d["proven_sub"], flush=True)
    sink.close()


def block_fo(a):
    sink = Sink("raw_fo.jsonl", lambda d: (d["kind"], d["inst"], d.get("method"), d.get("rep")))
    t0 = time.time()
    seeds = []
    for s in FO_SEEDS_SCREEN:
        m = make_instance("CLSP60x24", s)
        if ("screen", m.name, None, None) not in sink.done:
            sol = H.solve(m, 10.0, seed=0)
            sink.write({"kind": "screen", "inst": m.name, "seed": s, "feasible": bool(sol.feasible), "status": sol.status})
            print("SCREEN", m.name, sol.feasible, sol.status, flush=True)
    seeds = [d["seed"] for d in read(sink.path) if d["kind"] == "screen" and d["feasible"]]
    for rep in range(1, FO_REPS + 1):
        for s in seeds:
            m = make_instance("CLSP60x24", s)
            for method in ("alone", "fo_w6", "fo_w4"):
                if ("run", m.name, method, rep) in sink.done:
                    continue
                if time.time() - t0 > a.max_seconds:
                    print("Zeit aufgebraucht", flush=True)
                    sink.close()
                    return
                r = F.alone(m, FO_T, seed=rep) if method == "alone" else O.fix_and_optimize(m, FO_T, int(method[-1]), O.FA, O.SUB, seed=rep)
                d = r.as_dict()
                d.update({"kind": "run", "inst": m.name, "seed": s, "method": method, "rep": rep, "T": FO_T})
                sink.write(d)
                print("FO", m.name, method, "rep", rep, d["obj"], "t", d["seconds"], "Durchgänge", d.get("passes"), "von", d.get("per_pass"), d["note"], flush=True)
    sink.close()


def block_det(a):
    tag = a.tag
    sink = Sink(f"raw_det_{tag}.jsonl", lambda d: (d["inst"], d["variant"], d["k"]))
    for fam, seed, n_a, n_s, kk in DET:
        m = make_instance(fam, seed)
        for k in (1, 2):
            if (m.name, "Z", k) in sink.done:
                continue
            r = F.fixing(m, 4.0, "rins", seed=1)
            d = {"inst": m.name, "variant": "Z", "k": k, "obj": r.as_dict()["obj"], "n_sub": r.n_sub, "nodes": r.nodes, "iters": r.iters, "phi_end": r.extra.get("phi_end")}
            sink.write(d)
            print("DET-Z", d, flush=True)
        for k, sd in ((1, 1), (2, 1), (3, 2)):
            if (m.name, "C", k) in sink.done:
                continue
            c = F.fixing_count(m, n_a, n_s, kk, sd)
            d = {"inst": m.name, "variant": "C", "k": k, "seed": sd, "fingerprint": c["fingerprint"], "final": c["final"], "nodes": c["nodes"],
                 "iters": c["iters"], "safety": c["safety"], "n_a": n_a, "n_s": n_s, "K": kk}
            sink.write(d)
            print("DET-C", {kk_: v for kk_, v in d.items()}, flush=True)
    sink.close()


def build():
    raw = TB.load_raw()
    tables = TB.build_tables(raw)
    return TB.dumps(tables) + "\n", tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=["measure", "build"])
    ap.add_argument("block", nargs="?")
    ap.add_argument("--max-seconds", type=float, default=1e9)
    ap.add_argument("--tag", default="a")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        text, tables = build()
        have = TB.TABLES_PATH.read_text(encoding="utf-8") if TB.TABLES_PATH.exists() else ""
        if have != text:
            print("FEHLER: data/fnl_tables.json folgt nicht aus den Rohläufen (python tools/fnl_make_tables.py build)")
            sys.exit(1)
        if tables["meta"]["conflicts"]:
            print("FEHLER: Läufe unter dem bewiesenen Optimum:", tables["meta"]["conflicts"])
            sys.exit(1)
        print("OK: Tabellen folgen aus den Rohläufen", {k: v for k, v in tables["meta"]["n_runs"].items()})
        return
    if a.cmd == "build":
        text, tables = build()
        TB.TABLES_PATH.write_text(text, encoding="utf-8", newline="\n")
        print("geschrieben:", TB.TABLES_PATH, "Konflikte:", tables["meta"]["conflicts"])
        return
    if a.cmd == "measure":
        {"ref": block_ref, "tune": block_tune, "main": block_main, "live5": block_live5, "lb": block_lb, "fo": block_fo, "det": block_det}[a.block](a)
        print("FERTIG", a.block, flush=True)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
