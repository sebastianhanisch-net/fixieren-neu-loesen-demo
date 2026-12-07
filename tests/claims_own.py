"""Zweite, unabhängige Auswertung der Rohläufe (numpy, ohne `fnl_stats`, `fnl_tables`, `fnl_report`) und die Textbausteine, die in der README stehen.

`snippets(raw)` liefert je Schlüssel den Text, den die README an der Stelle `@@SCHLÜSSEL@@` enthalten muss; `tests/test_claims.py` prüft, dass jeder Baustein in der README steht,
und das Werkzeug zum Einsetzen benutzt dieselbe Funktion. Die Zahlen sind also nie aus den Auswertungsfunktionen der App abgeschrieben."""

from __future__ import annotations

import math

import numpy as np

FAMS = ("CFLP40x200", "CFLP25x120", "GAP10x150", "MKP100x5")
TOL = 5e-4


def de(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def sg(x, nd=1):
    return ("+" if x > 0 else "") + de(x, nd)


def seed_of(name):
    return int(name.rsplit("-s", 1)[1])


def bgs(d, tol=TOL):
    d = np.asarray(d, dtype=float)
    return int((d < -tol).sum()), int((np.abs(d) <= tol).sum()), int((d > tol).sum())


def se(d):
    d = np.asarray(d, dtype=float)
    return float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


class Own:
    def __init__(self, raw):
        best = {}
        for key in ("ref", "main", "live5"):
            for d in raw[key]:
                if d.get("obj") is not None:
                    best[d["inst"]] = min(best.get(d["inst"], math.inf), d["obj"])
        self.best = best
        self.raw = raw
        self.gap = {}
        for d in raw["main"]:
            if d["obj"] is not None:
                self.gap.setdefault((d["inst"], d["method"]), {})[d["rep"]] = 100.0 * (d["obj"] - best[d["inst"]]) / abs(best[d["inst"]])
        self.obj = {}
        for d in raw["main"]:
            if d["obj"] is not None:
                self.obj.setdefault((d["inst"], d["method"]), []).append(d["obj"])
        self.insts = {f: sorted({d["inst"] for d in raw["main"] if d["spec"] == f}, key=seed_of) for f in FAMS}

    def mean_gap(self, inst, method):
        return float(np.mean(list(self.gap[(inst, method)].values())))

    def diffs(self, fam, base, other, insts=None):
        return np.array([self.mean_gap(i, other) - self.mean_gap(i, base) for i in (insts or self.insts[fam])])

    @staticmethod
    def bgs(d, tol=TOL):
        return bgs(d, tol)

    def spanne(self, inst, method):
        o = np.array(self.obj[(inst, method)])
        return 100.0 * (o.max() - o.min()) / abs(o.mean())

    def mean_spanne(self, fam, method):
        return float(np.mean([self.spanne(i, method) for i in self.insts[fam]]))

    def rep_diffs(self, fam, base, other):
        out = []
        for i in self.insts[fam]:
            for r, g in self.gap[(i, base)].items():
                out.append(self.gap[(i, other)][r] - g)
        return np.array(out)

    # --- Abstimmung -----------------------------------------------------------------------------------------------------------------------
    def tune(self):
        rows = [d for d in self.raw["tune"] if d["obj"] is not None]
        best = {}
        for d in rows:
            best[d["inst"]] = min(best.get(d["inst"], math.inf), d["obj"])
        cells = {}
        for d in rows:
            g = 100.0 * (d["obj"] - best[d["inst"]]) / abs(best[d["inst"]])
            key = "alone" if d["method"] == "alone" else (d["fa"], d["sub"])
            cells.setdefault(key, []).append(g)
        return {k: float(np.mean(v)) for k, v in cells.items()}, len({d["inst"] for d in rows})

    # --- Zeitgrenze 5 s ------------------------------------------------------------------------------------------------------------------
    def live5(self):
        rows = [d for d in self.raw["live5"] if d["obj"] is not None]
        per = {}
        for d in rows:
            per.setdefault(d["inst"], {})[d["method"]] = 100.0 * (d["obj"] - self.best[d["inst"]]) / abs(self.best[d["inst"]])
        names = sorted((i for i, v in per.items() if "alone" in v and "rins_std" in v), key=seed_of)
        d5 = [per[i]["rins_std"] - per[i]["alone"] for i in names]
        d10 = [self.mean_gap(i, "rins_std") - self.mean_gap(i, "alone") for i in names]
        return names, bgs(d5), bgs(d10)

    def live5_diffs(self):
        """Differenzen (Fixieren − Löser allein, Prozentpunkte der Lücke) bei 5 s (ein Lauf) und bei 10 s (Mittel) auf denselben Instanzen."""
        per = {}
        for d in (d for d in self.raw["live5"] if d["obj"] is not None):
            per.setdefault(d["inst"], {})[d["method"]] = 100.0 * (d["obj"] - self.best[d["inst"]]) / abs(self.best[d["inst"]])
        names = sorted((i for i, v in per.items() if "alone" in v and "rins_std" in v), key=seed_of)
        return (np.array([per[i]["rins_std"] - per[i]["alone"] for i in names]),
                np.array([self.mean_gap(i, "rins_std") - self.mean_gap(i, "alone") for i in names]))

    # --- Local Branching -----------------------------------------------------------------------------------------------------------------
    def lb(self, k, warm=True, prefix=""):
        info = {d["inst"]: d for d in self.raw["lb"] if d["kind"] == "info"}
        steps = {(d["inst"], d["k"], d["warm"]): d for d in self.raw["lb"] if d["kind"] == "step"}
        vals = []
        for n, i in info.items():
            if not n.startswith(prefix) or i["limit"] != 10.0 or not i["opt_proven"] or i["inc"] <= i["opt"] + 1e-9:
                continue
            s = steps.get((n, k, warm))
            if s is None or s["obj"] is None:
                continue
            vals.append(100.0 * (i["inc"] - s["obj"]) / (i["inc"] - i["opt"]))
        return float(np.mean(vals)), len(vals)

    def lb_below_rows(self):
        """Zeilen mit k < d (alle Radien, alle Instanzen, warm und kalt): Zahl und Zahl der Treffer des Optimalwerts."""
        info = {d["inst"]: d for d in self.raw["lb"] if d["kind"] == "info"}
        n_rows = hits = 0
        for d in self.raw["lb"]:
            if d["kind"] != "step":
                continue
            i = info[d["inst"]]
            if i["limit"] != 10.0 or not i["opt_proven"] or i["inc"] <= i["opt"] + 1e-9:
                continue
            if d["k"] < i["dist"]:
                n_rows += 1
                hits += int(d["obj"] is not None and abs(d["obj"] - i["opt"]) <= 1e-6 * max(1.0, abs(i["opt"])))
        return n_rows, hits

    # --- Fix-and-Optimize ------------------------------------------------------------------------------------------------------------------
    def fo(self, w):
        runs = [d for d in self.raw["fo"] if d["kind"] == "run"]
        diffs = []
        for inst in sorted({d["inst"] for d in runs}, key=seed_of):
            a = [d["obj"] for d in runs if d["inst"] == inst and d["method"] == "alone" and d["obj"] is not None]
            f = [d["obj"] for d in runs if d["inst"] == inst and d["method"] == f"fo_w{w}" and d["obj"] is not None]
            if a and f:
                diffs.append(100.0 * (np.mean(f) - np.mean(a)) / abs(np.mean(a)))
        return np.array(diffs)

    def fo_no_solution(self):
        """Läufe von Fix-and-Optimize ohne Zielwert (der Vorlauf fand keine zulässige Lösung): (Zahl, Zahl aller Läufe, Namen mit Wiederholung)."""
        runs = [d for d in self.raw["fo"] if d["kind"] == "run" and d["method"].startswith("fo_w")]
        none = [d for d in runs if d["obj"] is None]
        return len(none), len(runs), sorted({(d["inst"], d["rep"]) for d in none})

    def fo_rep1(self, w):
        """Gepaarte Differenzen (Prozent des Zielwerts) nur der Wiederholung 1: Fix-and-Optimize gegen den Löser allein, je Instanz."""
        runs = [d for d in self.raw["fo"] if d["kind"] == "run" and d["rep"] == 1 and d["obj"] is not None]
        a = {d["inst"]: d["obj"] for d in runs if d["method"] == "alone"}
        f = {d["inst"]: d["obj"] for d in runs if d["method"] == f"fo_w{w}"}
        return np.array([100.0 * (f[i] - a[i]) / abs(a[i]) for i in sorted(f, key=seed_of) if i in a])

    def fo_passes(self):
        runs = [d for d in self.raw["fo"] if d["kind"] == "run" and d["method"].startswith("fo_w") and d.get("windows", 0) > 0]
        return len(runs), sum(1 for d in runs if d["passes"] >= 1)

    # --- Wiederholbarkeit -----------------------------------------------------------------------------------------------------------------
    def det(self):
        a = {(d["inst"], d["k"]): d for d in self.raw["det_a"] if d["variant"] == "C"}
        b = {(d["inst"], d["k"]): d for d in self.raw["det_b"] if d["variant"] == "C"}
        insts = sorted({k[0] for k in a})
        same = sum(1 for i in insts if all(a[(i, k)]["fingerprint"] == b[(i, k)]["fingerprint"] for k in (1, 2, 3)))
        za = {(d["inst"], d["k"]): d for d in self.raw["det_a"] if d["variant"] == "Z"}
        zb = {(d["inst"], d["k"]): d for d in self.raw["det_b"] if d["variant"] == "Z"}
        z_same = 0
        for i in insts:
            runs = [za[(i, 1)], za[(i, 2)], zb[(i, 1)], zb[(i, 2)]]
            sig = {(r["obj"], r["nodes"], r["iters"]) for r in runs}
            z_same += int(len(sig) == 1)
        return len(insts), same, z_same


def snippets(raw) -> dict[str, str]:
    o = Own(raw)
    out: dict[str, str] = {}
    for fam, tag in (("CFLP40x200", "40"), ("CFLP25x120", "25")):
        d = o.diffs(fam, "alone", "rins_std")
        b, g, s = bgs(d)
        out[f"K1_{tag}"] = f"{b}/{g}/{s}, {sg(d.mean(), 2)} ± {de(se(d), 2)}"
        out[f"B_K1_{tag}"] = f"{b}/{g}/{s} von {len(d)} Instanzen ({sg(d.mean(), 2)} ± {de(se(d), 2)} Prozentpunkte)"
    for fam in ("GAP10x150", "MKP100x5"):
        b, g, s = bgs(o.diffs(fam, "alone", "rins_std"))
        out["B_GAP" if fam.startswith("GAP") else "B_MKP"] = f"{b}/{g}/{s}"
    insts = o.insts["CFLP40x200"]
    d = o.diffs("CFLP40x200", "alone", "rins_std")
    first = [x for i, x in zip(insts, d) if seed_of(i) <= 4]
    new = [x for i, x in zip(insts, d) if seed_of(i) >= 21]
    f3, n3 = bgs(first), bgs(new)
    out["FIRSTNEW"] = f"{f3[0]}/{f3[1]}/{f3[2]} in den ersten vier, {n3[0]}/{n3[1]}/{n3[2]} in den zehn neueren"
    out["B_FIRST"] = f"{f3[0]}/{f3[1]}/{f3[2]}"
    out["B_NEW"] = f"{n3[0]}/{n3[1]}/{n3[2]}"
    a3 = bgs(d)
    out["B_ALL"] = f"{a3[0]}/{a3[1]}/{a3[2]}"
    lo, hi = wilson(a3[0], len(d))
    out["B_WILSON"] = f"{de(lo, 2)} bis {de(hi, 2)}"
    b, g, s = bgs(o.rep_diffs("CFLP40x200", "alone", "rins_std"))
    out["B_REP_40"] = f"besser/gleich/schlechter {b}/{g}/{s}"
    b, g, s = bgs(o.rep_diffs("CFLP25x120", "alone", "rins_std"))
    out["B_REP_25"] = f"besser/gleich/schlechter {b}/{g}/{s}"
    dw = o.diffs("CFLP40x200", "alone", "alone_ws")
    bw = bgs(dw)
    out["B_WS"] = f"in {bw[0]} Instanzen besser, in {bw[1]} gleich, in {bw[2]} schlechter ({sg(dw.mean(), 2)} ± {de(se(dw), 2)})"
    dr = o.diffs("CFLP40x200", "alone_ws", "rins_std")
    br = bgs(dr)
    out["B_WSR"] = f"in {br[0]} besser, in {br[1]} gleich, in {br[2]} schlechter ({sg(dr.mean(), 2)} ± {de(se(dr), 2)})"
    de5 = o.diffs("CFLP40x200", "alone", "alone_e05")
    b5 = bgs(de5)
    out["B_E05"] = f"{b5[0]}/{b5[1]}/{b5[2]} ({sg(de5.mean(), 3)} ± {de(se(de5), 3)})"
    for fam, tag in (("CFLP40x200", "40"), ("CFLP25x120", "25")):
        dd = o.diffs(fam, "rins_std", "rand_std")          # positiv: Zufall schlechter, RINS-artig besser
        bb, gg, ss = bgs(dd)
        txt = f"{ss}/{gg}/{bb}, {sg(dd.mean(), 1)} ± {de(se(dd), 1)}"   # RINS-artig besser / gleich / schlechter
        out[f"K2_{tag}"] = txt
        out[f"B_K2_{tag}"] = f"{ss}/{gg}/{bb} von {len(dd)} Instanzen ({sg(dd.mean(), 1)} ± {de(se(dd), 1)} Prozentpunkte)"
    rr = bgs(-o.rep_diffs("CFLP40x200", "rins_std", "rand_std"))        # je Lauf aus Sicht von RINS-artig: besser = Zufall schlechter
    out["B_K2REP"] = f"RINS-artig in {rr[0]} von {sum(rr)} Läufen besser"
    # Rangkorrelation Startlücke gegen Rückstand des Zufalls
    start = []
    for i in insts:
        firsts = [d_["first_obj"] for d_ in raw["main"] if d_["inst"] == i and d_["method"] == "rins_std" and d_.get("first_obj") is not None]
        start.append(float(np.mean([100.0 * (v - o.best[i]) / abs(o.best[i]) for v in firsts])))
    diff = o.diffs("CFLP40x200", "rins_std", "rand_std")

    def ranks(v):
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):                       # Mittelränge bei Gleichstand
            m = v == val
            r[m] = r[m].mean()
        return r

    rho = float(np.corrcoef(ranks(np.array(start)), ranks(diff))[0, 1])
    out["B_CORR"] = de(rho, 2)
    for fam, tag in (("CFLP40x200", "40"), ("CFLP25x120", "25")):
        a_, r_, z_ = (o.mean_spanne(fam, m) for m in ("alone", "rins_std", "rand_std"))
        out[f"B_SP_A{tag}"], out[f"B_SP_R{tag}"], out[f"B_SP_Z{tag}"] = de(a_, 2), de(r_, 2), de(z_, 2)
    out["K3_40"] = f"Löser allein {de(o.mean_spanne('CFLP40x200', 'alone'), 2)} %, Fixieren {de(o.mean_spanne('CFLP40x200', 'rins_std'), 2)} %"
    out["K3_25"] = f"Löser allein {de(o.mean_spanne('CFLP25x120', 'alone'), 2)} %, Fixieren {de(o.mean_spanne('CFLP25x120', 'rins_std'), 2)} %"
    cells, n_t = o.tune()
    best_cell = min((k for k in cells if k != "alone"), key=lambda k: cells[k])
    std_cell = cells[(0.3, 0.2)]
    out["TUNE"] = f"fa {de(best_cell[0], 1)} / sub {de(best_cell[1], 1)}"
    out["B_TUNE"] = f"{de(cells[best_cell], 2)} % (abgestimmt: fa {de(best_cell[0], 1)}, sub {de(best_cell[1], 1)}) gegen {de(std_cell, 2)} % (Standard) und {de(cells['alone'], 2)} % (Löser allein)"
    for fam, tag in (("CFLP40x200", "40"), ("CFLP25x120", "25")):
        dd = o.diffs(fam, "alone", "rins_abg")
        bb, gg, ss = bgs(dd)
        out[f"B_TUNE_{tag}"] = f"{bb}/{gg}/{ss} ({sg(dd.mean(), 2)} ± {de(se(dd), 2)})"
    names5, c5, c10 = o.live5()
    out["B_T5"] = f"{c5[0]}/{c5[1]}/{c5[2]}"
    out["B_T10"] = f"{c10[0]}/{c10[1]}/{c10[2]}"
    ks = (10, 40, 80, 160)
    lbm = {k: o.lb(k)[0] for k in ks}
    out["B_LB"] = ", ".join(f"k = {k}: {de(lbm[k], 0)} %" for k in ks)
    out["LB"] = f"k = 10: {de(lbm[10], 0)} %, k = 40: {de(lbm[40], 0)} %"
    n_below, hits_below = o.lb_below_rows()
    out["B_LBN"] = str(n_below)
    out["B_LBW"] = ", ".join(f"k = {k}: {de(o.lb(k, warm=False)[0], 0)} % ohne gegen {de(lbm[k], 0)} % mit Warmstart" for k in (10, 40, 80))
    out["_LB_HITS"] = str(hits_below)
    for w in (4, 6):
        dd = o.fo(w)
        bb, gg, ss = bgs(dd)
        out[f"B_FO{w}"] = f"{bb}/{gg}/{ss} von {len(dd)} Instanzen ({sg(dd.mean(), 3)} ± {de(se(dd), 3)} % des Zielwerts)"
        out[f"FO{w}"] = f"{bb}/{gg}/{ss}, {sg(dd.mean(), 3)} ± {de(se(dd), 3)} %"
    n_w, n_full = o.fo_passes()
    out["B_FOPASS"] = f"{n_full} von {n_w}"
    n_none, n_all_runs, _ = o.fo_no_solution()
    out["B_FONONE"] = f"{n_none} von {n_all_runs} Läufen"
    d1 = o.fo_rep1(6)
    b1 = bgs(d1)
    out["B_FOREP1"] = f"{b1[0]}/{b1[1]}/{b1[2]} ({sg(d1.mean(), 3)} ± {de(se(d1), 3)}"
    out["B_FO24"] = f"{n_full} von {n_w + n_none}"
    # Aufgabenarten im Local Branching, Abstimmung gegen den Standard, 5 s
    out["B_LBFAM"] = ("CFLP 25×120, 3 Instanzen: " + ", ".join(f"k = {k}: {de(o.lb(k, prefix='CFLP')[0], 1 if k == 10 else 0)} %" for k in ks)
                      + "; GAP 10×120, 4 Instanzen: " + ", ".join(de(o.lb(k, prefix="GAP")[0], 0) + " %" for k in ks))
    for fam, tag in (("CFLP40x200", "40"), ("CFLP25x120", "25")):
        dd = o.diffs(fam, "rins_std", "rins_abg")
        out[f"B_ABG_STD_{tag}"] = f"{sg(dd.mean(), 2)} ± {de(se(dd), 2)}"
    d5, d10 = o.live5_diffs()
    out["B_T5MEAN"] = f"bei 5 s {sg(d5.mean(), 1)} ± {de(se(d5), 1)}, bei 10 s {sg(d10.mean(), 2)} ± {de(se(d10), 2)} Prozentpunkte"
    n_i, same, z_same = o.det()
    out["B_DET"] = f"{same} von {n_i} Instanzen in zwei getrennten Prozessen bitgleich"
    out["B_DETZ"] = f"{z_same} von {n_i} Instanzen mit gleichen Werten, Knoten und Iterationen"
    out["DET"] = f"{same} von {n_i} Instanzen bitgleich, Zeit-Fassung {z_same} von {n_i}"
    # Bezug
    ref = {d["inst"]: d for d in raw["ref"]}
    proven = {}
    for fam in FAMS:
        names = o.insts[fam]
        proven[fam] = sum(1 for i in names if ref[i].get("proven") and ref[i].get("obj") is not None and abs(ref[i]["obj"] - o.best[i]) <= 1e-9 * max(1.0, abs(o.best[i])))
    out["G_BEZUG"] = (f"Das bewiesene Optimum liegt bei {proven['CFLP25x120']} von {len(o.insts['CFLP25x120'])} Instanzen CFLP 25×120, {proven['GAP10x150']} von {len(o.insts['GAP10x150'])} GAP, "
                      f"{proven['MKP100x5']} von {len(o.insts['MKP100x5'])} MKP, aber nur bei {proven['CFLP40x200']} von {len(o.insts['CFLP40x200'])} Instanzen CFLP 40×200.")
    return out
