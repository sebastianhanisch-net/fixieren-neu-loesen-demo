"""Eingefrorene Tabellen: die Datei folgt genau aus den Rohläufen (`tools/fnl_make_tables.py --check`), und die Rohläufe sind vollständig und in sich stimmig."""

import subprocess
import sys
from pathlib import Path

import fnl_tables as TB

ROOT = Path(__file__).resolve().parent.parent
MAIN_FAMILIES = {"CFLP40x200": 14, "CFLP25x120": 13, "GAP10x150": 3, "MKP100x5": 2}


def test_check_des_erzeugers_ist_gruen():
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT / "tools" / "fnl_make_tables.py"), "--check"], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, timeout=300, cwd=str(ROOT))
    assert r.returncode == 0, r.stdout + r.stderr


def test_tabellen_gleich_neu_gebildet_aus_den_rohlaeufen(raw):
    assert TB.dumps(TB.build_tables(raw)) + "\n" == TB.TABLES_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")


def test_hauptmessung_ist_vollstaendig(tables, raw):
    assert {f: len(TB.instances(tables, f)) for f in MAIN_FAMILIES} == MAIN_FAMILIES
    methods = {d["method"] for d in raw["main"]}
    assert methods >= {"alone", "alone_e05", "alone_ws", "rins_std", "rand_std"}
    reps = tables["meta"]["reps"]
    for inst, per in tables["main"].items():
        for m, e in per.items():
            assert e["rep"] == list(range(1, reps + 1)), (inst, m)
    keys = [(d["inst"], d["method"], d["rep"]) for d in raw["main"]]
    assert len(keys) == len(set(keys))                              # keine doppelte Zeile


def test_bezug_ist_nie_schlechter_als_ein_lauf_und_optimum_nur_mit_zweitem_verfahren(tables, raw):
    for inst, b in tables["bezug"].items():
        objs = [d["obj"] for d in raw["main"] if d["inst"] == inst and d["obj"] is not None]
        assert all(o >= b["value"] - 1e-6 * max(1.0, abs(b["value"])) for o in objs), inst
    for d in raw["ref"]:
        if tables["bezug"].get(d["inst"], {}).get("art") == "Optimum":
            assert d["proven"] and d["scipy_agree"]
    assert tables["meta"]["conflicts"] == []


def test_alle_luecken_nicht_negativ_gegen_den_bezug(tables):
    for per in tables["main"].values():
        for e in per.values():
            assert all(g is None or g >= -1e-9 for g in e["gap"])
