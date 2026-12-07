"""Wiederholbarkeit (Plan N5, Test 7): Einzelaufruf mit Knotengrenze und die zählende Fassung der Schleife sind bitgleich, auch über getrennte Prozesse;
die Zeit-Fassung nur als Band (Eigenschaften, nie ein Laufzeit-Schwellwert)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import fnl_fix as F
import fnl_generate as G
import fnl_highs as H
from fnl_model import check

CHILD = Path(__file__).resolve().parent / "det_child.py"


def _child() -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-X", "utf8", "-B", str(CHILD)], capture_output=True, text=True, env=env, timeout=300, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_einzelaufruf_mit_knotengrenze_ist_bitgleich_und_der_zufalls_seed_wirkt():
    m = G.make_gap(2, 6, 40)
    a = H.solve(m, None, node_limit=25, seed=1)
    b = H.solve(m, None, node_limit=25, seed=1)
    assert (a.obj, a.nodes, a.lp_iters, a.status) == (b.obj, b.nodes, b.lp_iters, b.status)
    c = H.solve(m, None, node_limit=25, seed=2)
    assert (c.nodes, c.lp_iters) != (a.nodes, a.lp_iters) or c.obj != a.obj      # anderer Zufalls-Seed, andere Suche


def test_zaehlende_fassung_gleiche_eingabe_gleicher_fingerabdruck_anderer_seed_anderer():
    m = G.make_gap(2, 6, 40)
    a = F.fixing_count(m, 15, 10, 2, seed=1)
    b = F.fixing_count(m, 15, 10, 2, seed=1)
    c = F.fixing_count(m, 15, 10, 2, seed=2)
    assert a["fingerprint"] == b["fingerprint"] and a["sub"] == b["sub"] and (a["nodes"], a["iters"]) == (b["nodes"], b["iters"])
    assert c["fingerprint"] != a["fingerprint"]
    assert not a["safety"]                     # keine Sicherheitsgrenze in einer Entscheidung


def test_zaehlende_fassung_bitgleich_ueber_zwei_getrennte_prozesse():
    a, b = _child(), _child()
    assert a == b and a["seed1"] != a["seed2"] and a["rand1"] != a["seed1"]
    m = G.make_cflp(1, 8, 40)
    assert a["seed1"] == F.fixing_count(m, 15, 10, 2, seed=1)["fingerprint"]    # auch gleich dem Lauf im Testprozess


def test_zeit_fassung_nur_als_band():
    """Die Zeit-Fassung hängt an der Wanduhr: geprüft werden nur Eigenschaften, die für jeden Ablauf gelten."""
    m = G.make_gap(2, 6, 40)
    r = F.fixing(m, 2.0, "rins", seed=1)
    assert r.x is not None
    ok, z = check(m, r.x)
    assert ok and z == pytest.approx(r.obj)
    assert r.obj <= r.first_obj + 1e-9                          # nie schlechter als der Inkumbent nach dem Vorlauf
    assert r.n_sub == r.n_improve + r.n_exhausted + r.n_timeout
