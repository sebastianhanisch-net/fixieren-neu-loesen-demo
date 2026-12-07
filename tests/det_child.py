"""Kindprozess für tests/test_determinism.py: rechnet die zählende Fassung auf einer festen Instanz und druckt Fingerabdrücke (eine Zeile JSON)."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fnl_fix as F  # noqa: E402
import fnl_generate as G  # noqa: E402

m = G.make_cflp(1, 8, 40)
out = {f"seed{s}": F.fixing_count(m, 15, 10, 2, seed=s)["fingerprint"] for s in (1, 2)}
out["rand1"] = F.fixing_count(m, 15, 10, 2, seed=1, mode="rand")["fingerprint"]
print(json.dumps(out))
