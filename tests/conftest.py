"""Gemeinsame Einrichtung: Importpfad, ein Thread für Rechenbibliotheken, kleine Instanzen für Handrechnung und Orakel (DEMO-PLAYBOOK §1b)."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

import fnl_generate as G  # noqa: E402


@pytest.fixture(scope="session")
def tables():
    import fnl_tables as TB

    return TB.load_tables()


@pytest.fixture(scope="session")
def raw():
    import fnl_tables as TB

    return TB.load_raw()


@pytest.fixture
def small_gap():
    """GAP mit 3 Maschinen und 6 Aufträgen: 3^6 = 729 Zuordnungen, von Hand aufzählbar."""
    return G.make_gap(5, 3, 6)


@pytest.fixture
def small_cflp():
    """CFLP mit 3 Standorten und 5 Kunden: 8 Öffnungsmuster × 3^5 Zuordnungen."""
    return G.make_cflp(4, 3, 5)
