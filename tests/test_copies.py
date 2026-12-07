"""Eigene Kopien gemeinsamer Module: Der Zufallsgenerator und `modul_frisch` sind unveränderte Kopien (Kopier-Test).

Gegen die Vorlage im Website-Repo, wenn sie neben diesem Ordner liegt, sonst gegen den hier gespeicherten Hash (die CI des Demo-Repos sieht das Website-Repo nicht)."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHA_RNG = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
SHA_MODUL_FRISCH = "68af7784ee3c1774c48837c5764a4981691c04bd89dad833c2528fae61f68b2f"
WEBSITE_TEMPLATE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_zufallsgenerator_ist_unveraenderte_kopie_der_vorlage():
    assert _sha(ROOT / "fnl_rng.py") == SHA_RNG
    if WEBSITE_TEMPLATE.exists():
        assert _sha(ROOT / "fnl_rng.py") == _sha(WEBSITE_TEMPLATE)


def test_modul_frisch_ist_unveraenderte_kopie():
    assert _sha(ROOT / "modul_frisch.py") == SHA_MODUL_FRISCH


def test_zufallsgenerator_bekannte_folge():
    """SplitMix64 ist definiert: Zufalls-Seed 0 gibt als Erstes 0xE220A8397B1DCDAF und als Zweites 0x6E789E6AA1B965F4 (Referenzimplementierung von Vigna)."""
    import fnl_rng

    r = fnl_rng.SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF
    assert r.next_u64() == 0x6E789E6AA1B965F4
