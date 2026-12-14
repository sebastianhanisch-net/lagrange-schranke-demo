"""Kleine Einheiten an Handrechnungen: Schrittregeln, Instanzfamilie, Zufallsquelle (Kopier-Test), Rucksack-Tabelle von Hand."""

import hashlib
from pathlib import Path

import pytest

import lgs_constants as C
import lgs_instance as I
import lgs_knapsack as K
import lgs_steps as S
from lgs_rng import SplitMix64

ROOT = Path(__file__).resolve().parent.parent


def test_schrittregeln_von_hand():
    assert S.alpha_size(4.0) == 4.0
    assert S.alpha_const_length(6.0, 3.0) == 2.0                     # Länge 6, ‖g‖ = 3: Weite 2
    assert S.alpha_harmonic(12.0, 2, 3.0) == pytest.approx(12 / 3 / 3)    # k = 2 (dritter Schritt): Länge 12/3 = 4, Weite 4/3
    assert S.alpha_geometric(8.0, 0.5, 3, 2.0) == pytest.approx(8 * 0.125 / 2)
    assert S.alpha_polyak(43.0, 25.0, 1.0, 6.0) == pytest.approx(3.0)     # (43 - 25)/6
    assert S.alpha_polyak(43.0, 50.0, 1.0, 6.0) == 0.0               # Ziel unterschritten: kein negativer Schritt
    assert S.path_length_bound(6.0, 0.5) == 12.0
    with pytest.raises(ValueError):
        S.path_length_bound(6.0, 1.0)
    with pytest.raises(ValueError):
        S.check_rule("unbekannt")


def test_rucksack_tabelle_von_hand_maschine_0_des_handbeispiels(hand):
    # lam = 4: Gewinne lam - c = (-1, -1, 2, 2, 2, 0); Aufträge 2, 3, 4 mit Bedarf 4, 5, 4, Kapazität 8: beste Menge {2, 4} mit Gewinn 4
    v, s = K.solve_machine(hand.c[0], hand.a[0], hand.b[0], [4.0] * 6)
    assert s == (2, 4) and v == -4.0


def test_familie_typ_c_und_d_bereiche_und_kapazitaet():
    for seed in range(40):
        c = I.gen_gap("C", 100, 12, 3, seed)
        assert all(5 <= x <= 25 for r in c.a for x in r) and all(10 <= x <= 50 for r in c.c for x in r)
        assert c.b == tuple(sum(r) // 3 for r in c.a)                # Kapazität in % der mittleren Last: Boden(100 % · Summe / m)
        d = I.gen_gap("D", 110, 12, 3, seed)
        assert all(1 <= x <= 100 for r in d.a for x in r)
        assert all(max(1, 111 - d.a[i][j] - 10) <= d.c[i][j] <= 111 - d.a[i][j] + 10 for i in range(3) for j in range(12))
        assert d.b == tuple((110 * sum(r)) // 300 for r in d.a)
    with pytest.raises(ValueError):
        I.gen_gap("X", 100, 5, 3, 1)


def test_handbeispiel_und_make_instance(hand):
    assert I.make_instance("Handbeispiel", 100, 12, 1) == hand
    assert I.make_instance("Typ C", 100, 9, 5).n == 9
    assert hand.m == 3 and hand.n == 6 and hand.skala == pytest.approx((134 / 18) * 6 ** 0.5)       # Kostensumme 20 + 55 + 59 = 134 über 18 Einträge
    I.check_instance(hand)


def test_splitmix64_bekannte_folge_und_kopie_der_vorlage():
    r = SplitMix64(0)
    assert r.next_u64() == 0xE220A8397B1DCDAF                        # erster Wert von SplitMix64 mit Seed 0 (Referenzimplementierung von Vigna)
    assert 0 <= SplitMix64(7).below(10) < 10


def test_kopie_von_lgs_rng_ist_unveraendert_gegen_gespeicherten_hash():
    """Eigene Kopie der gemeinsamen Zufallsquelle (kein Import aus anderen Demos): der Quelltext darf sich nicht ändern."""
    text = (ROOT / "lgs_rng.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"


def test_kopie_stimmt_mit_der_vorlage_ueberein_falls_vorhanden():
    vorlage = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not vorlage.is_file():
        pytest.skip("Vorlage nicht vorhanden (CI)")
    assert vorlage.read_bytes().replace(b"\r\n", b"\n") == (ROOT / "lgs_rng.py").read_bytes().replace(b"\r\n", b"\n")


def test_konstanten_stimmig():
    assert C.LEVELS == tuple(sorted(C.LEVELS)) and all(0 < x < 1 for x in C.LEVELS)
    assert set(C.LEVEL_TEXT) == set(C.LEVELS) and set(C.MESS_REGELN) < set(C.MESS_NAMEN)
    assert C.N_MIN <= C.DEFAULT_N <= C.N_MAX and C.KAPPA_MIN <= C.DEFAULT_KAPPA <= C.KAPPA_MAX
