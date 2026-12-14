"""Randfälle: n = 1, n = 2, Supergradient null, unzulässige Instanz (Status 2), Status 1 ohne Lösung (nicht "unzulässig"), Gleichstände, sehr große Kapazität."""

import numpy as np
import pytest
from helpers import enum_L

import lgs_instance as I
import lgs_knapsack as K
import lgs_subgradient as SG
import lgs_truth as T
from lgs_lagrange import L_eval


def test_n1_ein_auftrag_auf_drei_maschinen():
    inst = I.Instance(((7,), (4,), (9,)), ((2,), (2,), (2,)), (5, 5, 5))
    tr = T.truth(inst)
    assert tr.ip.value == 4 and tr.lp == pytest.approx(4) and tr.dual.value == pytest.approx(4)
    assert tr.closed_share is None                                 # keine LP-Lücke
    assert L_eval(inst, [4.5]).g[0] == 0 and L_eval(inst, [4.5]).value == pytest.approx(4)     # Fahrzeug 2 nimmt die Fahrt: Gewinn 0,5, L = 4,5 - 0,5
    assert L_eval(inst, [4.0]).g[0] == 1 and L_eval(inst, [4.0]).value == pytest.approx(4)     # Gewinn 0 ist ein Gleichstand: die leere Menge (kleinste Bitmaske) gewinnt


def test_bei_80_prozent_und_sechs_fahrten_ist_ein_grosser_teil_der_instanzen_unzulaessig():
    """README, Korrekturen Punkt 8: Typ C, n = 6, Kapazität 80 %: 56 von 100 Zufalls-Seeds (1 bis 100) ohne zulässige Zuordnung; bei 130 % keine einzige in dieser Stichprobe."""
    def unzulaessig(kappa):
        return [s for s in range(1, 101) if T.lp_bound(I.gen_gap("C", kappa, 6, 3, s)) is None or T.ip_milp(I.gen_gap("C", kappa, 6, 3, s)).status == 2]
    bad = unzulaessig(80)
    assert len(bad) == 56 and bad[:5] == [2, 4, 8, 9, 10]
    assert not unzulaessig(130)


def test_n2_zwei_auftraege_kapazitaet_zwingt_die_trennung():
    inst = I.Instance(((1, 1), (5, 5), (9, 9)), ((3, 3), (3, 3), (3, 3)), (3, 3, 3))
    tr = T.truth(inst)
    assert tr.ip.value == 1 + 5 and tr.dual.value == pytest.approx(6) and tr.lp == pytest.approx(6)
    v = T.verify_certificate(inst, tr.dual)
    assert v["ok"]


def test_supergradient_null_stoppt_das_verfahren_beim_optimum(hand):
    inst = I.Instance(((1, 1),), ((1, 1),), (2,))                 # eine Maschine, beide Aufträge: bei lam = (5, 5) wählt sie beide, also g = 0
    r = SG.run(inst, SG.RuleSpec("size", h=1.0), 10, np.array([5.0, 5.0]))
    assert r.stopped_g0 and r.n_eval == 1 and r.values[0] == pytest.approx(10 - 8)   # L = 10 + (1 - 5) + (1 - 5) = 2 = ganzzahliges Optimum
    e = L_eval(hand, [20, 14, 17, 26, 16, 22])                     # am Dual-Optimum ist L = 43 (Gleichstände: die feste Regel liefert einen gültigen Supergradienten)
    assert e.value == pytest.approx(43)


def test_unzulaessige_instanz_status_2_und_kein_dual():
    inst = I.Instance(((1, 1, 1), (1, 1, 1)), ((5, 5, 5), (5, 5, 5)), (5, 5))     # 3 Aufträge, Platz für 2
    tr = T.truth(inst)
    assert tr.ip.status == 2 and tr.ip.value is None and not tr.ip.proven
    assert tr.dual is None and tr.closed_share is None
    assert T.ip_enum(inst) is None


def test_status_1_ohne_loesung_heisst_nicht_unzulaessig(monkeypatch, hand):
    class Res:
        status, x, fun, message = 1, None, None, "Zeitgrenze"

    monkeypatch.setattr(T, "milp", lambda *a, **k: Res())
    r = T.ip_milp(hand)
    assert r.status == 1 and r.value is None and not r.proven      # keine Lösung gefunden, Lösbarkeit offen (nie "unzulässig")


def test_status_1_mit_loesung_ist_nicht_bewiesen(monkeypatch, hand):
    class Res:
        status, x, fun, message = 1, np.zeros(18), 48.0, "Zeitgrenze"

    monkeypatch.setattr(T, "milp", lambda *a, **k: Res())
    r = T.ip_milp(hand)
    assert r.status == 1 and r.value == 48.0 and not r.proven


def test_gleichstaende_beide_regeln_liefern_denselben_wert_aber_andere_supergradienten(hand):
    lam = list(SG.run(hand, SG.RuleSpec("size", h=4.0), 6, np.zeros(6), keep=True).lams[5])
    first, last = enum_L(hand, lam, "first"), enum_L(hand, lam, "last")
    assert first[0] == last[0] and first[1] != last[1]


def test_sehr_grosse_kapazitaet_der_rucksack_nimmt_alle_gewinnbringenden_auftraege():
    v, s = K.solve_machine([5, 5, 5], [1, 1, 1], 10 ** 6, [9.0, 4.0, 7.0])
    assert s == (0, 2) and v == pytest.approx(-(4 + 2))            # nur Aufträge mit lam > c, kein Auftrag mit Gewinn 0 oder darunter
    v0, s0 = K.solve_machine([5, 5, 5], [1, 1, 1], 0, [9.0, 9.0, 9.0])
    assert s0 == () and v0 == 0                                    # Kapazität 0: nichts passt


def test_gewinn_null_wird_nicht_aufgenommen_kleinste_bitmaske():
    v, s = K.solve_machine([5, 5], [1, 1], 2, [5.0, 6.0])
    assert s == (1,) and v == -1


def test_zufallsstrom_gleicher_zufalls_seed_gleiche_instanz_verschiedener_andere():
    a, b, c = I.gen_gap("C", 100, 10, 3, 5), I.gen_gap("C", 100, 10, 3, 5), I.gen_gap("C", 100, 10, 3, 6)
    assert a == b and a != c
