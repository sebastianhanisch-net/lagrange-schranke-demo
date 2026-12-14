"""Das Handbeispiel (6 Fahrten, 3 Fahrzeuge, Kapazität 8): jede Zahl ist von Hand nachrechenbar und hier gegen unabhängige Prüfer (Aufzählung, Bruchrechnung) gesichert.

Gleichstände im Rucksack: feste Regel "kleinste Bitmaske" (siehe lgs_knapsack); der Prüfer in tests/helpers.py zählt ALLE Mengen auf."""

import math
from fractions import Fraction

import numpy as np
import pytest
from helpers import dual_multiplier_lp, enum_ip, enum_L

import lgs_dw
import lgs_subgradient as SG
import lgs_truth as T
from lgs_lagrange import L_eval

LSTAR = [20, 14, 17, 26, 16, 22]
D_STAR = 43
IP = 47
LP = Fraction(674, 21)


def _run(hand, kind, steps, **kw):
    return SG.run(hand, SG.RuleSpec(kind, **kw), steps, np.zeros(6), keep=True)


def test_zulaessige_mengen_je_maschine(hand):
    import itertools
    zahlen = [sum(1 for r in range(7) for js in itertools.combinations(range(6), r) if sum(hand.a[i][j] for j in js) <= hand.b[i]) for i in range(3)]
    assert zahlen == [18, 16, 15]


def test_wahrheit_ganzzahliges_optimum_lp_und_dual(hand):
    assert enum_ip(hand) == IP                                    # 729 Zuordnungen aufgezählt
    ip = T.ip_milp(hand)
    assert ip.status == 0 and ip.proven and ip.value == pytest.approx(IP)
    assert T.ip_enum(hand) == pytest.approx(IP)
    assert T.lp_bound(hand) == pytest.approx(float(LP), abs=1e-7)  # 674/21
    for cert in (T.dual_enum(hand), T.dual_cg(hand)):
        assert cert.value == pytest.approx(D_STAR, abs=1e-6)
        v = T.verify_certificate(hand, cert)
        assert v["ok"] and v["primal"] == pytest.approx(43, abs=1e-6) and v["dual"] == pytest.approx(43, abs=1e-6)
    assert dual_multiplier_lp(hand) == pytest.approx(D_STAR, abs=1e-6)          # dritter Rechenweg
    assert enum_L(hand, LSTAR)[0] == 43                           # lam* = (20, 14, 17, 26, 16, 22) mit L(lam*) = 43 exakt
    assert L_eval(hand, LSTAR).value == pytest.approx(43)


def test_geschlossener_anteil_ist_229_durch_313(hand):
    tr = T.truth(hand)
    assert tr.closed_share == pytest.approx(229 / 313, abs=1e-9)
    assert Fraction(D_STAR) - LP == Fraction(229, 21) and Fraction(IP) - LP == Fraction(313, 21)
    assert LP < D_STAR < IP                                       # Dualitätslücke


def test_subgradient_schrittweite_4_von_hand(hand):
    r = _run(hand, "size", 5, h=4.0)
    assert list(r.values) == [0, 15, 14, 17, 25]
    assert [list(lam) for lam in r.lams] == [[0] * 6, [4] * 6, [4, 8, 4, 8, 0, 8], [8, 0, 8, 8, 4, 12], [8, 4, 8, 12, 4, 12]]
    assert [list(g) for g in r.gs] == [[1] * 6, [0, 1, 0, 1, -1, 1], [1, -2, 1, 0, 1, 1], [0, 1, 0, 1, 0, 0], [0, 1, 0, 1, 0, 0]]
    assert r.sets[1] == ((2, 4), (0,), (4,)) and r.sets[2] == ((1, 3), (1,), (1,)) and r.sets[3] == ((2, 5), (0,), (4,)) == r.sets[4]
    assert r.values[2] < r.values[1]                              # Nicht-Monotonie: 15 -> 14
    assert list(SG.best_so_far(r.values)) == [0, 15, 15, 17, 25]  # das laufende Maximum steigt, L nicht
    # Handrechnung: L(4,...,4) = 24 - 4 - 2 - 3 = 15; L3 = 40 - 14 - 6 - 3 = 17; L4 = 48 - 23 = 25
    assert 6 * 4 - 4 - 2 - 3 == 15 and 40 - 14 - 6 - 3 == 17 and 48 - 14 - 6 - 3 == 25
    for lam, v in zip(r.lams, r.values):                          # jede Auswertung gegen die Aufzählung
        assert enum_L(hand, list(lam))[0] == v


def test_gleichstaende_ab_der_sechsten_auswertung_aendern_den_supergradienten(hand):
    r = _run(hand, "size", 8, h=4.0)
    assert list(r.values) == [0, 15, 14, 17, 25, 28, 28, 28]
    lam = list(r.lams[5])                                         # Auswertung 6: L = 28, mehrere optimale Mengen in mindestens einem Rucksack
    first, last = enum_L(hand, lam, "first"), enum_L(hand, lam, "last")
    assert first[0] == last[0] == 28 and max(first[3]) > 1
    assert first[1] != last[1]
    assert list(L_eval(hand, lam).g) == first[1]                  # die feste Regel der Demo ist "kleinste Bitmaske"


@pytest.mark.parametrize("t,best", [(1.0, 42), (2.0, 41), (4.0, 37)])
def test_feste_schrittweite_erreicht_d_stern_in_1000_auswertungen_nicht(hand, t, best):
    r = SG.run(hand, SG.RuleSpec("size", h=t), 1000, np.zeros(6))
    assert r.values.max() == best < D_STAR
    assert r.values.max() <= D_STAR                                # schwache Dualität


def test_geometrisch_summe_der_schrittlaengen_ist_beschraenkt(hand):
    r = _run(hand, "geom", 600, h=6.0, r=0.5)
    weg = max(math.dist(lam, r.lams[0]) for lam in r.lams)
    assert weg <= 6.0 / (1 - 0.5) + 1e-9
    assert r.values.max() == pytest.approx(18.0584, abs=1e-3) and r.values.max() < D_STAR - 20


def test_polyak_mit_ziel_d_stern_erster_schritt_und_beweisungleichung(hand):
    r = _run(hand, "polyak", 60, gamma=1.0, target=43.0)
    assert r.values[1] == pytest.approx(64 / 3, abs=1e-9)         # Schritt 43/6, L(43/6, ..., 43/6) = 64/3
    assert r.lams[1][0] == pytest.approx(43 / 6)
    verletzt = 0
    for k in range(59):                                           # |lam+ - lam*|^2 <= |lam - lam*|^2 - gamma (2 - gamma) (D* - L)^2 / |g|^2
        g, v, lam, nxt = r.gs[k], r.values[k], np.array(r.lams[k]), np.array(r.lams[k + 1])
        d0, d1 = float(((lam - LSTAR) ** 2).sum()), float(((nxt - LSTAR) ** 2).sum())
        verletzt += d1 > d0 - (43 - v) ** 2 / float(g @ g) + 1e-7
        assert d1 < d0                                            # der Abstand zu lam* sinkt in jedem der 59 Schritte
    assert verletzt == 0


def test_polyak_mit_ziel_ueber_d_stern_braucht_die_halbierung(hand):
    ohne = SG.run(hand, SG.RuleSpec("polyak", gamma=1.0, target=47.0), 3000, np.zeros(6))
    mit = SG.run(hand, SG.RuleSpec("polyak", gamma=1.0, p=5, target=47.0), 400, np.zeros(6))
    assert ohne.values.max() < 42 and mit.values.max() > 42.9
    assert Fraction(47, 6) / Fraction(43, 6) == Fraction(47, 43)  # der erste Schritt ist 47/43 mal so lang


def test_schwellen_und_zaehlregel(hand):
    levels = [0.95 * 43, 0.99 * 43, 0.999 * 43]
    assert levels == pytest.approx([40.85, 42.57, 42.957])
    hk = SG.run(hand, SG.RuleSpec("harm", h=40.0), 400, np.zeros(6)).values
    geo = SG.run(hand, SG.RuleSpec("geom", h=15.0, r=0.9), 400, np.zeros(6)).values
    pol = SG.run(hand, SG.RuleSpec("polyak", gamma=1.0, p=5, target=47.0), 400, np.zeros(6)).values
    assert [SG.first_reach(hk, x) for x in levels] == [12, 68, None]
    assert [SG.first_reach(geo, x) for x in levels] == [23, 43, None]
    assert [SG.first_reach(pol, x) for x in levels] == [23, 47, 70]
    # die Rangfolge kippt: bei 95 % h/k vor Polyak, bei 99 % Polyak vor h/k (eine Instanz, eine Einstellung)
    assert SG.first_reach(hk, levels[0]) < SG.first_reach(pol, levels[0]) and SG.first_reach(pol, levels[1]) < SG.first_reach(hk, levels[1])


def test_zaehlregeln_an_der_synthetischen_tabelle():
    from lgs_measure import count_stats
    tab = {"X": [8, 9, 10, 11, 12], "Y": [3, 4, 5, None, None], "Z": [20, 21, 22, 23, 24]}
    st = {k: count_stats(v) for k, v in tab.items()}
    assert {k: s["median_reached"] for k, s in st.items()} == {"X": 10, "Y": 4, "Z": 22}      # Median der erreichenden
    assert {k: s["mean_never"] for k, s in st.items()} == {"X": 10.0, "Y": 402.4, "Z": 22.0}   # Mittel mit "nie" = 1000
    assert {k: s["share"] for k, s in st.items()} == {"X": 1.0, "Y": 0.6, "Z": 1.0}
    order = lambda key: sorted(st, key=lambda k: st[k][key])  # noqa: E731
    assert order("median_reached") == ["Y", "X", "Z"] and order("mean_never") == ["X", "Z", "Y"]


def test_spaltengenerierung_start_big_m(hand):
    d = lgs_dw.run(hand, np.full(6, 170.0))
    assert d.values[0] == pytest.approx(-115.0)                   # L(170, ..., 170) = 1020 - (336 + 471 + 328)
    assert d.converged and not d.infeasible
    assert d.master[-1] == pytest.approx(43.0, abs=1e-6)
    assert 3 <= d.n_rounds <= 40                                  # die Rundenzahl hängt an den Dualwerten des Lösers (entartet): nur ein Band
    assert d.master[-1] - d.values.max() <= 1e-6                  # Abbruchzertifikat: Master - bestes L <= 1e-7 (ein Subgradient-Verfahren hat keines)
    assert all(d.master[k + 1] <= d.master[k] + 1e-9 for k in range(len(d.master) - 1))   # Master-Werte fallen nie
    assert d.values.max() <= D_STAR + 1e-9


def test_fehlerfinder_kapazitaet_vorzeichen_und_zertifikat(hand):
    import dataclasses

    import lgs_instance as I
    # Kapazität um 1 zu groß im Rucksack: L weicht in vielen lam von der Aufzählung ab
    groesser = I.Instance(hand.c, hand.a, tuple(b + 1 for b in hand.b))
    rng = np.random.default_rng(23)
    abw = sum(abs(L_eval(groesser, lam).value - enum_L(hand, list(lam))[0]) > 1e-9 for lam in rng.uniform(0, 30, size=(200, 6)))
    assert abw > 50
    # Vorzeichenfehler im Schritt (lam <- lam - 4 g) macht L(lam1) = -24 statt 15
    lam1 = np.zeros(6) - 4.0 * np.ones(6)
    assert L_eval(hand, lam1).value == -24
    # das Zertifikat bestätigt nur D = 43, nicht 42 oder 44
    cert = T.dual_enum(hand)
    for falsch in (42.0, 44.0):
        fake = dataclasses.replace(cert, primal=falsch)
        assert not T.verify_certificate(hand, fake)["ok"]
    assert T.verify_certificate(hand, cert)["ok"]
