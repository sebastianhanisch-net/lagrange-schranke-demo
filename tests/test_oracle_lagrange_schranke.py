"""Orakel-Tests (ein ANDERER Rechenweg als die Demo, DEMO-PLAYBOOK §12): Rucksack-Tabelle gegen Aufzählung aller Mengen, ganzzahliges Optimum per Aufzählung gegen
`milp`, Dual-Optimum D* auf drei Wegen (Aufzählung aller Rucksack-Mengen, Spaltengenerierung mit Tabelle als Pricing, LP im Multiplikatorraum), angezeigte Kennzahlen
(LP-Schranke, geschlossener Anteil, Zertifikat). Mini-Instanzen n <= 8, m = 3, feste Zufalls-Seeds. Der große Lauf mit mehr als 200 Instanzen steht im Bericht (Scratch, nicht im Repo)."""

import numpy as np
import pytest
from helpers import dual_multiplier_lp, enum_ip, enum_L, enum_machine

import lgs_instance as I
import lgs_truth as T
from lgs_knapsack import solve_machine
from lgs_lagrange import L_eval

SEEDS = range(900, 1120)       # 220 Mini-Instanzen, n = 4 bis 8, m = 3


def _mini(seed):
    typ = "C" if seed % 2 == 0 else "D"
    n = 4 + seed % 5                                              # 4 bis 8 Aufträge
    kappa = (90, 100, 110, 120)[seed % 4]
    return I.gen_gap(typ, kappa, n, 3, seed)


@pytest.mark.parametrize("seed", SEEDS)
def test_rucksack_tabelle_gleich_aufzaehlung_wert_und_menge(seed):
    inst = _mini(seed)
    rng = np.random.default_rng(seed)
    scale = 30 if seed % 2 == 0 else 100
    lam_int = rng.integers(0, scale, size=inst.n).astype(float)   # ganzzahlig: Gleichstände exakt, auch die Menge muss übereinstimmen (kleinste Bitmaske)
    lam_real = rng.uniform(0, scale, size=inst.n)
    for lam in (lam_int, lam_real):
        for i in range(inst.m):
            v, s = solve_machine(inst.c[i], inst.a[i], inst.b[i], lam)
            ev, es, _ = enum_machine(inst, i, list(lam), "first")
            assert v == pytest.approx(ev, abs=1e-9)
            if lam is lam_int:
                assert s == es, (seed, i)
    total, g, sets, _ = enum_L(inst, list(lam_int))
    ev = L_eval(inst, lam_int)
    assert ev.value == pytest.approx(total, abs=1e-9) and list(ev.g) == g and ev.sets == sets


def test_ganzzahliges_optimum_aufzaehlung_gleich_milp():
    gefunden = 0
    for seed in SEEDS:
        inst = _mini(seed)
        if inst.n > 7:
            continue                                             # 3^7 Zuordnungen in reinem Python
        e = enum_ip(inst)
        ip = T.ip_milp(inst)
        if e is None:
            assert ip.status == 2 and ip.value is None            # unzulässig: Status 2, nicht "Status 0 = Beweis"
        else:
            assert ip.status == 0 and ip.proven and ip.value == pytest.approx(e, abs=1e-9)
            assert T.ip_enum(inst) == pytest.approx(e, abs=1e-9)
            gefunden += 1
    assert gefunden >= 60                                        # Instanzen mit n <= 7, die zulässig sind: Aufzählung gegen milp


def test_dual_optimum_auf_drei_wegen_und_kette_lp_dual_ip():
    gepr = 0
    for seed in SEEDS:
        inst = _mini(seed)
        ip = T.ip_milp(inst)
        if ip.status != 0:
            continue
        en, cg = T.dual_enum(inst), T.dual_cg(inst)
        mu = dual_multiplier_lp(inst)
        assert en.value == pytest.approx(cg.value, abs=1e-6) == pytest.approx(mu, abs=1e-6)
        for cert in (en, cg):
            v = T.verify_certificate(inst, cert)
            assert v["ok"], (seed, v)
        lp = T.lp_bound(inst)
        assert lp <= en.value + 1e-7 and en.value <= ip.value + 1e-7          # LP <= D* <= IP
        gepr += 1
    assert gepr >= 150                                           # zulässige Mini-Instanzen: D* auf drei Wegen gleich


def test_geschlossener_anteil_stimmt_mit_der_definition():
    for seed in SEEDS:
        inst = _mini(seed)
        tr = T.truth(inst)
        if tr.ip.status != 0:
            continue
        gap = tr.ip.value - tr.lp
        if gap <= 1e-6:
            assert tr.closed_share is None
        else:
            assert tr.closed_share == pytest.approx((tr.dual.value - tr.lp) / gap)
            assert -1e-9 <= tr.closed_share <= 1 + 1e-9


def test_dual_optimum_ist_maximum_von_l_gegen_zufaellige_multiplikatoren():
    for seed in range(930, 945):
        inst = _mini(seed)
        if T.ip_milp(inst).status != 0:
            continue
        dstar = T.dual_enum(inst).value
        rng = np.random.default_rng(seed)
        for _ in range(20):
            assert enum_L(inst, list(rng.uniform(0, 100, size=inst.n)))[0] <= dstar + 1e-7
