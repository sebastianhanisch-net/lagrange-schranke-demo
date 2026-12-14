"""Eigenschaftstests: schwache Dualität, Konkavität, Supergradient-Ungleichung, Polyak-Beweisungleichung, Master monoton, Abbruchzertifikat, Zweig-Tests der Regeln."""

import numpy as np
import pytest

import lgs_dw
import lgs_instance as I
import lgs_subgradient as SG
import lgs_truth as T
from lgs_lagrange import L_eval

CASES = [(typ, kap, n, seed) for typ in "CD" for kap in (90, 110) for n, seed in ((6, 11), (8, 12), (10, 13))]


def _inst(typ, kap, n, seed):
    return I.gen_gap(typ, kap, n, 3, seed)


@pytest.mark.parametrize("typ,kap,n,seed", CASES)
def test_schwache_dualitaet_konkavitaet_und_supergradient(typ, kap, n, seed):
    inst = _inst(typ, kap, n, seed)
    cert = T.dual_cg(inst)
    ip = T.ip_milp(inst)
    assert ip.status == 0 and cert is not None
    rng = np.random.default_rng(seed)
    hi = 50 if typ == "C" else 120
    for _ in range(40):
        l1, l2 = rng.uniform(0, hi, size=n), rng.uniform(0, hi, size=n)
        e1, e2 = L_eval(inst, l1), L_eval(inst, l2)
        assert e1.value <= cert.value + 1e-7 <= ip.value + 2e-7                      # schwache Dualität: L(lam) <= D* <= IP
        assert e2.value <= e1.value + float(e1.g @ (l2 - l1)) + 1e-7                 # Supergradient-Ungleichung
        mitte = L_eval(inst, (l1 + l2) / 2).value
        assert mitte >= (e1.value + e2.value) / 2 - 1e-7                             # Konkavität


@pytest.mark.parametrize("typ,kap,n,seed", CASES[:6])
def test_polyak_beweisungleichung_und_laufendes_maximum(typ, kap, n, seed):
    inst = _inst(typ, kap, n, seed)
    cert = T.dual_cg(inst)
    lstar, dstar = cert.lam, cert.value
    run = SG.run(inst, SG.RuleSpec("polyak", gamma=1.0, target=dstar), 40, np.zeros(n), keep=True)
    for k in range(run.n_eval - 1):
        lam, nxt, g, v = run.lams[k], run.lams[k + 1], run.gs[k], run.values[k]
        d0, d1 = float(((lam - lstar) ** 2).sum()), float(((nxt - lstar) ** 2).sum())
        assert d1 <= d0 - (dstar - v) ** 2 / float(g @ g) + 1e-6 * max(1.0, d0)       # |lam+ - lam*|^2 <= |lam - lam*|^2 - gamma (2 - gamma) (D* - L)^2 / |g|^2
    best = SG.best_so_far(run.values)
    assert all(best[k + 1] >= best[k] for k in range(len(best) - 1)) and best.max() <= dstar + 1e-7


@pytest.mark.parametrize("typ,kap,n,seed", CASES[:6])
def test_spaltengenerierung_master_monoton_und_abbruchzertifikat(typ, kap, n, seed):
    inst = _inst(typ, kap, n, seed)
    d = lgs_dw.run(inst, np.full(n, lgs_dw.big_m(inst)))
    assert d.converged and not d.infeasible
    assert np.all(np.diff(d.master) <= 1e-7)
    assert d.master[-1] - d.values.max() <= 1e-6 * max(1.0, d.master[-1])           # Abbruchzertifikat
    assert d.values.max() <= d.master[-1] + 1e-7                                      # untere Folge unter der oberen


def test_jede_regel_weicht_auf_mindestens_einer_instanz_von_der_nachbarregel_ab(hand):
    """Zweig-Test: keine Regel ist ein toter Zweig; jede Regel liefert auf dem Handbeispiel eine andere L-Folge als jede andere."""
    folgen = {}
    for name, spec in (("size", SG.RuleSpec("size", h=4.0)), ("const", SG.RuleSpec("const", h=8.0)), ("harm", SG.RuleSpec("harm", h=40.0)),
                       ("geom", SG.RuleSpec("geom", h=15.0, r=0.9)), ("polyak", SG.RuleSpec("polyak", gamma=1.0, target=43.0)),
                       ("polyak_halb", SG.RuleSpec("polyak", gamma=1.0, p=5, target=47.0)), ("polyak_ohne", SG.RuleSpec("polyak", gamma=1.0, target=47.0))):
        folgen[name] = tuple(np.round(SG.run(hand, spec, 60, np.zeros(6)).values, 9))
    assert len(set(folgen.values())) == len(folgen)


def test_start_ist_ein_regler(hand):
    a = SG.run(hand, SG.RuleSpec("harm", h=40.0), 5, SG.start_lambda(hand, "zero")).values
    b = SG.run(hand, SG.RuleSpec("harm", h=40.0), 5, SG.start_lambda(hand, "minc")).values
    assert list(SG.start_lambda(hand, "minc")) == [2, 3, 2, 2, 1, 4]
    assert a[0] == 0 and b[0] != a[0]


def test_halbierung_greift_nur_mit_p_groesser_null():
    import lgs_steps as S
    assert S.halve_gamma(1.0, 5, 0) == (1.0, 5)
    assert S.halve_gamma(1.0, 4, 5) == (1.0, 4)
    assert S.halve_gamma(1.0, 5, 5) == (0.5, 0)
