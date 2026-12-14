"""Die eingefrorenen Messtabellen (data/lgs_tables.json): innere Stimmigkeit, Stichprobe neu gerechnet (Band, nicht Bit für Bit: die CI läuft mit Python 3.12 unter Linux),
Zählregeln gegen den Erzeuger, und dass der Erzeuger einen eingebauten Fehler findet."""

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import lgs_make_tables as MK  # noqa: E402

import lgs_constants as C  # noqa: E402
import lgs_instance as I  # noqa: E402
import lgs_measure as M  # noqa: E402
import lgs_tables as TB  # noqa: E402
import lgs_truth as T  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return TB.load_tables()


def _fehler(fn, *a):
    MK.checks["n"], MK.checks["err"] = 0, 0
    fn(*a)
    return MK.checks["err"], MK.checks["n"]


def test_struktur_ohne_fehler(data):
    err, n = _fehler(MK.check_structure, data)
    assert err == 0 and n == 391


def test_erzeuger_findet_eingebaute_fehler_in_der_struktur(data):
    kaputt = copy.deepcopy(data)
    kaputt["results"]["standard"]["reach"]["99"]["harm"]["0.999"][0] = 1          # feinere Schwelle früher als die gröbere
    assert _fehler(MK.check_structure, kaputt)[0] >= 1
    kaputt = copy.deepcopy(data)
    kaputt["instances"][3]["dstar"] = kaputt["instances"][3]["ip"] + 5            # Kette LP <= D* <= IP verletzt
    assert _fehler(MK.check_structure, kaputt)[0] >= 1
    kaputt = copy.deepcopy(data)
    kaputt["results"]["minc"]["dw"]["converged"][0] = False
    assert _fehler(MK.check_structure, kaputt)[0] >= 1


def test_meta_stimmt_mit_den_konstanten_ueberein(data):
    meta = data["meta"]
    assert (meta["n"], meta["m"], meta["budget"]) == (C.N_MESS, C.M_MESS, C.BUDGET)
    assert meta["levels"] == list(C.LEVELS) and [tuple(z) for z in meta["zellen"]] == list(C.ZELLEN)
    assert (meta["pro_zelle_abstimmen"], meta["pro_zelle_messen"]) == (C.PRO_ZELLE_ABSTIMMEN, C.PRO_ZELLE_MESSEN)
    assert len(data["instances"]) == 4 * C.PRO_ZELLE_MESSEN and len(data["abstimm_instances"]) == 4 * C.PRO_ZELLE_ABSTIMMEN
    assert meta["fehler"] == 0 and meta["pruefungen"] > 5000
    seeds_m = {it["seed"] for it in data["instances"]}
    seeds_a = {it["seed"] for it in data["abstimm_instances"]}
    assert not seeds_m & seeds_a and len(seeds_m) == len(data["instances"])         # Abstimmen und Messen auf getrennten Instanzen


def test_gitter_erweitert_bis_kein_optimum_am_rand_liegt_ausser_polyak_beweisgrenze(data):
    for start in C.STARTS_MESS:
        for rule in C.MESS_REGELN:
            edge = data["tuned"][start][rule]["edge"]
            if rule == "pol_dstar":
                assert set(edge.values()) <= {"oberer Rand"}                  # γ < 2 ist die Grenze des Beweises, nicht des Gitters
            else:
                assert not edge, (start, rule, edge)


def test_stichprobe_neu_gerechnet_im_band(data):
    """Je Zelle zwei Instanzen mit den gespeicherten Parametern neu rechnen. Regeln ohne Bezugswert: Band ±15 % (plus 2). Polyak-Regeln reagieren auf Rundungsunterschiede
    der Rechner (Gleichstände im Rucksack bei nicht ganzzahligem λ): dort nur die Schwelle 95 % im Band 0,5 bis 2 (plus 3)."""
    rows = data["instances"]
    picked = []
    for typ, kappa in MK.CELLS:
        picked += [i for i, it in enumerate(rows) if it["typ"] == typ and it["kappa"] == kappa][:2]
    for idx in picked:
        it = rows[idx]
        inst = I.gen_gap(it["typ"], it["kappa"], C.N_MESS, C.M_MESS, it["seed"])
        for start in ("standard", "minc"):
            for rule in C.MESS_REGELN:
                par = data["tuned"][start][rule]["99"]
                run = M.run_rule(inst, rule, par, it["dstar"], it["ip"], start, C.BUDGET)
                assert run.values.max() <= it["dstar"] + 1e-7                          # schwache Dualität
                got = M.reach_levels(run.values, it["dstar"])
                for lv, g in zip(C.LEVELS, got):
                    want = data["results"][start]["reach"]["99"][rule][str(lv)][idx]
                    if rule.startswith("pol"):
                        if lv == 0.95:
                            assert g is not None and want is not None and want / 2 - 3 <= g <= 2 * want + 3, (start, rule, g, want)
                        continue
                    assert (g is None) == (want is None), (start, rule, lv, g, want)
                    if g is not None:
                        assert abs(g - want) <= max(2, 0.15 * want)


def test_wahrheit_der_stichprobe_neu_gerechnet(data):
    for typ, kappa in MK.CELLS:
        i = next(k for k, it in enumerate(data["instances"]) if it["typ"] == typ and it["kappa"] == kappa)
        it = data["instances"][i]
        inst = I.gen_gap(typ, kappa, C.N_MESS, C.M_MESS, it["seed"])
        ip = T.ip_milp(inst)
        assert ip.proven and ip.value == pytest.approx(it["ip"], abs=1e-6)
        assert T.lp_bound(inst) == pytest.approx(it["lp"], abs=1e-6)
        assert T.dual_cg(inst).value == pytest.approx(it["dstar"], abs=1e-6)
        assert M.greedy_simple(inst, it["seed"]) == it["greedy"]


def test_zaehlregeln_der_tabellen_gegen_handrechnung():
    idx = [0, 1, 2, 3]
    fake = {"results": {"standard": {"reach": {"99": {"harm": {"0.95": [10, 20, 30, None]}}}}}}
    s = M.count_stats(TB.reach(fake, "standard", "99", "harm", 0.95, idx))
    assert (s["n"], s["reached"], s["share"], s["median_reached"], s["mean_never"]) == (4, 3, 0.75, 20.0, (10 + 20 + 30 + 1000) / 4)
    with pytest.raises(ValueError):
        TB.reach(fake, "standard", "7", "harm", 0.95, idx)                          # unbekannte Abstimmung ist ein Fehler, kein stilles Leer
