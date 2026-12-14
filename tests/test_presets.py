"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, und dass jedes zeigt, was sein Name sagt (live nachgerechnet)."""

import pytest

import lgs_constants as C
import lgs_evaluation as ev
import lgs_presets as P
import lgs_truth as T

NAMEN = list(C.PRESETS)


def _settings(name):
    return ev.Settings(**C.PRESETS[name])


def _lauf(name):
    s = _settings(name)
    inst = ev.instance_of(s)
    tr = T.truth(inst)
    return s, inst, tr, ev.run_settings(s, inst, tr.dual.value, tr.ip.value)


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_regler_bounds():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            if spec.options is not None:
                assert preset[key] in spec.options, (name, key)
            else:
                assert spec.lo <= preset[key] <= spec.hi, (name, key, preset[key])


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS[NAMEN[0]]) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_clamp_begrenzt_und_ersetzt_ungueltige_auswahl():
    assert P.clamp(P.SETTING_SPECS["kappa_slider"], 9999) == C.KAPPA_MAX and P.clamp(P.SETTING_SPECS["kappa_slider"], -1) == C.KAPPA_MIN
    assert P.clamp(P.SETTING_SPECS["regel_select"], "gibt es nicht") == C.DEFAULT_REGEL
    assert P.clamp(P.SETTING_SPECS["regel_select"], "Polyak") == "Polyak"


def test_handbeispiel_preset_zeigt_den_abfall_von_15_auf_14():
    s, inst, tr, run = _lauf(NAMEN[0])
    assert inst.n == 6 and list(run.values[:5]) == [0, 15, 14, 17, 25] and run.n_eval == 8
    assert tr.ip.value == 47 and tr.dual.value == pytest.approx(43)


def test_preset_typ_c_dual_trifft_das_optimum():
    s, inst, tr, run = _lauf(NAMEN[1])
    assert s.typ == "Typ C" and tr.dual.value == pytest.approx(tr.ip.value, abs=1e-6)       # Dual-Wert gleich dem ganzzahligen Optimalwert
    assert tr.closed_share == pytest.approx(1.0)
    assert run.values.max() >= 0.999 * tr.dual.value                                         # h/k erreicht es innerhalb der 80 Auswertungen
    assert ev.verdict_truth(tr.lp, tr.dual.value, tr.ip.value)[0] == "success"


def test_preset_typ_d_eine_luecke_bleibt():
    s, inst, tr, run = _lauf(NAMEN[2])
    assert tr.ip.value - tr.dual.value >= 6.5                                                 # 801 gegen 794
    assert 0.70 < tr.closed_share < 0.80
    assert run.values.max() <= tr.dual.value + 1e-7 and run.values.max() >= 0.999 * tr.dual.value


def test_preset_falle_feste_schrittlaenge_erreicht_99_nie_99_9():
    s, inst, tr, run = _lauf(NAMEN[3])
    d = tr.dual.value
    assert s.regel == "Konstante Schrittlänge" and run.n_eval == 1000
    assert run.values.max() >= 0.99 * d and run.values.max() < 0.999 * d
    # das ist die auf 99 % abgestimmte Länge a = 0,02 der Messung (h = a · Skala, auf drei Stellen gerundet)
    assert s.h == pytest.approx(0.02 * inst.skala, abs=5e-4)


def test_preset_falle_abstimmung_auf_eine_schwelle():
    s, inst, tr, run = _lauf(NAMEN[4])
    d = tr.dual.value
    assert s.regel == "Geometrisch" and s.h == pytest.approx(1.0 * inst.skala, abs=5e-4) and s.r == 0.9
    assert run.values.max() < 0.999 * d                                                       # auf 99 % abgestimmt: 99,9 % nie
    bessere = ev.Settings(**dict(C.PRESETS[NAMEN[4]], h=round(0.5 * inst.skala, 3), r=0.95))   # die auf 99,9 % abgestimmte Fassung der Messung
    run2 = ev.run_settings(bessere, inst, d, tr.ip.value)
    assert run2.values.max() >= 0.999 * d


def test_tuned_runs_zeigt_beide_abstimmungen_der_messung_auf_dem_geometrie_preset():
    s, inst, tr, run = _lauf(NAMEN[4])
    import lgs_tables as TB
    rows = ev.tuned_runs(s, inst, tr.dual.value, tr.ip.value, TB.load_tables())
    assert [r["label"] for r in rows] == ["abgestimmt auf 99 %", "abgestimmt auf 99,9 %"]
    assert rows[0]["reach"][2] is None and rows[1]["reach"][2] is not None                    # 99,9 %: auf 99 % abgestimmt nie, auf 99,9 % abgestimmt erreicht


def test_fehlerfinder_andere_regel_auf_derselben_instanz_zeigt_die_falle_nicht():
    """Die Falle hängt an der Regel: h/k mit der Länge 1 · Skala erreicht auf derselben Instanz 99,9 %; wäre das Preset so gebaut, fiele der Test oben durch."""
    inst = ev.instance_of(ev.Settings(**C.PRESETS[NAMEN[3]]))
    s = ev.Settings(**dict(C.PRESETS[NAMEN[3]], regel="h/k (harmonisch)", h=round(inst.skala, 3)))
    tr = T.truth(inst)
    run = ev.run_settings(s, inst, tr.dual.value, tr.ip.value)
    assert run.values.max() >= 0.999 * tr.dual.value
