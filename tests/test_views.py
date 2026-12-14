"""Oberfläche (AppTest): Standardlauf, jede Auswahl der Experimente, jede Regel mit jedem Startpunkt, die Ränder der Regler, unzulässige Instanz.

Jeder Lauf rechnet die Wahrheit der Instanz live (milp, LP, Spaltengenerierung): bei n = 14 bleibt das unter rund 2 Sekunden (gemessen im Bericht, hier nur ein Band von 60 s)."""

import os
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import lgs_constants as C
import lgs_evaluation as ev
import lgs_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _run(**state) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, (state, [str(e) for e in at.exception])
    return at


def _texte(at) -> str:
    return " ".join([m.value for m in at.markdown] + [m.value for m in at.info] + [m.value for m in at.success] + [m.value for m in at.warning] + [m.value for m in at.caption])


def test_standardlauf_zeigt_alle_bloecke_und_die_handbeispiel_zahlen():
    at = _run()
    namen = " ".join(s.value for s in at.subheader)
    for i in range(1, 7):
        assert f"Experiment {i}" in namen
    assert "Wo die Annahmen enden" in namen
    labels = {m.label: m.value for m in at.metric}
    assert labels["LP-Schranke"] == "32,10" and labels["Dual-Optimum D*"] == "43,00" and labels["Ganzzahliges Optimum"] == "47,00"
    assert "So funktioniert" in " ".join(e.label for e in at.expander)
    assert any("73,2 %" in m.value for m in at.info)                    # 229/313 des Handbeispiels
    assert not at.warning                                               # nichts Unerwartetes im Standardlauf


def test_jede_auswahl_der_experimente_laeuft():
    at = _run()
    keys = [s.key for s in at.selectbox if s.key and s.key.startswith("e")]
    assert len(keys) >= 8
    for key in keys:
        for opt in at.selectbox(key=key).options:
            at2 = _run()
            at2.selectbox(key=key).select(opt).run()
            assert not at2.exception, (key, opt, [str(e) for e in at2.exception])


@pytest.mark.parametrize("regel", C.REGELN)
@pytest.mark.parametrize("start", C.STARTS)
def test_jede_regel_mit_jedem_startpunkt_auf_einer_zufallsinstanz(regel, start):
    at = _run(typ_select="Typ D", kappa_slider=100, n_slider=12, seed_input=4300001, regel_select=regel, start_select=start, steps_slider=60,
              h_input=20.0, ziel_select=C.ZIELE[1], p_slider=5)
    best = [m for m in at.metric if m.label.startswith("Bestes L nach")][0]
    assert "60 Auswertungen" in best.label or "Auswertungen" in best.label


@pytest.mark.parametrize("ziel", C.ZIELE)
def test_polyak_jedes_ziel(ziel):
    _run(typ_select="Typ C", seed_input=4300002, regel_select="Polyak", ziel_select=ziel, gamma_slider=1.9, p_slider=0, steps_slider=200)
    _run(typ_select="Typ C", seed_input=4300002, regel_select="Polyak", ziel_select=ziel, gamma_slider=0.1, p_slider=100, steps_slider=5)


@pytest.mark.parametrize("n,kappa", [(14, 80), (14, 130), (6, 80), (6, 130)])
def test_raender_der_instanz_und_rechenzeit(n, kappa):
    t0 = time.time()
    _run(typ_select="Typ D", n_slider=n, kappa_slider=kappa, seed_input=77, steps_slider=1000)
    assert time.time() - t0 < 60                                        # Band, kein Messwert


def test_unzulaessige_instanz_meldet_und_zeigt_den_fuss():
    """Typ C, n = 6, Kapazität 80 %: Zufalls-Seed 2 ist unzulässig (im Bau gemessen: 56 von 100 Seeds), Seed 3 ist zulässig."""
    at = _run(typ_select="Typ C", n_slider=6, kappa_slider=80, seed_input=2)
    assert at.warning and "keine zulässige Zuordnung" in at.warning[0].value
    assert any("Diese Demo ist Teil des Portfolios" in c.value for c in at.caption)
    assert not at.subheader                                              # keine Experimente ohne Wahrheit
    ok = _run(typ_select="Typ C", n_slider=6, kappa_slider=80, seed_input=3)
    assert not ok.warning and ok.subheader


def test_permalink_uebernimmt_werte_und_begrenzt_sie():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.query_params["typ"] = "Typ D"
    at.query_params["kappa"] = "9999"
    at.query_params["n"] = "-5"
    at.query_params["regel"] = "gibt es nicht"
    at.run()
    assert not at.exception
    assert at.session_state["typ_select"] == "Typ D"
    assert at.session_state["kappa_slider"] == C.KAPPA_MAX and at.session_state["n_slider"] == C.N_MIN
    assert at.session_state["regel_select"] == C.DEFAULT_REGEL


def test_adresszeile_spiegelt_die_konfiguration():
    at = _run(typ_select="Typ D", seed_input=5)
    assert at.query_params["typ"] == ["Typ D"] or at.query_params["typ"] == "Typ D"


def test_setting_specs_und_settings_haben_dieselben_felder():
    assert {s.url_param for s in P.SETTING_SPECS.values()} == {"typ", "kappa", "n", "seed", "regel", "h", "r", "gamma", "p", "ziel", "start", "steps"}
    assert set(ev.Settings.__dataclass_fields__) == set(P.PRESET_KEYS)
