"""Jede Zahl der README ist hier nachvollziehbar (DEMO-PLAYBOOK §4): Der Abschnitt „Befunde“ wird aus data/lgs_tables.json mit reinem Python berechnet (tests/claims_text.py)
und muss wörtlich in der README stehen; die App-Funktionen (lgs_tables, lgs_evaluation) müssen dieselben Zahlen liefern; die Tabelle selbst wird in tests/test_tables.py
gegen eine Neu-Rechnung geprüft. Keine Messung der Rechenzeit."""

import re
from pathlib import Path

import claims_text as CT
import pytest

import lgs_constants as C
import lgs_evaluation as ev
import lgs_tables as TB
from lgs_measure import count_stats

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.fixture(scope="module")
def d():
    return CT.load()


def test_befunde_abschnitt_der_readme_ist_der_aus_den_tabellen_berechnete_text(d):
    md = CT.befunde_md(d)
    assert md in README, "README weicht vom aus data/lgs_tables.json berechneten Befunde-Abschnitt ab"


def test_readme_nennt_keine_zahl_aus_einer_alten_messung():
    """Typische Zahlen des Plans (120 Instanzen, 24 Abstimm-Instanzen, 2,25 / 2,09 / 3,29 / 5,45) gelten für die alte Familie und stehen hier nicht."""
    for alt in ("120 Instanzen", "24 Instanzen", "5,45", "3,29", "2,25 / 2,09"):
        assert alt not in README, alt


# --- App-Funktionen gegen die unabhängige Rechnung --------------------------------------------------------------------------------------------

def test_stats_der_app_gleich_unabhaengige_rechnung(d):
    for start, crit in (("standard", "99"), ("standard", "999"), ("minc", "99"), ("minc", "999")):
        mine = CT.table(d, start, crit)
        app = TB.stats(d, start, crit, TB.select(d))
        for rule in CT.REGELN + ("dw",):
            for lv in CT.LEVELS:
                a, b = mine[rule][lv], app[rule][float(lv)]
                assert (a["n"], a["reached"]) == (b["n"], b["reached"])
                assert a["share"] == pytest.approx(b["share"]) and a["mean"] == pytest.approx(b["mean_never"])
                if a["reached"]:
                    assert a["median"] == pytest.approx(b["median_reached"])


def test_closure_der_app_gleich_unabhaengige_rechnung(d):
    mine, app = CT.closure(d), TB.closure_stats(d, TB.select(d))
    assert (mine["n"], mine["with_gap"], mine["dual_eq_ip"]) == (app["n"], app["with_gap"], app["dual_equals_ip"])
    assert mine["mean"] == pytest.approx(app["mean"]) and mine["median"] == pytest.approx(app["median"]) and mine["minimum"] == pytest.approx(app["minimum"])
    assert mine["greedy_failed"] == TB.greedy_stats(d, TB.select(d))["failed"]
    rows = ev.closure_rows(d)
    assert [r["Greedy ohne zulässige Lösung"] for r in rows] == [18, 1, 36, 6]


def test_spreizung_rang_und_kippen_der_app_gleich_unabhaengige_rechnung(d):
    t = CT.table(d)
    st = ev.frozen_stats(d, "standard", "99", "Alle Instanzen")
    for lv in CT.LEVELS:
        assert TB.spread(st, float(lv)) == pytest.approx(CT.spread(t, lv, CT.VIER))
        assert TB.spread(st, float(lv), TB.RULES_FREE) == pytest.approx(CT.spread(t, lv, ("harm", "geom")))
    assert TB.flips(st, "harm", "geom", "median") == [0.999, 0.9999]
    assert TB.flips(st, "harm", "geom", "mittel") == [0.99]                     # nach dem Mittel mit nie = 1000 kippt es schon bei 99 %: die Zählregel entscheidet


def test_dw_vergleich_der_app_gleich_unabhaengige_rechnung(d):
    idx = TB.select(d)
    for lv in CT.LEVELS:
        for rule in CT.REGELN:
            assert TB.dw_compare(d, "standard", "99", rule, float(lv), idx) == CT.dw_counts(d, "standard", "99", rule, lv)


# --- Zahlen im Wortlaut ------------------------------------------------------------------------------------------------------------------------

def test_schwellen_und_zaehlregeln_kernzahlen(d):
    t = CT.table(d)
    # Median der Erreichenden und Anteil, Standardstart, auf 99 % abgestimmt (Zeilen der README-Tabelle)
    assert [t["harm"][lv]["median"] for lv in CT.LEVELS] == [10, 26, 119, 48]
    assert [t["geom"][lv]["median"] for lv in CT.LEVELS] == [19, 32, 51, 49]
    assert [t["pol_dstar"][lv]["median"] for lv in CT.LEVELS] == [5, 12, 31.5, 55.5]
    assert [t["pol_ip"][lv]["median"] for lv in CT.LEVELS] == [7, 16, 31.5, 25.5]
    assert [t["dw"][lv]["median"] for lv in CT.LEVELS] == [16, 20, 22, 22]
    assert [t["const"][lv]["share"] for lv in CT.LEVELS] == [1.0, 1.0, 0.4, 0.335]
    assert [t["harm"][lv]["share"] for lv in CT.LEVELS] == [1.0, 0.985, 0.975, 0.555]
    assert all(t["dw"][lv]["share"] == 1.0 for lv in CT.LEVELS)


def test_der_vorn_liegende_wechselt_mit_zaehlregel_und_start(d):
    """Aussage der README: Median der Erreichenden und Mittel mit nie = 1000 ordnen bei 99,99 % verschieden; der Start ändert die Spitze bei 95 %."""
    for start, crit in (("standard", "99"), ("standard", "999"), ("minc", "99"), ("minc", "999")):
        t = CT.table(d, start, crit)
        best_med = [min(CT.VIER, key=lambda r: (t[r][lv]["median"], CT.VIER.index(r))) for lv in CT.LEVELS]
        assert len(set(best_med)) >= 2, (start, crit, best_med)                     # die Rangfolge hängt an der Schwelle
    t = CT.table(d)
    last_med = max(CT.VIER, key=lambda r: t[r]["0.9999"]["median"])
    first_mean = min(CT.VIER, key=lambda r: t[r]["0.9999"]["mean"])
    assert last_med == first_mean == "pol_dstar"
    assert t["pol_dstar"]["0.9999"]["share"] == 1.0 and max(t[r]["0.9999"]["share"] for r in ("harm", "geom", "pol_ip")) < 0.8
    tm = CT.table(d, "minc", "99")
    assert min(CT.VIER, key=lambda r: t[r]["0.95"]["median"]) == "pol_dstar" and min(CT.VIER, key=lambda r: tm[r]["0.95"]["median"]) == "harm"


def test_spreizung_wachst_nicht_mit_der_schwelle_und_zwei_regeln_enger(d):
    t = CT.table(d)
    sp4 = [CT.spread(t, lv, CT.VIER) for lv in CT.LEVELS]
    sp2 = [CT.spread(t, lv, ("harm", "geom")) for lv in CT.LEVELS]
    assert [round(x, 1) for x in sp4] == [3.8, 2.7, 3.8, 2.2] and [round(x, 1) for x in sp2] == [1.9, 1.2, 2.3, 1.0]
    assert sp4 != sorted(sp4)                                                    # nicht monoton wachsend
    assert all(a >= b - 1e-12 for a, b in zip(sp4, sp2))                          # zwei Regeln ohne Bezugswert spreizen höchstens so weit wie alle vier


def test_dw_vorsprung_bei_99_9_ist_je_gegner_verschieden(d):
    t = CT.table(d)
    r = {rule: t[rule]["0.999"]["median"] / t["dw"]["0.999"]["median"] for rule in CT.VIER}
    assert [round(r[x], 1) for x in ("harm", "geom", "pol_dstar", "pol_ip")] == [5.4, 2.3, 1.4, 1.4]
    # bei 95 % ist die Spaltengenerierung gegen drei der vier Regeln im Median langsamer, gegen geometrisch schneller
    assert [t[x]["0.95"]["median"] < t["dw"]["0.95"]["median"] for x in CT.VIER] == [True, False, True, True]
    # in jedem Fall verliert sie bei 99,9 % in einem Teil der Läufe gegen Polyak
    assert CT.dw_counts(d, "standard", "99", "pol_dstar", "0.999") == (120, 2, 78)
    assert CT.dw_counts(d, "standard", "99", "pol_ip", "0.999") == (121, 0, 79)


def test_uebertragung_der_abstimmung_je_regel_einzeln(d):
    def s(start, crit, rule):
        x = CT.stat(CT.reach(d, start, crit, rule, "0.999"))
        return x["share"], x["median"]
    # Standardstart: Konstante Schrittlänge, h/k und Polyak (Ziel D*) haben bei beiden Abstimmungen dieselben Parameter, die anderen nicht
    for rule in ("const", "harm", "pol_dstar"):
        assert d["tuned"]["standard"][rule]["99"] == d["tuned"]["standard"][rule]["999"]
        assert s("standard", "99", rule) == s("standard", "999", rule)
    assert s("standard", "99", "geom") == (0.92, 51) and s("standard", "999", "geom") == (0.975, 85)
    assert s("standard", "99", "pol_ip") == (0.94, 31.5) and s("standard", "999", "pol_ip") == (0.99, 45.5)
    # zweiter Start: die konstante Schrittlänge überträgt sich nicht (40,5 gegen 83,5 %)
    assert s("minc", "99", "const") == (0.405, 57) and s("minc", "999", "const") == (0.835, 523)
    assert d["tuned"]["minc"]["const"]["99"] != d["tuned"]["minc"]["const"]["999"]


def test_korrekturen_der_readme_startpunkt_und_polyak_grenze(d):
    tm = CT.table(d, "minc", "99")
    meds = [tm[r]["0.95"]["median"] for r in CT.REGELN]
    assert (min(meds), max(meds)) == (8, 76)                                       # „bis 95 % von 8 bis 76 Auswertungen“ (zweiter Start)
    assert all(tm[r]["0.95"]["median"] > 1 for r in CT.REGELN)                      # nicht „in der ersten Auswertung“
    for start in ("standard", "minc"):
        t = d["tuned"][start]["pol_dstar"]
        assert t["99"] == {"g": 1.9} and t["999"] == {"g": 1.9}                     # γ an der Beweisgrenze γ < 2, Gitter nicht weiter erweitert
        assert set(t["edge"].values()) == {"oberer Rand"}
        for rule in ("const", "harm", "geom", "pol_ip"):
            assert not d["tuned"][start][rule]["edge"]


def test_nicht_monotonie_kernzahlen(d):
    m = {r: CT.nonmono_mean(d, "standard", "99", r) for r in CT.REGELN}
    assert [round(100 * m[r], 1) for r in CT.REGELN] == [17.2, 43.6, 40.0, 27.6, 27.1]
    for r in CT.REGELN:
        assert 0.0 < m[r] < 0.6


def test_dualitaet_und_wahrheit_der_tabellen_sind_in_sich_stimmig(d):
    for it in d["instances"]:
        assert it["lp"] <= it["dstar"] + 1e-7 <= it["ip"] + 2e-7
    assert sum(abs(it["dstar"] - it["ip"]) < 1e-6 for it in d["instances"]) == 106
    assert len(d["instances"]) == 200 and len(d["abstimm_instances"]) == 40


def test_count_stats_gleich_claims_stat_auf_zufallslisten():
    import random
    rng = random.Random(7)
    for _ in range(50):
        vals = [rng.choice([None, rng.randint(1, 900)]) for _ in range(rng.randint(1, 30))]
        a, b = count_stats(vals), CT.stat(vals)
        assert a["share"] == pytest.approx(b["share"]) and a["mean_never"] == pytest.approx(b["mean"])
        if b["median"] is not None:
            assert a["median_reached"] == pytest.approx(b["median"])


def test_regelnamen_der_app_und_der_readme_stimmen_ueberein():
    for r in CT.REGELN:
        assert C.MESS_NAMEN[r] == CT.NAMEN[r], r
        assert re.search(re.escape("| " + CT.NAMEN[r] + " |"), README), r                   # jede Regel steht mit diesem Namen in einer Tabellenzeile der README
