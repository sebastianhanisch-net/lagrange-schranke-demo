"""Verdikte an von Hand gesetzten Werten: jede Schwelle der Art und jede genannte Zahl im Text steht hier. Ein Verdikt ist eine reine Funktion (Art, Text)
und bekommt Zahlen, nicht Seeds; die Tests bauen die Läufe-Listen selbst und rechnen jede Zahl des Textes von Hand nach."""

import numpy as np

import lgs_constants as C
import lgs_evaluation as ev
import lgs_tables as TB
from lgs_measure import count_stats


def _st(tab: dict) -> dict:
    """tab: {Regel: {Schwelle: Liste der Auswertungen bis zur Schwelle (None = nie)}} -> Zählregeln wie in lgs_tables.stats."""
    return {rule: {lv: count_stats(tab[rule][lv]) for lv in C.LEVELS} for rule in tab}


def _tab(harm, geom):
    full = {lv: [5, 6, 7, 8] for lv in C.LEVELS}
    t = {rule: dict(full) for rule in C.MESS_REGELN + ("dw",)}
    t["harm"], t["geom"] = harm, geom
    return t


LV = C.LEVELS


def test_truth_verdict_gleich_ip_und_geschlossener_anteil_von_hand():
    kind, text = ev.verdict_truth(32.1, 43.0, 47.0)
    assert kind == "info"
    assert "D* = 43,00" in text and "LP-Schranke 32,10" in text and "ganzzahligen Optimum 47,00" in text
    assert "73,2 %" in text                                           # (43 - 32,1) / (47 - 32,1) = 0,7315 (Handbeispiel: 229/313 mit LP = 674/21)
    assert "Dualitätslücke von 4,00" in text


def test_truth_verdict_exakt_674_21():
    kind, text = ev.verdict_truth(674 / 21, 43.0, 47.0)
    assert "73,2 %" in text                                          # 229/313 = 0,73163


def test_truth_verdict_dual_trifft_das_optimum_ist_success():
    kind, text = ev.verdict_truth(30.0, 40.0, 40.0)
    assert kind == "success" and "D* = IP = 40,00" in text and "100,0 %" in text
    assert ev.verdict_truth(30.0, 40.0, 40.0 + 1e-7)[0] == "success"  # innerhalb der Rechengenauigkeit gleich
    assert ev.verdict_truth(30.0, 40.0, 40.01)[0] == "info"


def test_truth_verdict_ohne_lp_luecke():
    kind, text = ev.verdict_truth(40.0, 40.0, 40.0)
    assert kind == "info" and "keine LP-Lücke" in text


def test_steps_verdict_nennt_den_ersten_abfall_und_zaehlt_alle():
    values = [0, 15, 14, 17, 25]
    kind, text = ev.verdict_steps(values, 43.0)
    assert kind == "info" and "Auswertung 3" in text and "von 15,00 auf 14,00" in text
    assert "in 1 von 4 Schritten" in text and "58,1 %" in text      # 25 / 43 = 0,5814


def test_steps_verdict_ohne_abfall_und_fehlerfall():
    kind, text = ev.verdict_steps([1, 2, 3], 10.0)
    assert kind == "info" and "kein einziges Mal" in text and "30,0 %" in text
    assert ev.verdict_steps([1, 2, 11], 10.0)[0] == "error"          # über D*: schwache Dualität verletzt


def test_threshold_verdict_rangfolge_kippt_und_zahlen_stimmen():
    harm = {LV[0]: [10, 10], LV[1]: [30, 30], LV[2]: [120, 130], LV[3]: [50, None]}
    geom = {LV[0]: [20, 20], LV[1]: [40, 40], LV[2]: [60, 70], LV[3]: [None, None]}
    kind, text = ev.verdict_threshold(_st(_tab(harm, geom)))
    assert kind == "info"
    assert "95 %: h/k (Median 10, 100 % erreichen) vor Geometrisch (Median 20, 100 % erreichen)" in text
    assert "99,9 %: Geometrisch (Median 65, 100 % erreichen) vor h/k (Median 125, 100 % erreichen)" in text
    assert "kippt bei 99,9 %" in text
    assert "99,99 %: h/k" in text and "in keinem Lauf" in text         # geometrisch erreicht 99,99 % nie: kein Median-Vergleich
    assert "Größter durch kleinster Median" in text


def test_threshold_verdict_knapper_umschlag_bei_verschiedenen_anteilen_ist_praktisch_gleichauf():
    harm = {LV[0]: [10, 10], LV[1]: [30, 30], LV[2]: [120, 130], LV[3]: [48, None]}
    geom = {LV[0]: [20, 20], LV[1]: [40, 40], LV[2]: [60, 70], LV[3]: [49, 49]}
    kind, text = ev.verdict_threshold(_st(_tab(harm, geom)))
    assert "kippt bei 99,9 %, 99,99 %" in text
    assert "Bei 99,99 % liegen die Mediane höchstens eine Auswertung auseinander" in text and "praktisch gleichauf" in text
    assert "Bei 99,9 %, 99,99 %" not in text and "Bei 99,9 % liegen" not in text      # 99,9 %: Unterschied 65 gegen 125, nicht knapp


def test_threshold_verdict_gleichauf_und_keine_umkehr():
    same = {lv: [10, 20] for lv in LV}
    kind, text = ev.verdict_threshold(_st(_tab(same, same)))
    assert "gleichauf" in text and "kippt bei keiner der vier Schwellen" in text


def test_threshold_verdict_spreizung_zwei_regeln_gegen_vier():
    harm = {lv: [10, 10] for lv in LV}
    geom = {lv: [30, 30] for lv in LV}
    t = _tab(harm, geom)
    t["pol_dstar"] = {lv: [5, 5] for lv in LV}
    kind, text = ev.verdict_threshold(_st(t))
    assert "95 %: 6,0 / 3,0" in text                                  # größter Median 30 durch kleinsten 5 = 6; nur h/k gegen geometrisch: 30 / 10 = 3


def test_trap_verdict_teilt_in_aenderung_und_praktisch_unveraendert():
    def tr(a, b, same=False):
        return {"on99": {"share": a}, "on999": {"share": b}, "same": same}
    rows = {"const": tr(0.4, 0.835), "harm": tr(0.985, 0.985, True), "geom": tr(0.935, 0.99), "pol_dstar": tr(1.0, 1.0, True), "pol_ip": tr(0.86, 0.975)}
    kind, text = ev.verdict_trap(rows)
    assert kind == "info"
    assert "Konstante Schrittlänge: 40,0 % gegen 83,5 %" in text and "Geometrisch: 93,5 % gegen 99,0 %" in text
    assert "praktisch unverändert" in text.lower() and "h/k (98,5 % gegen 98,5 %)" in text
    assert "Polyak (Ziel D*, Bezugswert) (100,0 % gegen 100,0 %)" in text


def test_trap_verdict_zwei_prozentpunkte_sind_noch_unveraendert():
    def tr(a, b):
        return {"on99": {"share": a}, "on999": {"share": b}, "same": False}
    kind, text = ev.verdict_trap({"harm": tr(0.90, 0.92), "geom": tr(0.90, 0.9201)})
    assert "h/k (90,0 % gegen 92,0 %)" in text and "Geometrisch: 90,0 % gegen 92,0 %" in text


def test_dw_verdict_nennt_jeden_gegner_einzeln():
    rows = [dict(rule=r, dw_median=22.0, rule_median=m, share_rule=s, less=a, eq=b, more=c, n=200)
            for r, m, s, a, b, c in (("const", 95.5, 0.4, 200, 0, 0), ("harm", 119.0, 0.975, 168, 1, 31), ("geom", 51.0, 0.92, 187, 1, 12),
                                     ("pol_dstar", 31.5, 1.0, 120, 2, 78), ("pol_ip", 31.5, 0.94, 121, 0, 79))]
    kind, text = ev.verdict_dw(rows, 0.999)
    assert kind == "info" and "Bis 99,9 % von D* braucht die Spaltengenerierung im Median 22 Runden" in text
    for name in ("Konstante Schrittlänge", "h/k", "Geometrisch", "Polyak (Ziel D*, Bezugswert)", "Polyak (Ziel ganzzahliges Optimum, γ halbiert)"):
        assert name in text
    assert "in 120 / 2 / 78 von 200 Läufen" in text and "Median 31,5 (Anteil 100,0 %)" in text and "Median 119 (Anteil 97,5 %)" in text


def test_geom_verdict_nennt_strecke_und_grenze():
    g = dict(max_dist=8.5, bound=10.0, best=40.0, dstar=43.0, n_eval=100)
    kind, text = ev.verdict_geom(g)
    assert "höchstens 8,50" in text and "h/(1 − r) = 10,00" in text and "93,0 %" in text and "100 Auswertungen" in text


def test_polyak_verdict_nennt_vier_ziele_und_den_effekt_der_halbierung():
    rows = [dict(label=f"Ziel {i}", target=1, best=b, share=b / 40) for i, b in enumerate((38.0, 30.0, 39.0, 36.0))]
    kind, text = ev.verdict_polyak(rows, 40.0)
    assert "95,0 %" in text and "75,0 %" in text and "97,5 %" in text and "90,0 %" in text
    assert "bleibt das beste L ohne Halbierung bei 30,00, mit Halbierung erreicht es 39,00" in text
    rows[2]["best"] = 30.0
    assert "ändert die Halbierung das beste L nicht" in ev.verdict_polyak(rows, 40.0)[1]


def test_greedy_verdict_beide_zweige():
    assert ev.verdict_greedy(None, 47.0)[0] == "warning"
    kind, text = ev.verdict_greedy(52.0, 47.0)
    assert kind == "info" and "52,00" in text and "47,00" in text and "einfache Greedy (Zufallsreihenfolge" in text


def test_formatierung_dezimalkomma_und_prozent():
    assert ev.de(3.14159, 2) == "3,14" and ev.pct(0.8505) == "85,0 %" and ev.pct(1.0, 0) == "100 %"
    assert ev.nz(float("nan")) == "–" and ev.nz(4.0) == "4" and ev.nz(4.5) == "4,5"


def test_ranking_zaehlregeln_geben_verschiedene_reihenfolgen():
    """Median der Erreichenden, Anteil und Mittel mit nie = 1000 sind drei Regeln: sie dürfen sich widersprechen (Zählregel-Falle)."""
    tab = {"harm": {lv: [10, 10, 10, None] for lv in LV}, "geom": {lv: [30, 30, 30, 30] for lv in LV}}
    st = _st({**_tab(tab["harm"], tab["geom"])})
    assert TB.ranking(st, 0.95, "median", TB.RULES_FREE) == ["harm", "geom"]
    assert TB.ranking(st, 0.95, "anteil", TB.RULES_FREE) == ["geom", "harm"]
    assert TB.ranking(st, 0.95, "mittel", TB.RULES_FREE) == ["geom", "harm"]    # (10 + 10 + 10 + 1000)/4 = 257,5 gegen 30
    assert np.isclose(st["harm"][0.95]["mean_never"], 257.5)
