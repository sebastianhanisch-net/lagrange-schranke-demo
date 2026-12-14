"""Kennzahlen und Verdikte. Jedes Verdikt ist eine reine Funktion (Art, Text): die App ruft st.<Art>(Text), tests/test_verdicts.py prüft Schwellen und jede Zahl im Text.

Zähleinheit überall: Auswertungen von L(lam). Schwellen sind Anteile des unabhängig bestimmten Dual-Optimums D* (lgs_truth), nie von IP oder LP."""

from dataclasses import dataclass

import numpy as np

import lgs_constants as C
import lgs_instance as I
import lgs_measure as M
import lgs_subgradient as SG
import lgs_tables as TB
import lgs_truth as T
from lgs_steps import path_length_bound

# --------------------------------------------------------------------------------------------------------------------------------- Formatierung


def de(x: float, nd: int = 1) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x: float, nd: int = 1) -> str:
    """Anteil (0..1) als Prozent mit Dezimalkomma."""
    return de(100.0 * x, nd) + " %"


def nz(x) -> str:
    """Median etc. mit Komma nur wenn nötig; NaN = kein Lauf erreicht die Schwelle."""
    if x != x:
        return "–"
    return de(x, 0) if abs(x - round(x)) < 1e-9 else de(x, 1)


# --------------------------------------------------------------------------------------------------------------------------------- Einstellungen


@dataclass(frozen=True)
class Settings:
    typ: str = C.DEFAULT_TYP
    kappa: int = C.DEFAULT_KAPPA
    n: int = C.DEFAULT_N
    seed: int = C.DEFAULT_SEED
    regel: str = C.DEFAULT_REGEL
    h: float = C.DEFAULT_H
    r: float = C.DEFAULT_R
    gamma: float = C.DEFAULT_GAMMA
    p: int = C.DEFAULT_P
    ziel: str = C.ZIELE[0]
    start: str = C.STARTS[0]
    steps: int = C.DEFAULT_STEPS


def instance_of(s: Settings) -> I.Instance:
    return I.make_instance(s.typ, s.kappa, s.n, s.seed)


def start_key(s: Settings) -> str:
    """Schlüssel des Startpunkts in den Tabellen: "standard" (Subgradient: lam = 0) oder "minc"."""
    return "standard" if s.start == C.STARTS[0] else "minc"


def target_of(ziel: str, dstar: float, ipv: float | None) -> float:
    if ziel == C.ZIELE[0]:
        return dstar
    if ziel == C.ZIELE[1]:
        return ipv if ipv is not None else dstar
    return 0.9 * dstar


def make_spec(s: Settings, dstar: float, ipv: float | None) -> SG.RuleSpec:
    """Regel der Seitenleiste -> RuleSpec."""
    if s.regel == "Konstante Schrittweite":
        return SG.RuleSpec("size", h=s.h)
    if s.regel == "Konstante Schrittlänge":
        return SG.RuleSpec("const", h=s.h)
    if s.regel == "h/k (harmonisch)":
        return SG.RuleSpec("harm", h=s.h)
    if s.regel == "Geometrisch":
        return SG.RuleSpec("geom", h=s.h, r=s.r)
    return SG.RuleSpec("polyak", gamma=s.gamma, p=s.p, target=target_of(s.ziel, dstar, ipv))


def tuned_key(s: Settings) -> str | None:
    """Welche abgestimmte Regel der Tabellen entspricht der gewählten (None: Schrittweite oder Polyak mit zu kleinem Ziel)."""
    if s.regel == "Konstante Schrittlänge":
        return "const"
    if s.regel == "h/k (harmonisch)":
        return "harm"
    if s.regel == "Geometrisch":
        return "geom"
    if s.regel == "Polyak" and s.ziel == C.ZIELE[0]:
        return "pol_dstar"
    if s.regel == "Polyak" and s.ziel == C.ZIELE[1]:
        return "pol_ip"
    return None


def run_settings(s: Settings, inst: I.Instance, dstar: float, ipv: float | None, keep: bool = True) -> SG.Run:
    lam0 = SG.start_lambda(inst, "zero" if s.start == C.STARTS[0] else "minc")
    return SG.run(inst, make_spec(s, dstar, ipv), s.steps, lam0, keep=keep)


def tuned_runs(s: Settings, inst: I.Instance, dstar: float, ipv: float | None, data: dict) -> list:
    """Die gewählte Regel mit den auf 99 % und auf 99,9 % abgestimmten Parametern der Tabellen (Längen relativ zur Skala dieser Instanz), je mit Auswertungen bis 95/99/99,9 %."""
    key = tuned_key(s)
    if key is None:
        return []
    out = []
    lam_start = "standard" if s.start == C.STARTS[0] else "minc"
    for crit, label in (("99", "abgestimmt auf 99 %"), ("999", "abgestimmt auf 99,9 %")):
        par = data["tuned"][lam_start][key][crit]
        run = M.run_rule(inst, key, par, dstar, ipv, lam_start, C.BUDGET)
        out.append(dict(label=label, par=par, best=float(run.values.max()), reach=M.reach_levels(run.values, dstar)[:3]))
    return out


@dataclass(frozen=True)
class Analysis:
    inst: I.Instance
    truth: T.Truth
    run: SG.Run | None
    dstar: float | None
    feasible: bool


def analyse(s: Settings, truth: T.Truth | None = None) -> Analysis:
    inst = instance_of(s)
    tr = truth if truth is not None else T.truth(inst)
    if tr.ip.status == 2 or tr.dual is None:
        return Analysis(inst, tr, None, None, False)
    run = run_settings(s, inst, tr.dual.value, tr.ip.value)
    return Analysis(inst, tr, run, tr.dual.value, True)


# --------------------------------------------------------------------------------------------------------------------------------- Experiment 4 und 5 (live)


def geom_run(s: Settings, inst: I.Instance, dstar: float) -> dict:
    """Geometrisch mit h und r der Seitenleiste: zurückgelegte Strecke gegen die Obergrenze h/(1-r)."""
    run = SG.run(inst, SG.RuleSpec("geom", h=s.h, r=s.r), s.steps, SG.start_lambda(inst, "zero" if s.start == C.STARTS[0] else "minc"))
    lam0 = run.lams[0]
    dist = max(float(np.linalg.norm(lam - lam0)) for lam in run.lams)
    return dict(max_dist=dist, bound=path_length_bound(s.h, s.r), best=float(run.values.max()), dstar=dstar, n_eval=run.n_eval, values=run.values)


def polyak_variants(s: Settings, inst: I.Instance, dstar: float, ipv: float | None) -> list:
    """Polyak mit gamma der Seitenleiste und je anderem Ziel: Bezugswert D*, ganzzahliges Optimum ohne und mit Halbierung (nach 5 Schritten ohne Verbesserung), zu kleines Ziel."""
    lam0 = SG.start_lambda(inst, "zero" if s.start == C.STARTS[0] else "minc")
    rows = []
    for label, target, p in (("Ziel D* (Bezugswert), ohne Halbierung", dstar, 0), ("Ziel ganzzahliges Optimum, ohne Halbierung", ipv, 0),
                             ("Ziel ganzzahliges Optimum, γ halbiert (nach 5 Schritten ohne Verbesserung)", ipv, 5), ("Ziel zu klein (0,9 · D*), ohne Halbierung", 0.9 * dstar, 0)):
        run = SG.run(inst, SG.RuleSpec("polyak", gamma=s.gamma, p=p, target=target), s.steps, lam0)
        rows.append(dict(label=label, target=target, best=float(run.values.max()), share=float(run.values.max()) / dstar))
    return rows


# --------------------------------------------------------------------------------------------------------------------------------- eingefrorene Tabellen

AUSWAHL = {"Alle Instanzen": (None, None), "Nur Typ C": ("C", None), "Nur Typ D": ("D", None),
           "Nur Kapazität 90 %": (None, 90), "Nur Kapazität 110 %": (None, 110)}
CRITS = {"auf 99 % abgestimmt": "99", "auf 99,9 % abgestimmt": "999"}
START_AUSWAHL = {"Standardstart (Subgradient λ = 0, Spaltengenerierung Big-M)": "standard", "Start λ_j = min_i c_ij (alle Verfahren)": "minc"}


def frozen_idx(data: dict, auswahl: str) -> list:
    typ, kappa = AUSWAHL[auswahl]
    return TB.select(data, typ, kappa)


def frozen_stats(data: dict, start: str, crit: str, auswahl: str) -> dict:
    return TB.stats(data, start, crit, frozen_idx(data, auswahl))


def stats_table(st: dict, rules) -> list:
    """Zeilen (Regel, Schwelle, Anteil der Läufe in %, Median der erreichenden Läufe, Mittel mit nie = 1000) für die Tabelle der App."""
    rows = []
    for r in rules:
        for lv in C.LEVELS:
            s = st[r][lv]
            rows.append({"Regel": C.MESS_NAMEN[r], "Schwelle (Anteil von D*)": C.LEVEL_TEXT[lv], "Läufe, die sie erreichen (%)": 100.0 * s["share"],
                         "Median der Auswertungen (nur erreichende Läufe)": None if s["median_reached"] != s["median_reached"] else s["median_reached"],
                         "Mittel mit nie = 1000 (zusätzliche Zählregel)": s["mean_never"]})
    return rows


def trap_rows(data: dict, start: str, auswahl: str) -> dict:
    """Übertragung der Abstimmung je Regel auf 99,9 % (Anteil und Median der erreichenden Läufe)."""
    idx = frozen_idx(data, auswahl)
    return {rule: TB.transfer(data, start, rule, idx) for rule in C.MESS_REGELN}


def dw_rows(data: dict, start: str, crit: str, auswahl: str, level: float) -> list:
    """Spaltengenerierung gegen jede einzelne Regel bei einer Schwelle."""
    idx = frozen_idx(data, auswahl)
    out = []
    dwm = count_stats_of(data, start, crit, "dw", level, idx)["median_reached"]
    for rule in C.MESS_REGELN:
        s = count_stats_of(data, start, crit, rule, level, idx)
        less, eq, more = TB.dw_compare(data, start, crit, rule, level, idx)
        out.append(dict(rule=rule, dw_median=dwm, rule_median=s["median_reached"], share_rule=s["share"], less=less, eq=eq, more=more, n=len(idx)))
    return out


def count_stats_of(data, start, crit, rule, level, idx):
    return M.count_stats(TB.reach(data, start, crit, rule, level, idx))


def closure_rows(data: dict) -> list:
    """Kernfrage: geschlossene Lücke je Zelle und insgesamt (D* − LP) / (IP − LP) über die Instanzen mit IP − LP > 1e-6."""
    out = []
    for typ, kappa in C.ZELLEN:
        idx = TB.select(data, typ[-1], kappa)
        c = TB.closure_stats(data, idx)
        g = TB.greedy_stats(data, idx)
        out.append({"Typ": typ, "Kapazität in % der mittleren Last": kappa, "Instanzen": c["n"], "mit LP-Lücke": c["with_gap"], "D* = IP": c["dual_equals_ip"],
                    "Lücke geschlossen, Mittel (%)": 100.0 * c["mean"], "Median (%)": 100.0 * c["median"], "Minimum (%)": 100.0 * c["minimum"],
                    "Greedy ohne zulässige Lösung": g["failed"]})
    return out


# --------------------------------------------------------------------------------------------------------------------------------- Verdikte


def verdict_truth(lp: float, dstar: float, ip: float) -> tuple[str, str]:
    """Kernfrage: wie viel der LP-Lücke schließt das Lagrange-Dual der Zuordnungsbedingung (Anteil (D* - LP) / (IP - LP))."""
    if ip - lp <= 1e-6:
        return "info", f"LP-Schranke {de(lp, 2)} und ganzzahliges Optimum {de(ip, 2)} sind gleich: Es gibt keine LP-Lücke, die das Dual schließen könnte (D* = {de(dstar, 2)})."
    share = (dstar - lp) / (ip - lp)
    if abs(dstar - ip) <= 1e-6:
        return "success", (f"Das Lagrange-Dual trifft hier das ganzzahlige Optimum: D* = IP = {de(ip, 2)}; die LP-Schranke liegt bei {de(lp, 2)}. Es schließt {pct(share)} der LP-Lücke (Zähler D* − LP, Nenner IP − LP).")
    return "info", (f"D* = {de(dstar, 2)} liegt zwischen der LP-Schranke {de(lp, 2)} und dem ganzzahligen Optimum {de(ip, 2)}: {pct(share)} der LP-Lücke (Zähler D* − LP, Nenner IP − LP) "
                    f"sind geschlossen, eine Dualitätslücke von {de(ip - dstar, 2)} bleibt.")


def verdict_steps(values, dstar: float) -> tuple[str, str]:
    """Experiment 1: fällt L in einem Schritt, und wie nah ist das laufende Maximum an D* nach den gezeigten Auswertungen."""
    values = np.asarray(values, dtype=float)
    k = len(values)
    best = float(values.max())
    if best > dstar + 1e-6:
        return "error", f"Das beste L ({de(best, 2)}) liegt über D* ({de(dstar, 2)}): schwache Dualität verletzt, die Rechnung ist fehlerhaft."
    near = f"Nach {k} Auswertungen sind {pct(best / dstar)} von D* erreicht (bestes L {de(best, 2)} von D* {de(dstar, 2)})."
    drops = [i for i in range(1, k) if values[i] < values[i - 1] - 1e-9]
    if drops:
        i = drops[0]
        return "info", (f"Auswertung {i + 1}: L fällt von {de(values[i - 1], 2)} auf {de(values[i], 2)}, obwohl der Schritt entlang des Supergradienten ging; nur das laufende Maximum "
                        f"fällt nie. L fiel in {len(drops)} von {k - 1} Schritten. {near}")
    return "info", f"In diesen {k} Auswertungen fiel L kein einziges Mal; das sagt nichts über spätere Schritte. {near}"


def verdict_geom(g: dict) -> tuple[str, str]:
    """Experiment 4: geometrische Schrittlänge h · r^k, Strecke gegen die Obergrenze h/(1 - r)."""
    near = f"Bestes L {de(g['best'], 2)} von D* {de(g['dstar'], 2)} ({pct(g['best'] / g['dstar'])})."
    return "info", (f"Die geometrische Regel legt in {g['n_eval']} Auswertungen höchstens {de(g['max_dist'], 2)} vom Start zurück; die Summe aller Schrittlängen ist nach oben durch h/(1 − r) = "
                    f"{de(g['bound'], 2)} beschränkt. {near}")


def verdict_polyak(rows: list, dstar: float) -> tuple[str, str]:
    """Experiment 5: Polyak mit verschiedenen Zielen auf dieser Instanz (bestes L je Variante, in Prozent von D*)."""
    part = "; ".join(f"{r['label']}: {pct(r['share'])}" for r in rows)
    ip_plain, ip_halve = rows[1]["best"], rows[2]["best"]
    if ip_halve > ip_plain + 1e-6:
        tail = f" Mit dem Ziel über D* bleibt das beste L ohne Halbierung bei {de(ip_plain, 2)}, mit Halbierung erreicht es {de(ip_halve, 2)}."
    else:
        tail = " Auf dieser Instanz ändert die Halbierung das beste L nicht."
    return "info", f"Bestes L in Prozent von D* = {de(dstar, 2)} nach den gewählten Schritten: {part}.{tail}"


def verdict_greedy(cost: float | None, ip: float | None) -> tuple[str, str]:
    if cost is None:
        return "warning", "Der einfache Greedy (Zufallsreihenfolge, 20 Starts, keine Reparatur) fand auf dieser Instanz keine zulässige Lösung: als Ziel für Polyak ist er hier nicht verwendbar."
    return "info", f"Der einfache Greedy (Zufallsreihenfolge, 20 Starts, keine Reparatur) findet Kosten {de(cost, 2)}; das ganzzahlige Optimum ist {de(ip, 2)}."


# --- Verdikte über eingefrorene Tabellen (Experimente 2, 3, 6) ---------------------------------------------------------------------------------

def _lv(lv: float) -> str:
    return C.LEVEL_TEXT[lv]


def verdict_threshold(st: dict) -> tuple[str, str]:
    """Experiment 2: Rangfolge von h/k und geometrisch (den beiden nicht konstanten Regeln ohne Bezugswert) nach dem Median der erreichenden Läufe je Schwelle, samt Umschlag."""
    parts, spreads = [], []
    for lv in C.LEVELS:
        a, b = TB.ranking(st, lv, "median", TB.RULES_FREE)
        sa, sb = st[a][lv], st[b][lv]
        da = f"Median {nz(sa['median_reached'])}, {pct(sa['share'], 0)} erreichen"
        db = f"Median {nz(sb['median_reached'])}, {pct(sb['share'], 0)} erreichen"
        if sa["reached"] == 0 or sb["reached"] == 0:
            parts.append(f"{_lv(lv)}: h/k ({da if a == 'harm' else db}) und geometrisch ({da if a == 'geom' else db}): mindestens eine erreicht sie in keinem Lauf")
        elif sa["median_reached"] == sb["median_reached"]:
            parts.append(f"{_lv(lv)}: h/k und geometrisch gleichauf ({da}; {db})")
        else:
            parts.append(f"{_lv(lv)}: {C.MESS_NAMEN[a]} ({da}) vor {C.MESS_NAMEN[b]} ({db})")
        sp4, sp2 = TB.spread(st, lv), TB.spread(st, lv, TB.RULES_FREE)
        spreads.append(f"{_lv(lv)}: {'–' if sp4 is None else de(sp4)} / {'–' if sp2 is None else de(sp2)}")
    fl = TB.flips(st, "harm", "geom", "median")
    tail = (" Die Reihenfolge von h/k und geometrisch kippt bei " + ", ".join(_lv(x) for x in fl) + ".") if fl else " Die Reihenfolge von h/k und geometrisch kippt bei keiner der vier Schwellen."
    close = [x for x in fl if st["harm"][x]["reached"] > 0 and st["geom"][x]["reached"] > 0 and abs(st["harm"][x]["median_reached"] - st["geom"][x]["median_reached"]) <= 1
             and st["harm"][x]["reached"] != st["geom"][x]["reached"]]
    if close:
        tail += " Bei " + ", ".join(_lv(x) for x in close) + " liegen die Mediane höchstens eine Auswertung auseinander, bei verschiedenen Anteilen erreichender Läufe: praktisch gleichauf."
    return "info", ("Gezählt wird die Zahl der Auswertungen von L bis zur Schwelle; verglichen werden h/k und geometrisch (ohne Bezugswert anwendbar), nach dem Median der Läufe, die die Schwelle erreichen, mit dem Anteil dieser Läufe daneben. "
                    + "; ".join(parts) + "." + tail + " Größter durch kleinster Median, alle vier nicht konstanten Regeln / nur h/k gegen geometrisch (je Schwelle, Anteil erreichender Läufe nicht berücksichtigt): " + "; ".join(spreads) + ".")


def verdict_start(data: dict, crit: str, auswahl: str) -> tuple[str, str]:
    """Experiment 2: der Startpunkt ist ein Regler. Median der Auswertungen (erreichende Läufe) bis 95 % und bis 99,9 % von D* mit beiden Startpunkten, je Regel."""
    out = []
    for lv in (0.95, 0.999):
        parts = []
        for rule in C.MESS_REGELN:
            a = frozen_stats(data, "standard", crit, auswahl)[rule][lv]["median_reached"]
            b = frozen_stats(data, "minc", crit, auswahl)[rule][lv]["median_reached"]
            parts.append(f"{C.MESS_NAMEN[rule]} {nz(a)} gegen {nz(b)}")
        out.append(f"bis {_lv(lv)}: " + "; ".join(parts))
    return "info", ("Der Startpunkt ist ein Regler. Median der Auswertungen, Standardstart gegen Start λ_j = min_i c_ij (Abstimmung und Instanzen wie gewählt): " + " | ".join(out) + ".")


def verdict_trap(rows: dict) -> tuple[str, str]:
    """Experiment 3: Anteil der Läufe, die 99,9 % erreichen, mit auf 99 % und auf 99,9 % abgestimmten Parametern, je Regel (rows: Regel -> transfer())."""
    parts, same = [], []
    for rule, t in rows.items():
        a, b = t["on99"]["share"], t["on999"]["share"]
        if t["same"] or abs(a - b) <= 0.02 + 1e-9:
            same.append(f"{C.MESS_NAMEN[rule]} ({pct(a)} gegen {pct(b)})")
        else:
            parts.append(f"{C.MESS_NAMEN[rule]}: {pct(a)} gegen {pct(b)}")
    txt = "Anteil der Läufe, die 99,9 % von D* erreichen, mit der auf 99 % gegen die auf 99,9 % abgestimmten Einstellung: " + ("; ".join(parts) if parts else "bei keiner Regel ein Unterschied über 2 Prozentpunkte")
    txt += "." + (" Praktisch unverändert (höchstens 2 Prozentpunkte Unterschied): " + "; ".join(same) + "." if same else "")
    return "info", txt


def verdict_dw(rows: list, level: float) -> tuple[str, str]:
    """Experiment 6: Spaltengenerierung gegen jede einzelne Regel bei einer Schwelle. rows: dict(rule, dw_median, rule_median, share_rule, less, eq, more, n)."""
    parts = []
    for r in rows:
        parts.append(f"{C.MESS_NAMEN[r['rule']]}: Median {nz(r['rule_median'])} (Anteil {pct(r['share_rule'])}); Spaltengenerierung in {r['less']} / {r['eq']} / {r['more']} von {r['n']} Läufen weniger / gleich viele / mehr Auswertungen")
    dwm = rows[0]["dw_median"]
    return "info", f"Bis {_lv(level)} von D* braucht die Spaltengenerierung im Median {nz(dwm)} Runden. Gegner einzeln: " + "; ".join(parts) + "."
