"""Auswertung der eingefrorenen Messtabellen (data/lgs_tables.json, Erzeuger tools/lgs_make_tables.py).

Alles hier sind reine Funktionen über die gespeicherten Läufe: Anteil der Läufe, die eine Schwelle erreichen; Median der erreichenden Läufe; Mittel mit
"nie" = 1000 (nur als zusätzliche, so benannte Zählregel); Rangfolgen; Spreizung; Vergleich mit der Spaltengenerierung. Zähleinheit: Auswertungen von L."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import lgs_constants as C
from lgs_measure import count_stats

ROOT = Path(__file__).resolve().parent
RULES_NC = ("harm", "geom", "pol_dstar", "pol_ip")      # die vier nicht konstanten Regeln (zwei davon kennen einen Bezugswert)
RULES_FREE = ("harm", "geom")                           # ohne Bezugswert anwendbar und nicht konstant
ALL_COLS = C.MESS_REGELN + ("dw",)


@lru_cache(maxsize=1)
def load_tables() -> dict:
    return json.loads((ROOT / C.TABLES_FILE).read_text(encoding="utf-8"))


def select(data: dict, typ: str | None = None, kappa: int | None = None) -> list:
    """Indizes der Messinstanzen; typ "C"/"D"/None (alle), kappa 90/110/None (alle)."""
    return [i for i, it in enumerate(data["instances"]) if (typ is None or it["typ"] == typ) and (kappa is None or it["kappa"] == kappa)]


def _crit(crit: str) -> str:
    if crit not in ("99", "999"):
        raise ValueError(crit)
    return crit


def reach(data: dict, start: str, crit: str, rule: str, level: float, idx: list) -> list:
    """Auswertungen bis zur Schwelle je Lauf (None = nie im Budget). rule "dw" kennt keine Abstimmung (crit wird ignoriert)."""
    res = data["results"][start]
    lv = str(level)
    src = res["dw"]["reach"][lv] if rule == "dw" else res["reach"][_crit(crit)][rule][lv]
    return [src[i] for i in idx]


def stats(data: dict, start: str, crit: str, idx: list) -> dict:
    """{Regel: {Schwelle: Zählregeln}} für alle Spalten (inklusive Spaltengenerierung)."""
    return {rule: {lv: count_stats(reach(data, start, crit, rule, lv, idx)) for lv in C.LEVELS} for rule in ALL_COLS}


def ranking(st: dict, level: float, how: str, rules=RULES_NC) -> list:
    """Regeln von der besten zur schlechtesten. how: "median" (Median der erreichenden, kleiner besser), "anteil" (Anteil der Läufe, größer besser),
    "mittel" (Mittel mit nie = 1000, kleiner besser). Läuft keine Regel einer Zählung (NaN), steht sie hinten. Gleichstand: Reihenfolge der Liste."""
    def key(r):
        s = st[r][level]
        if how == "anteil":
            return (-s["share"], rules.index(r))
        v = s["median_reached"] if how == "median" else s["mean_never"]
        return (float("inf") if v != v else v, rules.index(r))
    return sorted(rules, key=key)


def spread(st: dict, level: float, rules=RULES_NC) -> float | None:
    """Größter ÷ kleinster Median der erreichenden Läufe über die Regeln (nur Regeln, die die Schwelle in mindestens einem Lauf erreichen)."""
    vals = [st[r][level]["median_reached"] for r in rules if st[r][level]["reached"] > 0]
    return max(vals) / min(vals) if len(vals) >= 2 and min(vals) > 0 else None


def flips(st: dict, a: str, b: str, how: str = "median") -> list:
    """Schwellen (aufsteigend), bei denen die Reihenfolge von a und b nach `how` umschlägt gegenüber der vorherigen Schwelle; Gleichstand zählt nicht als Umschlag."""
    out, prev = [], None
    for lv in C.LEVELS:
        order = ranking(st, lv, how, rules=(a, b))
        sa, sb = st[a][lv], st[b][lv]
        va = sa["median_reached"] if how == "median" else sa["mean_never"] if how == "mittel" else -sa["share"]
        vb = sb["median_reached"] if how == "median" else sb["mean_never"] if how == "mittel" else -sb["share"]
        cur = None if va == vb else order[0]
        if prev is not None and cur is not None and cur != prev:
            out.append(lv)
        if cur is not None:
            prev = cur
    return out


def dw_compare(data: dict, start: str, crit: str, rule: str, level: float, idx: list) -> tuple:
    """(weniger, gleich, mehr): in wie vielen Läufen die Spaltengenerierung weniger / gleich viele / mehr Auswertungen als die Regel braucht ("nie" = Budget + 1)."""
    nie = C.BUDGET + 1
    less = eq = more = 0
    for x, y in zip(reach(data, start, crit, "dw", level, idx), reach(data, start, crit, rule, level, idx)):
        x, y = (nie if x is None else x), (nie if y is None else y)
        less += x < y
        eq += x == y
        more += x > y
    return less, eq, more


def closure_stats(data: dict, idx: list) -> dict:
    """Lücke geschlossen: (D* - LP) / (IP - LP) über die Instanzen mit IP - LP > 1e-6; Anteil D* = IP; Mittel, Median, Minimum."""
    its = [data["instances"][i] for i in idx]
    gaps = [(it["dstar"] - it["lp"]) / (it["ip"] - it["lp"]) for it in its if it["ip"] - it["lp"] > 1e-6]
    return dict(n=len(its), with_gap=len(gaps), mean=float(np.mean(gaps)) if gaps else float("nan"), median=float(np.median(gaps)) if gaps else float("nan"),
                minimum=float(np.min(gaps)) if gaps else float("nan"), dual_equals_ip=sum(abs(it["dstar"] - it["ip"]) < 1e-6 for it in its))


def greedy_stats(data: dict, idx: list) -> dict:
    """Einfacher Greedy: Zahl der Instanzen ohne zulässige Lösung (20 Starts) und Zahl der Instanzen."""
    its = [data["instances"][i] for i in idx]
    return dict(n=len(its), failed=sum(it["greedy"] is None for it in its))


def nonmono(data: dict, start: str, crit: str, rule: str, idx: list) -> dict:
    """Anteil der Schritte mit sinkendem L bis 99,9 %: Mittel über die Läufe mit mindestens 3 Auswertungen bis dahin."""
    vals = [data["results"][start]["nonmono"][_crit(crit)][rule][i] for i in idx]
    vals = [v for v in vals if v is not None]
    return dict(runs=len(vals), mean=float(np.mean(vals)) if vals else float("nan"), minimum=float(np.min(vals)) if vals else float("nan"),
                maximum=float(np.max(vals)) if vals else float("nan"))


def transfer(data: dict, start: str, rule: str, idx: list, level: float = 0.999) -> dict:
    """Übertragung der Abstimmung: Anteil der Läufe, die `level` erreichen, mit der Abstimmung auf 99 % und auf 99,9 %, dazu Median der erreichenden und Parameter."""
    a, b = (count_stats(reach(data, start, c, rule, level, idx)) for c in ("99", "999"))
    t = data["tuned"][start][rule]
    return dict(on99=a, on999=b, par99=t["99"], par999=t["999"], same=t["99"] == t["999"], edge=t["edge"])
