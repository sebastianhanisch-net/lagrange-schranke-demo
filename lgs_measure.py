"""Messbausteine für die eingefrorenen Tabellen (Erzeuger: tools/lgs_make_tables.py): Regeln mit Parametern, Abstimmung, Greedy, Zählregeln.

Zähleinheit überall: Auswertungen von L(lam). Schwellen sind Anteile des unabhängig bestimmten Dual-Optimums D* (lgs_truth). "nie" = Schwelle im Budget nicht erreicht.
Abstimmen (Rolle 1) und Messen (Rolle 2) benutzen getrennte Zufalls-Seeds und getrennte Instanzen."""

import math

import numpy as np

import lgs_constants as C
import lgs_dw
import lgs_subgradient as SG
from lgs_instance import Instance
from lgs_rng import SplitMix64

# --- Gitter der Abstimmung; Länge a·Skala (Skala = mittlere Kosten · Wurzel n) ------------------------------------------------------------------
# Je Dimension: Name, Startwerte, Grenzen (lo, hi) der Erweiterung. Liegt das Optimum am Rand, wird das Gitter erweitert und neu abgestimmt, bis kein
# Optimum mehr am Rand liegt oder die Grenze erreicht ist (dann wird die Grenze im Bericht genannt).
DIMS = {
    "const": [("a", [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], 1 / 256, 16.0)],
    "harm": [("a", [0.25, 0.5, 1.0, 2.0, 4.0, 8.0], 1 / 64, 256.0)],
    "geom": [("a", [0.25, 0.5, 1.0, 2.0], 1 / 64, 64.0), ("r", [0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.99], 0.1, 0.9995)],
    "pol_dstar": [("g", [0.5, 1.0, 1.5, 1.9], 1 / 16, 1.9)],
    "pol_ip": [("g0", [0.5, 1.0, 2.0], 1 / 8, 4.0), ("p", [2, 5, 10, 20, 50], 1, 400)],
}


def extend_value(name: str, values: list, side: str, lo: float, hi: float):
    """Der nächste Wert jenseits des Randes (side "lo" oder "hi") oder None, wenn die Grenze erreicht ist."""
    if name == "r":
        v = values[-1] if side == "hi" else values[0]
        new = 1 - (1 - v) / 2 if side == "hi" else round(v * 0.7, 4)
        new = round(new, 6)
    elif name == "p":
        v = values[-1] if side == "hi" else values[0]
        new = v * 2 if side == "hi" else v // 2
    else:
        v = values[-1] if side == "hi" else values[0]
        new = v * 2 if side == "hi" else v / 2
    if new > hi + 1e-12 or new < lo - 1e-12 or new == v:
        return None
    return new


def spec_for(rule: str, par: dict, inst: Instance, dstar: float, ipv: float | None) -> SG.RuleSpec:
    """Regel der Messung -> RuleSpec der Instanz (Längen relativ zur Skala der Instanz)."""
    sc = inst.skala
    if rule == "const":
        return SG.RuleSpec("const", h=par["a"] * sc)
    if rule == "harm":
        return SG.RuleSpec("harm", h=par["a"] * sc)
    if rule == "geom":
        return SG.RuleSpec("geom", h=par["a"] * sc, r=par["r"])
    if rule == "pol_dstar":
        return SG.RuleSpec("polyak", gamma=par["g"], p=0, target=dstar)
    if rule == "pol_ip":
        return SG.RuleSpec("polyak", gamma=par["g0"], p=int(par["p"]), target=ipv)
    raise ValueError(rule)


def run_rule(inst: Instance, rule: str, par: dict, dstar: float, ipv: float | None, start: str, steps: int = C.BUDGET, stop_level: float | None = None) -> SG.Run:
    return SG.run(inst, spec_for(rule, par, inst, dstar, ipv), steps, SG.start_lambda(inst, "zero" if start == "standard" else "minc"), stop_level=stop_level)


def reach_levels(values, dstar: float) -> list:
    """Auswertungen bis 95 / 99 / 99,9 / 99,99 % von D* (None = nie im Budget)."""
    return [SG.first_reach(values, lv * dstar) for lv in C.LEVELS]


def nonmono_share(values, upto: int) -> float | None:
    """Anteil der Schritte bis zur Auswertung upto, bei denen L gegenüber dem Vorgänger sinkt; None, wenn weniger als 2 Schritte."""
    d = np.diff(np.asarray(values)[:upto])
    return float((d < -1e-9).mean()) if len(d) else None


def dw_reach(inst: Instance, start: str, dstar: float) -> dict:
    """Spaltengenerierung: Auswertungen (Runden) bis zu den Schwellen; Standardstart = Big-M, sonst lam_j = min_i c_ij."""
    lam0 = np.full(inst.n, lgs_dw.big_m(inst)) if start == "standard" else SG.start_lambda(inst, "minc")
    r = lgs_dw.run(inst, lam0)
    return dict(reach=reach_levels(r.values, dstar), rounds=r.n_rounds, converged=bool(r.converged and not r.infeasible), master_end=float(r.master[-1]))


def greedy_simple(inst: Instance, seed: int, starts: int = 20) -> float | None:
    """Einfacher Greedy in Zufallsreihenfolge: je Auftrag die billigste Maschine mit genug Restkapazität, 20 Starts, keine Reparatur, nicht abgestimmt.
    Gibt die Kosten der besten zulässigen Lösung oder None, wenn kein Start eine fand."""
    rng = SplitMix64(seed)
    best = None
    for _ in range(starts):
        order = list(range(inst.n))
        rng.shuffle(order)
        rest = list(inst.b)
        cost, ok = 0.0, True
        for j in order:
            cand = [i for i in range(inst.m) if inst.a[i][j] <= rest[i]]
            if not cand:
                ok = False
                break
            i = min(cand, key=lambda x: (inst.c[x][j], x))
            rest[i] -= inst.a[i][j]
            cost += inst.c[i][j]
        if ok and (best is None or cost < best):
            best = cost
    return best


# --- Zählregeln -------------------------------------------------------------------------------------------------------------------------------

def count_stats(reaches: list, never: int = C.NIE_ZAEHLT) -> dict:
    """Zählregeln einer Liste von Läufen (None = nie): Anteil der Läufe, die die Schwelle erreichen; Median der erreichenden; Mittel mit "nie" = never."""
    reached = [x for x in reaches if x is not None]
    n = len(reaches)
    return dict(n=n, reached=len(reached), share=(len(reached) / n if n else math.nan),
                median_reached=(float(np.median(reached)) if reached else math.nan),
                mean_never=(float(np.mean([x if x is not None else never for x in reaches])) if n else math.nan))


def rank_by(stats_by_rule: dict, key: str, rules: list) -> list:
    """Regeln nach key aufsteigend (kleiner = besser, bei share größer = besser über das Vorzeichen im Aufruf); Gleichstand: Reihenfolge der Liste."""
    return sorted(rules, key=lambda r: (stats_by_rule[r][key], rules.index(r)))
