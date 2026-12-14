"""Das Subgradient-Verfahren für das Lagrange-Dual (Aufstieg auf der konkaven Funktion L). Komposition der Einheiten, keine eigene Regel.

Zähleinheit: eine AUSWERTUNG von L (= ein Subgradient-Schritt = eine Spaltengenerierungs-Runde = ein Master-LP; ohne Glättung gleich viele).
"Auswertungen bis zur Schwelle" zählt, bei der wievielten Auswertung das laufende Maximum von L die Schwelle (Anteil von D*) erstmals erreicht."""

from dataclasses import dataclass, field

import numpy as np

import lgs_steps as S
from lgs_instance import Instance
from lgs_lagrange import L_eval

TOL_LEVEL = 1e-9    # Toleranz beim Erreichen einer Schwelle (absolut, in Kosteneinheiten)


@dataclass(frozen=True)
class RuleSpec:
    kind: str                    # "size", "const", "harm", "geom", "polyak"
    h: float = 0.0               # Schrittlänge (const, harm, geom) bzw. Schrittweite t (size)
    r: float = 0.9               # Abnahme je Schritt (geom)
    gamma: float = 1.0           # Faktor (polyak)
    p: int = 0                   # polyak: nach p Schritten ohne Verbesserung gamma halbieren (0 = nie)
    target: float | None = None  # polyak: Zielwert


@dataclass
class Run:
    values: np.ndarray                          # L bei jeder Auswertung, Länge n_eval
    lams: list = field(default_factory=list)    # der Multiplikatorvektor jeder Auswertung
    sets: list = field(default_factory=list)    # die gewählten Mengen jeder Auswertung (nur wenn keep_sets)
    gs: list = field(default_factory=list)      # Supergradient jeder Auswertung (nur wenn keep_sets)
    n_eval: int = 0
    stopped_g0: bool = False                    # Supergradient 0: das Dual-Optimum ist erreicht


def start_lambda(inst: Instance, start: str) -> np.ndarray:
    """Startvektor: "zero" (lam = 0) oder "minc" (lam_j = kleinste Kosten von Auftrag j über die Maschinen)."""
    if start == "zero":
        return np.zeros(inst.n)
    if start == "minc":
        return inst.carr.min(axis=0).copy()
    raise ValueError(f"unbekannter Start {start!r}")


def best_so_far(values) -> np.ndarray:
    """Das laufende Maximum (nur dieses steigt monoton, das einzelne L nicht)."""
    return np.maximum.accumulate(np.asarray(values, dtype=np.float64))


def first_reach(values, level: float) -> int | None:
    """Nummer der Auswertung (ab 1), bei der das laufende Maximum den Wert level erstmals erreicht, sonst None ("nie" im Budget)."""
    idx = np.nonzero(best_so_far(values) >= level - TOL_LEVEL)[0]
    return int(idx[0]) + 1 if len(idx) else None


def run(inst: Instance, spec: RuleSpec, steps: int, lam0, stop_level: float | None = None, keep: bool = False) -> Run:
    """steps Auswertungen von L; Schritt lam <- lam + alpha·g nach der Regel spec. stop_level: abbrechen, sobald das laufende Maximum den Wert erreicht."""
    S.check_rule(spec.kind)
    lam = np.array(lam0, dtype=np.float64)
    out = Run(values=np.zeros(steps))
    best, noimp, gamma = -np.inf, 0, spec.gamma
    for k in range(steps):
        ev = L_eval(inst, lam)
        out.values[k] = ev.value
        out.n_eval = k + 1
        out.lams.append(lam.copy())
        if keep:
            out.sets.append(ev.sets)
            out.gs.append(ev.g.copy())
        if ev.value > best + 1e-12:
            best, noimp = ev.value, 0
        else:
            noimp += 1
        if stop_level is not None and best >= stop_level - TOL_LEVEL:
            out.values = out.values[: k + 1]
            return out
        gg = float(ev.g @ ev.g)
        if gg < 1e-18:
            out.stopped_g0 = True
            out.values = out.values[: k + 1]
            return out
        gnorm = gg ** 0.5
        if spec.kind == "size":
            alpha = S.alpha_size(spec.h)
        elif spec.kind == "const":
            alpha = S.alpha_const_length(spec.h, gnorm)
        elif spec.kind == "harm":
            alpha = S.alpha_harmonic(spec.h, k, gnorm)
        elif spec.kind == "geom":
            alpha = S.alpha_geometric(spec.h, spec.r, k, gnorm)
        else:
            gamma, noimp = S.halve_gamma(gamma, noimp, spec.p)
            alpha = S.alpha_polyak(spec.target, ev.value, gamma, gg)
        lam = lam + alpha * ev.g
    return out
