"""Die Lagrange-Funktion der Zuordnungsbedingung.

Relaxiert wird "jeder Auftrag genau einmal" mit freien Multiplikatoren lam_j (Gleichung, kein Vorzeichen). Bei Minimierung ist

    L(lam) = sum_j lam_j + sum_i min_{S zulässig für i} sum_{j in S} (c_ij - lam_j)

eine untere Schranke des ganzzahligen Optimums (schwache Dualität) und konkav in lam. Ein Supergradient ist g_j = 1 - (Zahl der Maschinen, die Auftrag j
wählen). Die Literatur sagt "subgradient" auch für die Maximierung einer konkaven Funktion; hier steht Supergradient, wo die Richtung gemeint ist,
und Subgradient-Verfahren für das Verfahren."""

from dataclasses import dataclass

import numpy as np

from lgs_instance import Instance
from lgs_knapsack import solve_machine


@dataclass(frozen=True)
class Eval:
    value: float            # L(lam)
    g: np.ndarray           # Supergradient, 1 - Zahl der wählenden Maschinen je Auftrag
    sets: tuple             # gewählte Menge je Maschine (Tupel von Indizes)


def L_eval(inst: Instance, lam) -> Eval:
    """Eine Auswertung von L: ein Durchlauf über alle Maschinen (die Zähleinheit aller Tabellen und Verdikte)."""
    lam = np.asarray(lam, dtype=np.float64)
    total = float(lam.sum())
    cover = np.zeros(inst.n)
    sets = []
    for i in range(inst.m):
        value, chosen = solve_machine(inst.c[i], inst.a[i], inst.b[i], lam)
        total += value
        for j in chosen:
            cover[j] += 1.0
        sets.append(chosen)
    return Eval(total, 1.0 - cover, tuple(sets))
