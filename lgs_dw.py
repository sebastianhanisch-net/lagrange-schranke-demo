"""Spaltengenerierung (Dantzig-Wolfe) für dieselbe Relaxation: Master-LP über die bisher erzeugten Rucksack-Mengen, Pricing = die Rucksäcke bei den Dualwerten.

Der Master wählt je Maschine eine Konvexkombination von Mengen, die zusammen jeden Auftrag genau einmal decken. Sein Dualvektor der Zuordnungszeilen
ist ein Multiplikatorvektor lam; das Pricing ist eine Auswertung von L(lam). Eine Runde = ein Master-LP und eine Auswertung von L (dieselbe Zähleinheit
wie ein Subgradient-Schritt). Anders als der Subgradient liefert der Master eine zweite, obere Zahl: master - bestes L <= tol ist ein Abbruchzertifikat.

Start: Runde 1 wertet L bei lam0 aus (Big-M-Start: lam0 = M · 1 mit M = 10 · größte Kosten, das sind die Dualwerte des Masters aus nur künstlichen Spalten);
die künstlichen Spalten (Kosten M je Auftrag) und die leere Menge je Maschine bleiben im Master. Ohne Stabilisierung, ohne Glättung."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linprog

from lgs_instance import Instance
from lgs_lagrange import L_eval

TOL_CERT = 1e-7
MAX_ROUNDS = 400


@dataclass
class DWRun:
    values: np.ndarray                                  # L je Runde (Auswertungen)
    master: np.ndarray                                  # Master-Wert nach jeder Runde (monoton fallend)
    converged: bool
    infeasible: bool                                    # künstliche Spalten im Optimum benutzt: die Hülle ist leer (Dual unbeschränkt)
    columns: list = field(default_factory=list)         # (Maschine, Menge, Kosten) der Spalten ohne künstliche
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))   # Gewicht der Spalten im letzten Master
    lam: np.ndarray = field(default_factory=lambda: np.zeros(0))       # letzte Dualwerte der Zuordnungszeilen
    best_lam: np.ndarray = field(default_factory=lambda: np.zeros(0))  # Multiplikatoren der Runde mit dem größten L (Dualseite des Zertifikats)
    n_rounds: int = 0


def big_m(inst: Instance) -> float:
    return 10.0 * float(inst.carr.max())


def _solve_master(inst: Instance, cols: list):
    """Master-LP min sum w_k cost_k, Zuordnungszeilen = 1, Maschinenzeilen = 1, w >= 0. cols: (Maschine oder -1, Menge, Kosten)."""
    n, m, K = inst.n, inst.m, len(cols)
    A = np.zeros((n + m, K))
    cost = np.zeros(K)
    for k, (i, s, c) in enumerate(cols):
        for j in s:
            A[j, k] = 1.0
        if i >= 0:
            A[n + i, k] = 1.0
        cost[k] = c
    res = linprog(cost, A_eq=A, b_eq=np.ones(n + m), bounds=(0, None), method="highs-ds")
    if res.status != 0:
        raise RuntimeError(f"Master-LP nicht gelöst (Status {res.status}): {res.message}")
    return float(res.fun), np.array(res.eqlin.marginals[:n], dtype=float), np.array(res.eqlin.marginals[n:], dtype=float), np.array(res.x)


def run(inst: Instance, lam0, max_rounds: int = MAX_ROUNDS, tol: float = TOL_CERT, bigm: float | None = None) -> DWRun:
    n, m = inst.n, inst.m
    M = big_m(inst) if bigm is None else bigm
    cols = [(i, (), 0.0) for i in range(m)] + [(-1, (j,), M) for j in range(n)]
    pool = {(i, ()) for i in range(m)}
    lam = np.array(lam0, dtype=np.float64)
    mu = None
    values, masters = [], []
    best, converged, w = -np.inf, False, np.zeros(len(cols))
    best_lam = lam.copy()
    for rnd in range(max_rounds):
        ev = L_eval(inst, lam)
        values.append(ev.value)
        if ev.value > best:
            best, best_lam = ev.value, lam.copy()
        added = 0
        for i, s in enumerate(ev.sets):
            if (i, s) in pool:
                continue
            cost = float(sum(inst.c[i][j] for j in s))
            if mu is not None and cost - float(sum(lam[j] for j in s)) - mu[i] >= -1e-9:
                continue
            pool.add((i, s))
            cols.append((i, s, cost))
            added += 1
        if added == 0 and mu is not None:
            converged = True
            break
        value, lam, mu, w = _solve_master(inst, cols)
        masters.append(value)
        if value - best <= tol * max(1.0, abs(value)):
            converged = True
            break
    art_weight = float(w[m:m + n].sum()) if len(w) >= m + n else 0.0
    real = [(i, s, c) for (i, s, c) in cols if i >= 0]
    real_idx = [k for k, (i, _, _) in enumerate(cols) if i >= 0]
    return DWRun(values=np.array(values), master=np.array(masters), converged=converged, infeasible=art_weight > 1e-7, columns=real,
                 weights=np.array([w[k] for k in real_idx]) if len(w) == len(cols) else np.zeros(len(real)), lam=lam, best_lam=best_lam, n_rounds=len(values))
