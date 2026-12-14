"""Unabhängige Prüfer für die Tests: Aufzählung statt Tabelle, Aufzählung statt milp (anderer Rechenweg als die Demo)."""

import itertools

import numpy as np


def enum_machine(inst, i, lam, tie="first"):
    """Rucksack der Maschine i durch Aufzählung ALLER Teilmengen (Bitmaske aufsteigend). tie "first": kleinste Bitmaske unter den Minimierern, "last": größte.
    Gibt (Minimalwert, Menge, Zahl der Minimierer)."""
    best, sets = None, []
    for mask in range(1 << inst.n):
        js = tuple(j for j in range(inst.n) if mask >> j & 1)
        if sum(inst.a[i][j] for j in js) > inst.b[i]:
            continue
        val = sum(inst.c[i][j] - lam[j] for j in js)
        if best is None or val < best - 1e-12:
            best, sets = val, [js]
        elif abs(val - best) <= 1e-12:
            sets.append(js)
    return best, (sets[0] if tie == "first" else sets[-1]), len(sets)


def enum_L(inst, lam, tie="first"):
    """L(lam), Supergradient, Mengen, Zahl der Minimierer je Maschine durch Aufzählung."""
    tot = float(sum(lam))
    cover = [0] * inst.n
    sets, nmin = [], []
    for i in range(inst.m):
        v, s, k = enum_machine(inst, i, lam, tie)
        tot += v
        for j in s:
            cover[j] += 1
        sets.append(s)
        nmin.append(k)
    return tot, [1 - x for x in cover], tuple(sets), nmin


def enum_ip(inst):
    """Ganzzahliges Optimum durch Aufzählung aller m^n Zuordnungen (kleine Instanzen); None, wenn keine zulässig ist."""
    best = None
    for assign in itertools.product(range(inst.m), repeat=inst.n):
        if all(sum(inst.a[i][j] for j in range(inst.n) if assign[j] == i) <= inst.b[i] for i in range(inst.m)):
            cost = sum(inst.c[assign[j]][j] for j in range(inst.n))
            if best is None or cost < best:
                best = cost
    return best


def dual_multiplier_lp(inst):
    """D* im Multiplikatorraum: max sum lam + sum z_i, z_i + sum_{j in S} lam_j <= cost_i(S) für alle zulässigen Mengen S (dritter Rechenweg)."""
    from scipy.optimize import linprog
    n, m = inst.n, inst.m
    rows, rhs = [], []
    for i in range(m):
        for mask in range(1 << n):
            js = [j for j in range(n) if mask >> j & 1]
            if sum(inst.a[i][j] for j in js) > inst.b[i]:
                continue
            row = np.zeros(n + m)
            row[js] = 1.0
            row[n + i] = 1.0
            rows.append(row)
            rhs.append(float(sum(inst.c[i][j] for j in js)))
    res = linprog(-np.ones(n + m), A_ub=np.array(rows), b_ub=rhs, bounds=[(None, None)] * (n + m), method="highs")
    return -float(res.fun) if res.status == 0 else None
