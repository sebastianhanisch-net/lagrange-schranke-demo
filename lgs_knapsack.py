"""Das Teilproblem je Maschine: ein 0/1-Rucksack, gelöst mit einer Tabelle über die Kapazität (dynamische Programmierung).

Gesucht ist die Menge S von Aufträgen mit Bedarf höchstens Kapazität, die  sum_{j in S} (c_j - lam_j)  minimiert. Aufträge mit lam_j <= c_j (Gewinn
höchstens 0) nimmt keine optimale Menge zwingend auf; bei Gleichstand gilt die feste Regel: unter allen optimalen Mengen die mit der kleinsten Bitmaske
(sum 2^j, j in S), also die ohne die Aufträge mit den größten Indizes. Die Rückverfolgung nimmt einen Auftrag nur, wenn er den Wert STRENG verbessert.

Eine Einheit je Regel (DEMO-PLAYBOOK 1b): `solve_machine` ist die ganze Regel; die Aufzählung aller Mengen als Prüfer steht in tests/."""

import numpy as np


def solve_machine(c_row, a_row, cap: int, lam) -> tuple[float, tuple]:
    """(Minimalwert, Menge S als aufsteigendes Tupel von Indizes) für die Kosten c_row, Bedarfe a_row, Kapazität cap und Preise lam."""
    items = [(j, int(a_row[j]), float(lam[j]) - float(c_row[j])) for j in range(len(c_row)) if lam[j] - c_row[j] > 0 and a_row[j] <= cap]
    cap = int(cap)
    tab = np.zeros((len(items) + 1, cap + 1))
    for t, (_, w, g) in enumerate(items):
        row = tab[t].copy()
        row[w:] = np.maximum(tab[t][w:], tab[t][: cap + 1 - w] + g)
        tab[t + 1] = row
    chosen = []
    x = cap
    for t in range(len(items) - 1, -1, -1):
        if tab[t + 1][x] > tab[t][x]:
            chosen.append(items[t][0])
            x -= items[t][1]
    return -float(tab[len(items)][cap]), tuple(sorted(chosen))
