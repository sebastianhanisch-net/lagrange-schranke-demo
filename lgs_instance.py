"""Instanzen der verallgemeinerten Zuordnung (GAP, Minimierung): n Aufträge (Fahrten) auf m Maschinen (Fahrzeuge).

Kosten c[i][j] und Bedarf a[i][j] für Auftrag j auf Maschine i, Kapazität b[i]. Jeder Auftrag geht an genau eine Maschine, der Bedarf je Maschine
darf die Kapazität nicht übersteigen. Alle Daten sind erfunden.

Familie der Linie (gleich in allen Stücken, aus dem Gedächtnis nachgebaut, nicht an den Dateien der OR-Library geprüft):
  Typ C: Bedarf a gleichverteilt auf {5, ..., 25}, Kosten c unabhängig gleichverteilt auf {10, ..., 50}.
  Typ D: Bedarf a gleichverteilt auf {1, ..., 100}, Kosten c = 111 - a + u mit u gleichverteilt auf {-10, ..., 10} (mindestens 1).
  Kapazität b_i = Boden von (Prozentsatz / 100 · Summe_j a_ij / m): "Kapazität in % der mittleren Last", größer = lockerer.
Zufall: SplitMix64 (lgs_rng), Zufalls-Seed = Eingabe."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

import lgs_constants as C
from lgs_rng import SplitMix64


@dataclass(frozen=True)
class Instance:
    c: tuple          # m Zeilen mit je n Kosten
    a: tuple          # m Zeilen mit je n Bedarfen (ganzzahlig, >= 1)
    b: tuple          # m Kapazitäten (ganzzahlig)
    name: str = ""

    @property
    def m(self) -> int:
        return len(self.c)

    @property
    def n(self) -> int:
        return len(self.c[0])

    @cached_property
    def carr(self) -> np.ndarray:
        return np.array(self.c, dtype=np.float64)

    @cached_property
    def aarr(self) -> np.ndarray:
        return np.array(self.a, dtype=np.int64)

    @property
    def skala(self) -> float:
        """Skala der Kosten für Schrittlängen: mittlere Kosten mal Wurzel aus n (Vergleichseinheit der Abstimmung)."""
        return float(self.carr.mean()) * float(np.sqrt(self.n))


def handbeispiel() -> Instance:
    """6 Fahrten auf 3 Fahrzeuge, Kapazität 8 je Fahrzeug (erfunden; von Hand nachrechenbar, siehe README)."""
    c = ((5, 5, 2, 2, 2, 4), (2, 4, 9, 10, 16, 14), (17, 3, 11, 14, 1, 13))
    a = ((4, 2, 4, 5, 4, 4), (6, 4, 3, 6, 2, 3), (3, 6, 3, 4, 5, 4))
    return Instance(c, a, (8, 8, 8), "Handbeispiel")


def gen_gap(typ: str, kappa_pct: int, n: int, m: int, seed: int) -> Instance:
    """Instanz der Familie (Typ "C" oder "D"), Kapazität in % der mittleren Last, deterministisch aus den Eingaben."""
    if typ not in ("C", "D"):
        raise ValueError(f"unbekannter Typ {typ!r}")
    r = SplitMix64(seed)
    lo_a, hi_a = (5, 25) if typ == "C" else (1, 100)
    a = [[lo_a + r.below(hi_a - lo_a + 1) for _ in range(n)] for _ in range(m)]
    if typ == "C":
        c = [[10 + r.below(41) for _ in range(n)] for _ in range(m)]
    else:
        c = [[max(1, 111 - a[i][j] + r.below(21) - 10) for j in range(n)] for i in range(m)]
    b = tuple((int(kappa_pct) * sum(a[i])) // (100 * m) for i in range(m))
    return Instance(tuple(map(tuple, c)), tuple(map(tuple, a)), b, f"Typ {typ}, {kappa_pct} %, n = {n}, Zufalls-Seed {seed}")


def make_instance(typ: str, kappa_pct: int, n: int, seed: int, m: int = C.M_MASCHINEN) -> Instance:
    """Die Instanz der Seitenleiste: "Handbeispiel", "Typ C" oder "Typ D"."""
    if typ == "Handbeispiel":
        return handbeispiel()
    return gen_gap(typ[-1], kappa_pct, n, m, seed)


def check_instance(inst: Instance) -> None:
    """Formale Prüfung (Werte ganzzahlig, Bedarf >= 1, Kapazität >= 0, gleiche Form)."""
    assert len(inst.a) == inst.m and len(inst.b) == inst.m
    assert all(len(row) == inst.n for row in inst.c) and all(len(row) == inst.n for row in inst.a)
    assert all(x >= 1 for row in inst.a for x in row) and all(x >= 0 for x in inst.b)
