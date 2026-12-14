"""Wahrheit je Instanz, unabhängig vom Subgradient-Verfahren.

* ganzzahliges Optimum IP: `milp` (HiGHS, mip_rel_gap = 0; Status wird getrennt ausgewiesen) und, auf kleinen Instanzen, Aufzählung aller m^n Zuordnungen;
* LP-Schranke: `linprog` über der Relaxation x in [0, 1];
* Dual-Optimum D* (Maximum von L): LP über die Rucksack-Mengen (Dantzig-Wolfe-Primalform), entweder über ALLE aufgezählten Mengen (n <= 14) oder per
  Spaltengenerierung mit Rucksack-Tabelle als Pricing. Jedes D* kommt mit einem ZERTIFIKATSPAAR: einer zulässigen Konvexkombination von Rucksack-Mengen
  (Kosten P) und einem Multiplikatorvektor lam* mit L(lam*) = D. "Status 0 ist kein Beweis": D* gilt erst, wenn beide Zahlen übereinstimmen.

Schwellen der Tabellen sind Anteile von D*, nie von IP oder LP."""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

import lgs_dw
from lgs_instance import Instance
from lgs_lagrange import L_eval

ENUM_LIMIT_N = 14


@dataclass(frozen=True)
class IPResult:
    status: int                 # scipy-Status: 0 optimal, 1 Limit, 2 unzulässig, 3 unbeschränkt, 4 sonstiges
    value: float | None
    proven: bool                # nur bei Status 0: optimal bewiesen (mip_rel_gap = 0)
    message: str = ""


@dataclass
class DualCert:
    value: float                # D*: der gemeinsame Wert beider Zahlen des Zertifikats
    lam: np.ndarray             # lam* mit L(lam*) = value (bis auf gap)
    primal: float               # Kosten der zulässigen Konvexkombination
    dual: float                 # L(lam*), mit dem Rucksack-Programm neu berechnet
    columns: list = field(default_factory=list)   # (Maschine, Menge, Gewicht) mit Gewicht > 0
    method: str = ""
    rounds: int = 0             # Spaltengenerierung: Runden bis zum Zertifikat (0 bei Aufzählung)

    @property
    def gap(self) -> float:
        return self.primal - self.dual


def _compact(inst: Instance):
    m, n = inst.m, inst.n
    aeq = sp.lil_matrix((n, m * n))
    aub = sp.lil_matrix((m, m * n))
    for i in range(m):
        for j in range(n):
            aeq[j, i * n + j] = 1.0
            aub[i, i * n + j] = float(inst.a[i][j])
    return inst.carr.reshape(-1), sp.csr_matrix(aeq), sp.csr_matrix(aub)


def ip_milp(inst: Instance, time_limit: float = 60.0) -> IPResult:
    """Ganzzahliges Optimum mit HiGHS (scipy.milp), strenge Einstellung mip_rel_gap = 0. Status 2 = unzulässig; Status 1 ohne Lösung heißt NICHT unzulässig."""
    cost, aeq, aub = _compact(inst)
    cons = [LinearConstraint(aeq, np.ones(inst.n), np.ones(inst.n)), LinearConstraint(aub, -np.inf, np.array(inst.b, dtype=float))]
    res = milp(cost, constraints=cons, integrality=np.ones(len(cost)), bounds=Bounds(0, 1), options=dict(mip_rel_gap=0.0, time_limit=time_limit))
    if res.status == 0:
        return IPResult(0, float(res.fun), proven=True)
    if res.status == 2:
        return IPResult(2, None, proven=False, message=str(res.message))
    return IPResult(int(res.status), float(res.fun) if res.x is not None else None, proven=False, message=str(res.message))


def ip_enum(inst: Instance) -> float | None:
    """Ganzzahliges Optimum durch Aufzählung aller m^n Zuordnungen (n <= 12, m = 3 sind 531 441 Zuordnungen); None, wenn keine zulässig ist. Nur Prüfer."""
    m, n = inst.m, inst.n
    total = m ** n
    if total > 2_000_000:
        raise ValueError("Aufzählung nur bis 2 Millionen Zuordnungen")
    idx = np.arange(total, dtype=np.int64)
    assign = np.zeros((total, n), dtype=np.int8)
    t = idx.copy()
    for j in range(n):
        assign[:, j] = t % m
        t //= m
    cost = np.zeros(total)
    ok = np.ones(total, dtype=bool)
    for i in range(m):
        sel = assign == i
        cost += sel @ inst.carr[i]
        ok &= (sel @ inst.aarr[i].astype(np.float64)) <= inst.b[i] + 1e-9
    return float(cost[ok].min()) if ok.any() else None


def lp_bound(inst: Instance) -> float | None:
    """LP-Schranke (x in [0, 1]); None, wenn die LP-Relaxation unzulässig ist."""
    cost, aeq, aub = _compact(inst)
    res = linprog(cost, A_ub=aub, b_ub=np.array(inst.b, dtype=float), A_eq=aeq, b_eq=np.ones(inst.n), bounds=(0, 1), method="highs")
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"LP nicht gelöst (Status {res.status}): {res.message}")
    return float(res.fun)


def feasible_sets(inst: Instance, i: int):
    """Alle zulässigen Mengen der Maschine i als (0/1-Matrix, Kosten); Reihenfolge: Bitmaske aufsteigend. Nur für n <= ENUM_LIMIT_N."""
    if inst.n > ENUM_LIMIT_N:
        raise ValueError(f"Aufzählung nur bis n = {ENUM_LIMIT_N}")
    masks = np.arange(1 << inst.n, dtype=np.int64)
    bits = ((masks[:, None] >> np.arange(inst.n)) & 1).astype(np.float64)
    load = bits @ inst.aarr[i].astype(np.float64)
    ok = load <= inst.b[i] + 1e-9
    return bits[ok], bits[ok] @ inst.carr[i]


def dual_enum(inst: Instance) -> DualCert | None:
    """D* als LP über ALLE aufgezählten Rucksack-Mengen; Dualwerte der Zuordnungszeilen = lam*. None, wenn die Hülle leer ist (Dual unbeschränkt)."""
    n, m = inst.n, inst.m
    blocks, costs, mach = [], [], []
    for i in range(m):
        bits, cst = feasible_sets(inst, i)
        blocks.append(bits.T)
        costs.append(cst)
        mach += [i] * len(cst)
    A = np.vstack([np.hstack(blocks), np.zeros((m, len(mach)))])
    for k, i in enumerate(mach):
        A[n + i, k] = 1.0
    res = linprog(np.concatenate(costs), A_eq=A, b_eq=np.ones(n + m), bounds=(0, None), method="highs-ds")
    if res.status == 2:
        return None
    if res.status != 0:
        raise RuntimeError(f"Dual-LP nicht gelöst (Status {res.status}): {res.message}")
    lam = np.array(res.eqlin.marginals[:n], dtype=float)
    cols = []
    allsets = np.vstack([b.T for b in blocks])
    for k in np.nonzero(res.x > 1e-12)[0]:
        cols.append((mach[k], tuple(int(j) for j in np.nonzero(allsets[k])[0]), float(res.x[k])))
    return DualCert(float(res.fun), lam, float(res.fun), L_eval(inst, lam).value, cols, "Aufzählung", 0)


def dual_cg(inst: Instance) -> DualCert | None:
    """D* per Spaltengenerierung (Big-M-Start) mit Rucksack-Tabelle als Pricing; dasselbe Zertifikatspaar. None, wenn die Hülle leer ist."""
    lam0 = np.full(inst.n, lgs_dw.big_m(inst))
    run = lgs_dw.run(inst, lam0)
    if run.infeasible or not run.converged:
        return None
    cols = [(i, s, float(w)) for (i, s, _), w in zip(run.columns, run.weights) if w > 1e-12]
    primal = float(run.master[-1])
    lam = run.best_lam      # die Runde mit dem größten L: L(lam) <= D* <= Master-Wert
    dual = L_eval(inst, lam).value
    return DualCert(primal, lam, primal, dual, cols, "Spaltengenerierung", run.n_rounds)


def verify_certificate(inst: Instance, cert: DualCert, tol: float = 1e-6) -> dict:
    """Unabhängige Prüfung des Zertifikatspaars; gibt die Einzelwerte und `ok` zurück.

    Primal: Gewichte >= 0, je Maschine Summe 1, je Auftrag Überdeckung 1, jede Menge zulässig, Kosten = cert.primal.
    Dual: L(lam*) mit dem Rucksack-Programm neu berechnet. Weil L(lam) <= D* <= primal (schwache Dualität), bestätigt `primal - dual <= tol` den Wert D*."""
    n, m = inst.n, inst.m
    weights = [0.0] * m
    cover = [0.0] * n
    cost = 0.0
    feasible = True
    for i, s, w in cert.columns:
        if w < -1e-12:
            feasible = False
        weights[i] += w
        for j in s:
            cover[j] += w
        feasible &= sum(inst.a[i][j] for j in s) <= inst.b[i]
        cost += w * sum(inst.c[i][j] for j in s)
    feasible &= all(abs(x - 1.0) <= 1e-8 for x in weights) and all(abs(x - 1.0) <= 1e-8 for x in cover)
    dual = L_eval(inst, cert.lam).value
    ok = bool(feasible and abs(cost - cert.primal) <= 1e-7 * max(1.0, abs(cost)) and cost - dual <= tol * max(1.0, abs(cost)) and dual <= cost + 1e-9)
    return dict(ok=ok, primal=cost, dual=dual, feasible=bool(feasible), gap=cost - dual)


@dataclass(frozen=True)
class Truth:
    ip: IPResult
    lp: float | None
    dual: DualCert | None

    @property
    def dstar(self) -> float | None:
        return None if self.dual is None else self.dual.value

    @property
    def closed_share(self) -> float | None:
        """(D* - LP) / (IP - LP): Anteil der LP-Lücke, den das Lagrange-Dual schließt; None ohne Lücke (IP = LP) oder ohne Werte."""
        if self.dual is None or self.lp is None or self.ip.value is None or self.ip.value - self.lp <= 1e-6:
            return None
        return (self.dual.value - self.lp) / (self.ip.value - self.lp)


def truth(inst: Instance) -> Truth:
    """Alle Wahrheiten einer Instanz: IP (milp), LP, D* mit Zertifikat (Spaltengenerierung)."""
    return Truth(ip_milp(inst), lp_bound(inst), dual_cg(inst))
