"""Erzeuger der eingefrorenen Messtabellen data/lgs_tables.json (Stück "Schranke und Schrittweite", Lagrange-Dual der Zuordnungsbedingung).

Aufruf (Test-venv, im Demo-Ordner, ohne Eingabe):
    python tools/lgs_make_tables.py            # alles neu messen und data/lgs_tables.json schreiben (rund 10 bis 20 Minuten)
    python tools/lgs_make_tables.py --check    # die Datei prüfen: innere Stimmigkeit und eine kleine Stichprobe neu rechnen (Band)
    python tools/lgs_make_tables.py --check --full   # alles neu rechnen und mit der Datei vergleichen (gleiche Plattform: gleiche Werte)

VOR dem Lauf festgelegte Entscheidungskriterien (nichts davon wurde nach dem Lauf geändert):
 K1  Schwellen trennen nicht gleich fein. "Spreizung" = größter / kleinster Median der erreichenden Läufe unter den vier nicht konstanten Regeln
     (h/k, geometrisch, Polyak mit Bezugswert D*, Polyak mit ganzzahligem Optimum). Wird berichtet je Schwelle; die Botschaft folgt der Messung.
 K2  Die Rangfolge hängt an Schwelle, Zählregel und Startpunkt. Gezählt wird, bei wie vielen Schwellen die Rangfolge nach Median der Erreichenden von der nach
     Anteil und von der nach Mittel ("nie" = 1000) abweicht, und bei welchem Paar die Reihenfolge kippt.
 K3  Abstimmung (Rolle 1: 40 Instanzen, 10 je Zelle, getrennte Zufalls-Seeds) auf 99 % und auf 99,9 % getrennt; Gitter erweitern, bis kein Optimum am Rand liegt
     (oder die Grenze erreicht ist). Gemessen wird auf anderen Instanzen (Rolle 2: 200 Instanzen, 50 je Zelle). Kriterium der Abstimmung: Mittel der Auswertungen
     bis zur Schwelle mit "nie" = 1000 (nur zum Abstimmen).
 K4  Übertragung der Abstimmung: Anteil der Läufe, die 99,9 % erreichen, mit der Abstimmung auf 99 % gegen die auf 99,9 %. Für jede Regel einzeln berichten,
     nie "die Abstimmung überträgt sich" für alle.
 K5  Spaltengenerierung gegen ALLE Gegner derselben Zählung (Runden = Auswertungen); je Schwelle der Anteil der Läufe, in denen sie weniger / gleich viele / mehr
     Auswertungen als jede einzelne Regel braucht (nie = Budget + 1).
 K6  Lücke geschlossen = (D* - LP) / (IP - LP), Mittel und Median über die Instanzen mit IP - LP > 1e-6; Anteil D* = IP.
 K7  Nicht-Monotonie: Anteil der Schritte mit sinkendem L bis zur Schwelle 99,9 % (Läufe mit mindestens 3 Auswertungen), je Regel.
 K8  Einfacher Greedy (Zufallsreihenfolge, billigste Maschine mit Restkapazität, 20 Starts, keine Reparatur): Anteil ohne zulässige Lösung je Zelle.
Zähleinheit: Auswertungen von L(lam). Wahrheit je Instanz: IP per milp (mip_rel_gap = 0) UND Aufzählung aller 3^12 Zuordnungen; D* per Spaltengenerierung UND
per Aufzählung aller Rucksack-Mengen, beide mit Zertifikatspaar; LP per linprog. Eine Abweichung ist ein Fehler im Lauf (GESAMT-Zeile)."""

import json
import math
import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import lgs_constants as C  # noqa: E402
import lgs_instance as I  # noqa: E402
import lgs_measure as M  # noqa: E402
import lgs_subgradient as SG  # noqa: E402
import lgs_truth as T  # noqa: E402

OUT = ROOT / C.TABLES_FILE
CELLS = [(t[-1], k) for t, k in C.ZELLEN]
STARTS = C.STARTS_MESS
checks = {"n": 0, "err": 0}


def chk(cond, msg):
    checks["n"] += 1
    if not cond:
        checks["err"] += 1
        print("FEHLER:", msg, flush=True)


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------------------------------------------- Instanzen

def build_set(base_seed: int, per_cell: int, label: str) -> list:
    """Instanzen je Zelle mit Wahrheit (IP, LP, D*) und zwei unabhängigen Prüfungen; unzulässige Instanzen werden übersprungen und gezählt."""
    out, skipped = [], 0
    for ci, (typ, kappa) in enumerate(CELLS):
        got, seed = 0, base_seed + ci * 1000
        while got < per_cell:
            seed += 1
            inst = I.gen_gap(typ, kappa, C.N_MESS, C.M_MESS, seed)
            ip = T.ip_milp(inst)
            ipe = T.ip_enum(inst)
            chk((ip.status == 0) == (ipe is not None), f"{label} {seed}: Zulässigkeit milp/Aufzählung verschieden")
            if ip.status != 0 or ipe is None:
                skipped += 1
                continue
            chk(ip.proven and abs(ip.value - ipe) < 1e-6, f"{label} {seed}: IP milp {ip.value} gegen Aufzählung {ipe}")
            lp = T.lp_bound(inst)
            cg = T.dual_cg(inst)
            en = T.dual_enum(inst)
            chk(cg is not None and en is not None, f"{label} {seed}: Dual nicht bestimmt")
            vcg, ven = T.verify_certificate(inst, cg), T.verify_certificate(inst, en)
            chk(vcg["ok"] and ven["ok"], f"{label} {seed}: Zertifikat nicht gültig ({vcg}, {ven})")
            chk(abs(cg.value - en.value) < 1e-6 * max(1.0, abs(en.value)), f"{label} {seed}: D* Spaltengenerierung {cg.value} gegen Aufzählung {en.value}")
            dstar = en.value
            chk(lp <= dstar + 1e-7 and dstar <= ip.value + 1e-7, f"{label} {seed}: Kette LP <= D* <= IP verletzt ({lp}, {dstar}, {ip.value})")
            gr = M.greedy_simple(inst, seed)
            chk(gr is None or gr >= ip.value - 1e-9, f"{label} {seed}: Greedy {gr} unter dem Optimum {ip.value}")
            out.append(dict(typ=typ, kappa=kappa, seed=seed, ip=ip.value, lp=lp, dstar=dstar, greedy=gr, inst=inst))
            got += 1
    log(f"{label}: {len(out)} Instanzen, {skipped} unzulässige übersprungen")
    return out


# ----------------------------------------------------------------------------------------------------------------------------------- Abstimmung

def _score(inst_rows: list, rule: str, par: dict, start: str) -> tuple:
    r99, r999 = [], []
    for it in inst_rows:
        run = M.run_rule(it["inst"], rule, par, it["dstar"], it["ip"], start, C.BUDGET, stop_level=0.999 * it["dstar"])
        chk(float(run.values.max()) <= it["dstar"] + 1e-7, f"Abstimmung {rule} {par}: L über D* (schwache Dualität)")
        a99, a999 = SG.first_reach(run.values, 0.99 * it["dstar"]), SG.first_reach(run.values, 0.999 * it["dstar"])
        r99.append(a99 if a99 else C.NIE_ZAEHLT)
        r999.append(a999 if a999 else C.NIE_ZAEHLT)
    return float(np.mean(r99)), float(np.mean(r999))


def tune_rule(rule: str, start: str, inst_rows: list) -> dict:
    """Gitter -> bestes Parameterpaar je Kriterium (99 %, 99,9 %); Rand-Optima erweitern, bis keines mehr am Rand liegt oder die Grenze erreicht ist."""
    dims = [(name, list(vals), lo, hi) for name, vals, lo, hi in M.DIMS[rule]]
    cache = {}
    passes = 0
    while True:
        passes += 1
        grid = [dict()]
        for name, vals, _, _ in dims:
            grid = [dict(g, **{name: v}) for g in grid for v in vals]
        for par in grid:
            key = json.dumps(par, sort_keys=True)
            if key not in cache:
                cache[key] = _score(inst_rows, rule, par, start)
        best = {}
        for crit, idx in (("99", 0), ("999", 1)):
            bk = min((json.dumps(p, sort_keys=True) for p in grid), key=lambda k: (cache[k][idx], 0))
            # Gleichstände: erster Eintrag des Gitters (min behält den ersten)
            best[crit] = json.loads(bk)
        extended = False
        for crit in ("99", "999"):
            for di, (name, vals, lo, hi) in enumerate(dims):
                if len(vals) < 2:
                    continue
                v = best[crit][name]
                side = "lo" if v == vals[0] else "hi" if v == vals[-1] else None
                if side is None:
                    continue
                new = M.extend_value(name, vals, side, lo, hi)
                if new is None:
                    continue
                if side == "hi":
                    vals.append(new)
                else:
                    vals.insert(0, new)
                extended = True
        if not extended or passes >= 8:
            break
    edge = {}
    for crit in ("99", "999"):
        for name, vals, lo, hi in dims:
            v = best[crit][name]
            if len(vals) > 1 and (v == vals[0] or v == vals[-1]):
                edge[f"{crit}:{name}"] = "unterer Rand" if v == vals[0] else "oberer Rand"
    return dict(**{"99": best["99"], "999": best["999"]}, score99=cache[json.dumps(best["99"], sort_keys=True)][0],
                score999=cache[json.dumps(best["999"], sort_keys=True)][1], grid={name: vals for name, vals, _, _ in dims}, passes=passes, edge=edge)


# ----------------------------------------------------------------------------------------------------------------------------------- Messen

def measure(rows: list, tuned: dict, start: str) -> dict:
    res = {"reach": {}, "nonmono": {}}
    for crit in ("99", "999"):
        res["reach"][crit], res["nonmono"][crit] = {}, {}
        for rule in C.MESS_REGELN:
            par = tuned[start][rule][crit]
            other = tuned[start][rule]["999" if crit == "99" else "99"]
            if crit == "999" and par == other:
                res["reach"]["999"][rule] = res["reach"]["99"][rule]
                res["nonmono"]["999"][rule] = res["nonmono"]["99"][rule]
                continue
            per_level = {str(lv): [] for lv in C.LEVELS}
            nm = []
            for it in rows:
                run = M.run_rule(it["inst"], rule, par, it["dstar"], it["ip"], start, C.BUDGET, stop_level=C.LEVELS[-1] * it["dstar"])
                chk(float(run.values.max()) <= it["dstar"] + 1e-7, f"Messung {rule}: L über D* (schwache Dualität)")
                rr = M.reach_levels(run.values, it["dstar"])
                for lv, x in zip(C.LEVELS, rr):
                    per_level[str(lv)].append(x)
                r999 = rr[2]
                nm.append(M.nonmono_share(run.values, r999) if r999 and r999 >= 3 else None)
            res["reach"][crit][rule] = per_level
            res["nonmono"][crit][rule] = nm
    dw = {"reach": {str(lv): [] for lv in C.LEVELS}, "rounds": [], "converged": []}
    for it in rows:
        d = M.dw_reach(it["inst"], start, it["dstar"])
        chk(abs(d["master_end"] - it["dstar"]) <= 1e-6 * max(1.0, abs(it["dstar"])) and d["converged"], f"DW-Master {d['master_end']} gegen D* {it['dstar']}")
        for lv, x in zip(C.LEVELS, d["reach"]):
            dw["reach"][str(lv)].append(x)
        dw["rounds"].append(d["rounds"])
        dw["converged"].append(d["converged"])
    res["dw"] = dw
    return res


def instance_records(rows: list) -> list:
    return [dict(typ=r["typ"], kappa=r["kappa"], seed=r["seed"], ip=r["ip"], lp=r["lp"], dstar=r["dstar"], greedy=r["greedy"]) for r in rows]


def build() -> dict:
    t0 = time.time()
    abst = build_set(C.SEED_ABSTIMMEN, C.PRO_ZELLE_ABSTIMMEN, "Rolle 1 (Abstimmen)")
    mess = build_set(C.SEED_MESSEN, C.PRO_ZELLE_MESSEN, "Rolle 2 (Messen)")
    log(f"Instanzen fertig nach {time.time() - t0:.0f} s; Prüfungen {checks['n']}, Fehler {checks['err']}")
    tuned = {}
    for start in STARTS:
        tuned[start] = {}
        for rule in C.MESS_REGELN:
            tuned[start][rule] = tune_rule(rule, start, abst)
            t = tuned[start][rule]
            log(f"abgestimmt {start} {rule}: auf 99 % {t['99']} ({t['score99']:.1f}); auf 99,9 % {t['999']} ({t['score999']:.1f}); Gitter {t['grid']}; Läufe {t['passes']}; Rand {t['edge']}  [{time.time() - t0:.0f} s]")
    results = {}
    for start in STARTS:
        results[start] = measure(mess, tuned, start)
        log(f"gemessen {start} [{time.time() - t0:.0f} s]")
    data = dict(
        meta=dict(n=C.N_MESS, m=C.M_MESS, budget=C.BUDGET, levels=list(C.LEVELS), zellen=[list(z) for z in C.ZELLEN], seed_abstimmen=C.SEED_ABSTIMMEN,
                  seed_messen=C.SEED_MESSEN, pro_zelle_abstimmen=C.PRO_ZELLE_ABSTIMMEN, pro_zelle_messen=C.PRO_ZELLE_MESSEN, greedy_starts=20,
                  pruefungen=checks["n"] + 0, fehler=checks["err"]),
        instances=instance_records(mess), abstimm_instances=instance_records(abst), tuned=tuned, results=results)
    return data


def dump(data: dict, path: Path) -> None:
    def fix(o):
        if isinstance(o, float):
            return None if math.isnan(o) else o     # volle Genauigkeit: Polyak reagiert auf 1e-11 im Ziel (Messung), gerundete Zielwerte ändern Läufe
        if isinstance(o, dict):
            return {k: fix(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [fix(v) for v in o]
        return o
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fix(data), ensure_ascii=False, indent=None, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------------------------------------------------------------- Prüfen

def check_structure(data: dict) -> None:
    """Innere Stimmigkeit der Datei (ohne Neu-Rechnen)."""
    inst = data["instances"]
    nn = len(inst)
    chk(nn == 4 * data["meta"]["pro_zelle_messen"], f"Zahl der Messinstanzen {nn}")
    for it in inst:
        chk(it["lp"] <= it["dstar"] + 1e-7 <= it["ip"] + 2e-7, f"Kette LP <= D* <= IP bei Zufalls-Seed {it['seed']}")
    for start in STARTS:
        res = data["results"][start]
        for crit in ("99", "999"):
            for rule in C.MESS_REGELN:
                for lv in map(str, C.LEVELS):
                    r = res["reach"][crit][rule][lv]
                    chk(len(r) == nn, f"{start} {crit} {rule} {lv}: Länge {len(r)}")
                    chk(all(x is None or 1 <= x <= C.BUDGET for x in r), f"{start} {crit} {rule} {lv}: Werte außerhalb des Budgets")
                r95, r99, r999, r9999 = (res["reach"][crit][rule][str(lv)] for lv in C.LEVELS)
                def fein_nicht_frueher(grob, fein):
                    """Wird die feinere Schwelle erreicht, dann auch die gröbere, und nicht später."""
                    return all(b is None or (a is not None and a <= b) for a, b in zip(grob, fein))
                mono = fein_nicht_frueher(r95, r99) and fein_nicht_frueher(r99, r999) and fein_nicht_frueher(r999, r9999)
                chk(mono, f"{start} {crit} {rule}: feinere Schwelle früher als gröbere")
        dw = res["dw"]
        chk(all(dw["converged"]), f"{start}: Spaltengenerierung nicht in allen Läufen konvergiert")
        for lv in map(str, C.LEVELS):
            chk(len(dw["reach"][lv]) == nn and all(x is not None for x in dw["reach"][lv]), f"{start} DW {lv}: nicht in jedem Lauf erreicht")


def check_sample(data: dict, per_cell: int = 2) -> dict:
    """Stichprobe neu rechnen (die ersten Instanzen je Zelle): Wahrheit (Band), Regeln beider Starts (Auswertungen bis Schwelle, Band)."""
    inst_rows = data["instances"]
    picked = []
    for typ, kappa in CELLS:
        picked += [i for i, it in enumerate(inst_rows) if it["typ"] == typ and it["kappa"] == kappa][:per_cell]
    worst = 0.0
    for idx in picked:
        it = inst_rows[idx]
        inst = I.gen_gap(it["typ"], it["kappa"], C.N_MESS, C.M_MESS, it["seed"])
        ip, lp, cg = T.ip_milp(inst), T.lp_bound(inst), T.dual_cg(inst)
        chk(ip.proven and abs(ip.value - it["ip"]) < 1e-6 and abs(lp - it["lp"]) < 1e-6 and abs(cg.value - it["dstar"]) < 1e-6, f"Wahrheit Zufalls-Seed {it['seed']}")
        for start in STARTS:
            for crit in ("99", "999"):
                for rule in C.MESS_REGELN:
                    par = data["tuned"][start][rule][crit]
                    run = M.run_rule(inst, rule, par, it["dstar"], it["ip"], start, C.BUDGET, stop_level=C.LEVELS[-1] * it["dstar"])
                    got = M.reach_levels(run.values, it["dstar"])
                    for lv, g in zip(C.LEVELS, got):
                        want = data["results"][start]["reach"][crit][rule][str(lv)][idx]
                        if (g is None) != (want is None):
                            chk(False, f"{start} {crit} {rule} {lv} Zufalls-Seed {it['seed']}: {g} gegen {want}")
                        elif g is not None:
                            worst = max(worst, abs(g - want) / max(1, want))
                            chk(abs(g - want) <= max(2, 0.15 * want), f"{start} {crit} {rule} {lv} Zufalls-Seed {it['seed']}: {g} gegen {want}")
    return dict(worst_relative_deviation=worst, instances=len(picked))


def check_full(data: dict) -> None:
    """Alles neu rechnen und mit der Datei vergleichen (gleiche Plattform: Gleichheit der Messzahlen)."""
    new = build()
    for key in ("instances", "abstimm_instances", "tuned", "results"):
        chk(_close(json.loads(json.dumps(new[key])), data[key]), f"Neu gerechnet gleich gespeichert: {key}")


def _close(a, b, tol=1e-7):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(b))
    return a == b


def main(argv: list) -> int:
    t0 = time.time()
    if "--check" in argv:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        check_structure(data)
        if "--full" in argv:
            check_full(data)
        else:
            log("Stichprobe:", check_sample(data))
    else:
        data = build()
        check_structure(data)
        data["meta"]["pruefungen"], data["meta"]["fehler"] = checks["n"], checks["err"]
        dump(data, OUT)
        log(f"geschrieben: {OUT} ({OUT.stat().st_size} Byte)")
    log(f"Laufzeit {time.time() - t0:.0f} s")
    log(f"GESAMT: {checks['n']} Prüfungen, {checks['err']} Fehler")
    return 1 if checks["err"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
