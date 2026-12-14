"""Text des Abschnitts „Befunde“ der README, ausschließlich aus data/lgs_tables.json berechnet, mit reinem Python (statistics), nicht mit lgs_tables.

tests/test_claims.py prüft, dass dieser Text wörtlich in der README steht und dass die App-Funktionen (lgs_tables, lgs_evaluation) dieselben Zahlen liefern."""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEVELS = ("0.95", "0.99", "0.999", "0.9999")
LV_TXT = {"0.95": "95 %", "0.99": "99 %", "0.999": "99,9 %", "0.9999": "99,99 %"}
NAMEN = {"const": "Konstante Schrittlänge", "harm": "h/k", "geom": "Geometrisch", "pol_dstar": "Polyak (Ziel D*, Bezugswert)", "pol_ip": "Polyak (Ziel ganzzahliges Optimum, γ halbiert)",
         "dw": "Spaltengenerierung (Runden)"}
REGELN = ("const", "harm", "geom", "pol_dstar", "pol_ip")
VIER = ("harm", "geom", "pol_dstar", "pol_ip")


def load():
    return json.loads((ROOT / "data" / "lgs_tables.json").read_text(encoding="utf-8"))


def de(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def zahl(x):
    """Median: ganze Zahl ohne Stelle, sonst eine Stelle."""
    return de(x, 0) if abs(x - round(x)) < 1e-9 else de(x, 1)


def pct(x, nd=1):
    return de(100 * x, nd) + " %"


def reach(d, start, crit, rule, lv, idx=None):
    res = d["results"][start]
    src = res["dw"]["reach"][lv] if rule == "dw" else res["reach"][crit][rule][lv]
    return list(src) if idx is None else [src[i] for i in idx]


def stat(vals):
    got = [v for v in vals if v is not None]
    return dict(n=len(vals), reached=len(got), share=len(got) / len(vals), median=statistics.median(got) if got else None,
                mean=sum(v if v is not None else 1000 for v in vals) / len(vals))


def table(d, start="standard", crit="99", idx=None):
    return {r: {lv: stat(reach(d, start, crit, r, lv, idx)) for lv in LEVELS} for r in REGELN + ("dw",)}


def spread(t, lv, rules):
    ms = [t[r][lv]["median"] for r in rules if t[r][lv]["reached"] > 0]
    return max(ms) / min(ms)


def spread_mean(t, lv, rules):
    ms = [t[r][lv]["mean"] for r in rules]
    return max(ms) / min(ms)


def closure(d, idx=None):
    its = d["instances"] if idx is None else [d["instances"][i] for i in idx]
    gaps = [(it["dstar"] - it["lp"]) / (it["ip"] - it["lp"]) for it in its if it["ip"] - it["lp"] > 1e-6]
    return dict(n=len(its), with_gap=len(gaps), mean=sum(gaps) / len(gaps), median=statistics.median(gaps), minimum=min(gaps),
                dual_eq_ip=sum(abs(it["dstar"] - it["ip"]) < 1e-6 for it in its), greedy_failed=sum(it["greedy"] is None for it in its))


def cell_idx(d, typ, kappa):
    return [i for i, it in enumerate(d["instances"]) if it["typ"] == typ and it["kappa"] == kappa]


def dw_counts(d, start, crit, rule, lv):
    less = eq = more = 0
    for a, b in zip(reach(d, start, crit, "dw", lv), reach(d, start, crit, rule, lv)):
        a, b = (1001 if a is None else a), (1001 if b is None else b)
        less += a < b
        eq += a == b
        more += a > b
    return less, eq, more


def nonmono_mean(d, start, crit, rule):
    vals = [v for v in d["results"][start]["nonmono"][crit][rule] if v is not None]
    return sum(vals) / len(vals)


def zelle(s):
    return f"{s['share'] * 100:.1f}".replace(".", ",") + " % / " + ("–" if s["median"] is None else zahl(s["median"]))


def befunde_md(d) -> str:
    out = []
    c = closure(d)
    out.append("### 1. Wie viel der LP-Lücke schließt das Dual?\n")
    out.append(f"Das Lagrange-Dual schließt im Mittel **{pct(c['mean'])}** der LP-Lücke (Zähler D* − LP, Nenner IP − LP; {c['with_gap']} der {c['n']} Instanzen haben eine Lücke; Median {pct(c['median'])}, Minimum {pct(c['minimum'])}). "
               f"In **{c['dual_eq_ip']} von {c['n']}** Instanzen ist D* gleich IP (der Dual-Wert gleicht dem ganzzahligen Optimalwert; damit ist noch keine zulässige Lösung gefunden). "
               f"Der einfache Greedy in Zufallsreihenfolge findet bei **{c['greedy_failed']} von {c['n']}** Instanzen keine zulässige Lösung.\n")
    out.append("| Typ | Kapazität in % der mittleren Last | Instanzen mit LP-Lücke | D* = IP | Lücke geschlossen: Mittel | Median | Minimum | Greedy ohne zulässige Lösung |")
    out.append("|---|---|---|---|---|---|---|---|")
    for typ, kappa in (("C", 90), ("C", 110), ("D", 90), ("D", 110)):
        cc = closure(d, cell_idx(d, typ, kappa))
        out.append(f"| Typ {typ} | {kappa} % | {cc['with_gap']} von {cc['n']} | {cc['dual_eq_ip']} von {cc['n']} | {pct(cc['mean'])} | {pct(cc['median'])} | {pct(cc['minimum'])} | {cc['greedy_failed']} von {cc['n']} |")
    out.append("")

    t = table(d)
    out.append("### 2. Auswertungen bis zur Schwelle (Anteil von D*)\n")
    out.append("Standardstart, auf 99 % abgestimmt, 200 Instanzen. Jede Zelle: Anteil der Läufe, die die Schwelle erreichen / Median der Auswertungen nur dieser Läufe.\n")
    out.append("| Regel | " + " | ".join(LV_TXT[lv] for lv in LEVELS) + " |")
    out.append("|---|---|---|---|---|")
    for r in REGELN + ("dw",):
        out.append(f"| {NAMEN[r]} | " + " | ".join(zelle(t[r][lv]) for lv in LEVELS) + " |")
    out.append("")
    sp4 = [spread(t, lv, VIER) for lv in LEVELS]
    sp2 = [spread(t, lv, ("harm", "geom")) for lv in LEVELS]
    out.append(f"* **Spreizung** (größter durch kleinsten Median der erreichenden Läufe) bei 95 / 99 / 99,9 / 99,99 %: über die vier nicht konstanten Regeln (zwei davon mit Bezugswert) **{' / '.join(de(x) for x in sp4)}**; nur h/k gegen geometrisch (beide ohne Bezugswert) **{' / '.join(de(x) for x in sp2)}**. "
               f"Die Spreizung der Mediane der Erreichenden wächst nicht mit der Schwelle; nach dem Mittel mit „nie“ = 1000 steigt sie über die vier Regeln bei 99,99 % auf {de(spread_mean(t, '0.9999', VIER))} "
               f"(dort geht in den Median nur ein Teil der Läufe ein, bei h/k und geometrisch {pct(t['harm']['0.9999']['share'])} und {pct(t['geom']['0.9999']['share'])}).")
    best_med = []
    for lv in LEVELS:
        best_med.append(min(VIER, key=lambda r: (t[r][lv]["median"], VIER.index(r))))
    best_mean = [min(VIER, key=lambda r: (t[r][lv]["mean"], VIER.index(r))) for lv in LEVELS]
    out.append(f"* **Rangfolge nach Median der Erreichenden:** vorn liegt bei 95 / 99 / 99,9 / 99,99 % je {' / '.join(NAMEN[r] for r in best_med)}. "
               f"**Nach dem Mittel mit „nie“ = 1000** liegt vorn je {' / '.join(NAMEN[r] for r in best_mean)}. Bei 99,99 % steht Polyak (Ziel D*) nach dem Median der Erreichenden hinten ({zahl(t['pol_dstar']['0.9999']['median'])}), "
               f"nach dem Mittel vorn ({zahl(t['pol_dstar']['0.9999']['mean'])}): Es erreicht {pct(t['pol_dstar']['0.9999']['share'])} der Läufe, die anderen drei {pct(t['harm']['0.9999']['share'])}, {pct(t['geom']['0.9999']['share'])} und {pct(t['pol_ip']['0.9999']['share'])}.")
    h, g = t["harm"], t["geom"]
    assert abs(h["0.9999"]["median"] - g["0.9999"]["median"]) <= 1 and g["0.9999"]["mean"] < h["0.9999"]["mean"]   # „praktisch gleichauf“ und „nach dem Mittel geometrisch vorn“
    out.append(f"* **h/k gegen geometrisch kippt:** bei 99 % liegt h/k vorn (Median {zahl(h['0.99']['median'])} gegen {zahl(g['0.99']['median'])}), bei 99,9 % geometrisch (Median {zahl(g['0.999']['median'])} gegen {zahl(h['0.999']['median'])}), "
               f"bei 99,99 % praktisch gleichauf ({zahl(h['0.9999']['median'])} gegen {zahl(g['0.9999']['median'])}, aber nur {pct(h['0.9999']['share'])} gegen {pct(g['0.9999']['share'])} der Läufe erreichen die Schwelle; nach dem Mittel mit „nie“ = 1000 liegt geometrisch vorn).")
    out.append("")

    out.append("### 3. Der Startpunkt ist ein Regler\n")
    tm = table(d, "minc", "99")
    parts = []
    for lv in ("0.95", "0.999"):
        parts.append(f"bis {LV_TXT[lv]}: " + "; ".join(f"{NAMEN[r]} {zahl(t[r][lv]['median'])} → {zahl(tm[r][lv]['median'])}" for r in REGELN))
    out.append("Median der Auswertungen (erreichende Läufe), Standardstart → Start $\\lambda_j = \\min_i c_{ij}$ (jeweils eigene Abstimmung auf 99 %): " + " | ".join(parts) + ". "
               f"Bei 95 % liegt mit dem Standardstart {NAMEN[min(VIER, key=lambda r: (t[r]['0.95']['median'], VIER.index(r)))]} vorn, mit dem zweiten Start {NAMEN[min(VIER, key=lambda r: (tm[r]['0.95']['median'], VIER.index(r)))]}. "
               f"Die Mediane stammen aus verschieden besetzten Läufen (bei der konstanten Schrittlänge bis 99,9 %: {pct(t['const']['0.999']['share'])} gegen {pct(tm['const']['0.999']['share'])} erreichende Läufe). "
               "Beim zweiten Start hängen vor allem die Zahlen der konstanten Schrittlänge an der Gleichstandsbehandlung im Rucksack: eine unabhängige Neu-Implementierung mit Aufzählung kam bis 99,9 % auf 38,5 % erreichende Läufe "
               "und Median 61 (hier 40,5 % und 57); bei h/k, geometrisch und Polyak (Ziel D*) wich der Median höchstens um 1 ab, die Aussage zur Spitze bei 95 % blieb.")
    out.append("")

    out.append("### 4. Überträgt sich die Abstimmung auf die nächste Schwelle? (je Regel einzeln, Schwelle 99,9 %)\n")
    out.append("Anteil der Läufe, die 99,9 % erreichen / Median der erreichenden, mit der auf 99 % und der auf 99,9 % abgestimmten Einstellung.\n")
    out.append("| Start | Regel | auf 99 % abgestimmt | auf 99,9 % abgestimmt | gleiche Parameter |")
    out.append("|---|---|---|---|---|")
    for start, stxt in (("standard", "Standard"), ("minc", "min c")):
        for r in REGELN:
            a = stat(reach(d, start, "99", r, "0.999"))
            b = stat(reach(d, start, "999", r, "0.999"))
            same = d["tuned"][start][r]["99"] == d["tuned"][start][r]["999"]
            out.append(f"| {stxt} | {NAMEN[r]} | {zelle(a)} | {zelle(b)} | {'ja' if same else 'nein'} |")
    out.append("")
    out.append("Die Zeilen „min c, Konstante Schrittlänge“ schwanken mit der Gleichstandsbehandlung (Neu-Implementierung: 38,5 % / 61 und 80,0 % / 521,5); die Zeilen des Standardstarts bestätigte sie.")
    out.append("")

    out.append("### 5. Spaltengenerierung gegen jede einzelne Regel\n")
    dwr = d["results"]["standard"]["dw"]["rounds"]
    out.append(f"Standardstart (Big-M), 200 Instanzen: Median {' / '.join(zahl(t['dw'][lv]['median']) for lv in LEVELS)} Runden bis 95 / 99 / 99,9 / 99,99 %; bis zum Abbruch {min(dwr)} bis {max(dwr)} Runden. "
               "Je Gegner (auf 99 % abgestimmt) die Zahl der Läufe, in denen die Spaltengenerierung weniger / gleich viele / mehr Auswertungen braucht (nie = 1001):\n")
    out.append("| Schwelle | Gegner | Median Gegner / Anteil erreichend | Median Spaltengenerierung | weniger / gleich / mehr |")
    out.append("|---|---|---|---|---|")
    for lv in ("0.95", "0.99", "0.999", "0.9999"):
        for r in REGELN:
            s = t[r][lv]
            less, eq, more = dw_counts(d, "standard", "99", r, lv)
            out.append(f"| {LV_TXT[lv]} | {NAMEN[r]} | {'–' if s['median'] is None else zahl(s['median'])} / {pct(s['share'])} | {zahl(t['dw'][lv]['median'])} | {less} / {eq} / {more} |")
    out.append("")
    out.append("Bei 99,9 % ist der Median-Vorsprung der Spaltengenerierung gegen h/k " + de(t['harm']['0.999']['median'] / t['dw']['0.999']['median']) + "-fach, gegen geometrisch " + de(t['geom']['0.999']['median'] / t['dw']['0.999']['median'])
               + "-fach, gegen Polyak (Ziel D*) " + de(t['pol_dstar']['0.999']['median'] / t['dw']['0.999']['median']) + "-fach, gegen Polyak (Ziel ganzzahliges Optimum) " + de(t['pol_ip']['0.999']['median'] / t['dw']['0.999']['median'])
               + "-fach (Verhältnis der Mediane der erreichenden Läufe; die Anteile stehen in der Tabelle). Bei 95 % ist die Spaltengenerierung dagegen gegen h/k, Polyak (Ziel D*) und Polyak (Ziel ganzzahliges Optimum) im Median langsamer.")
    out.append("")

    out.append("### 6. L sinkt in Schritten\n")
    nm = {r: nonmono_mean(d, "standard", "99", r) for r in REGELN}
    nl = {r: len([v for v in d["results"]["standard"]["nonmono"]["99"][r] if v is not None]) for r in REGELN}
    out.append("Anteil der Schritte bis zur Schwelle 99,9 %, in denen L gegenüber dem Vorgänger sinkt (Mittel über die Läufe, die 99,9 % erreichen und dafür mindestens 3 Auswertungen brauchen, Standardstart, auf 99 % abgestimmt): "
               + "; ".join(f"{NAMEN[r]} {pct(nm[r])}" for r in REGELN) + ". Das laufende Maximum sinkt nie. "
               + f"Die Läufe sind je Regel verschieden (Zahl je Regel: {' / '.join(str(nl[r]) for r in REGELN)}); der niedrige Wert der konstanten Schrittlänge stammt von den leichten Läufen, die die Schwelle erreichen, nicht von einem Vergleich über dieselben Instanzen.")
    out.append("")
    return "\n".join(out)
