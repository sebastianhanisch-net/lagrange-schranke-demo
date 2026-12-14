"""Schranke und Schrittweite – das Lagrange-Dual - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Lagrange-Relaxation der Zuordnungsbedingung einer verallgemeinerten Zuordnung (Fahrten auf Fahrzeuge): Wie gut ist die Schranke, und wie schnell erreicht das
Subgradientenverfahren sie, je nach Schrittregel, Schwelle und Startpunkt? Alle Daten sind erfunden.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import lgs_constants as C
import lgs_evaluation as ev
import lgs_tables as TB
import lgs_truth as T
from lgs_evaluation import Settings
from lgs_layout import dunkles_design, kopf_css
from lgs_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from lgs_visualization import build_dw, build_geom, build_medians, build_steps, build_trap, tuned_label

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Schranke und Schrittweite – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _tables():
    return TB.load_tables()


@st.cache_data(show_spinner="Wahrheit der Instanz bestimmen (ganzzahliges Optimum, LP, Dual-Optimum) …")
def _truth(typ, kappa, n, seed):
    return T.truth(ev.instance_of(Settings(typ=typ, kappa=kappa, n=n, seed=seed)))


def _meldung(kind_text):
    kind, text = kind_text
    getattr(st, kind)(text)


def _fuss():
    st.markdown("---")
    st.caption(
        "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
        "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
        "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
    )


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in lgs_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Schranke und Schrittweite – das Lagrange-Dual")
st.markdown(
    """
Fahrten sollen auf Fahrzeuge verteilt werden, jedes Fahrzeug hat eine Kapazität (**verallgemeinerte Zuordnung**, kurz GAP, Minimierung). Löst man die **Lagrange-Relaxation** der
Bedingung „jede Fahrt wird genau einmal gefahren“, bleibt für jedes Fahrzeug ein einzelnes Rucksack-Problem; die **untere Schranke** $L(\\lambda)$ hängt von den Multiplikatoren $\\lambda$ ab,
und das **Subgradientenverfahren** sucht ihr Maximum $D^*$ (das **Dual-Optimum**). Diese Demo misst, wie nah $D^*$ am ganzzahligen Optimum liegt und wie viele Auswertungen von $L$
jede **Schrittregel** bis zu 95, 99, 99,9 und 99,99 % von $D^*$ braucht. **Alle Daten sind erfunden** (Anwendungsbeispiel, keine Empfehlung für einen Betrieb).

Weiter unten: die Experimente **🔬 1 bis 6**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lagrange-schranke-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Die Demo verteilt Fahrten auf Fahrzeuge: jede Fahrt auf genau ein Fahrzeug, jedes Fahrzeug mit begrenzter Kapazität. Statt diese Regel zu erzwingen, bekommt jede Fahrt einen **Preis**. Dann entscheidet jedes Fahrzeug für sich, welche Fahrten es nimmt, solange sie in seine Kapazität passen. Die Summe daraus ist eine **untere Schranke**: Für jede Wahl der Preise kann kein echter Plan billiger sein als diese Zahl.

Das **Subgradientenverfahren** verbessert die Preise Schritt für Schritt: Eine Fahrt, die keiner nimmt, wird teurer, eine, die mehrere nehmen, billiger. Die Demo misst, wie nah die beste Schranke am echten Optimum liegt und wie viele Schritte jede Schrittregel dafür braucht. Welche Regel vorn liegt, hängt davon ab, wie nah man herankommen will, wie man zählt und wo man startet.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/lagrange-schranke-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Schranke und Schrittweite", expanded=True):
    st.markdown(
        """
1. **Multiplikatoren wählen:** Jede Fahrt $j$ bekommt einen Preis $\\lambda_j$ (am Anfang $0$ oder die billigste Fahrzeugkosten der Fahrt). Die Bedingung „genau ein Fahrzeug“ wird nicht mehr erzwungen, sondern bepreist.
2. **$L(\\lambda)$ auswerten:** Jedes Fahrzeug löst für sich ein Rucksack-Problem: Es wählt die Menge von Fahrten mit dem größten Gesamtgewinn $\\sum (\\lambda_j - c_{ij})$, die zusammen in die Kapazität passt. Die Summe der Preise plus der Rucksack-Werte ist eine **untere Schranke** des ganzzahligen Optimums.
3. **Schritt:** Eine Fahrt, die kein Fahrzeug nimmt, bekommt einen höheren Preis; eine, die mehrere nehmen, einen niedrigeren ($g_j = 1 - $ Zahl der Fahrzeuge, die $j$ wählen). Wie weit man geht, bestimmt die **Schrittregel**.
4. **Zählen:** Jede Auswertung von $L$ ist ein Schritt. Eine Schwelle ist erreicht, sobald $L$ einen Anteil (95 / 99 / 99,9 / 99,99 %) des Dual-Optimums $D^*$ erreicht, nicht des ganzzahligen Optimums.
5. **Warum das nützlich ist:** $L$ ist konkav, aber nicht glatt; der Schritt entlang $g$ kann $L$ senken, das laufende Maximum nie. Welche Schrittregel gewinnt, hängt von Schwelle, Startpunkt und Zählregel ab: das messen die Experimente.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz** (erfunden)")
    typ = st.selectbox(
        "Instanzfamilie", C.TYPEN, key="typ_select",
        help="Handbeispiel: 6 Fahrten, von Hand nachrechenbar. Typ C und Typ D: zufällig erzeugte Familien nach dem Muster der GAP-Instanzen der OR-Library, aus dem Gedächtnis nachgebaut und nicht gegen die Dateien geprüft. Typ C: Bedarf 5 bis 25, Kosten 10 bis 50. Typ D: Bedarf 1 bis 100, Kosten ≈ 111 − Bedarf ± 10 (je größer der Bedarf, desto billiger).",
    )
    kappa = st.slider("Kapazität in % der mittleren Last", *bounds("kappa_slider"), key="kappa_slider", step=C.KAPPA_STEP,
                      help="Nur Typ C und D. Kapazität je Fahrzeug = Boden(κ · Summe der Bedarfe / 3). Größer = lockerer. Bei 80 % und wenigen Fahrten ist ein großer Teil der Instanzen ohne zulässige Zuordnung; die App meldet das.")
    n = st.slider("Fahrten n", *bounds("n_slider"), key="n_slider", help="Nur Typ C und D (das Handbeispiel hat 6 Fahrten). Drei Fahrzeuge. Die gespeicherten Messungen laufen mit n = 12.")
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1, help="Nur Typ C und D.")
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed, help="Würfelt einen neuen Zufalls-Seed (Typ C und D).")
    st.markdown("**Verfahren** (Experimente 1, 4, 5)")
    regel = st.selectbox("Schrittregel", C.REGELN, key="regel_select",
                         help="Konstante Schrittweite: α fest. Konstante Schrittlänge: α‖g‖ = h. h/k: Länge h/k. Geometrisch: Länge h · r^k. Polyak: α = γ (Ziel − L) / ‖g‖².")
    h = st.number_input("Schritt-Parameter h", *bounds("h_input"), key="h_input", step=0.5, format="%.3f",
                        help="Bei konstanter Schrittweite die Weite α, bei den anderen Regeln außer Polyak die Schrittlänge h (in Kosteneinheiten). Experiment 4 nutzt h und r unabhängig von der gewählten Regel.")
    r = st.slider("Faktor r (geometrisch)", *bounds("r_slider"), key="r_slider", step=0.005,
                  help="Nur geometrisch und Experiment 4. Die Länge sinkt je Schritt um den Faktor r; die Summe aller Längen ist höchstens h / (1 − r).")
    gamma = st.slider("γ (Polyak)", *bounds("gamma_slider"), key="gamma_slider", step=0.05,
                      help="Nur Polyak und Experiment 5. Schrittfaktor; der Beweis verlangt 0 < γ < 2 und als Ziel genau D*.")
    p = st.slider("Halbieren nach p Schritten ohne Verbesserung (Polyak, 0 = nie)", *bounds("p_slider"), key="p_slider",
                  help="Nur Polyak. Ist das Ziel höher als D*, ist Polyak ein Näherungsverfahren: γ wird halbiert, wenn das beste L p Schritte lang nicht steigt.")
    ziel = st.selectbox("Ziel (Polyak)", C.ZIELE, key="ziel_select",
                        help="Nur Polyak. Der Bezugswert D* (das Dual-Optimum) ist im Betrieb unbekannt und dient nur zum Vergleich.")
    start = st.selectbox("Startpunkt", C.STARTS, key="start_select", help="λ = 0 oder λ_j = kleinste Kosten der Fahrt über die Fahrzeuge. Der Startpunkt ändert die Zahl der Auswertungen bis zu den Schwellen (Experiment 2 zeigt beide).")
    steps = st.slider("Auswertungen von L", *bounds("steps_slider"), key="steps_slider", help="Zahl der Schritte, die live gerechnet und gezeigt werden (Zähleinheit: Auswertung von L).")

sync_query_params({"typ_select": typ, "kappa_slider": int(kappa), "n_slider": int(n), "seed_input": int(seed), "regel_select": regel, "h_input": float(h),
                   "r_slider": float(r), "gamma_slider": float(gamma), "p_slider": int(p), "ziel_select": ziel, "start_select": start, "steps_slider": int(steps)})

settings = Settings(typ, int(kappa), int(n), int(seed), regel, float(h), float(r), float(gamma), int(p), ziel, start, int(steps))
data = _tables()
truth = _truth(settings.typ, settings.kappa, settings.n, settings.seed)
inst = ev.instance_of(settings)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
if truth.ip.status == 2 or truth.dual is None:
    st.warning(
        "Diese erfundene Instanz hat keine zulässige Zuordnung: Die Kapazitäten reichen nicht für alle Fahrten (milp-Status 2). Dann gibt es weder ein ganzzahliges Optimum noch ein "
        "endliches Dual-Optimum. Kapazität erhöhen oder einen anderen Zufalls-Seed wählen."
    )
    _fuss()
    st.stop()
if truth.ip.status != 0:
    st.warning(f"Das ganzzahlige Optimum wurde nicht bewiesen (milp-Status {truth.ip.status}); die Schranken unten gelten, der Vergleich mit dem ganzzahligen Optimum nicht.")
    _fuss()
    st.stop()

dstar, ipv, lp = truth.dual.value, truth.ip.value, truth.lp
run = ev.run_settings(settings, inst, dstar, ipv, keep=True)
best = float(run.values.max())

m1, m2, m3, m4 = st.columns(4)
m1.metric("LP-Schranke", f"{lp:.2f}".replace(".", ","), help="Relaxation der Ganzzahligkeit (x zwischen 0 und 1), Zuordnung und Kapazität bleiben.")
m2.metric("Dual-Optimum D*", f"{dstar:.2f}".replace(".", ","), help="Maximum von L(λ) über alle λ: Lagrange-Relaxation der Zuordnungsbedingung.")
m3.metric("Ganzzahliges Optimum", f"{ipv:.2f}".replace(".", ","), help="Aus milp (mip_rel_gap = 0) und durch Aufzählung aller Zuordnungen geprüft (Tests).")
m4.metric(f"Bestes L nach {run.n_eval} Auswertungen", f"{best:.2f}".replace(".", ","), delta=f"{best - dstar:+.2f} gegen D*".replace(".", ","), delta_color="off")
st.plotly_chart(build_steps(run.values, lp, dstar, ipv), width="stretch", key="main_chart")
st.caption("Blau: L(λ) je Auswertung, grün: laufendes Maximum, waagerecht: LP-Schranke, Dual-Optimum D* und ganzzahliges Optimum; gepunktet: die Schwellen 95 / 99 / 99,9 % von D*.")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viel der LP-Lücke schließt das Lagrange-Dual, und wie schnell ist es erreicht?")
_meldung(ev.verdict_truth(lp, dstar, ipv))
with st.expander("Wie groß ist der geschlossene Anteil auf den gespeicherten Messinstanzen?"):
    meta = data["meta"]
    st.caption(
        f"{4 * meta['pro_zelle_messen']} erfundene Instanzen mit n = {meta['n']} Fahrten und m = {meta['m']} Fahrzeugen, je {meta['pro_zelle_messen']} je Zelle (Typ und Kapazität). "
        "Anteil = (D* − LP) / (IP − LP) über die Instanzen mit IP − LP > 0; Greedy: einfacher Greedy in Zufallsreihenfolge, 20 Starts, keine Reparatur."
    )
    st.dataframe(ev.closure_rows(data), hide_index=True, width="stretch", column_config={
        "Lücke geschlossen, Mittel (%)": st.column_config.NumberColumn(format="%.1f %%"), "Median (%)": st.column_config.NumberColumn(format="%.1f %%"),
        "Minimum (%)": st.column_config.NumberColumn(format="%.1f %%")})

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------

# 1 ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 1: Schritt für Schritt – L sinkt, das laufende Maximum nie")
st.caption("Live auf der gewählten Instanz mit der gewählten Schrittregel (Seitenleiste). Zählt Auswertungen von L; der Startpunkt ist ein Regler.")
_meldung(ev.verdict_steps(run.values, dstar))
zeigen = min(run.n_eval, 15)
rows = []
for k in range(zeigen):
    rows.append({"Auswertung": k + 1, "L(λ)": float(run.values[k]), "bestes L": float(run.values[: k + 1].max()), "Supergradient g": " ".join(f"{int(x):+d}" for x in run.gs[k]),
                 "L fällt gegenüber dem Vorgänger": bool(k > 0 and run.values[k] < run.values[k - 1] - 1e-9)})
st.dataframe(rows, hide_index=True, width="stretch", column_config={"L(λ)": st.column_config.NumberColumn(format="%.2f"), "bestes L": st.column_config.NumberColumn(format="%.2f")})
st.caption(f"Die ersten {zeigen} von {run.n_eval} Auswertungen. g_j = 1 − (Zahl der Fahrzeuge, die Fahrt j wählen): +1 heißt „keine Fahrzeug nimmt sie“, 0 „genau eins“, −1 und weniger „mehrere“. "
           "Bei Gleichstand im Rucksack gilt die feste Regel: kleinste Bitmaske der gewählten Fahrten.")
abgestimmt = ev.tuned_runs(settings, inst, dstar, ipv, data) if ev.tuned_key(settings) else []
if abgestimmt:
    st.markdown(f"**Dieselbe Regel mit den abgestimmten Parametern der Messung** ({'Standardstart λ = 0' if ev.start_key(settings) == 'standard' else 'Start λ_j = min_i c_ij'}), 1000 Auswertungen auf dieser Instanz:")
    st.dataframe(
        [{"Abstimmung": a["label"], "Parameter (Länge in Einheiten der Skala der Instanz)": tuned_label(a["par"]),
          "Auswertungen bis 95 %": a["reach"][0], "bis 99 %": a["reach"][1], "bis 99,9 %": a["reach"][2], "bestes L": a["best"]} for a in abgestimmt],
        hide_index=True, width="stretch", column_config={"bestes L": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Leer = Schwelle in 1000 Auswertungen nicht erreicht. Die Parameter stammen aus der Abstimmung auf anderen Instanzen (Experiment 3), nicht von dieser.")
else:
    st.caption("Für die konstante Schrittweite und für Polyak mit zu kleinem Ziel gibt es keine abgestimmten Parameter in den Messungen.")

st.markdown("---")

# 2 ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 2: Welche Regel ist schneller? Das hängt an Schwelle, Zählregel und Startpunkt")
st.caption(
    "Gespeicherte Messung (data/lgs_tables.json): 200 Instanzen, je Regel mit abgestimmten Parametern, Budget 1000 Auswertungen von L. „Nie“ heißt: Schwelle im Budget nicht erreicht. "
    "Gezeigt werden immer zwei Zahlen: der Anteil der Läufe, die die Schwelle erreichen, und der Median der Auswertungen nur dieser Läufe."
)
c1, c2, c3 = st.columns(3)
e2_start = c1.selectbox("Startpunkt der Messung", list(ev.START_AUSWAHL), key="e2_start")
e2_crit = c2.selectbox("Abstimmung", list(ev.CRITS), key="e2_crit")
e2_sel = c3.selectbox("Instanzen", list(ev.AUSWAHL), key="e2_sel")
st2 = ev.frozen_stats(data, ev.START_AUSWAHL[e2_start], ev.CRITS[e2_crit], e2_sel)
_meldung(ev.verdict_threshold(st2))
st.plotly_chart(build_medians(st2, C.MESS_REGELN), width="stretch", key="e2_chart")
st.caption("Die Punktgröße zeigt den Anteil der Läufe, die die Schwelle erreichen; Regeln ohne erreichenden Lauf fehlen.")
st.dataframe(ev.stats_table(st2, C.MESS_REGELN), hide_index=True, width="stretch", column_config={
    "Läufe, die sie erreichen (%)": st.column_config.NumberColumn(format="%.1f %%"),
    "Median der Auswertungen (nur erreichende Läufe)": st.column_config.NumberColumn(format="%.1f"),
    "Mittel mit nie = 1000 (zusätzliche Zählregel)": st.column_config.NumberColumn(format="%.1f")})
_meldung(ev.verdict_start(data, ev.CRITS[e2_crit], e2_sel))
st.caption(
    "Polyak mit Ziel D* verwendet den Bezugswert D*, der im Betrieb nicht bekannt ist; Polyak mit dem ganzzahligen Optimum als Ziel und halbiertem γ ist ein Näherungsverfahren. "
    "Das gilt unter dieser erfundenen Familie, 12 Fahrten, 3 Fahrzeugen und diesen Abstimmungsgittern."
)

st.markdown("---")

# 3 ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 3: Abstimmung auf eine Schwelle – überträgt sie sich auf die nächste?")
st.caption("Jede Regel wurde auf 40 Abstimm-Instanzen einmal auf 99 % und einmal auf 99,9 % abgestimmt (Kriterium: Mittel der Auswertungen mit nie = 1000, nur beim Abstimmen) und auf 200 anderen Instanzen gemessen. Je Regel einzeln gelesen.")
d1, d2 = st.columns(2)
e3_start = d1.selectbox("Startpunkt der Messung", list(ev.START_AUSWAHL), key="e3_start")
e3_sel = d2.selectbox("Instanzen", list(ev.AUSWAHL), key="e3_sel")
trap = ev.trap_rows(data, ev.START_AUSWAHL[e3_start], e3_sel)
_meldung(ev.verdict_trap(trap))
st.plotly_chart(build_trap(trap), width="stretch", key="e3_chart")
st.dataframe(
    [{"Regel": C.MESS_NAMEN[rule], "Parameter, auf 99 % abgestimmt": tuned_label(t["par99"]), "Parameter, auf 99,9 % abgestimmt": tuned_label(t["par999"]),
      "erreichen 99,9 % (auf 99 % abgestimmt, %)": 100 * t["on99"]["share"], "erreichen 99,9 % (auf 99,9 % abgestimmt, %)": 100 * t["on999"]["share"],
      "Median (auf 99 %)": None if t["on99"]["median_reached"] != t["on99"]["median_reached"] else t["on99"]["median_reached"],
      "Median (auf 99,9 %)": None if t["on999"]["median_reached"] != t["on999"]["median_reached"] else t["on999"]["median_reached"],
      "Optimum am Rand des Gitters": ", ".join(f"{k.split(':')[1]} ({v})" for k, v in t["edge"].items()) or "–"} for rule, t in trap.items()],
    hide_index=True, width="stretch", column_config={"erreichen 99,9 % (auf 99 % abgestimmt, %)": st.column_config.NumberColumn(format="%.1f %%"),
                                                    "erreichen 99,9 % (auf 99,9 % abgestimmt, %)": st.column_config.NumberColumn(format="%.1f %%")})
st.caption("Längen als Vielfache von mittlere Kosten · √n der Instanz. Beim Polyak-Schritt mit Ziel D* ist γ durch die Beweisgrenze γ < 2 nach oben begrenzt; liegt das Optimum dort, ist das keine Grenze des Gitters, sondern die der Beweisbedingung; γ ≥ 2 wurde nicht gemessen.")

st.markdown("---")

# 4 ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 4: Geometrische Schrittlänge – die Summe aller Schritte ist beschränkt")
st.caption("Live auf der gewählten Instanz: Schrittlänge h · r^k mit h und r aus der Seitenleiste (unabhängig von der gewählten Schrittregel). Die Summe aller Längen ist höchstens h / (1 − r); liegt jedes optimale λ* weiter als diese Strecke vom Start entfernt, wird es nie erreicht.")
geo = ev.geom_run(settings, inst, dstar)
_meldung(ev.verdict_geom(geo))
st.plotly_chart(build_geom(geo["values"], geo["bound"], geo["max_dist"], dstar), width="stretch", key="e4_chart")

st.markdown("---")

# 5 ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 5: Polyak mit verschiedenen Zielen")
st.caption("Live: der Polyak-Schritt α = γ (Ziel − L) / ‖g‖² mit γ aus der Seitenleiste. Der Beweis der Konvergenz verlangt das Ziel D* (hier der Bezugswert D*); jedes andere Ziel ist eine Näherung.")
_meldung(ev.verdict_polyak(ev.polyak_variants(settings, inst, dstar, ipv), dstar))
sel_greedy = st.selectbox("Greedy auf den Messinstanzen", list(ev.AUSWAHL), key="e5_sel")
gr = TB.greedy_stats(data, ev.frozen_idx(data, sel_greedy))
st.caption(
    f"Einfacher Greedy in Zufallsreihenfolge (billigste Fahrzeug mit Restkapazität, 20 Starts, keine Reparatur, nicht abgestimmt): auf {gr['failed']} von {gr['n']} gespeicherten Instanzen "
    "ohne zulässige Lösung. Dort liefert er kein Ziel für Polyak; ein besserer Greedy oder eine Reparatur würde das ändern."
)

st.markdown("---")

# 6 ------------------------------------------------------------------------------------------------------------------------------------------
st.subheader("🔬 Experiment 6: Spaltengenerierung gegen jede einzelne Schrittregel")
st.caption("Eine Runde der Spaltengenerierung = eine Auswertung von L = ein Master-LP; dieselbe Zähleinheit wie beim Subgradientenverfahren. Gegen jede Regel einzeln, nicht nur gegen die langsamste.")
f1, f2, f3, f4 = st.columns(4)
e6_start = f1.selectbox("Startpunkt der Messung", list(ev.START_AUSWAHL), key="e6_start")
e6_crit = f2.selectbox("Abstimmung", list(ev.CRITS), key="e6_crit")
e6_sel = f3.selectbox("Instanzen", list(ev.AUSWAHL), key="e6_sel")
e6_level = f4.selectbox("Schwelle", C.LEVELS, index=2, format_func=lambda x: C.LEVEL_TEXT[x], key="e6_level")
dw_r = ev.dw_rows(data, ev.START_AUSWAHL[e6_start], ev.CRITS[e6_crit], e6_sel, e6_level)
_meldung(ev.verdict_dw(dw_r, e6_level))
st2b = ev.frozen_stats(data, ev.START_AUSWAHL[e6_start], ev.CRITS[e6_crit], e6_sel)
st.plotly_chart(build_dw(st2b, C.MESS_REGELN, e6_level), width="stretch", key="e6_chart")
st.dataframe(
    [{"Gegner": C.MESS_NAMEN[r["rule"]], "Median Gegner (erreichende Läufe)": r["rule_median"], "Gegner erreicht die Schwelle (%)": 100 * r["share_rule"],
      "Spaltengenerierung weniger Auswertungen": r["less"], "gleich viele": r["eq"], "mehr": r["more"], "Läufe": r["n"]} for r in dw_r],
    hide_index=True, width="stretch", column_config={"Gegner erreicht die Schwelle (%)": st.column_config.NumberColumn(format="%.1f %%")})
st.caption("In der Zählung „weniger / gleich / mehr“ gilt eine nicht erreichte Schwelle als Budget + 1 = 1001 Auswertungen. Der Standardstart der Spaltengenerierung ist Big-M (λ = 10 · größte Kosten); mit λ_j = min_i c_ij starten alle Verfahren gleich.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die Rangfolge der Schrittregeln gilt für diese erfundene Familie** (n = 12, 3 Fahrzeuge, Typ C und D) | Andere Größen, andere Familien und andere Abstimmungsgitter können die Reihenfolge ändern; die Messung zeigt nur, dass sie sich schon an Schwelle und Zählregel ändert. | – |
| **Abgestimmt wird auf anderen Instanzen als gemessen** | Auf derselben Instanz abgestimmt, wäre jede Regel besser, als sie im Betrieb sein kann. | – |
| **Die Zuordnung ist die einzige relaxierte Bedingung** | Wer die Kapazität relaxiert, hat ein anderes Teilproblem (Zuordnung statt Rucksack) und eine andere Schranke; sie wird hier nicht gemessen. | – |
| **D\\* ist bekannt (Bezugswert)** | Im Betrieb kennt man D\\* nicht; Polyak braucht dann ein Ziel und wird zum Näherungsverfahren. Aus den Multiplikatoren eine zulässige Lösung zu bauen, ist hier nicht Thema. | Stück „Aus Preisen eine Lösung machen“ der Reihe (Lagrange-Heuristik) |
| **Eine Instanz, ein Verfahren** | Kopien von Variablen und gekoppelte Teilprobleme (Zerlegen) kommen hier nicht vor. | Stück „Zerlegen und koppeln“ der Reihe (Dual Decomposition) |
| **Wann Lagrange mehr als die LP bringt** | Hier wird nur gemessen, wie viel der Lücke das Dual schließt; warum es auf anderen Aufgaben genau an der LP endet, klärt ein eigenes Stück. | Stück „Wann Lagrange mehr als die LP bringt“ der Reihe (Integralitätseigenschaft) |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/lagrange-schranke-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind Fahrten $j$ und Fahrzeuge $i$ mit Kosten $c_{ij}$, Bedarf $a_{ij}$ und Kapazität $b_i$; jede Fahrt muss auf genau ein Fahrzeug. Gesucht sind die billigste ganzzahlige Verteilung (IP) und die beste untere Schranke $D^*$, die man aus Preisen $\lambda_j$ für die Zuordnungsbedingung gewinnt.

| Symbol | Bedeutung |
|---|---|
| $j$, $i$ | Fahrt $j = 1, \dots, n$ und Fahrzeug $i = 1, \dots, m$ |
| $x_{ij}$ | 1, wenn Fahrt $j$ auf Fahrzeug $i$ fährt, sonst 0 |
| $c_{ij}$, $a_{ij}$ | Kosten und Bedarf der Fahrt $j$ auf Fahrzeug $i$ |
| $b_i$ | Kapazität von Fahrzeug $i$ |
| $\lambda_j$ | Multiplikator (Preis) der Fahrt $j$ |
| $S$, $\mathcal{S}_i$ | Menge von Fahrten; Menge aller Fahrtenmengen, die in Fahrzeug $i$ passen |
| $L(\lambda)$ | untere Schranke zu den Preisen $\lambda$ |
| $D^*$ | Dual-Optimum $\max_\lambda L(\lambda)$, in den Messungen der Bezugswert |
| $\mathrm{IP}$, $\mathrm{LP}$ | ganzzahliges Optimum und Optimum der LP-Relaxation |
| $g_j$ | Supergradient von $L$: 1 minus die Zahl der Fahrzeuge, die Fahrt $j$ wählen |
| $k$, $\alpha_k$ | Schrittzähler und Schrittweite des Schritts $k$ |
| $h$, $r$ | Anfangslänge der Schritte und Faktor der geometrischen Regel |
| $T$, $\gamma$ | Zielwert und Faktor der Polyak-Regel |
| $\operatorname{conv}$, $1_S$ | konvexe Hülle; Vektor mit Einsen für die Fahrten in $S$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/lagrange-schranke-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Problem (GAP, Minimierung).** Aufträge (Fahrten) $j = 1, \dots, n$, Maschinen (Fahrzeuge) $i = 1, \dots, m$; Kosten $c_{ij}$, Bedarf $a_{ij}$, Kapazität $b_i$. Gesucht ist $x_{ij} \in \{0,1\}$ mit
        """
    )
    st.markdown(r"**Zuordnung.** Jede Fahrt genau einmal:")
    st.latex(r"\sum_{i} x_{ij} = 1 \quad \text{für alle } j")
    st.markdown(r"**Kapazität.** Jede Maschine im Rahmen ihrer Kapazität:")
    st.latex(r"\sum_{j} a_{ij}\, x_{ij} \le b_i \quad \text{für alle } i")
    st.markdown(r"**Ziel.** Minimiere $\sum_{i,j} c_{ij} x_{ij}$. Das ganzzahlige Optimum heißt $\mathrm{IP}$.")
    st.markdown(r"**Lagrange-Relaxation der Zuordnung.** Mit freien Multiplikatoren $\lambda_j \in \mathbb{R}$ ist die Schranke")
    st.latex(r"L(\lambda) = \sum_j \lambda_j + \sum_i \min_{S \in \mathcal{S}_i} \sum_{j \in S} (c_{ij} - \lambda_j), \qquad \mathcal{S}_i = \Bigl\{ S : \sum_{j \in S} a_{ij} \le b_i \Bigr\}")
    st.markdown(r"Je Maschine ein Rucksack-Problem. $L$ ist konkav und stückweise linear; schwache Dualität: $L(\lambda) \le \mathrm{IP}$ für alle $\lambda$. Das **Dual-Optimum** ist $D^* = \max_\lambda L(\lambda)$.")
    st.markdown(r"**Supergradient und Schritt.** Wählen die Maschinen die Mengen $S_i$, ist $g_j = 1 - |\{ i : j \in S_i \}|$ ein Supergradient (für die konkave Funktion $L$; für $-L$ ein Subgradient, daher der Name Subgradientenverfahren). Der Schritt ist")
    st.latex(r"\lambda^{k+1} = \lambda^k + \alpha_k\, g^k")
    st.markdown(r"**Schrittregeln.** Konstante Schrittweite $\alpha_k = \alpha$; konstante Schrittlänge $\alpha_k \lVert g^k \rVert = h$; $h/k$: Länge $h/(k+1)$; geometrisch: Länge $h r^k$, die Summe aller Längen ist höchstens $h/(1-r)$; Polyak:")
    st.latex(r"\alpha_k = \gamma\, \frac{T - L(\lambda^k)}{\lVert g^k \rVert^2}, \quad 0 < \gamma < 2")
    st.markdown(r"Mit dem Ziel $T = D^*$ sinkt der Abstand zu einem optimalen $\lambda^*$ in jedem Schritt (Beweis über $\lVert \lambda^{k+1} - \lambda^* \rVert^2 \le \lVert \lambda^k - \lambda^* \rVert^2 - \gamma(2-\gamma)(D^* - L(\lambda^k))^2 / \lVert g^k \rVert^2$). Mit $T > D^*$ ist es ein Näherungsverfahren; hier wird $\gamma$ nach $p$ Schritten ohne Verbesserung halbiert.")
    st.markdown(r"**Was das Dual schließt (Geoffrion).** $D^*$ ist der Wert der Relaxation, bei der die Ganzzahligkeit nur für die **nicht relaxierten** Bedingungen (die Kapazitäten) bleibt, die relaxierte Bedingung (Zuordnung) aber stetig gilt: das Minimum über die konvexe Hülle der Mengen, die die nicht relaxierten Bedingungen erfüllen, geschnitten mit den relaxierten Bedingungen:")
    st.latex(r"D^* = \min \Bigl\{ \sum_{i,j} c_{ij} x_{ij} \;:\; x_{i\cdot} \in \operatorname{conv}\bigl\{ 1_S : S \in \mathcal{S}_i \bigr\}, \; \sum_i x_{ij} = 1 \Bigr\}")
    st.markdown(r"Deshalb gilt $\mathrm{LP} \le D^* \le \mathrm{IP}$; der **geschlossene Anteil** ist $(D^* - \mathrm{LP}) / (\mathrm{IP} - \mathrm{LP})$.")
    st.markdown(r"**Spaltengenerierung.** Dieselbe Relaxation als Master-LP über Rucksack-Mengen als Spalten; die Preise der Zuordnungszeilen sind die $\lambda$, das Pricing ist der Rucksack. Eine Runde = eine Auswertung von $L$.")
    st.markdown(r"**Zählregeln.** Anteil der Läufe, die die Schwelle erreichen; Median der Auswertungen nur dieser Läufe; Mittel mit „nie“ = 1000 als zusätzliche, so benannte Regel. Schwellen sind Anteile von $D^*$, nie von $\mathrm{IP}$ oder $\mathrm{LP}$.")
    st.markdown(
        "**Begriff.** „Dual“ meint hier das Lagrange-Dual der Zuordnungsbedingung. Die Demo [lagrange-kkt-demo](https://sebastianhanisch-lagrange-kkt-demo.streamlit.app/) behandelt die Lagrange-Multiplikatoren der KKT-Bedingungen glatter Probleme, nicht die Lagrange-Relaxation; "
        "die Namensgleichheit beruht auf demselben Bild (ein Preis je Nebenbedingung), nicht auf demselben Verfahren."
    )
    st.markdown(
        "**Literatur.** Fisher, M. L. (1981): The Lagrangian relaxation method for solving integer programming problems, Management Science 27 (aus der Literatur, Zusammenfassung gelesen). "
        "Geoffrion, A. M. (1974): Lagrangean relaxation for integer programming, Mathematical Programming Study 2 (aus der Literatur, Zusammenfassung gelesen). "
        "Polyak, B. T. (1969): Minimization of unsmooth functionals, USSR Computational Mathematics and Mathematical Physics 9 (aus der Literatur, Zusammenfassung gelesen). "
        "Die Instanzfamilien Typ C und Typ D sind aus dem Gedächtnis nachgebaut und nicht gegen die OR-Library geprüft."
    )
    st.markdown(
        "**Verwandte Demos (veröffentlicht):** [Kapazitierte Standortplanung](https://sebastianhanisch-kapazitierte-standortplanung-demo.streamlit.app/), "
        "[Untere Schranke für die Tour](https://sebastianhanisch-untere-schranke-tour-demo.streamlit.app/), "
        "[Spaltengenerierung im Mehrgüterfluss](https://sebastianhanisch-mcf-column-generation-demo.streamlit.app/), "
        "[Dualpreise](https://sebastianhanisch-pricing-dualpreise-demo.streamlit.app/), "
        "[Beschränkter Spannbaum](https://sebastianhanisch-constrained-mst-demo.streamlit.app/). Weitere Stücke dieser Reihe: Integralitätseigenschaft, Lagrange-Heuristik, Dual Decomposition."
    )

_fuss()
