"""Konstanten: Regler-Grenzen, feste Annahmen, Regelnamen, Farben und Presets.

Alle Daten der Demo sind erfunden (Fahrten auf Fahrzeuge; Aufträge auf Maschinen). Kein Datensatz stammt aus einer Quelle."""

# --- Familie der Instanzen (verallgemeinerte Zuordnung, Minimierung) ---------------------------------------------------------------------------
M_MASCHINEN = 3                       # Maschinen (Fahrzeuge): fest; die Messungen laufen mit m = 3
N_MIN, N_MAX, DEFAULT_N = 6, 14, 12   # Aufträge (Fahrten); bis 14 ist die Aufzählung aller Rucksack-Mengen (Prüfer) billig: 3 · 2^14 Mengen
KAPPA_MIN, KAPPA_MAX, DEFAULT_KAPPA = 80, 130, 100   # Kapazität in % der mittleren Last (größer = lockerer), Schritt 5; bei 80 % sind einzelne Instanzen unzulässig
KAPPA_STEP = 5
SEED_MAX, DEFAULT_SEED = 9_999_999, 4300001   # die Seeds der gespeicherten Messinstanzen (ab 4 300 001) müssen im Regler stehen
TYPEN = ("Handbeispiel", "Typ C", "Typ D")   # Auswahl der Instanzfamilie; das Handbeispiel hat 6 Fahrten und eigene Zahlen
TYP_C_BEDARF, TYP_C_KOSTEN = (5, 25), (10, 50)
TYP_D_BEDARF, TYP_D_STOER = (1, 100), 10   # Typ D: Kosten = 111 - Bedarf + U{-10, ..., 10}

# --- Messprotokoll (Erzeuger tools/lgs_make_tables.py; Werte hier nur zum Anzeigen und für Tests) ----------------------------------------------
BUDGET = 1000                  # Auswertungen je Lauf; "nie" heißt: Schwelle nicht innerhalb des Budgets erreicht
LEVELS = (0.95, 0.99, 0.999, 0.9999)
LEVEL_TEXT = {0.95: "95 %", 0.99: "99 %", 0.999: "99,9 %", 0.9999: "99,99 %"}
NIE_ZAEHLT = 1000              # Ersatzwert für "nie" nur beim Mittel (Zählregel Mittel)
N_MESS, M_MESS = 12, 3         # Aufträge und Maschinen der Messinstanzen
ZELLEN = (("Typ C", 90), ("Typ C", 110), ("Typ D", 90), ("Typ D", 110))   # Typ und Kapazität in % der mittleren Last
SEED_ABSTIMMEN = 4_100_000     # Rolle 1: Abstimmen (getrennt von den Messinstanzen)
SEED_MESSEN = 4_300_000        # Rolle 2: Messen
PRO_ZELLE_ABSTIMMEN, PRO_ZELLE_MESSEN = 10, 50
TABLES_FILE = "data/lgs_tables.json"

# --- Regeln -------------------------------------------------------------------------------------------------------------------------------------
REGELN = ("Konstante Schrittweite", "Konstante Schrittlänge", "h/k (harmonisch)", "Geometrisch", "Polyak")
DEFAULT_REGEL = "Konstante Schrittweite"
ZIELE = ("Bezugswert D* (nur zum Vergleich)", "Ganzzahliges Optimum", "Zu klein (0,9 · D*)")
STARTS = ("λ = 0", "λ_j = min_i c_ij")
DEFAULT_TYP = "Handbeispiel"
STEPS_MIN, STEPS_MAX, DEFAULT_STEPS = 5, 1000, 8
H_MIN, H_MAX, DEFAULT_H = 0.01, 5000.0, 4.0
R_MIN, R_MAX, DEFAULT_R = 0.50, 0.995, 0.90
GAMMA_MIN, GAMMA_MAX, DEFAULT_GAMMA = 0.1, 1.9, 1.0
P_MIN, P_MAX, DEFAULT_P = 0, 100, 0       # Polyak: nach p Schritten ohne Verbesserung wird γ halbiert (0 = nie)

# Messregeln der Tabellen (Schlüssel im JSON): Reihenfolge der Spalten
MESS_REGELN = ("const", "harm", "geom", "pol_dstar", "pol_ip")
MESS_NAMEN = {
    "const": "Konstante Schrittlänge",
    "harm": "h/k",
    "geom": "Geometrisch",
    "pol_dstar": "Polyak (Ziel D*, Bezugswert)",
    "pol_ip": "Polyak (Ziel ganzzahliges Optimum, γ halbiert)",
    "dw": "Spaltengenerierung",
}
STARTS_MESS = ("standard", "minc")
START_TEXT = {"standard": "Standardstart (Subgradient λ = 0, Spaltengenerierung Big-M)", "minc": "Start λ_j = min_i c_ij (alle Verfahren)"}

COLOR_L = "#4c78a8"
COLOR_BEST = "#2F6B65"
COLOR_DSTAR = "#b45f06"
COLOR_LP = "#7f7f7f"
COLOR_IP = "#a61e4d"
COLOR_OTHER = "rgba(150,150,150,0.55)"


# --- Presets (Werte der Seitenleiste; tests/test_presets.py prüft, dass jedes zeigt, was sein Name sagt) -------------------------------------
# Schlüssel wie PRESET_KEYS in lgs_presets.py. Seeds und Längen stammen aus der Messung: Seeds der Messinstanzen (data/lgs_tables.json), h = a · Skala der Instanz.
_BASIS = {"typ": "Handbeispiel", "kappa": 100, "n": 12, "seed": 4300001, "regel": "Konstante Schrittweite", "h": 4.0, "r": 0.9, "gamma": 1.0, "p": 0,
          "ziel": ZIELE[0], "start": STARTS[0], "steps": 8}
PRESETS = {
    "Handbeispiel (6 Fahrten)": dict(_BASIS),
    "Typ C, knapp: das Dual trifft das Optimum": dict(_BASIS, typ="Typ C", kappa=90, regel="h/k (harmonisch)", h=91.702, steps=80),
    "Typ D, knapp: eine Lücke bleibt": dict(_BASIS, typ="Typ D", kappa=90, seed=4302032, regel="Geometrisch", h=220.355, r=0.9, steps=200),
    "Falle: feste Schrittlänge": dict(_BASIS, typ="Typ D", kappa=110, seed=4303001, regel="Konstante Schrittlänge", h=4.394, steps=1000),
    "Falle: Abstimmung auf eine Schwelle": dict(_BASIS, typ="Typ C", kappa=90, seed=4300031, regel="Geometrisch", h=106.329, r=0.9, steps=1000),
}
PRESET_HELP = {
    "Handbeispiel (6 Fahrten)": "Sechs erfundene Fahrten auf drei Fahrzeuge, Schrittweite 4: Auswertung 3 senkt die Schranke von 15 auf 14, obwohl der Schritt entlang des Supergradienten ging.",
    "Typ C, knapp: das Dual trifft das Optimum": "Eine erfundene Instanz (Typ C, Kapazität 90 %), auf der das Dual-Optimum dem ganzzahligen Optimum gleicht; h/k erreicht es.",
    "Typ D, knapp: eine Lücke bleibt": "Eine erfundene Instanz (Typ D, Kapazität 90 %), auf der das Dual-Optimum unter dem ganzzahligen Optimum bleibt; die Schranke steigt auf D*, nicht darüber.",
    "Falle: feste Schrittlänge": "Konstante Schrittlänge, auf 99 % abgestimmt: Sie erreicht 99 % von D*, aber auf dieser Instanz nie 99,9 %. Mit Experiment 3 und 1 vergleichen.",
    "Falle: Abstimmung auf eine Schwelle": "Geometrisch, auf 99 % abgestimmt (a = 1, r = 0,9): erreicht auf dieser Instanz 99,9 % nie; die auf 99,9 % abgestimmte Fassung (a = 0,5, r = 0,95) schon (Tabelle in Experiment 1).",
}
