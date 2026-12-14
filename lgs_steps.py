"""Schrittregeln des Subgradient-Verfahrens: je Regel eine Funktion (eine Einheit, DEMO-PLAYBOOK 1b).

Der Schritt lautet lam <- lam + alpha · g mit dem Supergradienten g. Zwei Wörter, nie vermischen:
  Schrittweite = alpha (der Faktor vor g), Schrittlänge = alpha · ‖g‖ (die Länge des Schritts).
Die Regeln der Messung legen die LÄNGE fest (konstant, h/k, geometrisch) oder die Weite über einen Zielwert (Polyak); die konstante WEITE gehört zum Handbeispiel."""

KINDS = ("size", "const", "harm", "geom", "polyak")
KIND_NAMES = {"size": "Konstante Schrittweite", "const": "Konstante Schrittlänge", "harm": "h/k (harmonisch)", "geom": "Geometrisch", "polyak": "Polyak"}


def alpha_size(t: float) -> float:
    """Konstante Schrittweite: alpha = t in jedem Schritt."""
    return t


def alpha_const_length(h: float, gnorm: float) -> float:
    """Konstante Schrittlänge h: alpha = h / ‖g‖."""
    return h / gnorm


def alpha_harmonic(h: float, k: int, gnorm: float) -> float:
    """h/k: Länge h/(k+1) im Schritt k (k zählt ab 0), also nicht summierbar, aber gegen 0."""
    return h / (k + 1) / gnorm


def alpha_geometric(h: float, r: float, k: int, gnorm: float) -> float:
    """Geometrisch: Länge h · r^k im Schritt k; die Summe aller Längen ist höchstens h/(1-r)."""
    return h * r ** k / gnorm


def alpha_polyak(target: float, value: float, gamma: float, gnorm2: float) -> float:
    """Polyak: alpha = gamma · (Ziel - L) / ‖g‖², nie negativ. Der Beweis (gamma in (0, 2)) braucht das Dual-Optimum als Ziel."""
    return gamma * max(0.0, target - value) / gnorm2


def halve_gamma(gamma: float, noimp: int, p: int) -> tuple[float, int]:
    """Praxisregel: nach p Schritten ohne neues bestes L wird gamma halbiert (p = 0: nie). Gibt (gamma, Zähler)."""
    if p > 0 and noimp >= p:
        return gamma * 0.5, 0
    return gamma, noimp


def path_length_bound(h: float, r: float) -> float:
    """Obergrenze für die Strecke, die die geometrische Regel insgesamt zurücklegt: h / (1 - r), r < 1."""
    if not 0.0 <= r < 1.0:
        raise ValueError("r muss in [0, 1) liegen")
    return h / (1.0 - r)


def check_rule(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unbekannte Regel {kind!r}")
