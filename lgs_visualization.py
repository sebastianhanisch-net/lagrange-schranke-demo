"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import lgs_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_steps(values, lp, dstar, ip, thresholds=True):
    """L je Auswertung und laufendes Maximum; waagerecht LP-Schranke, D*, ganzzahliges Optimum und die Schwellen 95 / 99 / 99,9 % von D*."""
    values = np.asarray(values, dtype=float)
    xs = list(range(1, len(values) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=values, mode="lines+markers" if len(xs) <= 60 else "lines", name="L(λ) je Auswertung", line=dict(color=C.COLOR_L, width=2),
                             hovertemplate="Auswertung %{x}: L = %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=np.maximum.accumulate(values), mode="lines", name="laufendes Maximum", line=dict(color=C.COLOR_BEST, width=3),
                             hovertemplate="Auswertung %{x}: bestes L = %{y:.2f}<extra></extra>"))
    for name, y, color, dash in (("ganzzahliges Optimum IP", ip, C.COLOR_IP, "dash"), ("Dual-Optimum D*", dstar, C.COLOR_DSTAR, "solid"), ("LP-Schranke", lp, C.COLOR_LP, "dash")):
        if y is not None:
            fig.add_hline(y=y, line=dict(color=color, dash=dash, width=1.5), annotation_text=f"{name} {y:.2f}", annotation_position="top left")
    if thresholds and dstar:
        for lv in (0.95, 0.99, 0.999):
            fig.add_hline(y=lv * dstar, line=dict(color="rgba(180,95,6,0.35)", dash="dot", width=1))
    fig.update_xaxes(title_text="Auswertung von L (Schritt)")
    fig.update_yaxes(title_text="Schranke L")
    return _base(fig, 380)


def build_medians(st: dict, rules, selected_levels=C.LEVELS):
    """Median der Auswertungen bis zur Schwelle (nur erreichende Läufe, logarithmische Achse) je Regel; die Größe der Punkte zeigt den Anteil der erreichenden Läufe."""
    fig = go.Figure()
    xs = [C.LEVEL_TEXT[lv] for lv in selected_levels]
    for rule in rules:
        ys = [st[rule][lv]["median_reached"] for lv in selected_levels]
        shares = [st[rule][lv]["share"] for lv in selected_levels]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=C.MESS_NAMEN[rule], marker=dict(size=[6 + 14 * (s if s == s else 0) for s in shares]),
                                 customdata=[[100 * s if s == s else 0] for s in shares],
                                 hovertemplate=C.MESS_NAMEN[rule] + ": Median %{y}<br>Anteil der Läufe, die die Schwelle erreichen: %{customdata[0]:.1f} %<extra></extra>"))
    fig.update_yaxes(title_text="Median der Auswertungen (log)", type="log")
    fig.update_xaxes(title_text="Schwelle (Anteil von D*)", type="category")
    return _base(fig, 380)


def build_trap(rows: dict, level_text="99,9 %"):
    """Anteil der Läufe, die die Schwelle erreichen: Abstimmung auf 99 % gegen Abstimmung auf 99,9 % je Regel."""
    names = [C.MESS_NAMEN[r] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=names, y=[100 * t["on99"]["share"] for t in rows.values()], name="auf 99 % abgestimmt", marker_color="#4c78a8",
                         hovertemplate="%{x}: %{y:.1f} %<extra>auf 99 %</extra>"))
    fig.add_trace(go.Bar(x=names, y=[100 * t["on999"]["share"] for t in rows.values()], name="auf 99,9 % abgestimmt", marker_color="#f58518",
                         hovertemplate="%{x}: %{y:.1f} %<extra>auf 99,9 %</extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=f"Läufe, die {level_text} erreichen (%)", range=[0, 105])
    fig.update_xaxes(tickangle=-20)
    return _base(fig, 380)


def build_dw(st: dict, rules, level):
    """Median der Auswertungen bis zu einer Schwelle: Spaltengenerierung neben den Regeln."""
    cols = list(rules) + ["dw"]
    fig = go.Figure(go.Bar(x=[C.MESS_NAMEN[c] for c in cols], y=[st[c][level]["median_reached"] for c in cols],
                           marker_color=[C.COLOR_OTHER] * len(rules) + [C.COLOR_BEST],
                           hovertemplate="%{x}: Median %{y}<extra></extra>"))
    fig.update_yaxes(title_text="Median der Auswertungen (Runden)")
    fig.update_xaxes(tickangle=-20)
    return _base(fig, 340)


def build_geom(values, bound, max_dist, dstar):
    """Geometrische Regel: bestes L je Auswertung gegen D*."""
    values = np.asarray(values, dtype=float)
    xs = list(range(1, len(values) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=np.maximum.accumulate(values), mode="lines", name="laufendes Maximum von L", line=dict(color=C.COLOR_BEST, width=3)))
    fig.add_hline(y=dstar, line=dict(color=C.COLOR_DSTAR, width=1.5), annotation_text=f"D* {dstar:.2f}", annotation_position="bottom right")
    fig.update_xaxes(title_text="Auswertung von L")
    fig.update_yaxes(title_text="bestes L")
    return _base(fig, 320)


def tuned_label(par: dict) -> str:
    """Parameter einer abgestimmten Regel als Text (a = Länge in Einheiten der Skala der Instanz)."""
    return ", ".join(f"{k} = {str(v).replace('.', ',')}" for k, v in par.items())
