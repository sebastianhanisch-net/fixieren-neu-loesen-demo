"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.
Beschriftungen als Text, Zahlen mit Dezimalkomma (`fnl_evaluation.de`)."""

from __future__ import annotations

import math

import plotly.graph_objects as go

import fnl_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
                      legend=dict(orientation="h", y=-0.25))
    return lock_axes(fig)


def build_knapsack(case):
    """Die 12 Gegenstände nach Gewinn je Gewicht: festgehalten auf 1, festgehalten auf 0 (LP und Inkumbent stimmen überein) oder frei;
    ein dunkler Rand markiert die Gegenstände der (nächsten) Optimallösung."""
    opt_mask = case.opt_masks[0] if case.opt_masks else 0
    # nächste Optimallösung (kleinster Abstand zum Inkumbenten), nicht die erste
    inv = sum(1 << j for j in range(len(case.p)) if case.inc_x[j])
    opt_mask = min(case.opt_masks, key=lambda m: bin(m ^ inv).count("1"))
    fixed = set(case.fixed)
    groups = {"festgehalten, im Rucksack": [], "festgehalten, draußen": [], "frei (LP und Inkumbent weichen ab)": []}
    for j in range(len(case.p)):
        if j in fixed:
            groups["festgehalten, im Rucksack" if case.inc_x[j] else "festgehalten, draußen"].append(j)
        else:
            groups["frei (LP und Inkumbent weichen ab)"].append(j)
    colors = {"festgehalten, im Rucksack": C.COLOR_FIX_IN, "festgehalten, draußen": C.COLOR_FIX_OUT, "frei (LP und Inkumbent weichen ab)": C.COLOR_FREE}
    fig = go.Figure()
    for label, idx in groups.items():
        fig.add_trace(go.Bar(
            x=[f"G{j + 1}" for j in idx], y=[float(case.p[j] / case.w[j]) for j in idx], name=label, marker_color=colors[label],
            marker_line_color=["#111" if (opt_mask >> j) & 1 else "rgba(0,0,0,0)" for j in idx], marker_line_width=[3 if (opt_mask >> j) & 1 else 0 for j in idx],
            customdata=[[int(case.p[j]), int(case.w[j])] for j in idx], hovertemplate="%{x}: Gewinn %{customdata[0]}, Gewicht %{customdata[1]}<extra></extra>"))
    fig.update_xaxes(categoryorder="array", categoryarray=[f"G{j + 1}" for j in range(len(case.p))])
    fig.update_yaxes(title_text="Gewinn je Gewicht")
    fig.update_layout(barmode="stack")
    return _base(fig)


def build_diff_bars(names, diffs, selected=None, title_y="Differenz der Lücke (Prozentpunkte); negativ: Fixieren besser"):
    """Eine Säule je Instanz (Differenz des Fixierens zum Löser allein); die gewählte Instanz ist hervorgehoben."""
    labels = [n.split("-s")[-1] for n in names]
    colors = [C.COLOR_SELECTED if n == selected else (C.COLOR_BETTER if d < 0 else C.COLOR_WORSE) for n, d in zip(names, diffs)]
    fig = go.Figure(go.Bar(x=[f"s{lbl}" for lbl in labels], y=diffs, marker_color=colors, hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
    fig.add_hline(y=0, line_width=1, line_color="rgba(120,120,120,0.8)")
    fig.update_xaxes(title_text="Zufalls-Seed der Instanz", type="category")
    fig.update_yaxes(title_text=title_y)
    return _base(fig, legend=False)


def build_pfree(n: int, d: int, qs, log10p, q_marked=None):
    """log10 des Anteils zufälliger Mengen, die die Optimallösung frei lassen, über der Zahl festgehaltener Binärer q (Formel, Linie)."""
    ys = [(-14.0 if v == -math.inf else max(v, -14.0)) for v in log10p]
    fig = go.Figure(go.Scatter(x=list(qs), y=ys, mode="lines", line=dict(color=C.COLOR_LINE, width=3), name="Zufall: C(n−d, q)/C(n, q)",
                               hovertemplate="q = %{x}: 10^%{y:.1f}<extra></extra>"))
    if q_marked is not None:
        mv = log10p[list(qs).index(q_marked)] if q_marked in list(qs) else None
        if mv is not None:
            fig.add_trace(go.Scatter(x=[q_marked], y=[max(mv, -14.0) if mv != -math.inf else -14.0], mode="markers", marker=dict(size=12, color=C.COLOR_SELECTED),
                                     name="gewähltes q", hovertemplate="q = %{x}<extra></extra>"))
    fig.update_xaxes(title_text=f"festgehaltene Binäre q (von n = {n}; Abstand d = {d})")
    fig.update_yaxes(title_text="log10 des Anteils (unten abgeschnitten bei −14)", range=[-14.5, 0.5])
    return _base(fig)


def build_sample_dots(names, better_flags, in_sample):
    """Alle Instanzen einer Familie als Punkte: gefüllt, wenn die Instanz in der gezogenen Teilmenge liegt; Farbe: Fixieren besser oder nicht."""
    xs = [n.split("-s")[-1] for n in names]
    fig = go.Figure()
    for flag, label, color in ((True, "Fixieren besser", C.COLOR_BETTER), (False, "gleich oder schlechter", C.COLOR_WORSE)):
        idx = [i for i, b in enumerate(better_flags) if b == flag]
        fig.add_trace(go.Scatter(
            x=[f"s{xs[i]}" for i in idx], y=[1] * len(idx), mode="markers", name=label,
            marker=dict(size=[26 if in_sample[i] else 12 for i in idx], color=color, symbol="circle",
                        line=dict(width=[3 if in_sample[i] else 0 for i in idx], color="#111")),
            hovertemplate="%{x}<extra></extra>"))
    fig.update_xaxes(type="category", title_text="Zufalls-Seed der Instanz (große Punkte: gezogen)")
    fig.update_yaxes(visible=False, range=[0.5, 1.5])
    return _base(fig, height=190)


def build_lb_curves(ks, closed_by_inst, selected=None, k_marked=None):
    """Anteil der Lücke, den das Teil-MIP schließt, über dem Radius k, je Instanz eine Linie."""
    fig = go.Figure()
    for inst, vals in closed_by_inst.items():
        xs = [k for k, v in zip(ks, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=inst, line=dict(width=4 if inst == selected else 1.5, color=C.COLOR_SELECTED if inst == selected else None),
                                 opacity=1.0 if inst == selected else 0.55, hovertemplate=inst + ", k = %{x}: %{y:.0f} %<extra></extra>"))
    if k_marked is not None:
        fig.add_vline(x=k_marked, line_width=1, line_dash="dot", line_color="rgba(120,120,120,0.9)")
    fig.update_xaxes(title_text="Radius k (Hamming-Abstand der Binären)", type="log")
    fig.update_yaxes(title_text="Lücke geschlossen (%)", range=[-5, 105])
    return _base(fig, height=360)


def build_fo_bars(names, diffs):
    """Differenz je Instanz (Prozent des Zielwerts) von Fix-and-Optimize zum Löser allein; negativ: besser."""
    labels = [f"s{n.split('-s')[-1]}" for n in names]
    fig = go.Figure(go.Bar(x=labels, y=diffs, marker_color=[C.COLOR_BETTER if d < -1e-9 else (C.COLOR_WORSE if d > 1e-9 else C.COLOR_OTHER) for d in diffs],
                           hovertemplate="%{x}: %{y:.4f} %<extra></extra>"))
    fig.add_hline(y=0, line_width=1, line_color="rgba(120,120,120,0.8)")
    fig.update_xaxes(type="category", title_text="Zufalls-Seed der Instanz")
    fig.update_yaxes(title_text="Differenz in % des Zielwerts (negativ: besser)")
    return _base(fig, legend=False)
