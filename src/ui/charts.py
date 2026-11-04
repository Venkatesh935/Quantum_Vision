"""Themed Plotly figures.

Single-series charts use one hue: the top result in solid brand violet, the
rest in the same hue at lower opacity. Text uses text tokens, never the series
colour.
"""

from __future__ import annotations

import plotly.graph_objects as go

from src.results import LabelScore
from src.ui.styles import PALETTE

_FONT = "Inter, system-ui, sans-serif"


def _base_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=56, t=8, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=_FONT, size=13, color=PALETTE["text"]),
        hoverlabel=dict(bgcolor=PALETTE["surface"], bordercolor=PALETTE["border"], font=dict(color=PALETTE["text"])),
        showlegend=False,
    )
    return fig


def top_k_bars(items: list[LabelScore], x_title: str = "Relative match score (softmax over candidates)") -> go.Figure:
    ordered = list(reversed(items))  # Plotly draws bottom-up; best result on top
    n = len(ordered)
    colors = [PALETTE["brand"] if i == n - 1 else "rgba(124, 92, 255, 0.45)" for i in range(n)]
    fig = go.Figure(
        go.Bar(
            x=[it.score for it in ordered],
            y=[it.label for it in ordered],
            orientation="h",
            marker=dict(color=colors, cornerradius=4, line=dict(width=0)),
            text=[f"{it.score:.1%}" for it in ordered],
            textposition="outside",
            textfont=dict(color=PALETTE["text"], family="JetBrains Mono, monospace", size=12),
            cliponaxis=False,
            customdata=[[it.cosine] for it in ordered],
            hovertemplate="<b>%{y}</b><br>" + x_title.split(" (")[0] + " %{x:.1%}"
            + ("<br>Cosine similarity %{customdata[0]:.3f}" if any(it.cosine for it in ordered) else "")
            + "<extra></extra>",
        )
    )
    fig.update_xaxes(
        range=[0, 1],
        tickformat=".0%",
        title=dict(text=x_title, font=dict(size=12, color=PALETTE["muted"])),
        gridcolor=PALETTE["border"],
        zeroline=False,
        tickfont=dict(color=PALETTE["muted"]),
    )
    fig.update_yaxes(tickfont=dict(color=PALETTE["text"]), automargin=True)
    fig.update_traces(width=0.6)
    return _base_layout(fig, height=60 + 40 * n)


# ====================================================================== evaluation charts
# Two-series charts use brand violet and cyan, always with a legend. One axis per chart.

_SERIES = (PALETTE["brand"], PALETTE["cyan"])


def _axes(fig: go.Figure, x_title: str, y_title: str, x_pct: bool = True, y_pct: bool = True) -> None:
    common = dict(gridcolor=PALETTE["border"], zeroline=False, tickfont=dict(color=PALETTE["muted"]))
    fig.update_xaxes(title=dict(text=x_title, font=dict(size=12, color=PALETTE["muted"])),
                     tickformat=".0%" if x_pct else None, **common)
    fig.update_yaxes(title=dict(text=y_title, font=dict(size=12, color=PALETTE["muted"])),
                     tickformat=".0%" if y_pct else None, **common)


def _legend(fig: go.Figure) -> None:
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, x=0, font=dict(color=PALETTE["text"])))


def reliability_diagram(uncalibrated: list[dict], calibrated: list[dict]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                             line=dict(color=PALETTE["muted"], width=1, dash="dot"), hoverinfo="skip"))
    for (name, bins), color in zip((("Before (T = 1)", uncalibrated), ("After temperature scaling", calibrated)), _SERIES):
        pts = [b for b in bins if b["count"]]
        fig.add_trace(go.Scatter(
            x=[b["confidence"] for b in pts], y=[b["accuracy"] for b in pts], mode="lines+markers", name=name,
            line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(width=2, color=PALETTE["bg"])),
            customdata=[[b["count"]] for b in pts],
            hovertemplate="Confidence %{x:.1%}<br>Accuracy %{y:.1%}<br>%{customdata[0]} images<extra>" + name + "</extra>",
        ))
    _axes(fig, "Mean confidence in bin", "Accuracy in bin")
    fig.update_xaxes(range=[0, 1.02])
    fig.update_yaxes(range=[0, 1.02])
    _legend(fig)
    return _base_layout(fig, 360).update_layout(showlegend=True, margin=dict(l=8, r=16, t=40, b=40))


def risk_coverage_chart(rows: list[dict], chosen_coverage: float, chosen_accuracy: float) -> go.Figure:
    pts = [r for r in rows if r["accuracy_on_accepted"] is not None]
    fig = go.Figure(go.Scatter(
        x=[r["coverage"] for r in pts], y=[r["accuracy_on_accepted"] for r in pts], mode="lines+markers",
        name="Confidence threshold sweep", line=dict(color=_SERIES[0], width=2),
        marker=dict(size=8, color=_SERIES[0], line=dict(width=2, color=PALETTE["bg"])),
        customdata=[[r["threshold"]] for r in pts],
        hovertemplate="Threshold %{customdata[0]:.2f}<br>Coverage %{x:.1%}<br>Accuracy %{y:.2%}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=[chosen_coverage], y=[chosen_accuracy], mode="markers+text", name="Operating point used by the app",
        marker=dict(size=12, color=_SERIES[1], symbol="diamond", line=dict(width=2, color=PALETTE["bg"])),
        text=["app"], textposition="bottom left", textfont=dict(color=PALETTE["text"]),
        hovertemplate="App thresholds<br>Coverage %{x:.1%}<br>Accuracy %{y:.2%}<extra></extra>",
    ))
    _axes(fig, "Coverage (share of test images accepted)", "Accuracy on accepted images")
    _legend(fig)
    return _base_layout(fig, 340).update_layout(showlegend=True, margin=dict(l=8, r=16, t=40, b=40))


def confusion_heatmap(matrix: list[list[int]], names: list[str]) -> go.Figure:
    """Row-normalised (each row sums to 1 = recall view). One hue, light = more."""
    import numpy as np

    m = np.asarray(matrix, dtype=float)
    norm = m / np.clip(m.sum(axis=1, keepdims=True), 1, None)
    ids = [str(i) for i in range(len(names))]
    fig = go.Figure(go.Heatmap(
        z=norm, x=ids, y=ids, zmin=0, zmax=1,
        colorscale=[[0, PALETTE["surface"]], [0.15, "#3B2E7E"], [1, "#C4B5FD"]],
        customdata=[[[names[r], names[c], int(m[r, c])] for c in range(len(names))] for r in range(len(names))],
        hovertemplate="True: %{customdata[0]}<br>Predicted: %{customdata[1]}<br>%{customdata[2]} images "
                      "(%{z:.1%} of the row)<extra></extra>",
        colorbar=dict(tickformat=".0%", tickfont=dict(color=PALETTE["muted"]), outlinewidth=0),
        xgap=1, ygap=1,
    ))
    fig.update_yaxes(autorange="reversed", title=dict(text="True class id", font=dict(size=12, color=PALETTE["muted"])),
                     tickfont=dict(size=9, color=PALETTE["muted"]))
    fig.update_xaxes(title=dict(text="Predicted class id", font=dict(size=12, color=PALETTE["muted"])),
                     tickfont=dict(size=9, color=PALETTE["muted"]))
    return _base_layout(fig, 560).update_layout(margin=dict(l=8, r=8, t=8, b=40))


def measurement_bars(values: list[float]) -> go.Figure:
    """⟨Z_i⟩ per qubit on a fixed [-1, 1] axis (zero = maximally uncertain qubit)."""
    labels = [f"q{i}" for i in range(len(values))]
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker=dict(color=PALETTE["cyan"], cornerradius=4), width=0.55,
        text=[f"{v:+.3f}" for v in values], textposition="outside", cliponaxis=False,
        textfont=dict(color=PALETTE["text"], family="JetBrains Mono, monospace", size=12),
        hovertemplate="%{x}: ⟨Z⟩ = %{y:+.4f}<extra></extra>",
    ))
    fig.add_hline(y=0, line=dict(color=PALETTE["muted"], width=1))
    _axes(fig, "Qubit", "Expectation value ⟨Z⟩", x_pct=False, y_pct=False)
    fig.update_yaxes(range=[-1.15, 1.15])
    return _base_layout(fig, 260).update_layout(margin=dict(l=8, r=16, t=16, b=40))


def ablation_chart(models: list[dict], x_key: str, x_title: str, metric: str = "test_acc") -> go.Figure:
    """Mean ± std (over seeds) of a metric across one ablation axis, hybrid vs classical where both exist."""
    fig = go.Figure()
    for kind, name, color in (("hybrid", "Hybrid (quantum layer)", _SERIES[0]),
                              ("classical_matched", "Classical, parameter-matched", _SERIES[1])):
        pts = sorted((m for m in models if m["kind"] == kind), key=lambda m: m[x_key])
        if not pts:
            continue
        fig.add_trace(go.Scatter(
            x=[str(m[x_key]) for m in pts], y=[m[metric]["mean"] for m in pts], name=name, mode="lines+markers",
            error_y=dict(type="data", array=[m[metric]["std"] for m in pts], color=color, thickness=1.5, width=6),
            line=dict(color=color, width=2), marker=dict(size=9, color=color, line=dict(width=2, color=PALETTE["bg"])),
            customdata=[[m[metric]["std"], len(m["seeds"])] for m in pts],
            hovertemplate=x_title + " %{x}<br>%{y:.2%} ± %{customdata[0]:.2%} (n = %{customdata[1]} seeds)<extra>" + name + "</extra>",
        ))
    _axes(fig, x_title, "Test accuracy (mean ± std)", x_pct=False, y_pct=True)
    fig.update_xaxes(type="category")
    _legend(fig)
    return _base_layout(fig, 300).update_layout(showlegend=True, margin=dict(l=8, r=16, t=40, b=40))


def cost_chart(rows: list[dict]) -> go.Figure:
    """Median training-step time vs qubits (log scale), hybrid vs classical twin, with IQR as error bars."""
    fig = go.Figure()
    for kind, name, color in (("hybrid", "Hybrid (simulated circuit)", _SERIES[0]),
                              ("classical_matched", "Classical, parameter-matched", _SERIES[1])):
        pts = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["n_qubits"])
        med = [r["train_step_batch64"]["median_ms"] for r in pts]
        lo = [m - r["train_step_batch64"]["iqr_ms"][0] for m, r in zip(med, pts)]
        hi = [r["train_step_batch64"]["iqr_ms"][1] - m for m, r in zip(med, pts)]
        fig.add_trace(go.Scatter(
            x=[str(r["n_qubits"]) for r in pts], y=med, name=name, mode="lines+markers",
            error_y=dict(type="data", array=hi, arrayminus=lo, color=color, thickness=1.5, width=6),
            line=dict(color=color, width=2), marker=dict(size=9, color=color, line=dict(width=2, color=PALETTE["bg"])),
            customdata=[[r["state_vector_size"]] for r in pts],
            hovertemplate="%{x} qubits (state vector %{customdata[0]})<br>%{y:.1f} ms per training step<extra>" + name + "</extra>",
        ))
    _axes(fig, "Qubits", "Training step, batch 64 (ms, log scale)", x_pct=False, y_pct=False)
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="log")
    _legend(fig)
    return _base_layout(fig, 300).update_layout(showlegend=True, margin=dict(l=8, r=16, t=40, b=40))


def history_chart(history: list[dict], metric: str) -> go.Figure:
    """metric: 'loss' or 'acc'. Train and validation curves on one axis."""
    fig = go.Figure()
    for (key, name), color in zip(((f"train_{metric}", "Train"), (f"val_{metric}", "Validation")), _SERIES):
        fig.add_trace(go.Scatter(
            x=[h["epoch"] for h in history], y=[h[key] for h in history], mode="lines+markers", name=name,
            line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(width=2, color=PALETTE["bg"])),
            hovertemplate="Epoch %{x}<br>" + name + (" %{y:.2%}" if metric == "acc" else " %{y:.4f}") + "<extra></extra>",
        ))
    _axes(fig, "Epoch", "Accuracy" if metric == "acc" else "Cross-entropy loss", x_pct=False, y_pct=metric == "acc")
    _legend(fig)
    return _base_layout(fig, 300).update_layout(showlegend=True, margin=dict(l=8, r=16, t=40, b=40))
