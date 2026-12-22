"""Centralized Plotly styling so every chart shares one visual language."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from dashboard.theme.tokens import FONT_SANS, Palette

# Shared Plotly config: no logo, no editing, trimmed mode bar.
PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "select2d",
        "lasso2d",
        "autoScale2d",
        "toggleSpikelines",
        "hoverCompareCartesian",
        "hoverClosestCartesian",
    ],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


def base_layout(p: Palette, *, height: int = 320, legend: bool = True) -> dict[str, Any]:
    axis = {
        "showgrid": True,
        "gridcolor": p.grid,
        "zeroline": False,
        "linecolor": p.border,
        "tickcolor": p.border,
        "tickfont": {"color": p.text_muted, "size": 11},
        "title": {"font": {"color": p.text_muted, "size": 11}},
        "automargin": True,
    }
    return {
        "height": height,
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": FONT_SANS, "color": p.text, "size": 12},
        "colorway": list(p.series),
        "margin": {"l": 8, "r": 8, "t": 28 if legend else 12, "b": 8},
        "xaxis": dict(axis),
        "yaxis": dict(axis),
        "hovermode": "x unified",
        "hoverlabel": {
            "bgcolor": p.elevated,
            "bordercolor": p.border_strong,
            "font": {"family": FONT_SANS, "color": p.text, "size": 12},
        },
        "showlegend": legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.0,
            "xanchor": "left",
            "x": 0,
            "font": {"color": p.text_muted, "size": 11},
            "bgcolor": "rgba(0,0,0,0)",
        },
    }


def apply_theme(fig: go.Figure, p: Palette, *, height: int = 320, legend: bool = True) -> go.Figure:
    """Apply the shared layout. Call last, then override chart-specific settings."""
    fig.update_layout(**base_layout(p, height=height, legend=legend))
    fig.update_polars(
        bgcolor="rgba(0,0,0,0)",
        radialaxis={
            "gridcolor": p.grid,
            "linecolor": p.border,
            "tickfont": {"color": p.text_muted},
        },
        angularaxis={
            "gridcolor": p.grid,
            "linecolor": p.border,
            "tickfont": {"color": p.text_muted},
            "direction": "clockwise",
            "rotation": 90,
        },
    )
    return fig


def sequential_scale(p: Palette) -> list[list[Any]]:
    return [[0.0, p.surface], [0.5, p.accent_2], [1.0, p.accent]]


def diverging_scale(p: Palette) -> list[list[Any]]:
    return [[0.0, p.critical], [0.5, p.elevated], [1.0, p.accent]]
