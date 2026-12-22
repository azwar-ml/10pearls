"""Shared Plotly chart builders. Views compose these or build on ``apply_theme``."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from dashboard.services.contracts import Output, OutputSeries, SeriesPoint
from dashboard.theme.plotly_theme import PLOTLY_CONFIG, apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette
from dashboard.utils.formatting import OUTPUT_META
from dashboard.utils.timezones import local_hover, local_series, zone

BAR_OUTPUTS = {Output.PRECIPITATION, Output.RAIN_PROBABILITY}


def render(fig: go.Figure, *, key: str | None = None) -> None:
    """Render with the shared config. Always use this instead of st.plotly_chart directly."""
    st.plotly_chart(fig, config=PLOTLY_CONFIG, key=key, width="stretch")


def _xy(
    points: Sequence[SeriesPoint], tz: str
) -> tuple[list[datetime], list[float | None], list[str]]:
    ats = [pt.at for pt in points]
    return local_series(ats, tz), [pt.value for pt in points], local_hover(ats, tz)


def tz_abbr(at: datetime | None, tz: str) -> str:
    if at is None:
        return tz
    return at.astimezone(zone(tz)).tzname() or tz


def forecast_figure(
    series: OutputSeries,
    tz: str,
    p: Palette,
    *,
    origin: datetime | None = None,
    height: int = CHART_HEIGHT["default"],
    forecast_label: str = "Forecast",
) -> go.Figure:
    """Observed history (solid) + forecast (dashed or hatched bars) + origin marker.

    Confidence bands are drawn only when the series carries genuine bounds.
    """
    meta = OUTPUT_META[series.output]
    unit = meta["unit"]
    fig = go.Figure()
    hx, hy, hh = _xy(series.history, tz)
    fx, fy, fh = _xy(series.forecast, tz)
    as_bar = series.output in BAR_OUTPUTS
    dec = meta["decimals"]

    if series.has_uncertainty:
        lower = [pt.lower for pt in series.forecast]
        upper = [pt.upper for pt in series.forecast]
        fig.add_trace(
            go.Scatter(
                x=fx, y=upper, mode="lines", line={"width": 0}, hoverinfo="skip", showlegend=False
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fx,
                y=lower,
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor=p.accent_soft,
                name="Prediction interval",
                hoverinfo="skip",
            )
        )
    if hx:
        if as_bar:
            fig.add_trace(
                go.Bar(
                    x=hx,
                    y=hy,
                    name="Observed",
                    marker_color=p.observed,
                    customdata=hh,
                    hovertemplate=f"%{{customdata}}<br>%{{y:.{dec}f}} {unit}"
                    "<extra>Observed</extra>",
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=hx,
                    y=hy,
                    mode="lines",
                    name="Observed",
                    line={"color": p.observed, "width": 2},
                    customdata=hh,
                    hovertemplate=f"%{{customdata}}<br>%{{y:.{dec}f}} {unit}"
                    "<extra>Observed</extra>",
                )
            )
    if fx:
        if as_bar:
            fig.add_trace(
                go.Bar(
                    x=fx,
                    y=fy,
                    name=forecast_label,
                    marker={
                        "color": p.forecast,
                        "opacity": 0.85,
                        "pattern": {
                            "shape": "/",
                            "fgcolor": p.background,
                            "size": 6,
                            "solidity": 0.25,
                        },
                    },
                    customdata=fh,
                    hovertemplate=f"%{{customdata}}<br>%{{y:.{dec}f}} {unit}"
                    f"<extra>{forecast_label}</extra>",
                )
            )
        else:
            # Connect the forecast to the last observed point for visual continuity.
            cx, cy, ch = list(fx), list(fy), list(fh)
            if hx and hy[-1] is not None:
                cx, cy, ch = [hx[-1], *cx], [hy[-1], *cy], [hh[-1], *ch]
            fig.add_trace(
                go.Scatter(
                    x=cx,
                    y=cy,
                    mode="lines+markers",
                    name=forecast_label,
                    line={"color": p.forecast, "width": 2, "dash": "dash"},
                    marker={"size": 4},
                    customdata=ch,
                    hovertemplate=f"%{{customdata}}<br>%{{y:.{dec}f}} {unit}"
                    f"<extra>{forecast_label}</extra>",
                )
            )
    apply_theme(fig, p, height=height)
    if origin is not None:
        ox = local_series([origin], tz)[0]
        fig.add_vline(x=ox, line={"color": p.text_subtle, "width": 1, "dash": "dot"})
        fig.add_annotation(
            x=ox,
            y=0,
            yref="paper",
            text="Forecast origin",
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            xshift=4,
            font={"size": 10, "color": p.text_muted},
        )
    ytitle = f"{meta['label']} ({unit})" if unit else meta["label"]
    fig.update_yaxes(title_text=ytitle)
    fig.update_xaxes(title_text=f"Local time ({tz_abbr(origin, tz)})", tickformat="%H:%M\n%d %b")
    if series.output in (Output.HUMIDITY, Output.RAIN_PROBABILITY):
        fig.update_yaxes(range=[0, 100])
    if as_bar:
        fig.update_layout(bargap=0.15)
        fig.update_yaxes(rangemode="tozero")
    return fig


def wind_direction_figure(
    series: OutputSeries,
    speed: OutputSeries | None,
    tz: str,
    p: Palette,
    *,
    height: int = CHART_HEIGHT["default"],
) -> go.Figure:
    """Hourly wind direction as a polar scatter; radius = hours ahead, colour = speed."""
    pts = [pt for pt in series.forecast if pt.value is not None]
    speeds = {pt.at: pt.value for pt in (speed.forecast if speed else [])}
    hover = local_hover([pt.at for pt in pts], tz)
    fig = go.Figure(
        go.Scatterpolar(
            theta=[pt.value for pt in pts],
            r=list(range(1, len(pts) + 1)),
            mode="markers+lines",
            line={"color": p.border_strong, "width": 1},
            marker={
                "size": 9,
                "color": [speeds.get(pt.at) for pt in pts],
                "colorscale": [[0, p.accent_2], [1, p.accent]],
                "showscale": speed is not None,
                "colorbar": {
                    "title": {"text": "km/h", "font": {"size": 10}},
                    "thickness": 8,
                    "tickfont": {"size": 10, "color": p.text_muted},
                },
            },
            customdata=[[h, speeds.get(pt.at)] for h, pt in zip(hover, pts, strict=True)],
            hovertemplate="%{customdata[0]}<br>From %{theta:.0f}°<br>%{customdata[1]:.0f} km/h"
            "<extra></extra>",
            name="Wind direction",
        )
    )
    apply_theme(fig, p, height=height, legend=False)
    fig.update_layout(
        polar={
            "radialaxis": {"title": {"text": "hours ahead"}, "angle": 90, "tickfont": {"size": 9}},
            "angularaxis": {
                "tickmode": "array",
                "tickvals": [0, 45, 90, 135, 180, 225, 270, 315],
                "ticktext": ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
            },
        },
        margin={"l": 30, "r": 30, "t": 20, "b": 20},
    )
    return fig


def bar_compare(
    labels: Sequence[str],
    values: Sequence[float | None],
    p: Palette,
    *,
    title: str | None = None,
    highlight: str | None = None,
    height: int = CHART_HEIGHT["compact"],
    value_format: str = ".3f",
) -> go.Figure:
    colors = [p.accent if lab == highlight else p.border_strong for lab in labels]
    fig = go.Figure(
        go.Bar(
            x=list(labels),
            y=list(values),
            marker_color=colors,
            text=[None if v is None else format(v, value_format) for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>%{y:" + value_format + "}<extra></extra>",
        )
    )
    apply_theme(fig, p, height=height, legend=False)
    fig.update_layout(hovermode="closest")
    if title:
        fig.update_yaxes(title_text=title)
    return fig
