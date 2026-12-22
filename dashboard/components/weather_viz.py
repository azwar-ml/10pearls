"""Weather visualisation helpers shared by Overview, Global Locations and Air Quality.

Pure builders (HTML strings and Plotly figures). Nothing here reads a service or fabricates a
value: every number comes from the contract objects passed in, and scales are never mixed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime

import plotly.graph_objects as go

from dashboard.services.contracts import (
    AqiScale,
    ForecastBundle,
    Output,
    OutputSeries,
    SeriesPoint,
)
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette
from dashboard.utils.formatting import (
    OPENWEATHER_CATEGORY,
    compass,
    esc,
    fmt_number,
    is_missing,
)
from dashboard.utils.timezones import local_hover, local_series, to_local

# --------------------------------------------------------------------------- text helpers

US_EPA_BANDS: tuple[tuple[int, int, str, str, str], ...] = (
    # (low, high, label, tone, EPA definition of the category)
    (0, 50, "Good", "success", "Air quality is satisfactory; little or no risk."),
    (
        51,
        100,
        "Moderate",
        "warning",
        "Acceptable; a small number of unusually sensitive people may be affected.",
    ),
    (
        101,
        150,
        "Unhealthy for sensitive groups",
        "warning",
        "Sensitive groups may experience health effects; others are less likely to.",
    ),
    (
        151,
        200,
        "Unhealthy",
        "critical",
        "Some of the general public may feel effects; sensitive groups more seriously.",
    ),
    (
        201,
        300,
        "Very unhealthy",
        "critical",
        "Health alert: the risk of health effects is increased for everyone.",
    ),
    (
        301,
        500,
        "Hazardous",
        "critical",
        "Health warning of emergency conditions; everyone is more likely to be affected.",
    ),
)
OPENWEATHER_TONE = {1: "success", 2: "success", 3: "warning", 4: "critical", 5: "critical"}


def hover_safe(text: object) -> str:
    """Plotly hover text is pseudo-HTML: strip angle brackets and ampersands from strings."""
    return str(text).replace("<", "").replace(">", "").replace("&", "and")


def local_label(at: datetime, tz: str, pattern: str = "%a %H:%M") -> str:
    return to_local(at, tz).strftime(pattern)


def hours_ahead(at: datetime, origin: datetime | None) -> int | None:
    if origin is None:
        return None
    return round((at - origin).total_seconds() / 3600)


# --------------------------------------------------------------------------- forecast access


def forecast_hours(bundle: ForecastBundle, limit: int = 24) -> list[datetime]:
    """Forecast instants (UTC) from the temperature series, else the first usable series."""
    usable = {o: s for o, s in bundle.series.items() if s.availability.ok and s.forecast}
    base = usable.get(Output.TEMPERATURE) or next(iter(usable.values()), None)
    if base is None:
        return []
    return sorted({pt.at for pt in base.forecast})[:limit]


def point_at(series: OutputSeries | None, at: datetime) -> SeriesPoint | None:
    if series is None or not series.availability.ok:
        return None
    return next((pt for pt in series.forecast if pt.at == at), None)


def value_at(bundle: ForecastBundle, output: Output, at: datetime) -> float | None:
    pt = point_at(bundle.series.get(output), at)
    return None if pt is None else pt.value


# --------------------------------------------------------------------------- wind


def wind_arrow_svg(from_deg: float | None, *, size: int = 22) -> str:
    """Arrow showing where the wind blows TOWARDS (meteorological 'from' direction + 180°)."""
    if is_missing(from_deg):
        return ""
    towards = (from_deg + 180) % 360  # type: ignore[operator]
    return (
        f'<svg class="aw-ov-arrow" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'aria-hidden="true" focusable="false" style="transform:rotate({towards:.0f}deg)">'
        '<path d="M12 2 L19 21 L12 16.5 L5 21 Z" fill="currentColor"/></svg>'
    )


def wind_timeline_figure(
    bundle: ForecastBundle,
    tz: str,
    p: Palette,
    *,
    selected: datetime | None = None,
    height: int = CHART_HEIGHT["default"],
) -> go.Figure | None:
    """Wind speed over time; each marker is an arrow pointing where the wind blows towards.

    Hover reports the meteorological direction the wind comes FROM.
    """
    speed = bundle.series.get(Output.WIND_SPEED)
    direction = bundle.series.get(Output.WIND_DIRECTION)
    if speed is None or not speed.availability.ok or not speed.forecast:
        return None
    dirs = {pt.at: pt.value for pt in (direction.forecast if direction else [])}
    pts = [pt for pt in speed.forecast if pt.value is not None]
    if not pts:
        return None
    ats = [pt.at for pt in pts]
    from_deg = [dirs.get(a) for a in ats]
    hover = [
        f"{h}<br>{pt.value:.0f} km/h from "
        + (f"{compass(d)} ({d:.0f}°)" if not is_missing(d) else "unknown direction")
        for h, pt, d in zip(local_hover(ats, tz), pts, from_deg, strict=True)
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=local_series(ats, tz),
            y=[pt.value for pt in pts],
            mode="lines",
            line={"color": p.border_strong, "width": 1.5},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    has_dir = [not is_missing(d) for d in from_deg]
    fig.add_trace(
        go.Scatter(
            x=[x for x, ok in zip(local_series(ats, tz), has_dir, strict=True) if ok],
            y=[pt.value for pt, ok in zip(pts, has_dir, strict=True) if ok],
            mode="markers",
            name="Wind (arrow points where the wind blows to)",
            marker={
                "symbol": "arrow",
                "angleref": "up",
                "angle": [(d + 180) % 360 for d in from_deg if not is_missing(d)],
                "size": 14,
                "color": p.accent,
                "line": {"width": 0},
            },
            text=[h for h, ok in zip(hover, has_dir, strict=True) if ok],
            hovertemplate="%{text}<extra></extra>",
        )
    )
    missing = [i for i, ok in enumerate(has_dir) if not ok]
    if missing:
        fig.add_trace(
            go.Scatter(
                x=[local_series(ats, tz)[i] for i in missing],
                y=[pts[i].value for i in missing],
                mode="markers",
                name="Direction unavailable",
                marker={"symbol": "circle-open", "size": 8, "color": p.text_muted},
                text=[hover[i] for i in missing],
                hovertemplate="%{text}<extra></extra>",
            )
        )
    apply_theme(fig, p, height=height)
    fig.update_yaxes(title_text="Wind speed (km/h)", rangemode="tozero")
    fig.update_xaxes(title_text="Local time", tickformat="%H:%M\n%d %b")
    fig.update_layout(hovermode="closest")
    if selected is not None:
        add_hour_marker(fig, selected, tz, p)
    return fig


def compass_figure(
    bundle: ForecastBundle,
    tz: str,
    p: Palette,
    *,
    selected: datetime | None = None,
    height: int = CHART_HEIGHT["default"],
) -> go.Figure | None:
    """Polar dial: angle = direction the wind comes FROM (N at top), radius = speed (km/h)."""
    speed = bundle.series.get(Output.WIND_SPEED)
    direction = bundle.series.get(Output.WIND_DIRECTION)
    if speed is None or direction is None or not speed.forecast or not direction.forecast:
        return None
    spd = {pt.at: pt.value for pt in speed.forecast}
    pts = [
        (pt.at, pt.value, spd.get(pt.at))
        for pt in direction.forecast
        if pt.value is not None and spd.get(pt.at) is not None
    ]
    if not pts:
        return None
    hover = local_hover([a for a, _, _ in pts], tz)
    fig = go.Figure(
        go.Scatterpolar(
            theta=[d for _, d, _ in pts],
            r=[s for _, _, s in pts],
            mode="markers",
            name="Forecast hours",
            marker={"size": 6, "color": p.text_subtle, "opacity": 0.8},
            text=hover,
            hovertemplate="%{text}<br>From %{theta:.0f}°<br>%{r:.0f} km/h<extra></extra>",
        )
    )
    sel = next(((d, s) for a, d, s in pts if a == selected), None)
    if sel is not None:
        fig.add_trace(
            go.Scatterpolar(
                theta=[sel[0], sel[0]],
                r=[0, sel[1]],
                mode="lines+markers",
                name="Selected hour",
                line={"color": p.accent, "width": 3},
                marker={"size": [0, 11], "color": p.accent},
                hovertemplate=f"Selected hour<br>From {sel[0]:.0f}°<br>{sel[1]:.0f} km/h"
                "<extra></extra>",
            )
        )
    apply_theme(fig, p, height=height, legend=False)
    fig.update_layout(
        polar={
            "radialaxis": {"title": {"text": "km/h"}, "angle": 45, "tickfont": {"size": 9}},
            "angularaxis": {
                "tickmode": "array",
                "tickvals": [0, 45, 90, 135, 180, 225, 270, 315],
                "ticktext": ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
                "direction": "clockwise",
                "rotation": 90,
            },
        },
        margin={"l": 30, "r": 30, "t": 16, "b": 16},
        hovermode="closest",
    )
    return fig


# --------------------------------------------------------------------------- temp + rain


def add_hour_marker(fig: go.Figure, at: datetime, tz: str, p: Palette, label: str = "") -> None:
    x = local_series([at], tz)[0]
    fig.add_shape(
        type="line",
        x0=x,
        x1=x,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line={"color": p.accent, "width": 2},
    )
    if label:
        fig.add_annotation(
            x=x,
            y=1,
            yref="paper",
            text=hover_safe(label),
            showarrow=False,
            xanchor="left",
            yanchor="top",
            xshift=4,
            font={"size": 10, "color": p.accent},
        )


def temp_precip_figure(
    bundle: ForecastBundle,
    tz: str,
    p: Palette,
    *,
    selected: datetime | None = None,
    height: int = CHART_HEIGHT["default"],
) -> go.Figure | None:
    """Forecast temperature (line, left axis) with hourly precipitation (bars, right axis)."""
    temp = bundle.series.get(Output.TEMPERATURE)
    precip = bundle.series.get(Output.PRECIPITATION)
    t_ok = temp is not None and temp.availability.ok and temp.forecast
    p_ok = precip is not None and precip.availability.ok and precip.forecast
    if not t_ok and not p_ok:
        return None
    fig = go.Figure()
    if p_ok:
        assert precip is not None
        ats = [pt.at for pt in precip.forecast]
        fig.add_trace(
            go.Bar(
                x=local_series(ats, tz),
                y=[pt.value for pt in precip.forecast],
                name="Precipitation (mm)",
                yaxis="y2",
                marker={"color": p.accent_2, "opacity": 0.55},
                customdata=local_hover(ats, tz),
                hovertemplate="%{customdata}<br>%{y:.1f} mm<extra>Precipitation</extra>",
            )
        )
    if t_ok:
        assert temp is not None
        ats = [pt.at for pt in temp.forecast]
        fig.add_trace(
            go.Scatter(
                x=local_series(ats, tz),
                y=[pt.value for pt in temp.forecast],
                name="Temperature (°C)",
                mode="lines+markers",
                line={"color": p.forecast, "width": 2.5},
                marker={"size": 4},
                customdata=local_hover(ats, tz),
                hovertemplate="%{customdata}<br>%{y:.1f} °C<extra>Temperature</extra>",
            )
        )
    apply_theme(fig, p, height=height)
    fig.update_yaxes(title_text="Temperature (°C)")
    fig.update_xaxes(title_text="Local time", tickformat="%H:%M\n%d %b")
    fig.update_layout(
        yaxis2={
            "title": {"text": "Precipitation (mm per hour)", "font": {"color": p.text_muted}},
            "overlaying": "y",
            "side": "right",
            "rangemode": "tozero",
            "showgrid": False,
            "tickfont": {"color": p.text_muted, "size": 11},
        },
        bargap=0.25,
    )
    if selected is not None:
        add_hour_marker(fig, selected, tz, p)
    return fig


# --------------------------------------------------------------------------- AQI gauges


def _seg(tone: str, flex: float, active: bool, label: str) -> str:
    cls = "aw-aq-seg aw-aq-seg-on" if active else "aw-aq-seg"
    return (
        f'<span class="{cls}" style="--aw-tone:var(--aw-{tone});flex:{flex}" title="{esc(label)}">'
        "</span>"
    )


def aqi_gauge_html(value: float | None, scale: AqiScale | None) -> str:
    """Scale-correct band bar. Bands are drawn only for scales whose categories are validated.

    * US EPA: six official bands on 0–500.
    * OpenWeather: five categories (1–5); a category scale, not a numeric index.
    * AQICN reported index and unknown scales: no bands (AgentWeather does not map them).
    """
    if is_missing(value) or scale is None:
        return ""
    if scale == AqiScale.US_EPA:
        v = max(0, min(500, math.floor(float(value) + 0.5)))  # type: ignore[arg-type]
        segs = "".join(
            _seg(tone, hi - lo + 1, lo <= v <= hi, f"{label} {lo}–{hi}")
            for lo, hi, label, tone, _ in US_EPA_BANDS
        )
        legend = "".join(
            f'<li style="--aw-tone:var(--aw-{tone})"><span class="aw-aq-key"></span>'
            f"{esc(label)} <span class='aw-aq-range'>{lo}–{hi}</span></li>"
            for lo, hi, label, tone, _ in US_EPA_BANDS
        )
        pos = v / 500 * 100
        return (
            '<div class="aw-aq-gauge" role="img" aria-label="US EPA AQI '
            f'{v} on a 0 to 500 scale">'
            f'<div class="aw-aq-track">{segs}'
            f'<span class="aw-aq-marker" style="left:{pos:.1f}%"></span></div>'
            f'<div class="aw-aq-ends"><span>0</span><span>500</span></div>'
            f'<ul class="aw-aq-legend">{legend}</ul></div>'
        )
    if scale == AqiScale.OPENWEATHER_1_TO_5:
        n = int(value)  # type: ignore[arg-type]
        cells = "".join(
            f'<div class="aw-aq-cell{" aw-aq-cell-on" if k == n else ""}" '
            f'style="--aw-tone:var(--aw-{OPENWEATHER_TONE[k]})">'
            f'<span class="aw-aq-cellbar"></span>'
            f'<span class="aw-aq-cellnum">{k}</span>'
            f'<span class="aw-aq-celllab">{esc(name)}</span></div>'
            for k, name in OPENWEATHER_CATEGORY.items()
        )
        return (
            f'<div class="aw-aq-gauge" role="img" aria-label="OpenWeather category {n} of 5, '
            f'{esc(OPENWEATHER_CATEGORY.get(n, "unknown"))}">'
            f'<div class="aw-aq-cats">{cells}</div></div>'
        )
    return ""


def range_bar_html(
    lo: float, hi: float, current: float | None, *, label: str, unit: str = ""
) -> str:
    """Scale-neutral range bar: where the current value sits within an observed range."""
    span = (hi - lo) or 1.0
    pos = 50.0 if current is None else max(0.0, min(100.0, (current - lo) / span * 100))
    cur = "" if current is None else f'<span class="aw-aq-marker" style="left:{pos:.1f}%"></span>'
    u = f" {unit}" if unit else ""
    return (
        f'<div class="aw-aq-gauge" role="img" aria-label="{esc(label)}: '
        f'{fmt_number(lo, 0)} to {fmt_number(hi, 0)}{esc(u)}">'
        f'<div class="aw-aq-track aw-aq-track-neutral">{cur}</div>'
        f'<div class="aw-aq-ends"><span>{fmt_number(lo, 0)}{esc(u)}</span>'
        f"<span>{esc(label)}</span><span>{fmt_number(hi, 0)}{esc(u)}</span></div></div>"
    )


def epa_category_detail(value: float | None) -> tuple[str, str, str] | None:
    """(label, tone, EPA definition) for a US EPA AQI value."""
    if is_missing(value):
        return None
    v = math.floor(float(value) + 0.5)  # type: ignore[arg-type]
    for lo, hi, label, tone, text in US_EPA_BANDS:
        if lo <= v <= hi:
            return label, tone, text
    return ("Hazardous", "critical", US_EPA_BANDS[-1][4])


def series_text(points: Sequence[SeriesPoint]) -> list[float]:
    return [pt.value for pt in points if pt.value is not None]
