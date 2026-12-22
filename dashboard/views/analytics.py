"""Data Analytics view: exploratory analysis of the city's stored historical observations.

Every chart is computed from ``get_historical_analytics`` rows only. Observed quantile
bands are descriptive statistics of the selected history, never forecast intervals.
Historical pollutants are concentrations (µg/m³); AQICN sub-indices are never plotted here.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

from dashboard.components.charts import render as render_chart
from dashboard.components.empty_states import empty_state, guard, no_city_state
from dashboard.components.intelligence import callout, chip, footnote, stat_strip
from dashboard.components.layout import get_service, html, icon, section
from dashboard.components.navigation import view_context
from dashboard.components.retro_review import render_history, without_review
from dashboard.components.status_panel import origin_badge
from dashboard.services.contracts import AqiScale, Availability, HistoricalAnalytics, Output
from dashboard.theme.plotly_theme import apply_theme, diverging_scale, sequential_scale
from dashboard.theme.tokens import CHART_HEIGHT, Palette
from dashboard.utils.formatting import (
    AQI_SCALE_LABEL,
    COMPASS,
    OPENWEATHER_CATEGORY,
    OUTPUT_META,
    esc,
    fmt_number,
    fmt_pct,
)
from dashboard.utils.insights import source_kind_label
from dashboard.utils.timezones import fmt_local, utc_offset_label, zone

# field -> (label, unit). Output fields reuse the shared formatting metadata.
POLLUTANTS: dict[str, tuple[str, str]] = {
    "pm25": ("PM2.5", "µg/m³"),
    "pm10": ("PM10", "µg/m³"),
    "no2": ("NO₂", "µg/m³"),
    "o3": ("O₃", "µg/m³"),
}
OUTPUT_FIELDS = [o.value for o in Output]
POLLUTANT_FIELDS = list(POLLUTANTS)
ALL_FIELDS = OUTPUT_FIELDS + POLLUTANT_FIELDS
WET_HOUR_MM = 0.1
WIND_BINS = [0.0, 10.0, 20.0, 30.0, 40.0, float("inf")]
WIND_LABELS = ["0–10", "10–20", "20–30", "30–40", "40+"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MAX_SCATTER_POINTS = 1500


# ----------------------------------------------------------------------------- data


def _load(city_id: str, mode: str, start_iso: str, end_iso: str) -> dict:
    if mode == "demo":
        return _load_demo(city_id, start_iso, end_iso)
    return _load_window(get_service(), city_id, start_iso, end_iso)


@st.cache_data(show_spinner=False, ttl=300, max_entries=24)
def _load_demo(city_id: str, start_iso: str, end_iso: str) -> dict:
    from dashboard.services.demo_service import DemoDashboardDataService

    return _load_window(DemoDashboardDataService(), city_id, start_iso, end_iso)


def _load_window(service, city_id: str, start_iso: str, end_iso: str) -> dict:
    start = datetime.fromisoformat(start_iso) if start_iso else None
    end = datetime.fromisoformat(end_iso) if end_iso else None
    res: HistoricalAnalytics = service.get_historical_analytics(city_id, start, end)
    rows = [o.model_dump() for o in res.observations]
    cols = ["observed_at", "provider", *ALL_FIELDS, "imputed_fields"]
    df = pd.DataFrame.from_records(rows, columns=cols)
    df["observed_at"] = pd.to_datetime(df["observed_at"], utc=True)
    for col in ALL_FIELDS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("observed_at").reset_index(drop=True)
    return {
        "df": df,
        "state": res.availability.state,
        "reason": res.availability.reason,
        "origin": res.origin,
        "scale": res.aqi_scale,
        "feature_availability": dict(res.feature_availability_pct),
        "source_quality": [s.model_dump() for s in res.source_quality],
        "min_required": res.min_required_hours,
    }


def _availability(blob: dict) -> Availability:
    return Availability(state=blob["state"], reason=blob["reason"])


def _label(field: str, scale: AqiScale | None) -> tuple[str, str]:
    """(label, unit) for a field; AQI always carries its scale."""
    if field in POLLUTANTS:
        return POLLUTANTS[field]
    meta = OUTPUT_META[Output(field)]
    if field == Output.AQI.value:
        return (f"AQI ({AQI_SCALE_LABEL[scale]})" if scale else "AQI (scale unknown)"), ""
    return meta["label"], meta["unit"]


def _axis(field: str, scale: AqiScale | None) -> str:
    label, unit = _label(field, scale)
    return f"{label} ({unit})" if unit else label


def _localize(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    out = df.copy()
    loc = out["observed_at"].dt.tz_convert(zone(tz))
    out["local"] = loc.dt.tz_localize(None)
    out["hour"] = loc.dt.hour
    out["weekday"] = loc.dt.dayofweek
    out["month"] = loc.dt.tz_localize(None).dt.to_period("M")
    out["day"] = loc.dt.tz_localize(None).dt.normalize()
    off = loc.dt.strftime("%z")
    out["hover"] = loc.dt.strftime("%d %b %Y %H:%M") + " UTC" + off.str[:3] + ":" + off.str[3:]
    return out


def _chart(fig: go.Figure, key: str) -> None:
    with st.container(border=True):
        render_chart(fig, key=f"analytics_{key}")


def _is_category(field: str, scale: AqiScale | None) -> bool:
    return field == Output.AQI.value and scale == AqiScale.OPENWEATHER_1_TO_5


# ------------------------------------------------------------------- data readiness
# Display rule (not a policy): a source is "good" at >= 95 % complete and < 5 % rejected,
# "unusable" when it delivered nothing usable, otherwise "caution".
GOOD_COMPLETENESS_PCT = 95.0
GOOD_REJECTED_PCT = 5.0


@dataclass(frozen=True)
class SourceRow:
    provider: str
    kind_label: str
    kind_tip: str
    completeness_pct: float
    rejected_pct: float
    latency_min: float | None
    records: int
    state: str  # good | caution | unusable


@dataclass(frozen=True)
class Readiness:
    hours: int  # distinct stored hourly observations (whole history)
    required: int | None
    span_days: float
    lowest_feature: tuple[str, float] | None
    imputed_share_pct: float | None
    sources: tuple[SourceRow, ...]
    is_demo: bool = False

    @property
    def shortfall(self) -> int | None:
        return max(self.required - self.hours, 0) if self.required is not None else None

    @property
    def ready(self) -> bool | None:
        return self.hours >= self.required if self.required is not None else None

    @property
    def coverage_pct(self) -> float | None:
        return min(self.hours / self.required * 100, 100.0) if self.required else None

    @property
    def worst_completeness(self) -> SourceRow | None:
        return min(self.sources, key=lambda s: s.completeness_pct, default=None)

    @property
    def worst_rejected(self) -> SourceRow | None:
        return max(self.sources, key=lambda s: s.rejected_pct, default=None)


def source_state(completeness_pct: float, rejected_pct: float) -> str:
    if completeness_pct <= 0 or rejected_pct >= 100:
        return "unusable"
    if completeness_pct >= GOOD_COMPLETENESS_PCT and rejected_pct < GOOD_REJECTED_PCT:
        return "good"
    return "caution"


def data_readiness(df: pd.DataFrame, blob: dict) -> Readiness:
    """Training-readiness facts derived only from the service payload (whole history)."""
    hours = int(df["observed_at"].nunique()) if not df.empty else 0
    span = (
        (df["observed_at"].max() - df["observed_at"].min()).total_seconds() / 86400
        if len(df) > 1
        else 0.0
    )
    fa = blob["feature_availability"]
    lowest = min(fa.items(), key=lambda kv: kv[1]) if fa else None
    imputed = (
        float(df["imputed_fields"].map(lambda v: bool(v) if isinstance(v, list) else False).mean())
        * 100
        if not df.empty
        else None
    )
    rows = []
    for s in blob["source_quality"]:
        label, tip = source_kind_label(s["source_kind"])
        rows.append(
            SourceRow(
                provider=s["provider"],
                kind_label=label,
                kind_tip=tip,
                completeness_pct=s["completeness_pct"],
                rejected_pct=s["rejected_pct"],
                latency_min=s["median_latency_min"],
                records=s["records"],
                state=source_state(s["completeness_pct"], s["rejected_pct"]),
            )
        )
    is_demo = blob.get("origin") == "demo"
    return Readiness(hours, blob["min_required"], span, lowest, imputed, tuple(rows), is_demo)


_STATE_META = {
    "good": ("Good", "success", "check_circle"),
    "caution": ("Gaps", "warning", "error"),
    "unusable": ("Unusable", "critical", "cancel"),
}


def readiness_message(r: Readiness) -> str:
    """Plain-language "what this means" text, deterministic from the readiness facts."""
    if r.required is None:
        text = (
            "Training eligibility has not been assessed. The service supplied no history threshold."
        )
    else:
        scope = "This demonstration uses" if r.is_demo else "The service reports"
        comparison = (
            f"The history is {r.shortfall:,} h short."
            if r.shortfall
            else "The history meets this threshold."
        )
        text = (
            f"{scope} a history threshold of {r.required:,} h. "
            f"This city has {r.hours:,} h of history. {comparison} "
            "Training eligibility requires a separate review."
        )
    dead = [s.provider for s in r.sources if s.state == "unusable"]
    if dead:
        text += (
            f" {', '.join(dead)} returned no usable records here, so its fields are "
            "unavailable rather than estimated."
        )
    return text


def _readiness_strip(r: Readiness) -> None:
    ok = "history" if r.ready is None else ("check_circle" if r.ready else "error")
    hist_sub = f"{r.span_days:.0f} d span"
    if r.required is not None:
        qualifier = "demo threshold" if r.is_demo else "reported threshold"
        hist_sub = f"{r.required:,} h {qualifier} · {hist_sub}"
    cells: list[tuple[str, str, str | None]] = [
        (
            "History",
            f"{icon(ok, size=16)} {r.hours:,} h",
            esc(hist_sub),
        )
    ]
    if r.lowest_feature:
        name, pct = r.lowest_feature
        cells.append(
            ("Lowest feature coverage", esc(fmt_pct(pct, 1)), f"{esc(name)} · whole history")
        )
    w = r.worst_completeness
    if w:
        cells.append(
            ("Weakest source", esc(fmt_pct(w.completeness_pct, 1)), f"{esc(w.provider)} complete")
        )
    j = r.worst_rejected
    if j:
        cells.append(
            ("Highest rejection", esc(fmt_pct(j.rejected_pct, 1)), f"{esc(j.provider)} records")
        )
    if r.imputed_share_pct is not None:
        cells.append(
            (
                "Hours with imputed values",
                esc(fmt_pct(r.imputed_share_pct, 1)),
                "any field filled in",
            )
        )
    stat_strip(cells)


def _source_table(p: Palette, r: Readiness) -> None:
    if not r.sources:
        empty_state(
            p,
            "No source quality reported",
            "The service returned no per-source completeness for this history.",
            icon_name="fact_check",
        )
        return
    rows = []
    for s in r.sources:
        label, tone, glyph = _STATE_META[s.state]
        lat = "—" if s.latency_min is None else f"{s.latency_min:.1f} min"
        rows.append(
            f"<tr><th scope='row'>{esc(s.provider)}</th>"
            f"<td title='{esc(s.kind_tip)}'>{esc(s.kind_label)}</td>"
            f"<td class='num'>{esc(fmt_pct(s.completeness_pct, 1))}</td>"
            f"<td class='num'>{esc(fmt_pct(s.rejected_pct, 1))}</td>"
            f"<td class='num'>{esc(lat)}</td><td class='num'>{s.records:,}</td>"
            f"<td>{chip(p, label, tone=tone, icon_name=glyph)}</td></tr>"
        )
    html(
        '<div class="aw-table-wrap aw-an-sources" role="region" '
        'aria-label="Source credibility and quality"><table class="aw-table"><thead><tr>'
        "<th scope='col'>Source</th><th scope='col'>Source type</th>"
        "<th scope='col' class='num'>Completeness</th><th scope='col' class='num'>Rejected</th>"
        "<th scope='col' class='num'>Median latency</th><th scope='col' class='num'>Records</th>"
        "<th scope='col'>Status</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )
    footnote(
        "Status is a display rule: Good = at least "
        f"{GOOD_COMPLETENESS_PCT:.0f}% complete and under {GOOD_REJECTED_PCT:.0f}% rejected; "
        "Unusable = nothing usable delivered. Source type shows how credible a reading is: "
        "a station measurement is a direct reading, a modeled estimate or reanalysis is not."
    )


def _readiness_section(p: Palette, r: Readiness) -> None:
    section("Data readiness", "Historical coverage and source quality")
    _readiness_strip(r)
    callout(p, readiness_message(r), tone="info", title="What this means")
    _source_table(p, r)


# ------------------------------------------------------------------------ takeaways


def _takeaway(text: str) -> None:
    html(
        '<div class="aw-an-take" role="note">'
        f"{icon('lightbulb', size=15)}<span>{esc(text)}</span></div>"
    )


def series_takeaway(data: pd.DataFrame, field: str, label: str, unit: str) -> str:
    s = data[field].dropna()
    if s.empty:
        return "No values in this selection."
    u = f" {unit}" if unit else ""
    text = (
        f"Mean {fmt_number(s.mean(), 1)}{u} over {len(s):,} hours, "
        f"ranging {fmt_number(s.min(), 1)} to {fmt_number(s.max(), 1)}{u}."
    )
    last = data.dropna(subset=[field]).set_index("observed_at")[field]
    recent = last[last.index > last.index.max() - pd.Timedelta(hours=24)]
    if len(recent) >= 12 and len(s) > len(recent):
        d = recent.mean() - s.mean()
        where = "above" if d >= 0 else "below"
        text += f" The last 24 h averaged {fmt_number(abs(d), 1)}{u} {where} the period mean."
    return f"{label}: {text}"


def distribution_takeaway(data: pd.Series, label: str) -> str:
    q = data.quantile([0.05, 0.5, 0.95])
    skew = data.skew() if len(data) > 2 else 0.0
    shape = (
        "roughly symmetric" if abs(skew) < 0.5 else ("skewed high" if skew > 0 else "skewed low")
    )
    return (
        f"{label} is {shape}: half of hours sit below {fmt_number(q[0.5], 1)}, "
        f"and 90% fall between {fmt_number(q[0.05], 1)} and {fmt_number(q[0.95], 1)}."
    )


def seasonality_takeaway(data: pd.DataFrame, field: str, label: str) -> str:
    g = data.groupby("hour")[field].median().dropna()
    if g.empty:
        return "No values in this selection."
    return (
        f"{label} typically peaks around {int(g.idxmax()):02d}:00 and is lowest around "
        f"{int(g.idxmin()):02d}:00 local time (median by hour)."
    )


def correlation_matrix(
    df: pd.DataFrame, scale: AqiScale | None
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Pearson matrix over varying fields; wind direction encoded as sin/cos."""
    fields = [f for f in ALL_FIELDS if df[f].notna().sum() >= 10 and df[f].nunique() > 1]
    if scale == AqiScale.OPENWEATHER_1_TO_5 and "aqi" in fields:
        fields.remove("aqi")
    work = df[fields].copy()
    labels = [_label(f, scale)[0].split(" (")[0] for f in fields]
    if "wind_direction_deg" in fields:
        rad = np.deg2rad(work.pop("wind_direction_deg"))
        idx = fields.index("wind_direction_deg")
        work["wind_dir_sin"] = np.sin(rad)
        work["wind_dir_cos"] = np.cos(rad)
        fields = [f for f in fields if f != "wind_direction_deg"]
        fields[idx:idx] = ["wind_dir_sin", "wind_dir_cos"]
        circ = {"wind_dir_sin": "Wind dir (sin)", "wind_dir_cos": "Wind dir (cos)"}
        labels = [circ[f] if f in circ else _label(f, scale)[0].split(" (")[0] for f in fields]
    return work[fields].corr(min_periods=10), labels, fields


def strongest_pair(corr: pd.DataFrame, labels: list[str]) -> tuple[str, str, float] | None:
    best: tuple[str, str, float] | None = None
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            v = corr.iat[i, j]
            if pd.isna(v) or {labels[i], labels[j]} == {"Wind dir (sin)", "Wind dir (cos)"}:
                continue
            if best is None or abs(v) > abs(best[2]):
                best = (labels[i], labels[j], float(v))
    return best


def _correlation_takeaway(corr: pd.DataFrame, labels: list[str]) -> str:
    best = strongest_pair(corr, labels)
    if best is None:
        return "No pair of fields has enough overlapping data to correlate."
    a, b, v = best
    strength = "strong" if abs(v) >= 0.7 else "moderate" if abs(v) >= 0.4 else "weak"
    direction = "move together" if v > 0 else "move in opposite directions"
    return (
        f"Strongest link: {a} and {b} ({strength}, r = {v:+.2f}); they tend to {direction}. "
        "Association only, not cause."
    )


def quality_takeaway(df: pd.DataFrame, scale: AqiScale | None) -> str:
    missing = (df[ALL_FIELDS].isna().mean() * 100).sort_values(ascending=False)
    top = missing.index[0]
    name = _label(top, scale)[0].split(" (")[0]
    if missing.iloc[0] < 1:
        return "Every field is at least 99% present in this selection."
    return f"{name} has the most gaps: {missing.iloc[0]:.1f}% of selected hours are missing."


# ----------------------------------------------------------------------------- tabs


def _time_series(df: pd.DataFrame, field: str, scale: AqiScale | None, p: Palette) -> None:
    data = df.dropna(subset=[field])
    title = _axis(field, scale)
    fig = go.Figure()
    if _is_category(field, scale):
        fig.add_trace(
            go.Scatter(
                x=data["local"],
                y=data[field],
                mode="markers",
                name="Hourly category",
                marker={"color": p.accent, "size": 5},
                text=data["hover"],
                hovertemplate="%{text}<br>Category %{y}<extra></extra>",
            )
        )
        fig.update_yaxes(
            tickvals=list(OPENWEATHER_CATEGORY),
            ticktext=[f"{k} · {v}" for k, v in OPENWEATHER_CATEGORY.items()],
            title_text="OpenWeather category (1–5)",
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=data["local"],
                y=data[field],
                mode="lines",
                name="Hourly observed",
                line={"color": p.observed, "width": 1.2},
                text=data["hover"],
                hovertemplate="%{text}<br>%{y:,.2f}<extra>Hourly</extra>",
            )
        )
        roll = data.set_index("observed_at")[field].rolling("24h", min_periods=12).mean()
        fig.add_trace(
            go.Scatter(
                x=data["local"],
                y=roll.to_numpy(),
                mode="lines",
                name="24 h rolling mean",
                line={"color": p.accent, "width": 2.2},
                text=data["hover"],
                hovertemplate="%{text}<br>%{y:,.2f}<extra>24 h mean</extra>",
            )
        )
        fig.update_yaxes(title_text=title)
    fig.update_xaxes(title_text="Local time")
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    _chart(fig, "timeseries")
    label, unit = _label(field, scale)
    if _is_category(field, scale):
        _takeaway(
            "OpenWeather AQI is an ordinal category (1–5), so hourly categories are plotted "
            "and no rolling mean is computed."
        )
    else:
        _takeaway(series_takeaway(data, field, label, unit))


def _distributions(df: pd.DataFrame, field: str, scale: AqiScale | None, p: Palette) -> None:
    data = df[field].dropna()
    title = _axis(field, scale)
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        if _is_category(field, scale):
            counts = (
                data.astype(int).value_counts().reindex(list(OPENWEATHER_CATEGORY), fill_value=0)
            )
            fig.add_trace(
                go.Bar(
                    x=[f"{k} · {OPENWEATHER_CATEGORY[k]}" for k in counts.index],
                    y=counts.to_numpy(),
                    marker={"color": p.accent},
                    hovertemplate="%{x}<br>%{y:,} hours<extra></extra>",
                )
            )
            fig.update_xaxes(title_text="OpenWeather category")
        else:
            fig.add_trace(
                go.Histogram(
                    x=data,
                    nbinsx=30,
                    marker={"color": p.accent},
                    hovertemplate=f"{title}: %{{x}}<br>%{{y:,}} hours<extra></extra>",
                )
            )
            fig.update_xaxes(title_text=title)
        fig.update_yaxes(title_text="Hours")
        apply_theme(fig, p, height=CHART_HEIGHT["default"], legend=False)
        _chart(fig, "histogram")
    with b:
        if _is_category(field, scale):
            empty_state(
                p,
                "Box plot not applicable",
                "A categorical scale has no meaningful quartiles; use the category counts.",
                icon_name="info",
            )
        else:
            fig = go.Figure(
                go.Box(
                    y=data,
                    name=_label(field, scale)[0],
                    boxmean=True,
                    marker={"color": p.accent_2},
                    line={"color": p.accent_2},
                    hovertemplate="%{y:,.2f}<extra></extra>",
                )
            )
            fig.update_yaxes(title_text=title)
            fig.update_xaxes(title_text="Selected period")
            apply_theme(fig, p, height=CHART_HEIGHT["default"], legend=False)
            _chart(fig, "box")
    if not data.empty and not _is_category(field, scale):
        _takeaway(distribution_takeaway(data, _label(field, scale)[0]))
        st.caption(f"n = {len(data):,} hours. Box shows quartiles; the dashed line is the mean.")
    elif not data.empty:
        top = data.astype(int).value_counts().idxmax()
        _takeaway(
            f"Most hours fall in category {top} ({OPENWEATHER_CATEGORY[top]}), "
            f"{(data.astype(int) == top).mean():.0%} of {len(data):,} hours."
        )


def _bars(x: list, y: list, p: Palette, xt: str, yt: str, key: str, hover: str) -> None:
    fig = go.Figure(
        go.Bar(
            x=x, y=y, marker={"color": p.accent}, hovertemplate=f"%{{x}}<br>{hover}<extra></extra>"
        )
    )
    fig.update_xaxes(title_text=xt)
    fig.update_yaxes(title_text=yt)
    apply_theme(fig, p, height=CHART_HEIGHT["compact"], legend=False)
    _chart(fig, key)


def _seasonality(df: pd.DataFrame, field: str, scale: AqiScale | None, p: Palette) -> None:
    if _is_category(field, scale):
        empty_state(
            p,
            "Seasonality not shown for a categorical scale",
            "Averaging OpenWeather categories would imply a numeric AQI. "
            "Choose another metric for seasonal patterns.",
            icon_name="info",
        )
        return
    data = df.dropna(subset=[field])
    title = _axis(field, scale)
    a, b = st.columns(2)
    with a:
        monthly = data.groupby("month")[field].mean()
        _bars(
            [m.strftime("%b %Y") for m in monthly.index],
            monthly.round(3).tolist(),
            p,
            "Month (local)",
            f"Mean {title}",
            "monthly",
            "Mean %{y:,.2f}",
        )
        if len(monthly) < 2:
            st.caption("The selected period spans fewer than two calendar months.")
    with b:
        wd = data.groupby("weekday")[field].mean().reindex(range(7))
        _bars(
            WEEKDAYS,
            wd.round(3).tolist(),
            p,
            "Day of week (local)",
            f"Mean {title}",
            "weekday",
            "Mean %{y:,.2f}",
        )
    grp = data.groupby("hour")[field]
    med, q1, q3 = grp.median(), grp.quantile(0.25), grp.quantile(0.75)
    hours = list(range(24))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=q3.reindex(hours),
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=q1.reindex(hours),
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=p.accent_soft,
            name="Observed 25th–75th percentile",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=med.reindex(hours),
            mode="lines+markers",
            name="Median",
            line={"color": p.accent, "width": 2.2},
            marker={"size": 5},
            hovertemplate="%{x:02d}:00<br>Median %{y:,.2f}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Hour of day (local)", dtick=3)
    fig.update_yaxes(title_text=title)
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    _chart(fig, "hourly")
    _takeaway(seasonality_takeaway(data, field, _label(field, scale)[0]))
    st.caption(
        "Shaded band = observed 25th–75th percentile of this history by hour. "
        "It is descriptive, not a forecast interval."
    )


def _correlations(df: pd.DataFrame, scale: AqiScale | None, p: Palette) -> None:
    corr, labels, fields = correlation_matrix(df, scale)
    if len(fields) < 2:
        empty_state(
            p,
            "Not enough overlapping data",
            "At least two fields with 10 or more varying observations are required.",
            icon_name="grid_off",
        )
        return
    z = corr.to_numpy()
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=diverging_scale(p),
            text=[[("—" if pd.isna(v) else f"{v:.2f}") for v in row] for row in z],
            texttemplate="%{text}",
            textfont={"size": 10, "color": p.text},
            colorbar={"title": {"text": "Pearson r"}, "thickness": 12},
            hovertemplate="%{y} vs %{x}<br>r = %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", title_text="Field")
    fig.update_xaxes(title_text="Field", tickangle=-35)
    apply_theme(fig, p, height=CHART_HEIGHT["tall"], legend=False)
    fig.update_layout(hovermode="closest")
    _chart(fig, "corr")
    _takeaway(_correlation_takeaway(corr, labels))
    with st.expander("How to read this"):
        notes = ["Pearson correlation on hourly values; association, not causation."]
        if "wind_dir_sin" in fields:
            notes.append(
                "Wind direction is circular, so it is encoded as sin and cos of its angle "
                "(sin = east-west component, cos = north-south component)."
            )
        if scale == AqiScale.OPENWEATHER_1_TO_5:
            notes.append("OpenWeather AQI categories are excluded (ordinal, not numeric).")
        dropped = [
            f for f in ALL_FIELDS if f not in fields and f not in ("aqi", "wind_direction_deg")
        ]
        if dropped:
            notes.append("Excluded for lack of varying data: " + ", ".join(dropped) + ".")
        st.markdown(" ".join(notes))


def _pollutants(df: pd.DataFrame, p: Palette) -> None:
    have = [f for f in POLLUTANT_FIELDS if df[f].notna().sum() >= 5]
    if not have:
        empty_state(
            p,
            "No pollutant concentrations in this period",
            "Historical pollutant fields are absent for the selected data.",
            icon_name="air",
        )
        return
    if {"pm25", "pm10"} <= set(have):
        d = df.dropna(subset=["pm25", "pm10"])
        r = d["pm25"].corr(d["pm10"]) if len(d) >= 10 else float("nan")
        d = d.sample(MAX_SCATTER_POINTS, random_state=0) if len(d) > MAX_SCATTER_POINTS else d
        color = d["humidity_pct"]
        has_hum = color.notna().any()
        marker: dict = {"size": 6, "opacity": 0.75}
        if has_hum:
            marker.update(
                color=color,
                colorscale=sequential_scale(p),
                colorbar={"title": {"text": "Humidity (%)"}, "thickness": 12},
                showscale=True,
            )
        else:
            marker["color"] = p.accent
        fig = go.Figure(
            go.Scattergl(
                x=d["pm25"],
                y=d["pm10"],
                mode="markers",
                marker=marker,
                text=d["hover"],
                customdata=color,
                hovertemplate="%{text}<br>PM2.5 %{x:,.1f} µg/m³<br>PM10 %{y:,.1f} µg/m³"
                "<br>Humidity %{customdata:.0f}%<extra></extra>",
            )
        )
        fig.update_xaxes(title_text="PM2.5 (µg/m³)")
        fig.update_yaxes(title_text="PM10 (µg/m³)")
        apply_theme(fig, p, height=CHART_HEIGHT["default"], legend=False)
        fig.update_layout(hovermode="closest")
        _chart(fig, "pm_scatter")
        if not pd.isna(r):
            _takeaway(
                f"PM2.5 and PM10 move together (r = {r:+.2f}): fine particles are a share of "
                "the coarse total, so a high PM10 hour usually has high PM2.5 too."
                if r >= 0.5
                else f"PM2.5 and PM10 are only loosely linked here (r = {r:+.2f})."
            )
        st.caption(
            "Concentrations in µg/m³; AQICN pollutant sub-indices are not mixed in. "
            + (
                f"Random sample of {MAX_SCATTER_POINTS:,} hours shown."
                if len(d) == MAX_SCATTER_POINTS
                else ""
            )
        )
    else:
        _takeaway("PM2.5 and PM10 are not both available, so no pair comparison is shown.")
    if len(have) >= 3:
        with st.expander("Scatter matrix of all pollutants"):
            d = df.dropna(subset=have)
            d = d.sample(MAX_SCATTER_POINTS, random_state=0) if len(d) > MAX_SCATTER_POINTS else d
            dims = [{"label": POLLUTANTS[f][0], "values": d[f]} for f in have]
            fig = go.Figure(
                go.Splom(
                    dimensions=dims,
                    marker={"color": p.accent_2, "size": 3, "opacity": 0.6},
                    showupperhalf=False,
                    diagonal_visible=True,
                )
            )
            apply_theme(fig, p, height=CHART_HEIGHT["tall"], legend=False)
            fig.update_layout(hovermode="closest")
            _chart(fig, "splom")
            st.caption("Pollutant concentrations (µg/m³), rows where all are present.")


def prevailing_sector(w: pd.DataFrame) -> tuple[str, float] | None:
    """Most frequent 16-point sector and its share of hours (direction wind blows from)."""
    if w.empty:
        return None
    sector = ((w["wind_direction_deg"] % 360 + 11.25) // 22.5).astype(int) % 16
    top = sector.value_counts().idxmax()
    return COMPASS[top], float((sector == top).mean())


def _wind_rain(df: pd.DataFrame, p: Palette) -> None:
    a, b = st.columns(2)
    with a:
        w = df.dropna(subset=["wind_speed_kmh", "wind_direction_deg"]).copy()
        if w.empty:
            empty_state(p, "No wind records", "Wind speed and direction are both required.")
        else:
            w["sector"] = ((w["wind_direction_deg"] % 360 + 11.25) // 22.5).astype(int) % 16
            w["cls"] = pd.cut(w["wind_speed_kmh"], bins=WIND_BINS, labels=WIND_LABELS, right=False)
            tbl = (
                w.groupby(["cls", "sector"], observed=False)
                .size()
                .unstack(fill_value=0)
                .reindex(columns=range(16), fill_value=0)
            )
            colors = sample_colorscale(
                [[0.0, p.accent], [0.5, p.accent_2], [1.0, p.warning]],
                [i / (len(WIND_LABELS) - 1) for i in range(len(WIND_LABELS))],
            )
            fig = go.Figure()
            for lab, col in zip(WIND_LABELS, colors, strict=True):
                fig.add_trace(
                    go.Barpolar(
                        r=(tbl.loc[lab] / len(w) * 100).round(2).tolist(),
                        theta=list(COMPASS),
                        name=f"{lab} km/h",
                        marker={"color": col},
                        hovertemplate="%{theta}<br>%{r:.1f}% of hours<extra>"
                        + lab
                        + " km/h</extra>",
                    )
                )
            apply_theme(fig, p, height=CHART_HEIGHT["tall"])
            fig.update_layout(
                polar={"radialaxis": {"title": {"text": "% of hours"}, "ticksuffix": "%"}},
                hovermode="closest",
            )
            _chart(fig, "windrose")
            top = prevailing_sector(w)
            if top:
                _takeaway(
                    f"Wind most often blows from the {top[0]} ({top[1]:.0%} of {len(w):,} hours)."
                )
    with b:
        r = df.dropna(subset=["precipitation_mm"]).copy()
        if r.empty:
            empty_state(p, "No precipitation records", icon_name="water_drop")
        else:
            r["wet"] = (r["precipitation_mm"] > WET_HOUR_MM).astype(float) * 100
            by_hour = r.groupby("hour")["wet"].mean().reindex(range(24))
            _bars(
                list(range(24)),
                by_hour.round(2).tolist(),
                p,
                "Hour of day (local)",
                "Wet hours (%)",
                "rain_hour",
                "%{y:.1f}% of hours wet",
            )
            _takeaway(
                f"{r['wet'].mean():.0f}% of hours were wet overall; rain is most frequent "
                f"around {int(by_hour.idxmax()):02d}:00 local time."
            )
            by_month = r.groupby("month")["wet"].mean()
            if len(by_month) >= 2:
                with st.expander("Wet hours by month"):
                    _bars(
                        [m.strftime("%b %Y") for m in by_month.index],
                        by_month.round(2).tolist(),
                        p,
                        "Month (local)",
                        "Wet hours (%)",
                        "rain_month",
                        "%{y:.1f}% of hours wet",
                    )
    st.caption(
        f"Wind rose shows the direction wind blows from, 16 sectors. "
        f"Wet hour = precipitation above {WET_HOUR_MM} mm."
    )


def _data_quality(df: pd.DataFrame, blob: dict, scale: AqiScale | None, p: Palette) -> None:
    names = [_label(f, scale)[0].split(" (")[0] for f in ALL_FIELDS]
    missing = (df[ALL_FIELDS].isna().mean() * 100).round(2)
    counts: Counter[str] = Counter()
    for fl in df["imputed_fields"]:
        counts.update(fl if isinstance(fl, list) else [])
    total = max(len(df), 1)
    rates = [counts.get(f, 0) / total * 100 for f in ALL_FIELDS]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=missing.to_numpy(),
            y=names,
            orientation="h",
            name="Missing",
            marker={"color": p.warning},
            hovertemplate="%{y}<br>%{x:.1f}% missing<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=rates,
            y=names,
            orientation="h",
            name="Imputed",
            marker={"color": p.accent_2},
            hovertemplate="%{y}<br>%{x:.1f}% of hours imputed<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Share of selected hours (%)", rangemode="tozero")
    fig.update_yaxes(autorange="reversed", title_text="Field")
    apply_theme(fig, p, height=CHART_HEIGHT["tall"])
    fig.update_layout(barmode="group")
    _chart(fig, "missing")
    _takeaway(quality_takeaway(df, scale))
    fa = blob["feature_availability"]
    with st.expander("Feature availability and daily gap map"):
        if fa:
            items = sorted(fa.items(), key=lambda kv: kv[1])
            fig = go.Figure(
                go.Bar(
                    x=[v for _, v in items],
                    y=[k for k, _ in items],
                    orientation="h",
                    marker={"color": p.success},
                    hovertemplate="%{y}<br>%{x:.1f}% available<extra></extra>",
                )
            )
            fig.update_xaxes(title_text="Feature availability (%)", range=[0, 100])
            fig.update_yaxes(title_text="Feature")
            apply_theme(
                fig, p, height=max(CHART_HEIGHT["compact"], 26 * len(items) + 80), legend=False
            )
            _chart(fig, "feature_avail")
            st.caption("Feature availability covers the whole stored history, not only the filter.")
        else:
            empty_state(p, "No feature availability reported", icon_name="rule")
        daily = df.groupby("day")[ALL_FIELDS].agg(lambda s: s.isna().mean() * 100)
        if len(daily) >= 1:
            fig = go.Figure(
                go.Heatmap(
                    z=daily.T.to_numpy(),
                    x=daily.index,
                    y=names,
                    zmin=0,
                    zmax=100,
                    colorscale=[[0.0, p.elevated], [1.0, p.critical]],
                    colorbar={"title": {"text": "% missing"}, "thickness": 12},
                    hovertemplate="%{y}<br>%{x|%d %b %Y}<br>%{z:.0f}% missing<extra></extra>",
                )
            )
            fig.update_xaxes(title_text="Day (local)")
            fig.update_yaxes(autorange="reversed", title_text="Field")
            apply_theme(fig, p, height=CHART_HEIGHT["tall"], legend=False)
            fig.update_layout(hovermode="closest")
            _chart(fig, "missing_heat")


# ----------------------------------------------------------------------------- page


def _selection_line(
    df: pd.DataFrame, start: datetime, end: datetime, tz: str, providers: list[str]
) -> None:
    expected = max(int((end - start).total_seconds() // 3600), 1)
    cov = min(df["observed_at"].nunique() / expected * 100, 100.0)
    period = (
        f"{fmt_local(start, tz, '%d %b')} – "
        f"{fmt_local(end - timedelta(seconds=1), tz, '%d %b %Y')} ({utc_offset_label(start, tz)})"
    )
    html(
        '<div class="aw-an-selection" role="status">'
        f"<span><b>{len(df):,}</b> observations</span>"
        f"<span><b>{esc(fmt_pct(cov, 1))}</b> of {expected:,} expected hours"
        f"{' · gaps present' if cov < 99 else ''}</span>"
        f"<span>{esc(period)}</span>"
        f"<span>Weather rows from {esc(', '.join(providers) or '—')}; AQI keeps its own source and "
        "scale</span></div>"
    )


def render() -> None:
    ctx = view_context()
    p = ctx.palette
    if ctx.city is None:
        no_city_state(p, ctx.service.mode)
        return
    if render_history(ctx):
        return
    cid, tz, mode = ctx.city.city_id, ctx.tz, ctx.service.mode
    full = _load(cid, mode, "", "")
    if not guard(p, without_review(_availability(full)), subject="Historical analytics"):
        return
    full_df: pd.DataFrame = full["df"]
    if full_df.empty:
        empty_state(
            p,
            "No historical observations stored",
            "This city has no stored observation history to analyse yet.",
            icon_name="query_stats",
        )
        return

    scale: AqiScale | None = full["scale"]
    lo_local = full_df["observed_at"].min().tz_convert(zone(tz)).date()
    hi_local = full_df["observed_at"].max().tz_convert(zone(tz)).date()
    default_start = max(lo_local, hi_local - timedelta(days=29))
    all_providers = sorted(full_df["provider"].dropna().unique().tolist())

    demo_note = (
        " · demonstration observations, not real measurements" if full["origin"] == "demo" else ""
    )
    html(
        '<div class="aw-an-meta">'
        f"{origin_badge(p, full['origin'], ', '.join(all_providers))}"
        f"<span>AQI scale: "
        f"{esc(AQI_SCALE_LABEL[scale] if scale else 'not reported')}"
        f"{demo_note}"
        "</span></div>"
    )

    _readiness_section(p, data_readiness(full_df, full))

    section("Explore the history", "Filters apply to every view below")
    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    with c1:
        field = st.selectbox(
            "Metric",
            ALL_FIELDS,
            format_func=lambda f: _axis(f, scale),
            key="analytics_metric",
        )
    with c2:
        picked = st.date_input(
            "Date range (city-local)",
            value=(default_start, hi_local),
            min_value=lo_local,
            max_value=hi_local,
            key=f"analytics_range_{cid}",
        )
    with c3:
        providers = st.multiselect(
            "Data sources",
            all_providers,
            default=all_providers,
            key=f"analytics_sources_{cid}",
        )

    if not (isinstance(picked, (tuple, list)) and len(picked) == 2):
        st.info("Select both a start and an end date.")
        return
    d0: date = picked[0]
    d1: date = picked[1]
    z = zone(tz)
    start = datetime(d0.year, d0.month, d0.day, tzinfo=z).astimezone(UTC)
    end_day = d1 + timedelta(days=1)
    end = datetime(end_day.year, end_day.month, end_day.day, tzinfo=z).astimezone(UTC)
    blob = _load(cid, mode, start.isoformat(), end.isoformat())
    if blob["state"] not in ("available", "partial"):
        guard(p, _availability(blob), subject="Historical analytics")
        return
    df: pd.DataFrame = blob["df"]
    if providers:
        df = df[df["provider"].isin(providers)]

    if df.empty:
        empty_state(
            p,
            "No observations match the filters",
            "Widen the date range or select more data sources.",
            icon_name="filter_alt_off",
        )
        return

    local = _localize(df, tz)
    _selection_line(local, start, end, tz, sorted(local["provider"].dropna().unique().tolist()))

    label, unit = _label(field, scale)
    if local[field].notna().sum() == 0:
        empty_state(
            p,
            f"No {label} values in this selection",
            "Choose another metric, date range or data source.",
            icon_name="search_off",
        )
        # Data quality remains useful when the metric is absent.
        section("Data quality", "Field completeness for this selection")
        _data_quality(local, blob, scale, p)
        return

    views = [
        "Time series",
        "Distributions",
        "Seasonality",
        "Correlations",
        "Pollutants",
        "Wind & rain",
        "Data quality",
    ]
    view = st.segmented_control(
        "Analytics view",
        views,
        default="Time series",
        key="analytics_view",
        label_visibility="collapsed",
    )
    view = view or "Time series"
    if view == "Time series":
        section(f"{label} over time", f"Hourly, local time ({utc_offset_label(start, tz)})")
        _time_series(local, field, scale, p)
    elif view == "Distributions":
        section(f"{label} distribution", "How often each value occurred")
        _distributions(local, field, scale, p)
    elif view == "Seasonality":
        section(f"{label} seasonality", "Local clock and calendar patterns")
        _seasonality(local, field, scale, p)
    elif view == "Correlations":
        section("Field correlations", "Which fields move together")
        _correlations(local, scale, p)
    elif view == "Pollutants":
        section("Pollutant relationships", "Concentrations, µg/m³")
        _pollutants(local, p)
    elif view == "Wind & rain":
        section("Wind and rainfall", "Direction, speed and wet-hour patterns")
        _wind_rain(local, p)
    else:
        section("Data quality", "Missing and imputed values in this selection")
        _data_quality(local, blob, scale, p)
    html(
        '<div class="aw-footnote">Charts are descriptive statistics of stored hourly '
        "observations; they are not forecasts.</div>"
    )


if __name__ == "__main__":
    render()
