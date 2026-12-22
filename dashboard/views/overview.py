"""Weather Overview: intelligence first (summary, changes, risks, reliability), then exploration.

Reading order: current conditions -> executive summary -> what changes next and risks ->
forecast reliability -> next-24-hours strip -> hour scrubber with an "at this hour" panel ->
forecast chart, temperature + precipitation, wind -> hourly strip -> report.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

import plotly.graph_objects as go
import streamlit as st

from dashboard.components import charts
from dashboard.components.alerts import alert_card
from dashboard.components.empty_states import availability_state, empty_state, guard, no_city_state
from dashboard.components.intelligence import (
    callout,
    chip,
    factor_grid,
    insight_list,
    stat_strip,
    summary_panel,
)
from dashboard.components.layout import html, icon, section
from dashboard.components.metric_cards import sparkline_svg
from dashboard.components.navigation import ViewContext, view_context
from dashboard.components.retro_review import render_replay
from dashboard.components.status_panel import badge, cache_badge, origin_badge, primary_cache
from dashboard.components.weather_viz import (
    compass_figure,
    forecast_hours,
    hours_ahead,
    local_label,
    point_at,
    temp_precip_figure,
    wind_arrow_svg,
    wind_timeline_figure,
)
from dashboard.services.contracts import (
    AqiScale,
    CacheStatus,
    CurrentConditions,
    ForecastBundle,
    Output,
    OutputSeries,
    WeatherReport,
    unavailable,
)
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette, Tone
from dashboard.utils.formatting import (
    AQI_SCALE_LABEL,
    OPENWEATHER_CATEGORY,
    OUTPUT_META,
    compass,
    esc,
    fmt_ago,
    fmt_aqi,
    fmt_number,
    fmt_output,
    fmt_pct,
    fmt_wind,
    is_missing,
    md,
    safe,
    us_epa_category,
)
from dashboard.utils.insights import (
    NO_ALERTS_LINE,
    executive_summary,
    merge_audiences,
    ranked_alerts,
    reliability_factors,
    significant_changes,
    source_kind_label,
)
from dashboard.utils.timezones import (
    fmt_local,
    fmt_local_hour,
    local_hover,
    to_local,
    utc_offset_label,
)

METRIC_KEY = "overview_metric"
HOUR_KEY = "overview_hour"
STALE_AFTER_MIN = 30
CHANGES_SHOWN = 4
RISKS_SHOWN = 3
SUMMARY_PROVENANCE = "Deterministic summary of returned values"
RELIABILITY_NOTE = (
    "Factors are shown separately on purpose: folding them into one score would imply a "
    "precision the underlying data does not support."
)
GENERATION_META: dict[str, tuple[str, Tone]] = {
    "demo": ("Demonstration report", "demo"),
    "llm": ("LLM-generated", "accent"),
    "deterministic_fallback": ("Deterministic fallback", "info"),
}
AQI_SHORT = {
    AqiScale.US_EPA: "US AQI",
    AqiScale.AQICN_REPORTED: "AQICN",
    AqiScale.OPENWEATHER_1_TO_5: "/ 5",
}


# ----------------------------------------------------------------------------- status bands


def _band(value: float | None, bands: Sequence[tuple[float, str, Tone]], top: tuple[str, Tone]):
    if is_missing(value):
        return None
    for upper, label, tone in bands:
        if value < upper:  # type: ignore[operator]
            return label, tone
    return top


def aqi_status(value: float | None, scale: AqiScale | None) -> tuple[str, Tone] | None:
    """Category only where the scale validates one; AQICN gets an explicit index badge."""
    if is_missing(value) or scale is None:
        return None
    if scale == AqiScale.OPENWEATHER_1_TO_5:
        n = int(value)  # type: ignore[arg-type]
        tone: Tone = "success" if n <= 2 else "warning" if n == 3 else "critical"
        return f"Category: {OPENWEATHER_CATEGORY.get(n, 'Unknown')}", tone
    if scale == AqiScale.US_EPA:
        band = us_epa_category(value)
        return (band[0], band[1]) if band else None  # type: ignore[return-value]
    return "AQICN index", "neutral"


def uv_status(value: float | None) -> tuple[str, Tone] | None:
    """WHO UV index exposure categories."""
    if is_missing(value):
        return None
    v = int(value + 0.5)  # type: ignore[operator]
    if v <= 2:
        return "Low", "success"
    if v <= 5:
        return "Moderate", "warning"
    if v <= 7:
        return "High", "warning"
    if v <= 10:
        return "Very high", "critical"
    return "Extreme", "critical"


def temperature_status(c: float | None) -> tuple[str, Tone] | None:
    return _band(
        c,
        [
            (0, "Freezing", "info"),
            (10, "Cold", "info"),
            (18, "Cool", "neutral"),
            (26, "Mild", "success"),
            (32, "Warm", "warning"),
            (38, "Hot", "critical"),
        ],
        ("Extreme heat", "critical"),
    )


def humidity_status(pct: float | None) -> tuple[str, Tone] | None:
    return _band(
        pct,
        [(30, "Dry", "warning"), (60, "Comfortable", "success"), (80, "Humid", "warning")],
        ("Very humid", "warning"),
    )


def wind_status(kmh: float | None) -> tuple[str, Tone] | None:
    return _band(
        kmh,
        [
            (2, "Calm", "success"),
            (20, "Light", "success"),
            (39, "Moderate", "warning"),
            (62, "Strong", "critical"),
        ],
        ("Gale-force", "critical"),
    )


def precip_status(mm: float | None, prob: float | None) -> tuple[str, Tone] | None:
    if is_missing(mm) and is_missing(prob):
        return None
    if not is_missing(mm) and mm >= 0.1:  # type: ignore[operator]
        return "Raining", "info"
    if not is_missing(prob) and prob >= 60:  # type: ignore[operator]
        return "Rain likely", "warning"
    if not is_missing(prob) and prob >= 30:  # type: ignore[operator]
        return "Rain possible", "neutral"
    return "Dry", "success"


# ----------------------------------------------------------------------------- series helpers


def _usable(series: OutputSeries | None) -> OutputSeries | None:
    if series is None or not series.availability.ok or not series.forecast:
        return None
    return series


def _points(series: OutputSeries | None) -> list[tuple[datetime, float]]:
    if series is None or not series.availability.ok:
        return []
    return [(pt.at, pt.value) for pt in series.forecast if pt.value is not None]


def _spark(series: OutputSeries | None, now_value: float | None):
    """Last-24h history + next-24h forecast; falls back to the current value as the anchor."""
    series = _usable(series)
    if series is None:
        return None, None
    hist = [pt.value for pt in series.history[-24:]]
    fut = [pt.value for pt in series.forecast]
    if not any(v is not None for v in hist):
        hist = [] if is_missing(now_value) else [now_value]
    if not hist:
        return fut, None
    return [*hist, *fut], len(hist)


def _forecast_label(fc: ForecastBundle) -> str:
    if fc.origin == "provider_forecast":
        return f"Provider forecast ({fc.provider})"
    if fc.origin == "demo":
        return "Forecast (demo)"
    return "AgentWeather forecast"


def _upcoming_provider_points(fc: ForecastBundle, now: datetime) -> ForecastBundle:
    """Use native valid times within the displayed window, without filling gaps."""
    series = {}
    end = now + timedelta(hours=24)
    for out, product in fc.series.items():
        points = [
            point
            for point in product.forecast
            if now < point.at <= end and not is_missing(point.value)
        ]
        if points and product.availability.ok:
            series[out] = product.model_copy(update={"forecast": points})
    if not series and fc.availability.ok:
        return fc.model_copy(
            update={
                "series": series,
                "availability": unavailable("No provider points in the next 24 hours."),
            }
        )
    return fc.model_copy(update={"series": series})


# ----------------------------------------------------------------------------- hero


def _fact(key: str, value: str, extra: str = "") -> str:
    more = f'<div class="k aw-ov-fact-note">{esc(extra)}</div>' if extra else ""
    k, v = f'<div class="k">{esc(key)}</div>', f'<div class="v">{value}</div>'
    return f'<div class="aw-fact">{k}{v}{more}</div>'


def _hero(ctx: ViewContext, cur: CurrentConditions) -> None:
    p, city = ctx.palette, ctx.city
    assert city is not None
    tz = city.timezone
    region = f"{esc(city.region)}, " if city.region else ""
    clock = "Snapshot" if ctx.service.mode == "demo" else "Local time"
    age_min = None if cur.observed_at is None else (ctx.now - cur.observed_at).total_seconds() / 60
    stale = ""
    if age_min is not None and age_min > STALE_AFTER_MIN:
        stale = badge(p, "Delayed observation", "warning", "history")
    kind = source_kind_label(cur.source_kind)[0] if cur.source_kind else ""
    uv = uv_status(cur.uv_index)
    aqi = aqi_status(cur.aqi, cur.aqi_scale)
    scale = AQI_SCALE_LABEL.get(cur.aqi_scale) if cur.aqi_scale else None
    aqi_text = fmt_aqi(cur.aqi, cur.aqi_scale)
    if aqi and cur.aqi_scale != AqiScale.OPENWEATHER_1_TO_5:
        aqi_text = f"{aqi_text} · {aqi[0]}"
    facts = "".join(
        [
            _fact("Humidity", esc(fmt_pct(cur.humidity_pct))),
            _fact("Wind", esc(fmt_wind(cur.wind_speed_kmh, cur.wind_direction_deg))),
            _fact(
                "UV index",
                esc(fmt_number(cur.uv_index, 1) + (f" · {uv[0]}" if uv else "")),
                "WHO exposure category",
            ),
            _fact("Rain probability", esc(fmt_pct(cur.rain_probability_pct))),
            _fact("Precipitation", esc(fmt_output(Output.PRECIPITATION, cur.precipitation_mm))),
            _fact("Air quality", esc(aqi_text), scale or ""),
        ]
    )
    feels = fmt_output(Output.TEMPERATURE, cur.feels_like_c)
    hi = fmt_output(Output.TEMPERATURE, cur.high_c)
    rng = f"{hi} / {fmt_output(Output.TEMPERATURE, cur.low_c)}"
    html(
        '<div class="aw-hero aw-ov-hero" role="region" aria-label="Current conditions">'
        '<div class="aw-hero-grid">'
        '<div><div class="aw-hero-city">'
        f"{icon('location_on', size=16)}<b>{esc(city.name)}</b> · {region}{esc(city.country_name)}"
        f" {origin_badge(p, cur.origin, cur.provider)}{stale}</div>"
        f'<div class="aw-hero-temp">{icon(cur.condition_icon) if cur.condition else ""}'
        f"<span>{esc(fmt_output(Output.TEMPERATURE, cur.temperature_c))}</span></div>"
        f'<div class="aw-hero-cond">{safe(cur.condition, 60) or "Condition unavailable"}'
        f" · Feels like {esc(feels)}</div>"
        + (
            f'<div class="aw-hero-meta">Today (estimated) high / low <b>{esc(rng)}</b></div>'
            if cur.high_c is not None or cur.low_c is not None
            else ""
        )
        + f'<div class="aw-hero-meta">{esc(clock)} '
        f"{esc(fmt_local(ctx.now, tz, '%A %d %B %Y, %H:%M'))} {esc(utc_offset_label(ctx.now, tz))}"
        "</div>"
        f'<div class="aw-hero-meta">Observed {esc(fmt_local(cur.observed_at, tz, "%H:%M"))} '
        f"({esc(fmt_ago(cur.observed_at, ctx.now))}) · {esc(cur.provider)}"
        f"{' · ' + esc(kind) if kind else ''}</div></div>"
        f'<div class="aw-hero-facts">{facts}</div></div></div>'
    )


def _provenance(
    ctx: ViewContext, cur: CurrentConditions, fc: ForecastBundle, primary: CacheStatus | None
) -> None:
    """One-line source credibility and freshness strip under the hero."""
    p = ctx.palette
    parts: list[str] = []
    if cur.source_kind:
        label, tip = source_kind_label(cur.source_kind)
        parts.append(chip(p, f"Observation: {label}", icon_name="sensors", title=tip))
    if fc.availability.ok and fc.series:
        parts.append(chip(p, _forecast_label(fc), icon_name="query_stats", title="Forecast source"))
    if primary is not None:
        parts.append(cache_badge(p, primary.state, primary.product))
        parts.append(
            '<span class="aw-ov-prov-age">Cache updated '
            f"{esc(fmt_ago(primary.last_updated_at, ctx.now))}"
            f" · provider {esc(primary.provider)}</span>"
        )
    if parts:
        html(
            '<div class="aw-ov-prov" role="group" aria-label="Data freshness and sources">'
            + "".join(parts)
            + "</div>"
        )


# ----------------------------------------------------------------------------- intelligence


def _changes(ctx: ViewContext, fc: ForecastBundle) -> None:
    p, tz = ctx.palette, ctx.tz
    section("What changes next", "Threshold crossings and named display rules, city-local time")
    items = significant_changes(fc, tz)
    labels = {i.key: local_label(i.at, tz, "%a %H:%M") for i in items if i.at is not None}
    insight_list(
        p,
        items,
        limit=CHANGES_SHOWN,
        time_labels=labels,
        empty_text="No threshold crossings or notable shifts in the forecast window.",
    )
    if len(items) > CHANGES_SHOWN:
        with st.expander(f"All {len(items)} forecast changes", icon=":material/expand_more:"):
            insight_list(p, items, time_labels=labels)


def _risks(ctx: ViewContext, alerts) -> None:
    p, tz = ctx.palette, ctx.tz
    live = ctx.service.mode != "demo"
    section(
        "Current-condition screening" if live else "Risk priority",
        "Private screening findings. Consult local authorities for official alerts."
        if live
        else "Active first, then upcoming; by severity",
    )
    ranked = ranked_alerts(alerts, ctx.now)
    if not ranked:
        empty_state(
            p,
            "No current screening findings returned" if live else "No alert records returned",
            "Screening may be incomplete when inputs are unavailable."
            if live
            else "This is not an all-clear. Check the forecast changes for values that cross an "
            "alert threshold.",
            icon_name="notifications_off",
            tone="neutral",
        )
        return
    cards = [
        alert_card(p, a, tz, ctx.now, state=state, audiences=audiences)
        for a, state, audiences in merge_audiences(ranked)
    ]
    html("".join(cards[:RISKS_SHOWN]))
    if len(cards) > RISKS_SHOWN:
        with st.expander(f"{len(cards) - RISKS_SHOWN} more", icon=":material/expand_more:"):
            html("".join(cards[RISKS_SHOWN:]))
    st.caption("Ranking rule: active before upcoming, then severity, then start time.")


def _reliability(
    ctx: ViewContext, fc: ForecastBundle, primary: CacheStatus | None, provider_only: bool
) -> None:
    p = ctx.palette
    section("Forecast reliability", "Source, freshness, uncertainty and model evidence")
    perf = ctx.service.get_model_performance(ctx.city_id or "")
    factor_grid(p, reliability_factors(fc, primary, ctx.now, perf), note=RELIABILITY_NOTE)
    if provider_only:
        callout(
            p,
            f"This forecast comes from {fc.provider}. It is not produced or validated by "
            "AgentWeather models, so no AgentWeather accuracy evidence applies to it.",
            tone="warning",
            icon_name="warning",
            title="Not validated by AgentWeather models",
        )


# ----------------------------------------------------------------------------- 24h strip


def _day_strip(ctx: ViewContext, cur: CurrentConditions, fc: ForecastBundle) -> None:
    p, tz = ctx.palette, ctx.tz
    section("Next 24 hours", "Range and peak per output; line = last 24 h (solid) and forecast")
    s = fc.series

    def cell(out: Output, value: str, sub: str, now_value: float | None) -> tuple[str, str, str]:
        spark, split = _spark(s.get(out), now_value)
        line = (
            sparkline_svg(
                spark,
                p.accent,
                split=split,
                muted_color=p.observed,
                label=f"{OUTPUT_META[out]['label']} trend",
            )
            if spark
            else ""
        )
        return (
            OUTPUT_META[out]["label"],
            esc(value),
            f'{esc(sub)}<div class="aw-ov-spark">{line}</div>',
        )

    ok = cur.availability.ok
    items: list[tuple[str, str, str]] = []

    t = _points(s.get(Output.TEMPERATURE))
    if t:
        lo, hi = min(v for _, v in t), max(v for _, v in t)
        at_hi = next(a for a, v in t if v == hi)
        items.append(
            cell(
                Output.TEMPERATURE,
                f"{fmt_output(Output.TEMPERATURE, lo, with_unit=False)}–"
                f"{fmt_output(Output.TEMPERATURE, hi)}",
                f"peak {fmt_local_hour(at_hi, tz)}",
                cur.temperature_c if ok else None,
            )
        )
    else:
        items.append(cell(Output.TEMPERATURE, "—", "forecast unavailable", None))

    r = _points(s.get(Output.RAIN_PROBABILITY))
    if r:
        at_pk, pk = max(r, key=lambda tv: tv[1])[0], max(v for _, v in r)
        items.append(
            cell(
                Output.RAIN_PROBABILITY,
                f"peak {pk:.0f}%",
                f"at {fmt_local_hour(at_pk, tz)}",
                cur.rain_probability_pct if ok else None,
            )
        )
    else:
        items.append(cell(Output.RAIN_PROBABILITY, "—", "forecast unavailable", None))

    pr = _points(s.get(Output.PRECIPITATION))
    if pr:
        wet = max(pr, key=lambda tv: tv[1])
        items.append(
            cell(
                Output.PRECIPITATION,
                fmt_output(Output.PRECIPITATION, sum(v for _, v in pr)),
                f"total · wettest {fmt_local_hour(wet[0], tz)}" if wet[1] > 0 else "total · dry",
                cur.precipitation_mm if ok else None,
            )
        )
    else:
        items.append(cell(Output.PRECIPITATION, "—", "forecast unavailable", None))

    h = _points(s.get(Output.HUMIDITY))
    if h:
        items.append(
            cell(
                Output.HUMIDITY,
                f"{min(v for _, v in h):.0f}–{max(v for _, v in h):.0f}%",
                "range",
                cur.humidity_pct if ok else None,
            )
        )
    else:
        items.append(cell(Output.HUMIDITY, "—", "forecast unavailable", None))

    u = _points(s.get(Output.UV))
    if u:
        at_u, pk_u = max(u, key=lambda tv: tv[1])
        cat = uv_status(pk_u)
        items.append(
            cell(
                Output.UV,
                f"peak {pk_u:.1f}",
                f"{cat[0] if cat else ''} at {fmt_local_hour(at_u, tz)}",
                cur.uv_index if ok else None,
            )
        )
    else:
        items.append(cell(Output.UV, "—", "forecast unavailable", None))

    w = _points(s.get(Output.WIND_SPEED))
    if w:
        at_w, pk_w = max(w, key=lambda tv: tv[1])
        items.append(
            cell(
                Output.WIND_SPEED,
                f"{pk_w:.0f} km/h",
                f"peak at {fmt_local_hour(at_w, tz)}",
                cur.wind_speed_kmh if ok else None,
            )
        )
    else:
        items.append(cell(Output.WIND_SPEED, "—", "forecast unavailable", None))

    a = _points(s.get(Output.AQI))
    scale = fc.aqi_scale
    if a and scale is not None:
        lo_a, hi_a = min(v for _, v in a), max(v for _, v in a)
        if scale == AqiScale.OPENWEATHER_1_TO_5:
            val = f"{int(lo_a)}–{int(hi_a)} of 5"
        else:
            val = f"{lo_a:.0f}–{hi_a:.0f}"
        items.append(cell(Output.AQI, val, AQI_SCALE_LABEL[scale], cur.aqi if ok else None))
    else:
        items.append(cell(Output.AQI, "—", "forecast unavailable", None))
    stat_strip(items)


# ----------------------------------------------------------------------------- explorer


def _hour_choice(ctx: ViewContext, fc: ForecastBundle, hours: list[datetime]) -> datetime | None:
    if not hours:
        return None
    tz = ctx.tz
    opts = list(range(len(hours)))
    if st.session_state.get(HOUR_KEY) not in opts:
        st.session_state.pop(HOUR_KEY, None)

    def label(i: int) -> str:
        ahead = hours_ahead(hours[i], fc.forecast_origin)
        lead = f"+{ahead}h · " if ahead is not None else ""
        return f"{lead}{local_label(hours[i], tz, '%a %H:%M')}"

    idx = st.select_slider(
        f"Forecast hour (city-local time, {tz})",
        options=opts,
        format_func=label,
        key=HOUR_KEY,
        help="Move through the next 24 hours; the panel below and the chart markers follow.",
    )
    return hours[idx]


def _hour_cell(label: str, value: str, sub: str = "", badge_html: str = "") -> str:
    sub_html = f'<div class="aw-ov-hc-sub">{sub}</div>' if sub else ""
    return (
        '<div class="aw-ov-hc" role="listitem">'
        f'<div class="aw-ov-hc-label">{esc(label)}</div>'
        f'<div class="aw-ov-hc-value">{value}</div>{badge_html}{sub_html}</div>'
    )


def _interval(out: Output, pt) -> str:
    if pt is None or pt.lower is None or pt.upper is None:
        return ""
    lo = fmt_output(out, pt.lower, with_unit=False)
    return f"interval {lo}–{fmt_output(out, pt.upper)}"


def _hour_panel(ctx: ViewContext, cur: CurrentConditions, fc: ForecastBundle, at: datetime) -> None:
    p, tz = ctx.palette, ctx.tz
    ahead = hours_ahead(at, fc.forecast_origin)
    head = (
        f"{'+' + str(ahead) + 'h · ' if ahead is not None else ''}"
        f"{fmt_local(at, tz, '%A %H:%M')} ({utc_offset_label(at, tz)})"
    )

    def pt(out: Output):
        return point_at(fc.series.get(out), at)

    def val(out: Output) -> float | None:
        x = pt(out)
        return None if x is None else x.value

    def b(status) -> str:
        return badge(p, status[0], status[1]) if status else ""

    cells: list[str] = []
    t = val(Output.TEMPERATURE)
    delta = ""
    if t is not None and cur.availability.ok and not is_missing(cur.temperature_c):
        delta = f"{t - cur.temperature_c:+.1f}°C vs current observation"  # type: ignore[operator]
    cells.append(
        _hour_cell(
            "Temperature",
            esc(fmt_output(Output.TEMPERATURE, t)),
            esc(
                " · ".join(
                    x for x in (_interval(Output.TEMPERATURE, pt(Output.TEMPERATURE)), delta) if x
                )
            ),
            b(temperature_status(t)),
        )
    )
    pr, rp = val(Output.PRECIPITATION), val(Output.RAIN_PROBABILITY)
    cells.append(
        _hour_cell(
            "Precipitation",
            esc(fmt_output(Output.PRECIPITATION, pr)),
            esc(_interval(Output.PRECIPITATION, pt(Output.PRECIPITATION))),
            b(precip_status(pr, rp)),
        )
    )
    cells.append(
        _hour_cell(
            "Rain probability",
            esc(fmt_output(Output.RAIN_PROBABILITY, rp)),
            esc(_interval(Output.RAIN_PROBABILITY, pt(Output.RAIN_PROBABILITY))),
        )
    )
    hu = val(Output.HUMIDITY)
    cells.append(
        _hour_cell(
            "Humidity",
            esc(fmt_output(Output.HUMIDITY, hu)),
            esc(_interval(Output.HUMIDITY, pt(Output.HUMIDITY))),
            b(humidity_status(hu)),
        )
    )
    uv = val(Output.UV)
    cells.append(
        _hour_cell(
            "UV index",
            esc(fmt_output(Output.UV, uv)),
            esc(_interval(Output.UV, pt(Output.UV))),
            b(uv_status(uv)),
        )
    )
    ws, wd = val(Output.WIND_SPEED), val(Output.WIND_DIRECTION)
    cells.append(
        _hour_cell(
            "Wind speed",
            esc(fmt_output(Output.WIND_SPEED, ws)),
            esc(_interval(Output.WIND_SPEED, pt(Output.WIND_SPEED))),
            b(wind_status(ws)),
        )
    )
    cells.append(
        _hour_cell(
            "Wind direction",
            f"{wind_arrow_svg(wd)}<span>{esc('from ' + compass(wd) if not is_missing(wd) else '—')}"
            "</span>",
            esc(
                f"{wd:.0f}° (meteorological: where the wind comes from)"
                if not is_missing(wd)
                else ""
            ),
        )
    )
    aq = val(Output.AQI)
    scale = fc.aqi_scale
    aqi_sub = AQI_SCALE_LABEL[scale] if scale else "scale not reported"
    cells.append(
        _hour_cell(
            "Air quality",
            esc(fmt_aqi(aq, scale)),
            esc(aqi_sub),
            b(aqi_status(aq, scale)),
        )
    )
    html(
        f'<div class="aw-ov-hour" role="region" aria-label="Forecast at the selected hour">'
        f'<div class="aw-ov-hour-head">{icon("schedule", size=16)}<b>{esc(head)}</b>'
        f"<span>{esc(_forecast_label(fc))}</span></div>"
        f'<div class="aw-ov-hc-grid" role="list">{"".join(cells)}</div></div>'
    )


def _aqi_axes(fig, scale: AqiScale | None) -> None:
    if scale is None:
        return
    fig.update_yaxes(title_text=AQI_SCALE_LABEL[scale])
    if scale == AqiScale.OPENWEATHER_1_TO_5:
        fig.update_yaxes(
            tickmode="array",
            tickvals=[1, 2, 3, 4, 5],
            ticktext=[f"{k} · {v}" for k, v in OPENWEATHER_CATEGORY.items()],
            range=[0.5, 5.5],
        )


def _chart(ctx: ViewContext, fc: ForecastBundle, selected: datetime | None) -> None:
    from dashboard.components.weather_viz import add_hour_marker

    p = ctx.palette
    section("Forecast chart", "Observed history and forecast; marker = selected hour")
    options = [o.value for o in Output]
    choice = st.segmented_control(
        "Forecast output",
        options=options,
        format_func=lambda v: OUTPUT_META[Output(v)]["label"],
        default=Output.TEMPERATURE.value,
        key=METRIC_KEY,
        label_visibility="collapsed",
    )
    out = Output(choice or Output.TEMPERATURE.value)
    series = fc.series.get(out)
    label = OUTPUT_META[out]["label"]
    if series is None or not series.availability.ok or not series.forecast:
        reason = series.availability.reason if series is not None else None
        empty_state(
            p,
            f"{label} forecast unavailable",
            reason or "No forecast series is available for this output.",
            icon_name="query_stats",
            tone="warning",
        )
        return
    fl = _forecast_label(fc)
    with st.container(border=True):
        if out == Output.WIND_DIRECTION:
            fig = charts.wind_direction_figure(
                series, fc.series.get(Output.WIND_SPEED), ctx.tz, p, height=CHART_HEIGHT["default"]
            )
        else:
            fig = charts.forecast_figure(
                series,
                ctx.tz,
                p,
                origin=fc.forecast_origin,
                height=CHART_HEIGHT["default"],
                forecast_label=fl,
            )
            if out == Output.AQI:
                _aqi_axes(fig, fc.aqi_scale)
            if selected is not None:
                add_hour_marker(fig, selected, ctx.tz, p, "Selected hour")
        charts.render(fig, key=f"overview_chart_{out.value}")
    model = (
        f"Model version {series.model_version}"
        if series.model_version
        else "No AgentWeather model version (not an AgentWeather prediction)"
        if fc.origin == "provider_forecast"
        else "Model version not reported"
    )
    if out == Output.WIND_DIRECTION:
        shape = "Each marker is a forecast hour; distance from centre = hours ahead."
    elif series.has_uncertainty:
        shape = "Shaded band = prediction interval supplied with the forecast."
    else:
        shape = "No prediction interval is available for this series."
    st.caption(f"{md(fl)} · {md(model)} · {shape} Solid = observed, dashed/hatched = forecast.")


def _provider_chart(ctx: ViewContext, fc: ForecastBundle) -> None:
    section("Explore the provider forecast", "Native forecast times in the next 24 hours")
    output = st.selectbox(
        "Forecast output",
        list(fc.series),
        format_func=lambda out: OUTPUT_META[out]["label"],
        key="overview_provider_output",
    )
    series = fc.series[output]
    points = sorted(series.forecast, key=lambda point: point.at)
    times = [point.at for point in points]
    local_times = local_hover(times, ctx.tz)
    trace = go.Bar if output == Output.PRECIPITATION else go.Scatter
    style = (
        {"marker_color": ctx.palette.forecast, "width": 90 * 60 * 1000}
        if output == Output.PRECIPITATION
        else {"mode": "markers", "marker": {"color": ctx.palette.forecast, "size": 8}}
    )
    fig = go.Figure(
        trace(
            x=times,
            y=[point.value for point in points],
            name=OUTPUT_META[output]["label"],
            customdata=local_times,
            hovertemplate=f"%{{customdata}}<br>%{{y:.2f}} {esc(series.unit)}<extra></extra>",
            **style,
        )
    )
    apply_theme(fig, ctx.palette, height=CHART_HEIGHT["default"])
    fig.update_xaxes(title_text="Valid time (UTC)", tickformat="%H:%M\n%d %b")
    fig.update_yaxes(title_text=f"{OUTPUT_META[output]['label']} ({series.unit})")
    charts.render(fig, key="overview_native_provider")
    st.caption(
        f"{md(_forecast_label(fc))}. Each mark is a supplied provider value. "
        f"Hover shows local valid times in {md(ctx.tz)}. No hourly points are interpolated."
    )
    if output == Output.PRECIPITATION:
        st.caption(f"Each value covers the provider accumulation interval ({md(series.unit)}).")
    with st.expander("Forecast values"):
        st.dataframe(
            {
                "Local valid time": local_times,
                f"Value ({series.unit})": [point.value for point in points],
            },
            hide_index=True,
        )


def _temp_precip(ctx: ViewContext, fc: ForecastBundle, selected: datetime | None) -> None:
    p, tz = ctx.palette, ctx.tz
    section("Temperature and precipitation", "Hourly forecast, city-local time")
    fig = temp_precip_figure(fc, tz, p, selected=selected)
    if fig is None:
        empty_state(
            p,
            "Temperature and precipitation unavailable",
            "Neither series is available for this city.",
            icon_name="query_stats",
            tone="warning",
        )
        return
    with st.container(border=True):
        charts.render(fig, key="overview_temp_precip")
    temps = _points(fc.series.get(Output.TEMPERATURE))
    rain = _points(fc.series.get(Output.PRECIPITATION))
    bits = []
    if temps:
        hi = max(temps, key=lambda tv: tv[1])
        lo = min(temps, key=lambda tv: tv[1])
        bits.append(
            f"Warmest {fmt_output(Output.TEMPERATURE, hi[1])} at {fmt_local_hour(hi[0], tz)}, "
            f"coolest {fmt_output(Output.TEMPERATURE, lo[1])} at {fmt_local_hour(lo[0], tz)}."
        )
    if rain:
        total = sum(v for _, v in rain)
        bits.append(
            f"Total precipitation {fmt_output(Output.PRECIPITATION, total)} over the window."
            if total > 0
            else "No precipitation forecast in the window."
        )
    st.caption(
        " ".join(bits) + f" {md(_forecast_label(fc))}. Line = temperature (left axis); "
        "bars = precipitation (right axis)."
    )


def _wind(ctx: ViewContext, fc: ForecastBundle, selected: datetime | None) -> None:
    p, tz = ctx.palette, ctx.tz
    section("Wind", "Speed and direction; direction is where the wind comes from")
    arrows = wind_timeline_figure(fc, tz, p, selected=selected)
    if arrows is None:
        empty_state(
            p,
            "Wind forecast unavailable",
            "No wind speed series is available for this city.",
            icon_name="air",
            tone="warning",
        )
        return
    left, right = st.columns([1.7, 1], gap="medium")
    with left, st.container(border=True):
        charts.render(arrows, key="overview_wind_arrows")
    dial = compass_figure(fc, tz, p, selected=selected)
    with right:
        if dial is None:
            empty_state(
                p,
                "Wind direction unavailable",
                "No direction series was returned, so no compass is drawn.",
                icon_name="explore_off",
            )
        else:
            with st.container(border=True):
                charts.render(dial, key="overview_wind_compass")
    ws = _points(fc.series.get(Output.WIND_SPEED))
    sel_text = ""
    if selected is not None:
        s_sel = next((v for a, v in ws if a == selected), None)
        d_sel = next(
            (v for a, v in _points(fc.series.get(Output.WIND_DIRECTION)) if a == selected), None
        )
        if s_sel is not None:
            sel_text = f"Selected hour: {fmt_wind(s_sel, d_sel)} (from {compass(d_sel)}). "
    st.caption(
        sel_text + "Arrows point where the wind blows to; hover text and the compass use the "
        "meteorological convention (direction the wind comes from, N at top, clockwise). "
        "Compass radius = speed in km/h."
    )


# ----------------------------------------------------------------------------- timeline


def _hour_icon(hour: int, rain_p: float | None, precip: float | None, uv: float | None):
    if (precip or 0) >= 0.1 or (rain_p or 0) >= 60:
        return "rainy", "Rain likely"
    if (rain_p or 0) >= 30:
        return "cloud", "Cloudy, chance of rain"
    night = (uv < 0.3) if uv is not None else (hour < 6 or hour >= 19)
    if night:
        return "clear_night", "Night"
    if uv is not None and uv >= 3:
        return "sunny", "Sunny"
    return "partly_cloudy_day", "Partly cloudy"


def _timeline(ctx: ViewContext, fc: ForecastBundle, selected: datetime | None) -> None:
    section("Hourly forecast", "Next 24 hours · icons derived from rain, precipitation and UV")
    by: dict[Output, dict[datetime, float | None]] = {
        out: {pt.at: pt.value for pt in s.forecast}
        for out, s in fc.series.items()
        if s.availability.ok
    }
    base = by.get(Output.TEMPERATURE) or next(iter(by.values()), {})
    hours = sorted(base)[:24]
    if not hours:
        empty_state(ctx.palette, "Hourly forecast unavailable", icon_name="schedule")
        return
    cells = []
    for at in hours:
        g = {o: by.get(o, {}).get(at) for o in Output}
        local = to_local(at, ctx.tz)
        ic, desc = _hour_icon(
            local.hour, g[Output.RAIN_PROBABILITY], g[Output.PRECIPITATION], g[Output.UV]
        )
        day = f"{local.strftime('%a')} " if local.hour == 0 else ""
        temp = "—" if is_missing(g[Output.TEMPERATURE]) else f"{g[Output.TEMPERATURE]:.0f}°"
        wind = fmt_wind(g[Output.WIND_SPEED], g[Output.WIND_DIRECTION])
        current = at == selected
        cls = "aw-hour aw-now" if current else "aw-hour"
        aria = ' aria-current="true"' if current else ""
        cells.append(
            f'<div class="{cls}" role="listitem" aria-label="{esc(desc)}" '
            f'title="{esc(desc)}"{aria}>'
            f'<div class="t">{esc(day + fmt_local_hour(at, ctx.tz))}</div>{icon(ic)}'
            f'<div class="v">{esc(temp)}</div>'
            f'<div class="s">{esc(fmt_pct(g[Output.RAIN_PROBABILITY]))} rain<br>{esc(wind)}</div>'
            "</div>"
        )
    html(
        f'<div class="aw-timeline" role="list" aria-label="Hourly forecast">{"".join(cells)}</div>'
    )


# ----------------------------------------------------------------------------- report


def _report_teaser(p: Palette, report: WeatherReport, tz: str, now: datetime) -> None:
    section("Latest weather report")
    if not report.availability.ok or not report.headline:
        availability_state(p, report.availability, subject="Weather report")
        return
    label, tone = GENERATION_META.get(report.generation or "", ("Unknown generation", "neutral"))
    summary = safe(report.summary, 280)
    html(
        '<div class="aw-card"><div class="aw-card-head"><span class="aw-label">'
        f"{icon('article', size=16)}AI weather report</span>{badge(p, label, tone)}</div>"
        f'<div class="aw-ov-report-head">{safe(report.headline, 160)}'
        f'</div><div class="aw-card-sub" style="display:block">{summary}</div>'
        f'<div class="aw-alert-meta">Generated {esc(fmt_local(report.generated_at, tz))} '
        f"({esc(fmt_ago(report.generated_at, now))})</div></div>"
    )
    try:
        st.page_link("views/weather_report.py", label="Read full report", icon=":material/article:")
    except Exception:  # Link target not registered (e.g. isolated page run).
        pass


# ----------------------------------------------------------------------------- page


def render() -> None:
    ctx = view_context()
    p = ctx.palette
    city = ctx.city
    if city is None:
        no_city_state(p, ctx.service.mode)
        return
    cur = ctx.service.get_current_conditions(city.city_id)
    fc = ctx.service.get_forecast(city.city_id)
    live = ctx.service.mode != "demo"
    native = live and fc.origin == "provider_forecast"
    if native:
        fc = _upcoming_provider_points(fc, ctx.now)
    fc_ok = fc.availability.ok and bool(fc.series)

    if not cur.availability.ok and not fc_ok:
        availability_state(p, cur.availability, subject="Weather data")
        if fc.availability.reason != cur.availability.reason:
            availability_state(p, fc.availability, subject="Forecast")
        render_replay(ctx)
        return

    statuses = ctx.service.get_cache_status(city.city_id)
    primary = primary_cache(statuses)
    alerts = ctx.service.get_alerts(city.city_id)
    cur_ok = cur.availability.ok

    if guard(p, cur.availability, subject="Current conditions"):
        _hero(ctx, cur)
        if fc_ok:
            _provenance(ctx, cur, fc, primary)

    provider_only = fc.origin == "provider_forecast"
    if not fc_ok:
        availability_state(p, fc.availability, subject="Forecast")
    elif fc.availability.state != "available" and not provider_only:
        guard(p, fc.availability, subject="Forecast")
    if fc_ok and provider_only:
        st.info(
            f"Forecasts below come from {md(fc.provider)}. "
            "Operational AgentWeather forecasts are unavailable."
            if live
            else "AgentWeather models are not initialized for this city. Forecasts below come from "
            f"{md(fc.provider)} and are not AgentWeather predictions.",
            icon=":material/info:",
        )

    # --- Intelligence first -------------------------------------------------------------
    lines = executive_summary(
        city.name,
        cur if cur_ok else None,
        fc if fc_ok and not native else None,
        [] if live else alerts,
        ctx.now,
        ctx.tz,
    )
    if live:
        lines.remove(NO_ALERTS_LINE)
    if native and fc_ok:
        lines.append("The provider forecast includes only the supplied valid times.")
    section("Executive summary", "What is happening and what to expect")
    summary_panel(p, lines, title="Today in " + city.name, provenance=SUMMARY_PROVENANCE)

    if fc_ok and native:
        _risks(ctx, alerts)
        _reliability(ctx, fc, primary, provider_only)
    elif fc_ok:
        left, right = st.columns([1.35, 1], gap="large")
        with left:
            _changes(ctx, fc)
        with right:
            _risks(ctx, alerts)
        _reliability(ctx, fc, primary, provider_only)
        if cur_ok:
            _day_strip(ctx, cur, fc)
    else:
        _risks(ctx, alerts)
        empty_state(
            p,
            "24-hour forecast unavailable",
            fc.availability.reason or "No forecast has been issued for this city.",
            icon_name="query_stats",
            tone="warning",
        )

    # --- Explore ------------------------------------------------------------------------
    if fc_ok and native:
        _provider_chart(ctx, fc)
    elif fc_ok:
        section("Explore the forecast", "Step through the next 24 hours")
        selected = _hour_choice(ctx, fc, forecast_hours(fc))
        if selected is not None:
            _hour_panel(ctx, cur, fc, selected)
        _chart(ctx, fc, selected)
        _temp_precip(ctx, fc, selected)
        _wind(ctx, fc, selected)
        _timeline(ctx, fc, selected)

    _report_teaser(p, ctx.service.get_weather_report(city.city_id), ctx.tz, ctx.now)
    render_replay(ctx)
    st.caption(f"Times shown in {md(city.timezone)} ({utc_offset_label(ctx.now, city.timezone)}).")


if __name__ == "__main__":
    render()
