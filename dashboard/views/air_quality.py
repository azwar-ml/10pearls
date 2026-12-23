"""Air Quality: what the air is like, what the number means, how credible the source is.

Reading order: summary + key facts -> scale-correct gauge and plain-language meaning ->
source credibility (and the AQICN-unavailable case) -> trend/forecast -> pollutants ->
station details. Scales are never mixed: US EPA bands only for the US EPA scale, a 1-5
category bar for OpenWeather, and a scale-neutral range for the AQICN reported index.
"""

from __future__ import annotations

from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from dashboard.components import charts
from dashboard.components.empty_states import availability_state, empty_state, guard, no_city_state
from dashboard.components.intelligence import callout, chip, stat_strip, summary_panel
from dashboard.components.layout import html, kv_list, section
from dashboard.components.navigation import ViewContext, view_context
from dashboard.components.status_panel import badge, origin_badge
from dashboard.components.weather_viz import (
    aqi_gauge_html,
    epa_category_detail,
    local_label,
    range_bar_html,
)
from dashboard.services.contracts import AirQualityReport, AqiScale, PollutantReading, SeriesPoint
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette, Tone
from dashboard.utils.formatting import (
    AQI_SCALE_LABEL,
    MISSING,
    OPENWEATHER_CATEGORY,
    esc,
    fmt_ago,
    fmt_aqi,
    fmt_number,
    md,
    safe,
    us_epa_category,
)
from dashboard.utils.insights import source_kind_label
from dashboard.utils.timezones import fmt_local, local_hover, local_series, utc_offset_label

POLLUTANT_LABEL = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "co": "CO",
    "no2": "NO₂",
    "so2": "SO₂",
    "o3": "O₃",
}
# General reference text about each pollutant. It is not a measured source attribution.
POLLUTANT_NOTE = {
    "pm25": "Fine particles under 2.5 µm that can reach deep into the lungs; typically from "
    "combustion (traffic, burning, industry) and secondary formation.",
    "pm10": "Coarser particles under 10 µm such as dust and road or construction debris.",
    "co": "Carbon monoxide, a gas from incomplete combustion such as traffic and heating.",
    "no2": "Nitrogen dioxide, mainly from road traffic and combustion; irritates airways.",
    "so2": "Sulphur dioxide, mainly from burning sulphur-containing fuels and industry.",
    "o3": "Ground-level ozone, formed in sunlight from other pollutants; peaks on warm, "
    "sunny afternoons.",
}
FORECAST_ORIGIN_LABEL = {
    "demo": "Forecast (demo)",
    "agentweather_ml": "AgentWeather forecast",
    "provider_forecast": "Provider forecast",
}
AQICN_NOT_DERIVED = "Category not derived: AQICN scale not validated against US EPA"
EPA_BANDS = (
    (0, 50, "Good", "success"),
    (50, 100, "Moderate", "warning"),
    (100, 150, "Unhealthy for sensitive groups", "warning"),
    (150, 200, "Unhealthy", "critical"),
)
SUMMARY_PROVENANCE = "Deterministic summary of returned values"


def _scale_text(scale: AqiScale | None) -> str:
    return AQI_SCALE_LABEL[scale] if scale else "Scale not reported"


def aqi_category(aq: AirQualityReport) -> tuple[str, Tone, str | None]:
    """(label, tone, note). A category is produced only where the scale validates one."""
    if aq.aqi is None or aq.aqi_scale is None:
        return "No category", "neutral", None
    if aq.aqi_scale == AqiScale.OPENWEATHER_1_TO_5:
        n = int(aq.aqi)
        label = aq.category or OPENWEATHER_CATEGORY.get(n, "Unknown")
        return label, ("success" if n <= 2 else "warning" if n == 3 else "critical"), None
    if aq.aqi_scale == AqiScale.US_EPA:
        band = us_epa_category(aq.aqi)
        if band:
            return band[0], band[1], None  # type: ignore[return-value]
        return "No category", "neutral", None
    return "AQICN index", "neutral", AQICN_NOT_DERIVED


def _value_parts(aq: AirQualityReport) -> tuple[str, str]:
    if aq.aqi is None or aq.aqi_scale is None:
        return MISSING, ""
    if aq.aqi_scale == AqiScale.OPENWEATHER_1_TO_5:
        return str(int(aq.aqi)), "/ 5 category"
    return fmt_aqi(aq.aqi, aq.aqi_scale), "US AQI" if aq.aqi_scale == AqiScale.US_EPA else "AQICN"


def _valid(points: list[SeriesPoint]) -> list[SeriesPoint]:
    return [pt for pt in points if pt.value is not None]


def _forecast_peak(aq: AirQualityReport) -> SeriesPoint | None:
    fut = _valid(aq.forecast)
    return max(fut, key=lambda pt: pt.value) if fut else None  # type: ignore[arg-type,return-value]


def _fmt_point(aq: AirQualityReport, value: float) -> str:
    if aq.aqi_scale == AqiScale.OPENWEATHER_1_TO_5:
        return f"category {int(value)} ({OPENWEATHER_CATEGORY.get(int(value), 'unknown')})"
    return f"{value:.0f}"


# ----------------------------------------------------------------------------- summary


def _summary_lines(ctx: ViewContext, aq: AirQualityReport) -> list[str]:
    tz = ctx.tz
    label = aqi_category(aq)[0]
    lines: list[str] = []
    if aq.aqi is None or aq.aqi_scale is None:
        lines.append("No air-quality index was reported for this city.")
    elif aq.aqi_scale == AqiScale.OPENWEATHER_1_TO_5:
        lines.append(f"Category {int(aq.aqi)} of 5 ({label}) on the OpenWeather scale.")
    elif aq.aqi_scale == AqiScale.US_EPA:
        lines.append(f"US AQI {fmt_aqi(aq.aqi, aq.aqi_scale)}: {label}.")
    else:
        lines.append(
            f"AQICN reported index {fmt_aqi(aq.aqi, aq.aqi_scale)}. "
            "AgentWeather does not assign a health category to this scale."
        )
    if aq.dominant_pollutant:
        lines.append(f"Dominant pollutant: {POLLUTANT_LABEL.get(aq.dominant_pollutant)}.")
    kind = source_kind_label(aq.source_kind)[0] if aq.source_kind else "Source type not reported"
    where = ""
    if aq.station is not None and aq.station.distance_km is not None:
        where = f", {fmt_number(aq.station.distance_km, 1)} km from the city centre"
    lines.append(f"{kind} from {aq.provider}{where}; observed {fmt_ago(aq.observed_at, ctx.now)}.")
    peak = _forecast_peak(aq)
    if peak is not None:
        origin = FORECAST_ORIGIN_LABEL.get(aq.forecast_origin or "", "Forecast")
        lines.append(
            f"{origin} peaks at {_fmt_point(aq, peak.value)} around {local_label(peak.at, tz)}."  # type: ignore[arg-type]
        )
    else:
        lines.append("No AQI forecast is available for this city.")
    return lines


def _lead(ctx: ViewContext, aq: AirQualityReport) -> None:
    p, tz = ctx.palette, ctx.tz
    label, tone, note = aqi_category(aq)
    value, unit = _value_parts(aq)
    kind = source_kind_label(aq.source_kind)[0]
    dominant = POLLUTANT_LABEL.get(aq.dominant_pollutant or "", MISSING)
    cat_html = badge(p, label, tone) if aq.aqi is not None else esc(MISSING)
    section("Air quality now", "Summary of the latest reading")
    summary_panel(
        p,
        _summary_lines(ctx, aq),
        title=f"Air quality in {ctx.city.name if ctx.city else 'this city'}",
        provenance=SUMMARY_PROVENANCE,
    )
    stat_strip(
        [
            (
                "Index",
                f"{esc(value)} <span class='aw-aq-unit'>{esc(unit)}</span>",
                _scale_text(aq.aqi_scale),
            ),
            ("Category", cat_html, esc(note) if note else None),
            ("Dominant pollutant", esc(dominant), None),
            ("Source type", esc(kind), esc(aq.provider)),
            (
                "Observed",
                esc(fmt_local(aq.observed_at, tz, "%H:%M")),
                esc(fmt_ago(aq.observed_at, ctx.now)),
            ),
        ]
    )


# ----------------------------------------------------------------------------- scale + meaning


def _meaning(ctx: ViewContext, aq: AirQualityReport) -> None:
    p = ctx.palette
    section("What the number means", "Read on its own scale; scales are never converted")
    if aq.aqi is None or aq.aqi_scale is None:
        empty_state(
            p,
            "No index to interpret",
            "The service returned no AQI value or no scale, so nothing is classified.",
            icon_name="airwave",
        )
        return
    gauge = aqi_gauge_html(aq.aqi, aq.aqi_scale)
    label, tone, _ = aqi_category(aq)
    has_range = False
    if aq.aqi_scale == AqiScale.AQICN_REPORTED:
        hist = [pt.value for pt in _valid(aq.history)]
        has_range = len(hist) >= 2
        if has_range:
            gauge = range_bar_html(
                min(hist), max(hist), aq.aqi, label="Observed range, last 48 h", unit=""
            )
    if gauge:  # A single AQICN reading has no range to draw.
        head = f'<div class="aw-aq-scale-name">{esc(_scale_text(aq.aqi_scale))}</div>'
        html(f'<div class="aw-aq-panel" role="group" aria-label="AQI scale">{head}{gauge}</div>')
    if aq.aqi_scale == AqiScale.US_EPA:
        detail = epa_category_detail(aq.aqi)
        if detail:
            callout(
                p,
                f"{detail[0]}: {detail[2]} (US EPA category definition).",
                tone=detail[1],  # type: ignore[arg-type]
                title="What this means",
                icon_name="health_and_safety",
            )
    elif aq.aqi_scale == AqiScale.OPENWEATHER_1_TO_5:
        callout(
            p,
            f"Category {int(aq.aqi)} of 5 is “{label}”. This is a five-step category scale, "
            "not a concentration or a 0–500 index, so it is not comparable with US AQI or AQICN "
            "values. No health guidance is shown because this scale has no validated "
            "sensitive-group mapping here.",
            tone=tone,
            title="What this means",
        )
    else:
        callout(
            p,
            "This is the index as reported by AQICN. AgentWeather has not validated its "
            "categories against the US EPA bands, so no health category or sensitive-group "
            "guidance is derived."
            + (
                " The bar shows only where the reading sits in the recently observed range."
                if has_range
                else ""
            ),
            tone="info",
            title="What this means",
        )
    if aq.dominant_pollutant:
        name = POLLUTANT_LABEL.get(aq.dominant_pollutant, aq.dominant_pollutant)
        st.caption(
            f"About {name}: {POLLUTANT_NOTE.get(aq.dominant_pollutant, '')} (General reference.)"
        )


# ----------------------------------------------------------------------------- credibility


def _aqicn_unavailable(ctx: ViewContext, aq: AirQualityReport) -> None:
    p = ctx.palette
    city = ctx.city.name if ctx.city else "this city"
    detail = (
        f"The values on this page are {aq.provider} modeled estimates, not station observations."
        if aq.source_kind == "model_estimate"
        else ""
    )
    empty_state(
        p,
        f"AQICN station data unavailable for {city}",
        "No eligible current AQICN station reading is available. " + detail,
        icon_name="sensors_off",
        tone="warning",
    )


def _aqicn_history(ctx: ViewContext, diagnostics: dict) -> None:
    reasons = {
        "station_outside_radius": "Station outside the permitted radius",
        "stale_observation": "Reading failed the freshness check",
    }
    findings = []
    for item in diagnostics.get("historical_checks", ()):
        reason = reasons.get(item.get("reason"))
        try:
            checked = datetime.fromisoformat(item.get("checked_at", ""))
        except (TypeError, ValueError):
            continue
        if reason and checked.tzinfo is not None:
            findings.append(
                f"{fmt_local(checked, ctx.tz)} {utc_offset_label(checked, ctx.tz)} — {reason}"
            )
    if findings:
        with st.expander("Historical AQICN station checks"):
            st.caption("Past connectivity checks. Current station coverage can differ.")
            for finding in findings:
                st.text(finding)


def _credibility(ctx: ViewContext, aq: AirQualityReport, aqicn_off: bool) -> None:
    p, tz = ctx.palette, ctx.tz
    section("Source and freshness", "How much weight this reading deserves")
    kind, tip = source_kind_label(aq.source_kind)
    measured = aq.source_kind is not None and str(aq.source_kind) == "station_measurement"
    chips = [
        chip(
            p,
            kind,
            tone="success" if measured else "warning",
            icon_name="sensors" if measured else "model_training",
            title=tip,
        ),
        origin_badge(p, aq.origin, aq.provider),
    ]
    html(f'<div class="aw-aq-chips">{"".join(chips)}</div>')
    if aqicn_off:
        _aqicn_unavailable(ctx, aq)
    elif not measured and aq.source_kind is not None:
        callout(
            p,
            f"{tip}. Treat the value as an estimate for the area, not a reading at one location.",
            tone="warning",
            icon_name="info",
            title="Not a direct measurement",
        )
    st_ = aq.station
    if st_ is None:
        if aqicn_off:
            return  # The notice above already says the values are not station readings.
        empty_state(
            p,
            "Station details unavailable" if measured else "No monitoring station — modeled data",
            "The source classified this value as a station measurement."
            if measured
            else "This reading is not tied to a physical monitoring station.",
            icon_name="sensors_off",
        )
        return
    dist = MISSING if st_.distance_km is None else f"{fmt_number(st_.distance_km, 1)} km from city"
    rows = [
        ("Station", safe(st_.name, 120)),
        ("Distance", esc(dist)),
        ("Attribution", safe(st_.attribution, 200) or esc(MISSING)),
        (
            "Last reading",
            f"{esc(fmt_local(aq.observed_at, tz))} · {esc(fmt_ago(aq.observed_at, ctx.now))}",
        ),
    ]
    html(f'<div class="aw-card">{kv_list(rows)}</div>')
    with st.expander("Technical details", icon=":material/info:"):
        tech = [
            ("AQI scale", esc(_scale_text(aq.aqi_scale))),
            ("Provider", safe(aq.provider, 60)),
            ("Station ID", f'<span class="aw-mono">{safe(st_.station_id, 60)}</span>'),
            ("Coordinates", esc(f"{st_.latitude:.4f}°, {st_.longitude:.4f}°")),
        ]
        html(f'<div class="aw-card">{kv_list(tech)}</div>')


# ----------------------------------------------------------------------------- pollutants


def _pollutant_group(
    ctx: ViewContext,
    aq: AirQualityReport,
    readings: list[PollutantReading],
    *,
    measure: str,
) -> None:
    p = ctx.palette
    is_conc = measure == "concentration"
    unit = "µg/m³" if is_conc else "unitless sub-index"
    heading = "Concentrations (µg/m³)" if is_conc else "AQICN individual sub-indices"
    st.markdown(f"**{heading}**")
    names = [POLLUTANT_LABEL[r.code] for r in readings]
    values = [r.value for r in readings]
    colors = [p.accent if r.code == aq.dominant_pollutant else p.border_strong for r in readings]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[None if v is None else f"{v:,.1f}" if is_conc else f"{v:,.0f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,.1f} " + unit + "<extra></extra>",
        )
    )
    apply_theme(fig, p, height=CHART_HEIGHT["compact"], legend=False)
    fig.update_layout(hovermode="closest", margin={"l": 8, "r": 40, "t": 12, "b": 8})
    fig.update_yaxes(autorange="reversed", title_text="Pollutant")
    positive = [v for v in values if v is not None and v > 0]
    use_log = is_conc and len(positive) >= 2 and max(positive) / min(positive) > 20
    if use_log:
        fig.update_xaxes(
            title_text="Concentration (µg/m³, log scale)",
            type="log",
            dtick=1,
            tickformat="~g",
        )
    else:
        fig.update_xaxes(
            title_text="Concentration (µg/m³)" if is_conc else "AQICN sub-index (unitless)",
            rangemode="tozero",
        )
    with st.container(border=True):
        charts.render(fig, key=f"aq_pollutants_{measure}")
    if use_log:
        st.caption(
            "Log scale: concentrations differ by orders of magnitude, so bar length is not "
            "proportional to value. Exact values are on each bar and in the table below."
        )
    if is_conc:
        if aq.source_kind and str(aq.source_kind) == "model_estimate":
            st.caption(
                f"{md(aq.provider)} modeled concentrations. These are model estimates, not "
                "station measurements. Highlighted bar = largest relative contribution "
                "(dominant pollutant)."
            )
        else:
            st.caption("Highlighted bar = largest relative contribution (dominant pollutant).")
    else:
        st.caption(
            "AQICN sub-indices are unitless per-pollutant indices on the AQICN scale. They are "
            "not concentrations and are never combined with µg/m³ values. Highlighted bar = "
            "highest sub-index."
        )
    with st.expander("Exact values", icon=":material/table:"):
        st.dataframe(
            [
                {
                    "Pollutant": POLLUTANT_LABEL[r.code],
                    "Value": r.value,
                    "Unit": "µg/m³" if is_conc else "index",
                    "Dominant": "Yes" if r.code == aq.dominant_pollutant else "—",
                }
                for r in readings
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "Value": st.column_config.NumberColumn(
                    "Value", format="%.1f" if is_conc else "%.0f"
                )
            },
        )


def _pollutants(ctx: ViewContext, aq: AirQualityReport) -> None:
    section("Pollutant breakdown", "Concentrations and sub-indices are kept separate")
    conc = [r for r in aq.pollutants if r.measure == "concentration"]
    subs = [r for r in aq.pollutants if r.measure == "aqicn_subindex"]
    if not conc and not subs:
        empty_state(
            ctx.palette,
            "No pollutant breakdown reported",
            "The provider did not return per-pollutant values for this reading.",
            icon_name="science",
        )
        return
    if conc:
        _pollutant_group(ctx, aq, conc, measure="concentration")
    if subs:
        _pollutant_group(ctx, aq, subs, measure="aqicn_subindex")


# ----------------------------------------------------------------------------- trend


def _trend_takeaway(ctx: ViewContext, aq: AirQualityReport) -> str:
    hist, fut = _valid(aq.history), _valid(aq.forecast)
    bits: list[str] = []
    if hist:
        hi = max(hist, key=lambda pt: pt.value)  # type: ignore[arg-type,return-value]
        bits.append(
            f"Observed peak {_fmt_point(aq, hi.value)} at {local_label(hi.at, ctx.tz)}."  # type: ignore[arg-type]
        )
    if fut:
        pk = _forecast_peak(aq)
        lo = min(fut, key=lambda pt: pt.value)  # type: ignore[arg-type,return-value]
        if pk is not None:
            bits.append(
                f"Forecast ranges from {_fmt_point(aq, lo.value)} to {_fmt_point(aq, pk.value)}, "  # type: ignore[arg-type]
                f"peaking around {local_label(pk.at, ctx.tz)}."
            )
    return " ".join(bits)


def _trend(ctx: ViewContext, aq: AirQualityReport) -> None:
    p, tz = ctx.palette, ctx.tz
    section("AQI trend and forecast", "Last 48 hours and next 24 hours, city-local time")
    hist, fut = _valid(aq.history), _valid(aq.forecast)
    if not hist and not fut:
        empty_state(
            p,
            "No AQI history or forecast",
            "No hourly AQI series is available for this city yet.",
            icon_name="show_chart",
        )
        return
    scale = aq.aqi_scale
    fmt = "Category %{y:.0f}" if scale == AqiScale.OPENWEATHER_1_TO_5 else "%{y:.0f}"
    fl = FORECAST_ORIGIN_LABEL.get(aq.forecast_origin or "", "Forecast")
    categorical = scale == AqiScale.OPENWEATHER_1_TO_5
    shape = "hv" if categorical else "linear"
    fig = go.Figure()
    if hist:
        ats = [pt.at for pt in hist]
        fig.add_trace(
            go.Scatter(
                x=local_series(ats, tz),
                y=[pt.value for pt in hist],
                mode="lines+markers" if categorical else "lines",
                name="Observed",
                line={"color": p.observed, "width": 2, "shape": shape},
                marker={"size": 4},
                customdata=local_hover(ats, tz),
                hovertemplate=f"%{{customdata}}<br>{fmt}<extra>Observed</extra>",
            )
        )
    if fut:
        pts = ([hist[-1]] if hist else []) + fut
        ats = [pt.at for pt in pts]
        fig.add_trace(
            go.Scatter(
                x=local_series(ats, tz),
                y=[pt.value for pt in pts],
                mode="lines+markers",
                name=fl,
                line={"color": p.forecast, "width": 2, "dash": "dash", "shape": shape},
                marker={"size": 4},
                customdata=local_hover(ats, tz),
                hovertemplate=f"%{{customdata}}<br>{fmt}<extra>{fl}</extra>",
            )
        )
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    fig.update_yaxes(title_text=_scale_text(scale))
    fig.update_xaxes(title_text=f"Local time ({tz})", tickformat="%H:%M\n%d %b")
    if scale == AqiScale.OPENWEATHER_1_TO_5:
        fig.update_yaxes(
            tickmode="array",
            tickvals=[1, 2, 3, 4, 5],
            ticktext=[f"{k} · {v}" for k, v in OPENWEATHER_CATEGORY.items()],
            range=[0.5, 5.5],
        )
    elif scale == AqiScale.US_EPA:
        tones = {"success": p.success, "warning": p.warning, "critical": p.critical}
        for lo, hi, name, tone in EPA_BANDS:
            fig.add_hrect(
                y0=lo,
                y1=hi,
                fillcolor=tones[tone],
                opacity=0.06,
                line_width=0,
                annotation_text=name,
                annotation_position="top right",
                annotation_font={"size": 9, "color": p.text_muted},
            )
        fig.update_yaxes(rangemode="tozero")
    if hist and fut:
        ox = local_series([hist[-1].at], tz)[0]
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
    with st.container(border=True):
        charts.render(fig, key="aq_trend")
    takeaway = _trend_takeaway(ctx, aq)
    if takeaway:
        st.caption(md(takeaway))
    if fut and aq.forecast_origin:
        html(
            f'<div class="aw-alert-meta">Forecast source: '
            f"{origin_badge(p, aq.forecast_origin, aq.provider)}</div>"
        )
    elif not fut:
        st.caption(
            "No AQI forecast for this city: AgentWeather AQI models are not available, and no "
            "provider AQI forecast is substituted."
        )


# ----------------------------------------------------------------------------- page


def render() -> None:
    ctx = view_context()
    p: Palette = ctx.palette
    city = ctx.city
    if city is None:
        no_city_state(p, ctx.service.mode)
        return
    aq = ctx.service.get_air_quality(city.city_id)
    get_diagnostics = getattr(ctx.service, "get_aqicn_diagnostics", None)
    diagnostics = (get_diagnostics(city.city_id) or {}) if callable(get_diagnostics) else {}
    if diagnostics.get("city_id") != city.city_id:
        diagnostics = {}
    aqicn_off = city.source_capabilities.get("aqicn") == "unavailable"
    if diagnostics.get("state") in {"unavailable", "available"}:
        aqicn_off = diagnostics["state"] == "unavailable"
    if not aq.availability.ok:
        availability_state(p, aq.availability, subject="Air quality")
        if aqicn_off:
            _aqicn_unavailable(ctx, aq)
        _aqicn_history(ctx, diagnostics)
        return
    # The dedicated AQICN panel replaces the generic notice for that known case.
    if not (aqicn_off and aq.availability.state == "partial"):
        guard(p, aq.availability, subject="Air quality")

    _lead(ctx, aq)
    _meaning(ctx, aq)
    _credibility(ctx, aq, aqicn_off)
    _aqicn_history(ctx, diagnostics)
    _trend(ctx, aq)
    _pollutants(ctx, aq)


if __name__ == "__main__":
    render()
