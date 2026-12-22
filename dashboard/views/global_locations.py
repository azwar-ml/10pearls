"""Global Locations: where cities are, how fresh each one is, and how they compare.

Map markers encode lifecycle (shape + colour + legend text); hover adds local time, freshness
and source. A city can be inspected from the map or a keyboard-accessible selector, and up to
four registered cities can be compared on current conditions and on the next 24 hours.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import city_selector
from dashboard.components.charts import render as render_chart
from dashboard.components.empty_states import empty_state
from dashboard.components.intelligence import callout, stat_strip
from dashboard.components.layout import html, kv_list, section
from dashboard.components.navigation import ViewContext, view_context
from dashboard.components.status_panel import (
    CACHE_STATE_META,
    badge,
    cache_badge,
    freshness_panel,
    lifecycle_badge,
    mode_badge,
    primary_cache,
)
from dashboard.components.weather_viz import hover_safe
from dashboard.services.contracts import (
    AqiScale,
    CacheState,
    CacheStatus,
    CityMode,
    CitySearchResult,
    CitySummary,
    LifecycleState,
    Output,
)
from dashboard.theme.plotly_theme import PLOTLY_CONFIG, apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Tone
from dashboard.utils.formatting import (
    OUTPUT_META,
    esc,
    fmt_aqi,
    fmt_output,
    fmt_pct,
    fmt_wind,
    md,
    safe,
)
from dashboard.utils.insights import source_kind_label
from dashboard.utils.timezones import fmt_local, local_hover, utc_offset_label

FOCUS_KEY = "gl_focus"
COMPARE_KEY = "gl_compare"
COMPARE_METRIC_KEY = "gl_compare_metric"
MAP_KEY = "locations_map"
MAP_SELECTION_APPLIED = "gl_map_applied"
MAX_COMPARE = 4

LIFECYCLE_TEXT: dict[LifecycleState, str] = {
    "initializing": "Initializing",
    "forecast_ready": "Forecast ready",
    "insufficient_data": "Insufficient historical data",
    "temporarily_unavailable": "Temporarily unavailable",
}
# Marker shape + tone per lifecycle: never colour alone.
LIFECYCLE_MARK: dict[LifecycleState, tuple[str, Tone, str]] = {
    "forecast_ready": ("circle", "success", "●"),
    "initializing": ("diamond", "info", "◆"),
    "insufficient_data": ("square", "warning", "■"),
    "temporarily_unavailable": ("x", "critical", "✕"),
}
MODE_TEXT: dict[CityMode, str] = {
    CityMode.MANAGED: "Managed",
    CityMode.ON_DEMAND: "On-demand",
}
CACHE_MEANING: dict[CacheState, str] = {
    "fresh": "Within its freshness window; served as is.",
    "cached": "Served from cache; not yet due for refresh.",
    "refresh_required": "Past freshness; a refresh is due (on-demand: only on request).",
    "refresh_in_progress": "A refresh is running; the previous entry stays visible.",
    "stale": "Refresh failed or is delayed; last good entry shown, clearly marked.",
    "expired": "Beyond its maximum age; not presented as current.",
    "unavailable": "No forecast could be produced or retrieved for this city.",
    "model_not_initialized": "No trained model exists yet; no ML forecast is shown.",
}
SOURCE_TONE = {"available": "success", "unavailable": "critical", "disabled": "neutral"}
SOURCE_LABEL = {"available": "Available", "unavailable": "Unavailable", "disabled": "Disabled"}
AQI_SCALE_SHORT = {
    AqiScale.US_EPA: "US EPA",
    AqiScale.AQICN_REPORTED: "AQICN index",
    AqiScale.OPENWEATHER_1_TO_5: "OpenWeather 1–5",
}
COMPARE_METRICS: dict[str, Output] = {
    "Temperature": Output.TEMPERATURE,
    "Rain probability": Output.RAIN_PROBABILITY,
    "Precipitation": Output.PRECIPITATION,
    "Humidity": Output.HUMIDITY,
    "Wind speed": Output.WIND_SPEED,
    "UV index": Output.UV,
}


def _sources_available(city: CitySummary) -> int:
    return sum(1 for v in city.source_capabilities.values() if v == "available")


def _frame(cities: list[CitySummary]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "City": [c.name for c in cities],
            "Country": [c.country_name for c in cities],
            "Mode": [MODE_TEXT[c.mode] for c in cities],
            "Lifecycle": [LIFECYCLE_TEXT[c.lifecycle] for c in cities],
            "Onboarding": [c.onboarding_status.value for c in cities],
            "Timezone": [c.timezone for c in cities],
            "Operational model": ["Yes" if c.has_trained_models else "No" for c in cities],
            "Sources available": [_sources_available(c) for c in cities],
        }
    )


def _freshness_map(ctx: ViewContext, cities: list[CitySummary]) -> dict[str, CacheStatus | None]:
    return {c.city_id: primary_cache(ctx.service.get_cache_status(c.city_id)) for c in cities}


# --------------------------------------------------------------------------- summary


def _summary_strip(registered: list[CitySummary], *, demo: bool) -> None:
    ready = sum(1 for c in registered if c.lifecycle == "forecast_ready")
    pending = sum(1 for c in registered if c.lifecycle in ("initializing", "insufficient_data"))
    degraded = sum(1 for c in registered if c.lifecycle == "temporarily_unavailable")
    managed = sum(1 for c in registered if c.mode == CityMode.MANAGED)
    stat_strip(
        [
            (
                "Registered cities" if demo else "Catalog cities",
                str(len(registered)),
                f"{managed} managed",
            ),
            ("On-demand", str(len(registered) - managed), "refreshed only on request"),
            ("Forecast ready", str(ready), None),
            ("Initializing / insufficient", str(pending), "no ML forecast yet"),
            ("Temporarily unavailable", str(degraded), None),
        ]
    )


# --------------------------------------------------------------------------- search


def _search_panel(ctx: ViewContext) -> None:
    demo = ctx.service.mode == "demo"
    section("Find a city", "Demonstration catalog" if demo else "Cities this backend can return")
    city_selector.search_form(ctx.service, key="locations_search")
    st.caption(
        "Search is read-only: it never onboards, activates or trains a city. "
        "Opening a result only selects it for viewing."
    )


# --------------------------------------------------------------------------- map


def _hover(c: CitySummary, ctx: ViewContext, fresh: CacheStatus | None) -> str:
    glyph = LIFECYCLE_MARK[c.lifecycle][2]
    freshness = CACHE_STATE_META[fresh.state][0] if fresh else "Freshness not reported"
    source = fresh.provider if fresh else "—"
    return (
        f"<b>{hover_safe(c.name)}</b>, {hover_safe(c.country_name)}<br>"
        f"{glyph} {LIFECYCLE_TEXT[c.lifecycle]} · {MODE_TEXT[c.mode]}<br>"
        f"Local time {fmt_local(ctx.now, c.timezone, '%a %H:%M')} "
        f"({utc_offset_label(ctx.now, c.timezone)})<br>"
        f"Freshness: {hover_safe(freshness)}<br>Source: {hover_safe(source)}"
    )


def _candidate_hover(c: CitySummary) -> str:
    return (
        f"<b>{hover_safe(c.name)}</b>, {hover_safe(c.country_name)}<br>"
        f"{hover_safe(c.timezone)}<br>Search candidate (read-only)"
    )


def _map_figure(
    ctx: ViewContext,
    registered: list[CitySummary],
    focus: CitySummary | None,
    candidates: list[CitySummary],
    fresh: dict[str, CacheStatus | None],
) -> tuple[go.Figure, list[list[str]]]:
    """Figure plus, per trace, the city ids behind each point (for click selection)."""
    p = ctx.palette
    fig = go.Figure()
    trace_ids: list[list[str]] = []
    for lifecycle, (symbol, tone, _glyph) in LIFECYCLE_MARK.items():
        subset = [c for c in registered if c.lifecycle == lifecycle]
        if not subset:
            continue
        colour = getattr(p, tone)
        fig.add_trace(
            go.Scattergeo(
                lat=[c.latitude for c in subset],
                lon=[c.longitude for c in subset],
                name=f"{LIFECYCLE_TEXT[lifecycle]} ({len(subset)})",
                mode="markers",
                marker={
                    "size": 12,
                    "color": colour,
                    "symbol": symbol,
                    "line": {"width": 2 if symbol == "x" else 1, "color": colour},
                },
                selected={"marker": {"size": 16}},
                hovertext=[_hover(c, ctx, fresh.get(c.city_id)) for c in subset],
                hoverinfo="text",
            )
        )
        trace_ids.append([c.city_id for c in subset])
    reg_ids = {c.city_id for c in registered}
    cands = [c for c in candidates if c.city_id not in reg_ids]
    if cands:
        fig.add_trace(
            go.Scattergeo(
                lat=[c.latitude for c in cands],
                lon=[c.longitude for c in cands],
                name=f"Search candidates ({len(cands)})",
                mode="markers",
                marker={
                    "size": 11,
                    "symbol": "circle-open",
                    "color": p.warning,
                    "line": {"width": 2, "color": p.warning},
                },
                hovertext=[_candidate_hover(c) for c in cands],
                hoverinfo="text",
            )
        )
        trace_ids.append([])
    if focus is not None:
        fig.add_trace(
            go.Scattergeo(
                lat=[focus.latitude],
                lon=[focus.longitude],
                name="Inspected city",
                mode="markers+text",
                text=[hover_safe(focus.name)],
                textposition="top center",
                textfont={"size": 11, "color": p.text},
                marker={
                    "size": 22,
                    "symbol": "circle-open",
                    "color": p.text,
                    "line": {"width": 3, "color": p.text},
                },
                hoverinfo="skip",
            )
        )
        trace_ids.append([])
    apply_theme(fig, p, height=CHART_HEIGHT["tall"] + 30)
    fig.update_geos(
        projection_type="natural earth",
        showland=True,
        landcolor=p.elevated,
        showocean=True,
        oceancolor=p.background,
        showcountries=True,
        countrycolor=p.border,
        showcoastlines=True,
        coastlinecolor=p.border_strong,
        showframe=False,
        showlakes=False,
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_layout(
        hovermode="closest",
        margin={"l": 0, "r": 0, "t": 28, "b": 0},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "font": {"size": 11}},
        clickmode="event+select",
    )
    return fig, trace_ids


def _apply_map_selection(event, trace_ids: list[list[str]]) -> None:
    """Translate a map click into the inspector's selection (only when the click is new)."""
    try:
        points = event.selection.points  # type: ignore[union-attr]
    except AttributeError:
        points = (event or {}).get("selection", {}).get("points", []) if event else []
    if not points:
        return
    pt = points[0]
    try:
        cid = trace_ids[int(pt["curve_number"])][int(pt["point_index"])]
    except (KeyError, IndexError, TypeError, ValueError):
        return
    signature = f"{pt.get('curve_number')}:{pt.get('point_index')}:{cid}"
    if st.session_state.get(MAP_SELECTION_APPLIED) != signature:
        st.session_state[MAP_SELECTION_APPLIED] = signature
        st.session_state[FOCUS_KEY] = cid
        st.rerun()


def _map_section(
    ctx: ViewContext,
    registered: list[CitySummary],
    focus: CitySummary | None,
    fresh: dict[str, CacheStatus | None],
) -> None:
    section("World map", "Marker shape and colour = lifecycle; click a marker to inspect it")
    result: CitySearchResult | None = st.session_state.get(city_selector.SEARCH_KEY)
    candidates = list(result.candidates) if result else []
    if not registered and ctx.city is None and not candidates:
        empty_state(
            ctx.palette,
            "No locations to plot",
            "No registered cities are available and no search results are pending.",
            icon_name="public_off",
        )
        return
    fig, trace_ids = _map_figure(ctx, registered, focus, candidates, fresh)
    with st.container(border=True):
        event = st.plotly_chart(
            fig,
            config=PLOTLY_CONFIG,
            key=MAP_KEY,
            width="stretch",
            on_select="rerun",
            selection_mode="points",
        )
    _apply_map_selection(event, trace_ids)
    st.caption(
        "Hollow rings mark the inspected city and unregistered search candidates. "
        "Hover for local time, freshness and source. Keyboard users: use “Inspect a city”, which "
        "also works if the map outline cannot be downloaded."
    )


# --------------------------------------------------------------------------- inspector


def _sources_panel(ctx: ViewContext, city: CitySummary) -> None:
    p = ctx.palette
    if not city.source_capabilities:
        st.caption("No source capabilities reported for this city.")
        return
    cells = "".join(
        f"<span>{esc(name)} {badge(p, SOURCE_LABEL[state], SOURCE_TONE[state])}</span>"  # type: ignore[arg-type]
        for name, state in sorted(city.source_capabilities.items())
    )
    html(f'<div class="aw-gl-sources" role="group" aria-label="Source availability">{cells}</div>')


def _model_init_panel(ctx: ViewContext, city: CitySummary) -> None:
    if city.has_trained_models:
        return
    empty_state(
        ctx.palette,
        "Model initialization",
        "No operational AgentWeather model is available for this city. Any forecast shown here is "
        "a provider forecast and is identified by its source. A refresh never trains a model; "
        "promotion to managed requires an explicit operator action.",
        icon_name="model_training",
        tone="info",
    )


def _inspector(ctx: ViewContext, registered: list[CitySummary]) -> CitySummary | None:
    """Selector + summary card for one city. Returns the inspected city."""
    p = ctx.palette
    options: dict[str, CitySummary] = {c.city_id: c for c in registered}
    if ctx.city is not None and ctx.city.city_id not in options:
        options = {ctx.city.city_id: ctx.city, **options}
    section("Inspect a city", "Local time, freshness and sources")
    if not options:
        empty_state(
            p,
            "No city selected",
            "Search for a city or choose one from the directory.",
            icon_name="location_off",
        )
        return None
    if st.session_state.get(FOCUS_KEY) not in options:
        st.session_state[FOCUS_KEY] = (
            ctx.city.city_id
            if ctx.city is not None and ctx.city.city_id in options
            else next(iter(options))
        )
    focus_id = st.selectbox(
        "Inspect a city",
        list(options),
        format_func=lambda cid: city_selector.city_label(options[cid]),
        key=FOCUS_KEY,
        label_visibility="collapsed",
    )
    city = options[focus_id]
    statuses = ctx.service.get_cache_status(city.city_id)
    fresh = primary_cache(statuses)
    cur = ctx.service.get_current_conditions(city.city_id)
    kind = source_kind_label(cur.source_kind)[0] if cur.availability.ok and cur.source_kind else "—"
    local = fmt_local(ctx.now, city.timezone, "%a %d %b, %H:%M")
    fresh_html = (
        cache_badge(p, fresh.state, fresh.product) + f" {esc(fresh.provider)}"
        if fresh
        else "Not reported"
    )
    rows = [
        ("Local time", f"{esc(local)}<br>{esc(utc_offset_label(ctx.now, city.timezone))}"),
        ("Mode", mode_badge(p, city.mode)),
        ("Active in registry", "Yes" if city.active else "No"),
        ("Lifecycle", lifecycle_badge(p, city.lifecycle)),
        ("Freshness", fresh_html),
        ("Observation source", esc(kind)),
        ("Operational models", "Yes" if city.has_trained_models else "None"),
    ]
    html(
        f'<div class="aw-card aw-gl-inspect"><div class="aw-gl-name"><b>{esc(city.name)}</b>'
        f" {esc(city.country_name)}</div>{kv_list(rows)}</div>"
    )
    _sources_panel(ctx, city)
    if ctx.city is None or city.city_id != ctx.city.city_id:
        if st.button(
            "Open in dashboard",
            key="gl_inspect_open",
            icon=":material/arrow_forward:",
            width="stretch",
        ):
            city_selector.set_city(city.city_id)
            st.rerun()
    else:
        st.caption("This is the city currently shown across the dashboard.")
    with st.expander("Technical details", icon=":material/info:"):
        tech = [
            ("City ID", f'<span class="aw-mono">{esc(city.city_id)}</span>'),
            ("Region", esc(city.region or "—")),
            ("Country", f"{esc(city.country_name)} ({esc(city.country_code)})"),
            ("Coordinates", f"{city.latitude:.4f}, {city.longitude:.4f}"),
            ("Timezone", esc(city.timezone)),
            ("Onboarding", esc(city.onboarding_status.value)),
        ]
        html(f'<div class="aw-card">{kv_list(tech)}</div>')
    _model_init_panel(ctx, city)
    return city


# --------------------------------------------------------------------------- compare


def _compare_defaults(ctx: ViewContext, registered: list[CitySummary]) -> list[str]:
    ids = [c.city_id for c in registered]
    first = [ctx.city.city_id] if ctx.city is not None and ctx.city.city_id in ids else []
    rest = [i for i in ids if i not in first]
    return (first + rest)[:2]


def _status_row(city: CitySummary, reason: str, cols: int) -> str:
    return (
        f"<tr><th scope='row'>{esc(city.name)}</th>"
        f"<td colspan='{cols - 1}' class='aw-muted'>Unavailable: {safe(reason, 160)}</td></tr>"
    )


def _compare_table(ctx: ViewContext, cities: list[CitySummary], fresh: dict) -> None:
    p = ctx.palette
    headers = (
        "City · local time",
        "Lifecycle",
        "Temperature",
        "Humidity",
        "Wind",
        "Rain probability",
        "Air quality",
        "Freshness",
        "Source",
    )
    rows = []
    for c in cities:
        cur = ctx.service.get_current_conditions(c.city_id)
        if not cur.availability.ok:
            reason = cur.availability.reason or cur.availability.state.replace("_", " ")
            rows.append(_status_row(c, reason, len(headers)))
            continue
        scale = AQI_SCALE_SHORT.get(cur.aqi_scale, "scale not reported") if cur.aqi_scale else ""
        kind = source_kind_label(cur.source_kind)[0] if cur.source_kind else ""
        fr = fresh.get(c.city_id)
        local = fmt_local(ctx.now, c.timezone, "%a %H:%M")
        rows.append(
            f"<tr><th scope='row'>{esc(c.name)}"
            f"<div class='aw-gl-sub'>{esc(local)}<br>{esc(utc_offset_label(ctx.now, c.timezone))}"
            "</div></th>"
            f"<td>{lifecycle_badge(p, c.lifecycle)}</td>"
            f"<td class='num'>{esc(fmt_output(Output.TEMPERATURE, cur.temperature_c))}"
            f"<div class='aw-gl-sub'>feels {esc(fmt_output(Output.TEMPERATURE, cur.feels_like_c))}"
            "</div></td>"
            f"<td class='num'>{esc(fmt_pct(cur.humidity_pct))}</td>"
            f"<td class='num'>{esc(fmt_wind(cur.wind_speed_kmh, cur.wind_direction_deg))}</td>"
            f"<td class='num'>{esc(fmt_pct(cur.rain_probability_pct))}</td>"
            f"<td class='num'>{esc(fmt_aqi(cur.aqi, cur.aqi_scale))}"
            f"<div class='aw-gl-sub'>{esc(scale)}</div></td>"
            f"<td>{cache_badge(p, fr.state, fr.product) if fr else 'Not reported'}</td>"
            f"<td>{esc(cur.provider)}<div class='aw-gl-sub'>{esc(kind)}</div></td></tr>"
        )
    head = "".join(f"<th scope='col'>{esc(h)}</th>" for h in headers)
    html(
        '<div class="aw-table-wrap" role="region" aria-label="City comparison table" tabindex="0">'
        f'<table class="aw-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
    st.caption(
        "Air quality values are shown on each city's own scale and are not comparable across "
        "scales. Missing values stay as “—”; nothing is estimated."
    )


def _compare_chart(ctx: ViewContext, cities: list[CitySummary]) -> None:
    p = ctx.palette
    label = st.segmented_control(
        "Compare metric",
        options=list(COMPARE_METRICS),
        default="Temperature",
        key=COMPARE_METRIC_KEY,
        label_visibility="collapsed",
    )
    metric = COMPARE_METRICS[label or "Temperature"]
    meta = OUTPUT_META[metric]
    fig = go.Figure()
    skipped: list[str] = []
    unit: str | None = None
    for i, c in enumerate(cities):
        fc = ctx.service.get_forecast(c.city_id)
        series = fc.series.get(metric) if fc.availability.ok else None
        native_live = ctx.service.mode == "live" and fc.origin == "provider_forecast"
        pts = [
            pt
            for pt in (series.forecast if series else [])
            if pt.value is not None
            and (not native_live or ctx.now < pt.at <= ctx.now + timedelta(hours=24))
        ]
        if series is None or not series.availability.ok or not pts:
            reason = fc.availability.reason or "no forecast series"
            skipped.append(f"{c.name} ({reason})")
            continue
        if unit is not None and series.unit != unit:
            skipped.append(f"{c.name} ({series.unit} is not comparable with {unit})")
            continue
        unit = series.unit
        tag = " · provider forecast" if fc.origin == "provider_forecast" else ""
        fig.add_trace(
            go.Scatter(
                x=[pt.at for pt in pts],
                y=[pt.value for pt in pts],
                mode="lines+markers",
                name=f"{hover_safe(c.name)}{tag}",
                line={"color": p.series[i % len(p.series)], "width": 2},
                marker={"size": 4},
                customdata=local_hover([pt.at for pt in pts], c.timezone),
                hovertemplate="%{customdata}<br>%{y:.1f} " + hover_safe(series.unit) + "<extra>"
                f"{hover_safe(c.name)}</extra>",
            )
        )
    if not fig.data:
        empty_state(
            p,
            "No forecast to compare",
            "None of the selected cities has a forecast series for this output.",
            icon_name="query_stats",
            tone="warning",
        )
    else:
        apply_theme(fig, p, height=CHART_HEIGHT["default"])
        fig.update_xaxes(title_text="Forecast valid time (UTC)")
        fig.update_yaxes(title_text=f"{meta['label']} ({unit})" if unit else meta["label"])
        fig.update_layout(hovermode="x unified")
        with st.container(border=True):
            render_chart(fig, key="gl_compare_chart")
        st.caption(
            "The axis uses forecast valid times in UTC. Hover shows each city's local time. "
            "Provider series retain their native forecast times."
        )
    if skipped:
        st.caption("Not plotted: " + md("; ".join(skipped), 1200) + ".")


def _compare_section(ctx: ViewContext, registered: list[CitySummary]) -> None:
    p = ctx.palette
    section("Compare cities", "Current conditions and the next 24 hours, side by side")
    if len(registered) < 2:
        empty_state(
            p,
            "Not enough registered cities to compare",
            "Comparison needs at least two registered cities from the service.",
            icon_name="compare_arrows",
        )
        return
    by_id = {c.city_id: c for c in registered}
    current = st.session_state.get(COMPARE_KEY)
    if not isinstance(current, list) or any(i not in by_id for i in current):
        st.session_state[COMPARE_KEY] = _compare_defaults(ctx, registered)
    picked = st.multiselect(
        f"Cities to compare (2–{MAX_COMPARE})",
        list(by_id),
        format_func=lambda cid: city_selector.city_label(by_id[cid]),
        key=COMPARE_KEY,
        max_selections=MAX_COMPARE,
    )
    if len(picked) < 2:
        callout(
            p,
            "Choose at least two cities to compare them.",
            tone="info",
            title="Select more cities",
        )
        return
    cities = [by_id[i] for i in picked]
    fresh = _freshness_map(ctx, cities)
    _compare_table(ctx, cities, fresh)
    _compare_chart(ctx, cities)


# --------------------------------------------------------------------------- freshness


def _cache_section(ctx: ViewContext, city: CitySummary) -> None:
    p = ctx.palette
    section("Cache and freshness", f"Per product · {city.name}")
    freshness_panel(p, ctx.service.get_cache_status(city.city_id), city.timezone, ctx.now)
    with st.expander("Cache states and refresh policy", icon=":material/info:"):
        legend = "".join(
            f"<div>{cache_badge(p, state)}</div><div>{esc(CACHE_MEANING[state])}</div>"
            for state in CACHE_STATE_META
        )
        html(f'<div class="aw-kv">{legend}</div>')
        st.markdown(
            "- **Managed:** refreshed by the scheduled pipeline.\n"
            "- **On-demand:** refreshed only on explicit request, and only when the cache "
            "has expired."
            if ctx.service.mode == "demo"
            else "- **Managed:** eligible for scheduled processing when activated and approved.\n"
            "- **On-demand:** refresh requires an approved, explicit request.\n"
            "- **Private review:** production schedules are disabled."
        )


# --------------------------------------------------------------------------- directory


def _directory(ctx: ViewContext, registered: list[CitySummary]) -> None:
    section("City directory", "Registry and recent views")
    managed = [c for c in registered if c.mode == CityMode.MANAGED]
    on_demand = [c for c in registered if c.mode == CityMode.ON_DEMAND]
    recent = city_selector.recent_cities(ctx.service)
    tabs = st.tabs(["Managed", "On-demand", "Recently viewed"])
    for tab, cities, label in zip(
        tabs, (managed, on_demand, recent), ("managed", "on-demand", "recently viewed"), strict=True
    ):
        with tab:
            if not cities:
                empty_state(ctx.palette, f"No {label} cities", icon_name="location_city")
                continue
            st.dataframe(_frame(cities), hide_index=True, width="stretch")

    options: dict[str, CitySummary] = {c.city_id: c for c in [*registered, *recent]}
    if not options:
        return
    ids = list(options)
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    pick = c1.selectbox(
        "Open a listed city",
        ids,
        format_func=lambda cid: city_selector.city_label(options[cid]),
        key="locations_open_pick",
    )
    if c2.button(
        "Open", key="locations_open_btn", icon=":material/arrow_forward:", width="stretch"
    ):
        city_selector.set_city(pick)
        st.rerun()


# --------------------------------------------------------------------------- render


def render() -> None:
    ctx = view_context()
    registered = ctx.service.list_cities()
    if not registered:
        empty_state(
            ctx.palette,
            "No registered cities available",
            "The registry is empty or the backend is not connected. "
            "Search results, if any, are shown below; nothing is fabricated.",
            icon_name="public_off",
            tone="info",
        )
    else:
        _summary_strip(registered, demo=ctx.service.mode == "demo")
    fresh = _freshness_map(ctx, registered)
    left, right = st.columns([1, 2.1], gap="large")
    with left:
        _search_panel(ctx)
    # The map runs before the inspector so a click can set the inspector's selection first.
    focus_hint = st.session_state.get(FOCUS_KEY)
    focus_city = next((c for c in registered if c.city_id == focus_hint), ctx.city)
    with right:
        _map_section(ctx, registered, focus_city, fresh)
    with left:
        inspected = _inspector(ctx, registered)
    if registered:
        _compare_section(ctx, registered)
    if inspected is not None:
        _cache_section(ctx, inspected)
    _directory(ctx, registered)


if __name__ == "__main__":
    render()
