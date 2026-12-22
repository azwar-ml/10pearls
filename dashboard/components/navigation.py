"""Page registry, shared view context and the global contextual header."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import streamlit as st

from dashboard.components.city_selector import city_label, get_city, search_form
from dashboard.components.layout import current_palette, get_service, html, icon
from dashboard.components.status_panel import (
    cache_badge,
    lifecycle_badge,
    mode_badge,
    origin_badge,
    primary_cache,
)
from dashboard.services.contracts import CitySummary
from dashboard.services.data_service import DashboardDataService
from dashboard.theme.tokens import Palette
from dashboard.utils.formatting import esc, fmt_ago, md
from dashboard.utils.timezones import fmt_local, utc_offset_label


@dataclass(frozen=True)
class ViewContext:
    service: DashboardDataService
    city: CitySummary | None
    palette: Palette
    now: datetime

    @property
    def tz(self) -> str:
        return self.city.timezone if self.city else "UTC"

    @property
    def city_id(self) -> str | None:
        return self.city.city_id if self.city else None


def view_context() -> ViewContext:
    service = get_service()
    return ViewContext(
        service=service, city=get_city(service), palette=current_palette(), now=service.now()
    )


@dataclass(frozen=True)
class PageSpec:
    group: str
    title: str
    icon: str  # Material Symbols name
    module: str  # dashboard/views/<module>.py: render() + __main__ guard


PAGES: tuple[PageSpec, ...] = (
    PageSpec("Weather Intelligence", "Weather Overview", "partly_cloudy_day", "overview"),
    PageSpec("Weather Intelligence", "Air Quality", "airwave", "air_quality"),
    PageSpec("Weather Intelligence", "Global Locations", "public", "global_locations"),
    PageSpec("AI Intelligence", "AI Weather Report", "article", "weather_report"),
    PageSpec("AI Intelligence", "Agent Observability", "hub", "agent_activity"),
    PageSpec("MLOps & Monitoring", "Model Performance", "model_training", "model_performance"),
    PageSpec("MLOps & Monitoring", "Data Analytics", "query_stats", "analytics"),
    PageSpec("MLOps & Monitoring", "Explainable AI", "psychology", "explainability"),
    PageSpec("MLOps & Monitoring", "Drift Monitoring", "ssid_chart", "drift_monitoring"),
    PageSpec("MLOps & Monitoring", "System Health", "monitor_heart", "system_health"),
)


VIEWS_DIR = Path(__file__).resolve().parents[1] / "views"


def page_path(spec: PageSpec) -> str:
    """Page script path relative to dashboard/app.py (required by st.Page and AppTest)."""
    return f"views/{spec.module}.py"


def build_pages() -> dict[str, list[st.Page]]:
    groups: dict[str, list[st.Page]] = {}
    for i, spec in enumerate(PAGES):
        page = st.Page(
            page_path(spec),
            title=spec.title,
            icon=f":material/{spec.icon}:",
            url_path=spec.module,  # must match the filename for AppTest.switch_page
            default=i == 0,
        )
        groups.setdefault(spec.group, []).append(page)
    return groups


def spec_for(title: str) -> PageSpec | None:
    return next((s for s in PAGES if s.title == title), None)


def render_header(
    title: str, page_icon: str | None, ctx: ViewContext, *, group: str | None = None
) -> None:
    """Breadcrumb title, global search, refresh, and a one-line city context strip.

    The strip answers, left to right: where (city, local time), what state (mode, lifecycle),
    how fresh (cache state, age) and from where (origin). Technical identifiers (model
    version, run) are disclosed on hover rather than competing with the essentials.
    """
    p = ctx.palette
    spec = spec_for(title)
    group = group or (spec.group if spec else None)
    left, search_col, refresh_col = st.columns([5, 1.4, 1.4], vertical_alignment="bottom")
    with left:
        crumb = (
            f'<span class="aw-crumb-group">{esc(group)}</span>'
            f'<span class="aw-crumb-sep" aria-hidden="true">/</span>'
            if group
            else ""
        )
        html(
            f'<nav class="aw-pagehead" aria-label="Breadcrumb"><div><div class="aw-eyebrow">'
            f"{icon(page_icon or 'dashboard', size=14)}{crumb}<span>AgentWeather</span></div>"
            f'<h1 class="aw-title">{esc(title)}</h1></div></nav>'
        )
    with search_col, st.popover("Search", icon=":material/search:", width="stretch"):
        st.markdown("**Find a city**")
        st.caption(
            "Searching is read-only. Opening an unregistered city shows its onboarding "
            "status; it does not start a backend job."
        )
        search_form(ctx.service, key="aw_header_search")
    with refresh_col:
        refresh = st.button(
            "Refresh",
            icon=":material/refresh:",
            width="stretch",
            disabled=ctx.city is None,
            help="Re-read cached results. On-demand cities request a refresh "
            "only when the cached forecast has expired.",
        )
    if refresh and ctx.city is not None:
        result = ctx.service.request_refresh(ctx.city.city_id)
        (st.success if result.accepted else st.info)(md(result.message), icon=":material/info:")

    city = ctx.city
    if city is None:
        hint = (
            "No city available. The live backend is not connected."
            if ctx.service.mode == "unavailable"
            else "No city selected. Use Search to find a city."
        )
        html(
            '<div class="aw-context" role="region" aria-label="City context">'
            f'<span class="aw-ctx-item">{icon("travel_explore", size=16)}'
            f"{esc(hint)}</span></div>"
        )
        return
    statuses = ctx.service.get_cache_status(city.city_id)
    primary = primary_cache(statuses)
    clock_label = "Snapshot" if ctx.service.mode == "demo" else "Local time"
    items = [
        f'<span class="aw-ctx-item aw-city">{icon("location_on", size=16)}'
        f"<b>{esc(city_label(city))}</b></span>",
        f'<span class="aw-ctx-item">{icon("schedule", size=15)}{esc(clock_label)} '
        f"<b>{esc(fmt_local(ctx.now, city.timezone, '%a %d %b, %H:%M'))}</b>"
        f" {esc(utc_offset_label(ctx.now, city.timezone))}</span>",
        f'<span class="aw-ctx-item">{mode_badge(p, city.mode)}'
        f"{lifecycle_badge(p, city.lifecycle)}</span>",
    ]
    if primary is not None:
        pending_model = ""
        if primary.product != "ml_forecast" and any(
            s.product == "ml_forecast" and s.state == "model_not_initialized" for s in statuses
        ):
            pending_model = cache_badge(p, "model_not_initialized")
        tech = [f"Provider: {primary.provider}"]
        if primary.model_version:
            tech.append(f"Model: {primary.model_version}")
        if primary.generated_at is not None:
            tech.append(f"Generated: {primary.generated_at:%Y-%m-%d %H:%M} UTC")
        items.append(
            f'<span class="aw-ctx-item">{pending_model}{cache_badge(p, primary.state)}'
            f"Updated <b>{esc(fmt_ago(primary.last_updated_at, ctx.now))}</b></span>"
        )
        items.append(
            f'<span class="aw-ctx-item aw-ctx-end" title="{esc(" · ".join(tech))}">'
            f"{origin_badge(p, primary.origin, primary.provider)}"
            + (
                f'<span class="aw-mono" style="font-size:.72rem">'
                f"{esc(primary.model_version)}</span>"
                if primary.model_version
                else ""
            )
            + "</span>"
        )
    html(f'<div class="aw-context" role="region" aria-label="City context">{"".join(items)}</div>')
