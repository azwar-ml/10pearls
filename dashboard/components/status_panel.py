"""Status badges, provenance labels and freshness/cache indicators."""

from __future__ import annotations

from datetime import datetime

from dashboard.components.layout import get_service, html, icon, tone_style
from dashboard.services.contracts import (
    Availability,
    CacheState,
    CacheStatus,
    CityMode,
    CitySummary,
    DataOrigin,
    LifecycleState,
)
from dashboard.theme.tokens import Palette, Tone
from dashboard.utils.formatting import esc, fmt_ago
from dashboard.utils.timezones import fmt_local

CACHE_STATE_META: dict[CacheState, tuple[str, Tone, str]] = {
    "fresh": ("Fresh forecast", "success", "check_circle"),
    "cached": ("Cached forecast", "accent", "cached"),
    "refresh_required": ("Refresh required", "warning", "update"),
    "refresh_in_progress": ("Refresh in progress", "info", "sync"),
    "stale": ("Temporarily stale", "warning", "history"),
    "expired": ("Expired", "critical", "timer_off"),
    "unavailable": ("Forecast unavailable", "critical", "cloud_off"),
    "model_not_initialized": ("Model not initialized", "neutral", "model_training"),
}

LIFECYCLE_META: dict[LifecycleState, tuple[str, Tone, str]] = {
    "initializing": ("Initializing", "info", "hourglass_top"),
    "forecast_ready": ("Forecast ready", "success", "verified"),
    "insufficient_data": ("Insufficient historical data", "warning", "data_alert"),
    "temporarily_unavailable": ("Temporarily unavailable", "critical", "cloud_off"),
}

MODE_META: dict[CityMode, tuple[str, Tone, str]] = {
    CityMode.MANAGED: ("Managed", "accent", "schedule"),
    CityMode.ON_DEMAND: ("On-demand", "neutral", "touch_app"),
}

ORIGIN_META: dict[DataOrigin, tuple[str, Tone, str]] = {
    "demo": ("Demonstration data", "demo", "science"),
    "agentweather_ml": ("AgentWeather ML", "accent", "neurology"),
    "provider_forecast": ("Provider forecast", "warning", "cloud"),
    "observation": ("Observation", "success", "sensors"),
    "retrospective_reference": ("Retrospective ERA5 reference", "info", "history"),
    "private_telemetry": ("Private local telemetry", "info", "monitoring"),
    "unavailable": ("Unavailable", "neutral", "block"),
}

AVAILABILITY_META: dict[str, tuple[str, Tone, str]] = {
    "available": ("Available", "success", "check_circle"),
    "partial": ("Partial", "warning", "rule"),
    "pending": ("Pending", "info", "pending"),
    "not_initialized": ("Not initialized", "neutral", "model_training"),
    "unavailable": ("Unavailable", "critical", "cloud_off"),
}


def badge(
    p: Palette,
    text: str,
    tone: Tone = "neutral",
    icon_name: str | None = None,
    title: str | None = None,
) -> str:
    ic = icon(icon_name) if icon_name else ""
    t = f' title="{esc(title)}"' if title else ""
    return f'<span class="aw-badge" style="{tone_style(p, tone)}"{t}>{ic}{esc(text)}</span>'


def dot(p: Palette, tone: Tone, label: str) -> str:
    """Status dot always paired with a text label (never colour alone)."""
    return (
        f'<span class="aw-ctx-item"><span class="aw-dot" style="{tone_style(p, tone)}"></span>'
        f"{esc(label)}</span>"
    )


# Product-neutral wording for non-forecast cache rows (observations, hazard alerts).
NEUTRAL_CACHE_LABEL: dict[CacheState, str] = {
    "fresh": "Fresh",
    "cached": "Cached",
    "refresh_required": "Refresh required",
    "refresh_in_progress": "Refresh in progress",
    "stale": "Temporarily stale",
    "expired": "Expired",
    "unavailable": "Unavailable",
    "model_not_initialized": "Model not initialized",
}


def cache_badge(p: Palette, state: CacheState, product: str | None = None) -> str:
    """Cache-state badge. Forecast wording only for forecast products (or the legend)."""
    label, tone, ic = CACHE_STATE_META[state]
    if product is not None and product not in ("ml_forecast", "provider_forecast"):
        label = NEUTRAL_CACHE_LABEL[state]
    return badge(p, label, tone, ic)


def lifecycle_badge(p: Palette, state: LifecycleState) -> str:
    label, tone, ic = LIFECYCLE_META[state]
    return badge(p, label, tone, ic)


def mode_badge(p: Palette, mode: CityMode) -> str:
    label, tone, ic = MODE_META[mode]
    return badge(p, label, tone, ic)


def origin_badge(p: Palette, origin: DataOrigin, provider: str | None = None) -> str:
    label, tone, ic = ORIGIN_META[origin]
    if origin == "provider_forecast" and provider:
        label = f"Provider forecast · {provider}"
    if origin != "demo" and get_service().mode == "demo":
        # Demo fixtures may illustrate other origins; never let them read as real data.
        label = f"{label} (demo example)"
    return badge(p, label, tone, ic, title="Data origin")


def availability_badge(p: Palette, availability: Availability) -> str:
    label, tone, ic = AVAILABILITY_META[availability.state]
    return badge(p, label, tone, ic, title=availability.reason)


def primary_cache(statuses: list[CacheStatus]) -> CacheStatus | None:
    """The forecast cache entry that best describes what the user is seeing.

    Without an AgentWeather model the page shows the provider forecast, so its entry applies.
    """
    by_product = {s.product: s for s in reversed(statuses)}
    ml, provider = by_product.get("ml_forecast"), by_product.get("provider_forecast")
    if ml and provider and ml.state == "model_not_initialized" and provider.state != "unavailable":
        return provider
    for product in ("ml_forecast", "provider_forecast", "observation"):
        for s in statuses:
            if s.product == product:
                return s
    return None


def freshness_panel(p: Palette, statuses: list[CacheStatus], tz: str, now: datetime) -> None:
    """Compact table of cache entries: product, state, generated, updated, expiry, source."""
    if not statuses:
        html('<div class="aw-card"><div class="aw-card-sub">No cache entries reported.</div></div>')
        return
    rows = []
    for s in statuses:
        product = {
            "ml_forecast": "ML forecast",
            "provider_forecast": "Provider forecast",
            "observation": "Observation",
            "hazard": "Hazard alerts",
        }[s.product]
        version = (
            f'<div class="aw-mono" style="font-size:.6875rem">{esc(s.model_version)}</div>'
            if s.model_version
            else ""
        )
        rows.append(
            "<tr>"
            f"<td><b>{esc(product)}</b>{version}</td>"
            f"<td>{cache_badge(p, s.state, s.product)}</td>"
            f"<td>{esc(fmt_local(s.generated_at, tz, '%d %b %H:%M'))}</td>"
            f"<td>{esc(fmt_ago(s.last_updated_at, now))}</td>"
            f"<td>{esc(fmt_local(s.expires_at, tz, '%d %b %H:%M'))}</td>"
            f"<td>{esc(s.provider)}</td>"
            "</tr>"
        )
    html(
        '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="Cache and freshness">'
        '<table style="width:100%;border-collapse:collapse;font-size:.8125rem" class="aw-table">'
        "<thead><tr>"
        + "".join(
            f'<th scope="col" style="text-align:left;color:var(--aw-text-muted);'
            f'font-weight:600;padding:6px 8px;border-bottom:1px solid var(--aw-border)">{h}</th>'
            for h in ("Product", "State", "Generated", "Updated", "Expires", "Source")
        )
        + "</tr></thead><tbody>"
        + "".join(rows).replace(
            "<td>",
            '<td style="padding:7px 8px;border-bottom:1px solid '
            'var(--aw-border);vertical-align:top">',
        )
        + "</tbody></table></div>"
    )


def city_badges(p: Palette, city: CitySummary) -> str:
    return mode_badge(p, city.mode) + " " + lifecycle_badge(p, city.lifecycle)
