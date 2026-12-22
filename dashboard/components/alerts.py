"""Alert cards. Only alerts active at the service reference time are shown as active."""

from __future__ import annotations

from datetime import datetime

from dashboard.components.empty_states import empty_state
from dashboard.components.layout import html, icon, tone_style
from dashboard.services.contracts import AlertView
from dashboard.theme.tokens import Palette, Tone
from dashboard.utils.formatting import esc, fmt_ago, safe
from dashboard.utils.timezones import fmt_local

SEVERITY_TONE: dict[str, Tone] = {"advisory": "warning", "high": "critical", "severe": "critical"}
SEVERITY_RANK = {"severe": 0, "high": 1, "advisory": 2}
CATEGORY_ICON = {
    "aqi": "airwave",
    "temperature": "thermostat",
    "precipitation": "rainy",
    "humidity": "humidity_percentage",
    "uv": "wb_sunny",
    "wind": "air",
}
AUDIENCE_LABEL = {
    "general_public": "General public",
    "sensitive_groups": "Sensitive groups",
    "outdoor_workers": "Outdoor workers",
}


def split_alerts(
    alerts: list[AlertView], now: datetime
) -> tuple[list[AlertView], list[AlertView], list[AlertView]]:
    """Return (active, upcoming, expired) using half-open validity [from, until)."""
    active = [a for a in alerts if a.is_active(now)]
    upcoming = [a for a in alerts if a.valid_from > now]
    expired = [a for a in alerts if a.valid_until <= now]
    key = lambda a: (SEVERITY_RANK.get(a.severity, 9), a.valid_from)  # noqa: E731
    return sorted(active, key=key), sorted(upcoming, key=key), sorted(expired, key=key)


def alert_card(
    p: Palette,
    alert: AlertView,
    tz: str,
    now: datetime,
    *,
    state: str,
    audiences: tuple[str, ...] = (),
) -> str:
    audience = ", ".join(AUDIENCE_LABEL.get(a, a) for a in audiences or (alert.audience,))
    tone = SEVERITY_TONE.get(alert.severity, "warning") if state == "active" else "neutral"
    window = (
        f"{fmt_local(alert.valid_from, tz, '%d %b %H:%M')} → "
        f"{fmt_local(alert.valid_until, tz, '%d %b %H:%M')}"
    )
    status = {
        "active": f"ends {fmt_ago(alert.valid_until, now)}".replace(" ago", ""),
        "upcoming": f"starts {fmt_ago(alert.valid_from, now)}",
        "expired": f"expired {fmt_ago(alert.valid_until, now)}",
    }[state]
    sev = (
        f'<span class="aw-badge" style="{tone_style(p, tone)}">{esc(alert.severity.upper())}</span>'
    )
    return (
        f'<div class="aw-alert" style="{tone_style(p, tone)}" role="article">'
        f'<div class="aw-alert-top"><div class="aw-alert-title">'
        f"{icon(CATEGORY_ICON.get(alert.category, 'warning'))}{safe(alert.title, 120)}"
        f"</div>{sev}</div>"
        f'<div class="aw-alert-msg">{safe(alert.message, 400)}</div>'
        f'<div class="aw-alert-meta">{esc(audience)}'
        f" · {esc(window)} · {esc(status)} · rule <span class='aw-mono'>{esc(alert.rule_id)}</span>"
        "</div></div>"
    )


def alert_list(
    p: Palette,
    alerts: list[AlertView],
    tz: str,
    now: datetime,
    *,
    show_upcoming: bool = True,
    limit: int | None = None,
) -> None:
    active, upcoming, expired = split_alerts(alerts, now)
    if not active and not (show_upcoming and upcoming):
        empty_state(
            p,
            "No active alerts",
            "No alert rule is currently triggered for this city."
            + (f" {len(expired)} expired alert(s) are hidden." if expired else ""),
            icon_name="notifications_off",
            tone="success",
        )
        return
    cards = [alert_card(p, a, tz, now, state="active") for a in active]
    if show_upcoming:
        cards += [alert_card(p, a, tz, now, state="upcoming") for a in upcoming]
    if limit:
        cards = cards[:limit]
    html("".join(cards))
    if expired:
        html(
            f'<div class="aw-alert-meta">{len(expired)} expired alert(s) not shown as active.</div>'
        )
