"""Professional empty, pending and unavailable states. Never substitutes fake data."""

from __future__ import annotations

from dashboard.components.layout import html, icon, tone_style
from dashboard.services.contracts import Availability
from dashboard.theme.tokens import Palette, Tone
from dashboard.utils.formatting import esc, sanitize_text

_STATE_COPY: dict[str, tuple[str, str, Tone]] = {
    "unavailable": ("Data unavailable", "cloud_off", "critical"),
    "not_initialized": ("Not initialized yet", "model_training", "info"),
    "pending": ("Pending", "hourglass_top", "info"),
    "partial": ("Partially available", "rule", "warning"),
}


def empty_state(
    p: Palette,
    title: str,
    message: str | None = None,
    *,
    icon_name: str = "inbox",
    tone: Tone = "neutral",
) -> None:
    msg = f"<p>{esc(sanitize_text(message, 400))}</p>" if message else ""
    html(
        f'<div class="aw-empty" role="note" style="{tone_style(p, tone)}">'
        f"{icon(icon_name)}<div><h2>{esc(title)}</h2>{msg}</div></div>"
    )


def no_city_state(p: Palette, mode: str) -> None:
    """No city in context. Without a backend, do not suggest a search that cannot return cities."""
    if mode == "unavailable":
        text = "The live backend is not connected, so no cities can be listed or searched yet."
        empty_state(p, "No city available", text, icon_name="cloud_off", tone="warning")
        return
    empty_state(p, "No city selected", "Use Search to choose a city.", icon_name="location_off")


def availability_state(p: Palette, availability: Availability, *, subject: str) -> None:
    title, ic, tone = _STATE_COPY.get(
        availability.state, ("Data unavailable", "cloud_off", "critical")
    )
    empty_state(p, f"{subject}: {title.lower()}", availability.reason, icon_name=ic, tone=tone)


def guard(p: Palette, availability: Availability, *, subject: str) -> bool:
    """Render the state and return False when content cannot be shown.

    ``partial`` returns True after rendering a notice so the page shows what exists.
    """
    if availability.state == "available":
        return True
    availability_state(p, availability, subject=subject)
    return availability.state == "partial"
