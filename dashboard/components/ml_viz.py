"""Small ML-visualisation helpers shared by the Model Performance and Explainable AI views.

Pure presentation: every value passed in is already derived from the service contract.
"""

from __future__ import annotations

from collections.abc import Sequence

from dashboard.components.layout import html, icon, tone_style
from dashboard.theme.tokens import Palette, Tone
from dashboard.utils.formatting import esc


def legend_row(
    p: Palette, items: Sequence[tuple[str, str, Tone]], *, label: str, prefix: str
) -> None:
    """Chart legend that never relies on colour alone: icon + text per entry.

    ``items`` are ``(icon_name, text, tone)``; ``label`` is the accessible name of the group and
    ``prefix`` the page CSS prefix (``aw-mp`` or ``aw-xai``) whose stylesheet styles it.
    """
    cells = "".join(
        f'<span class="{prefix}-key" style="{tone_style(p, tone)}">{icon(glyph, size=15)}'
        f"{esc(text)}</span>"
        for glyph, text, tone in items
    )
    html(f'<div class="{prefix}-legend" role="group" aria-label="{esc(label)}">{cells}</div>')


def takeaway(text: str, *, source: str, prefix: str) -> None:
    """One-line chart takeaway with its data origin."""
    html(
        f'<p class="{prefix}-takeaway">{esc(text)} '
        f'<span class="{prefix}-source">{esc(source)}</span></p>'
    )
