"""Compact metric cards with inline SVG sparklines (no per-card Plotly cost)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from dashboard.components.layout import html, icon, tone_style
from dashboard.theme.tokens import Palette, Tone
from dashboard.utils.formatting import esc, is_missing


@dataclass(frozen=True)
class CardSpec:
    label: str
    value: str  # Pre-formatted number (no unit).
    unit: str = ""
    icon_name: str = "monitoring"
    status_text: str | None = None
    status_tone: Tone = "neutral"
    sub: list[tuple[str, str]] = field(default_factory=list)  # (label, value) pairs.
    spark: Sequence[float | None] | None = None
    spark_split: int | None = None  # Index where forecast starts (dashed after).
    muted: bool = False
    help_text: str | None = None


def sparkline_svg(
    values: Sequence[float | None],
    color: str,
    *,
    split: int | None = None,
    muted_color: str | None = None,
    width: int = 160,
    height: int = 36,
    label: str = "trend",
) -> str:
    """Accessible inline SVG sparkline. History solid, forecast dashed after ``split``."""
    pts = [(i, v) for i, v in enumerate(values) if not is_missing(v)]
    if len(pts) < 2:
        return ""
    lo = min(v for _, v in pts)
    hi = max(v for _, v in pts)
    span = (hi - lo) or 1.0
    n = max(len(values) - 1, 1)

    def xy(i: int, v: float) -> str:
        return f"{i / n * width:.1f},{height - 3 - (v - lo) / span * (height - 6):.1f}"

    def path(seg: list[tuple[int, float]]) -> str:
        return " ".join(("M" if k == 0 else "L") + xy(i, v) for k, (i, v) in enumerate(seg))

    if split is not None and 0 < split < len(values):
        hist = [pt for pt in pts if pt[0] <= split]
        fut = [pt for pt in pts if pt[0] >= split]
    else:
        hist, fut = pts, []
    hist_color = muted_color or color
    parts = []
    if len(hist) >= 2:
        parts.append(
            f'<path d="{path(hist)}" fill="none" stroke="{hist_color}" '
            'stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    if len(fut) >= 2:
        parts.append(
            f'<path d="{path(fut)}" fill="none" stroke="{color}" stroke-width="1.6" '
            'stroke-dasharray="3 3" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    return (
        f'<svg class="aw-spark" viewBox="0 0 {width} {height}" preserveAspectRatio="none" '
        f'role="img" aria-label="{esc(label)}">{"".join(parts)}</svg>'
    )


def card_html(p: Palette, spec: CardSpec) -> str:
    status = ""
    if spec.status_text:
        status = (
            f'<span class="aw-badge" style="{tone_style(p, spec.status_tone)}">'
            f"{esc(spec.status_text)}</span>"
        )
    unit = f'<span class="aw-unit">{esc(spec.unit)}</span>' if spec.unit else ""
    sub = ""
    if spec.sub:
        sub = (
            '<div class="aw-card-sub">'
            + "".join(f"<span>{esc(k)} <b>{esc(v)}</b></span>" for k, v in spec.sub)
            + "</div>"
        )
    spark = ""
    if spec.spark:
        spark = sparkline_svg(
            spec.spark,
            p.accent,
            split=spec.spark_split,
            muted_color=p.observed,
            label=f"{spec.label} trend",
        )
    title = f' title="{esc(spec.help_text)}"' if spec.help_text else ""
    muted = " aw-muted" if spec.muted else ""
    return (
        f'<div class="aw-card{muted}"{title}>'
        f'<div class="aw-card-head"><span class="aw-label">{icon(spec.icon_name, size=16)}'
        f"{esc(spec.label)}</span>{status}</div>"
        f'<div class="aw-card-value">{esc(spec.value)}{unit}</div>{sub}{spark}</div>'
    )


def metric_card(p: Palette, spec: CardSpec) -> None:
    html(card_html(p, spec))


def card_row(
    p: Palette,
    specs: Sequence[CardSpec],
    *,
    min_width: int = 180,
    max_columns: int | None = None,
) -> None:
    """Responsive auto-fit grid of cards; wraps naturally on narrow screens.

    ``max_columns`` caps the columns on wide screens (e.g. 3 gives a balanced 3x2 grid
    for six cards) while ``min_width`` still drives wrapping on narrow screens.
    """
    cells = "".join(card_html(p, s) for s in specs)
    track = f"{min_width}px"
    if max_columns:
        gaps = 12 * (max_columns - 1)
        track = f"max({min_width}px, calc((100% - {gaps}px) / {max_columns}))"
    html(
        '<div style="display:grid;gap:12px;'
        f'grid-template-columns:repeat(auto-fit,minmax({track},1fr))">{cells}</div>'
    )
