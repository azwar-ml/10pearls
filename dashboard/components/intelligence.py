"""Shared "intelligence" UI patterns: insights, summaries, reliability factors, disclosure.

Every component renders evidence next to the statement it supports and labels where the
statement comes from (alert policy, display heuristic or service data). Components accept
already-derived objects from ``dashboard.utils.insights`` and escape all text.
"""

from __future__ import annotations

from collections.abc import Sequence

from dashboard.components.layout import html, icon, tone_style
from dashboard.theme.tokens import Palette, Tone
from dashboard.utils.formatting import esc, safe
from dashboard.utils.insights import Factor, Insight, OutputReadiness

BASIS_LABEL = {
    "policy": ("Alert policy", "Compared with a threshold in configs/alert_rules.yaml"),
    "heuristic": ("Display rule", "Dashboard display threshold, not an alert"),
    "service": ("Service data", "Computed directly from values the service returned"),
}
FACTOR_META: dict[str, tuple[str, Tone]] = {
    "good": ("check_circle", "success"),
    "caution": ("error", "warning"),
    "poor": ("cancel", "critical"),
    "unknown": ("help", "neutral"),
}
VERDICT_META: dict[str, tuple[str, Tone, str]] = {
    "ready": ("Ready", "success", "Beats the seasonal-naive baseline consistently"),
    "marginal": ("Marginal", "warning", "Gains are small or inconsistent across horizons"),
    "underperforming": ("Below baseline", "critical", "Worse than the seasonal-naive baseline"),
    "unvalidated": ("Not validated", "warning", "Champion has not passed validation"),
    "no_data": ("No evidence", "neutral", "No operational validation samples"),
}


def chip(
    p: Palette,
    label: str,
    *,
    tone: Tone = "neutral",
    icon_name: str | None = None,
    title: str | None = None,
) -> str:
    """Small outlined label. Quieter than a badge; used for provenance and basis."""
    glyph = icon(icon_name, size=13) if icon_name else ""
    tip = f' title="{esc(title)}"' if title else ""
    return f'<span class="aw-chip" style="{tone_style(p, tone)}"{tip}>{glyph}{esc(label)}</span>'


def insight_html(p: Palette, item: Insight, *, time_label: str | None = None) -> str:
    basis, basis_tip = BASIS_LABEL.get(item.basis, BASIS_LABEL["service"])
    when = f'<span class="aw-insight-when">{esc(time_label)}</span>' if time_label else ""
    evidence = ""
    if item.evidence:
        rows = "".join(f"<li>{safe(e, 200)}</li>" for e in item.evidence)
        evidence = (
            f'<details class="aw-evidence"><summary>Evidence</summary><ul>{rows}</ul></details>'
        )
    return (
        f'<div class="aw-insight" style="{tone_style(p, item.tone)}">'
        f'<div class="aw-insight-icon">{icon(item.icon, size=18)}</div>'
        '<div class="aw-insight-body">'
        f'<div class="aw-insight-title">{safe(item.title, 160)}{when}</div>'
        f'<div class="aw-insight-detail">{safe(item.detail, 300)}</div>'
        f'<div class="aw-insight-foot">{chip(p, basis, title=basis_tip)}{evidence}</div>'
        "</div></div>"
    )


def insight_list(
    p: Palette,
    items: Sequence[Insight],
    *,
    limit: int | None = None,
    empty_text: str = "Nothing notable in the forecast window.",
    time_labels: dict[str, str] | None = None,
) -> None:
    """Ranked insight feed. Shows ``empty_text`` rather than inventing filler."""
    shown = list(items)[:limit] if limit else list(items)
    if not shown:
        html(
            f'<div class="aw-insight aw-insight-empty" style="{tone_style(p, "neutral")}">'
            f'<div class="aw-insight-icon">{icon("check", size=18)}</div>'
            f'<div class="aw-insight-body"><div class="aw-insight-detail">{esc(empty_text)}'
            "</div></div></div>"
        )
        return
    labels = time_labels or {}
    html(
        '<div class="aw-insights" role="list">'
        + "".join(
            f'<div role="listitem">{insight_html(p, i, time_label=labels.get(i.key))}</div>'
            for i in shown
        )
        + "</div>"
    )
    hidden = len(items) - len(shown)
    if hidden > 0:
        html(f'<div class="aw-footnote">{hidden} more in the full list below.</div>')


def summary_panel(
    p: Palette,
    lines: Sequence[str],
    *,
    title: str = "Summary",
    provenance: str,
    tone: Tone = "accent",
) -> None:
    """Executive summary block. ``provenance`` says how the text was produced."""
    body = "".join(f"<li>{safe(line, 240)}</li>" for line in lines)
    html(
        f'<section class="aw-summary" style="{tone_style(p, tone)}" aria-label="{esc(title)}">'
        f'<div class="aw-summary-head"><span class="aw-summary-title">{icon("summarize", size=16)}'
        f"{esc(title)}</span>{chip(p, provenance, icon_name='info')}</div>"
        f"<ul>{body}</ul></section>"
    )


def factor_grid(p: Palette, factors: Sequence[Factor], *, note: str | None = None) -> None:
    """Reliability factors side by side. Deliberately no combined score."""
    cells = []
    for f in factors:
        glyph, tone = FACTOR_META.get(f.state, FACTOR_META["unknown"])
        cells.append(
            f'<div class="aw-factor" style="{tone_style(p, tone)}">'
            f'<div class="aw-factor-label">{icon(glyph, size=16)}{esc(f.label)}</div>'
            f'<div class="aw-factor-value">{safe(f.value, 80)}</div>'
            f'<div class="aw-factor-evidence">{safe(f.evidence, 260)}</div></div>'
        )
    foot = f'<div class="aw-footnote">{esc(note)}</div>' if note else ""
    html(f'<div class="aw-factors">{"".join(cells)}</div>{foot}')


def readiness_badge(p: Palette, verdict: str) -> str:
    label, tone, tip = VERDICT_META.get(verdict, VERDICT_META["no_data"])
    return chip(p, label, tone=tone, title=tip)


def readiness_row(p: Palette, r: OutputReadiness, label: str) -> str:
    """One output's readiness as a compact table row (HTML)."""
    skill = "—" if r.mean_skill is None else f"{r.mean_skill:+.0%}"
    horizons = (
        "—" if r.beats_baseline_share is None else f"{r.horizons_won} / {r.horizons_evaluated}"
    )
    notes = "; ".join(r.notes) if r.notes else VERDICT_META.get(r.verdict, ("", "", ""))[2]
    return (
        f"<tr><th scope='row'>{esc(label)}</th><td>{readiness_badge(p, r.verdict)}</td>"
        f"<td class='num'>{esc(skill)}</td><td class='num'>{esc(horizons)}</td>"
        f"<td>{esc(r.family or '—')}</td><td class='aw-muted'>{safe(notes, 200)}</td></tr>"
    )


def stat_strip(items: Sequence[tuple[str, str, str | None]]) -> None:
    """Compact inline KPIs: (label, value_html, sub_html). Values must be escaped."""
    cells = "".join(
        f'<div class="aw-stat"><div class="aw-stat-label">{esc(label)}</div>'
        f'<div class="aw-stat-value">{value}</div>'
        + (f'<div class="aw-stat-sub">{sub}</div>' if sub else "")
        + "</div>"
        for label, value, sub in items
    )
    html(f'<div class="aw-stats">{cells}</div>')


def callout(
    p: Palette, text: str, *, tone: Tone = "info", icon_name: str = "info", title: str | None = None
) -> None:
    """Inline explanatory note for non-technical readers ("what this means")."""
    head = f'<div class="aw-callout-title">{esc(title)}</div>' if title else ""
    html(
        f'<div class="aw-callout" role="note" style="{tone_style(p, tone)}">'
        f"{icon(icon_name, size=16)}<div>{head}{safe(text, 600)}</div></div>"
    )


def footnote(text: str) -> None:
    html(f'<div class="aw-footnote">{esc(text)}</div>')
