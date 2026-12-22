"""Drift Monitoring view: is the world, or the model's error, moving away from training?

Shows only what ``get_drift_events`` reports. Demonstration records are labelled as such;
nothing here claims live drift detection unless the service supplies live records.
Thresholds come from ``configs/drift.yaml`` (read-only); the overall verdict is the
worst of data drift and model drift, and the rule is shown next to it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import render as render_chart
from dashboard.components.empty_states import empty_state, guard, no_city_state
from dashboard.components.intelligence import callout, footnote, stat_strip
from dashboard.components.layout import html, icon, section, tone_style
from dashboard.components.navigation import view_context
from dashboard.components.retro_review import render_drift
from dashboard.components.status_panel import origin_badge
from dashboard.services.contracts import (
    DriftCheckView,
    DriftSummary,
    FeatureDistribution,
    Output,
    RetrainingEvent,
)
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette, Tone
from dashboard.utils.formatting import (
    OUTPUT_META,
    esc,
    fmt_duration,
    fmt_number,
    safe,
    sanitize_text,
)
from dashboard.utils.insights import promotion_min_improvement
from dashboard.utils.timezones import fmt_local, local_hover, local_series

# Mirrors configs/drift.yaml; overridden by the file when it is readable (read-only).
_DEFAULTS = {
    "reference_days": 30,
    "recent_days": 7,
    "minimum_samples": 72,
    "feature_ks_threshold": 0.25,
    "performance_degradation_fraction": 0.20,
    "retraining_cooldown_hours": 168,
}
_STATUS: dict[str, tuple[str, Tone, str]] = {
    "stable": ("Stable", "success", "check_circle"),
    "drift": ("Drift detected", "critical", "cancel"),
    "insufficient_data": ("Insufficient data", "warning", "error"),
    "unknown": ("Not reported", "neutral", "help"),
}
_SEVERITY = {"drift": 3, "insufficient_data": 2, "unknown": 1, "stable": 0}
_RETRAIN_STATUS = {
    "requested": "Requested",
    "cooldown_skipped": "Skipped (cooldown)",
    "running": "Running",
    "completed": "Completed",
    "rejected": "Rejected",
    "failed": "Failed",
}
_KIND_LABEL = {"feature": "Feature (KS)", "performance": "Performance (error ratio)"}
_SCORE_TITLE = {
    "feature": "Two-sample KS statistic",
    "performance": "Performance degradation score",
}


@st.cache_data(show_spinner=False)
def _policy() -> dict[str, float]:
    out = dict(_DEFAULTS)
    try:
        import yaml

        path = Path(__file__).resolve().parents[2] / "configs" / "drift.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key in out:
            if isinstance(raw.get(key), (int, float)):
                out[key] = raw[key]
    except Exception:  # noqa: BLE001 - policy display must never break the page
        pass
    return out


def _output_label(output: object) -> str:
    if output is None:
        return "—"
    try:
        return OUTPUT_META[Output(output)]["label"]
    except (ValueError, KeyError):
        return str(output)


def _chart(fig: go.Figure, key: str) -> None:
    with st.container(border=True):
        render_chart(fig, key=f"drift_{key}")


def _takeaway(text: str) -> None:
    html(
        '<div class="aw-dr-take" role="note">'
        f"{icon('lightbulb', size=15)}<span>{esc(text)}</span></div>"
    )


# ----------------------------------------------------------------------- derivations


def worst_status(*statuses: str) -> str:
    """Overall status = the most severe input (drift > insufficient > not reported > stable)."""
    return max(statuses, key=lambda s: _SEVERITY.get(s, 1), default="unknown")


def error_change(d: DriftSummary) -> float | None:
    """Relative change of recent versus reference error, or None when not computable."""
    if d.recent_error is None or not d.reference_error:
        return None
    return (d.recent_error - d.reference_error) / d.reference_error


@dataclass(frozen=True)
class FeatureRank:
    feature: str
    ks: float | None
    threshold: float
    above: bool

    @property
    def share_of_threshold(self) -> float | None:
        return None if self.ks is None or not self.threshold else self.ks / self.threshold

    @property
    def state_text(self) -> str:
        if self.ks is None:
            return "KS not reported"
        return "Above threshold" if self.above else "Within threshold"


def rank_features(dists: list[FeatureDistribution], threshold: float) -> list[FeatureRank]:
    """Features by KS statistic, highest first; unreported statistics last."""
    rows = [
        FeatureRank(
            x.feature,
            x.ks_statistic,
            threshold,
            x.ks_statistic is not None and x.ks_statistic >= threshold,
        )
        for x in dists
    ]
    return sorted(rows, key=lambda r: (r.ks is None, -(r.ks or 0.0)))


def ranking_takeaway(ranks: list[FeatureRank]) -> str:
    scored = [r for r in ranks if r.ks is not None]
    if not scored:
        return "No feature reported a KS statistic, so no ranking is possible."
    over = [r for r in scored if r.above]
    top = scored[0]
    if over:
        names = ", ".join(r.feature for r in over[:3])
        return (
            f"{len(over)} of {len(scored)} features are at or above the threshold ({names}); "
            f"{top.feature} is highest at {top.ks:.3f}."
        )
    return (
        f"No feature crosses the threshold. The highest, {top.feature}, is at {top.ks:.3f} "
        f"({top.share_of_threshold:.0%} of the {top.threshold:g} limit)."
    )


Step = tuple[str, str, str, Tone]  # label, state, icon, tone


def retraining_steps(e: RetrainingEvent) -> list[Step]:
    """Lifecycle steps. Only transitions that the recorded status proves are shown as done."""
    done: Step = ("Requested", "done", "check_circle", "success")
    todo = "radio_button_unchecked"
    if e.status == "requested":
        return [
            ("Requested", "current", "radio_button_checked", "info"),
            ("Running", "pending", todo, "neutral"),
            ("Completed", "pending", todo, "neutral"),
        ]
    if e.status == "running":
        return [
            done,
            ("Running", "current", "radio_button_checked", "info"),
            ("Completed", "pending", todo, "neutral"),
        ]
    if e.status == "completed":
        last: Step = (
            ("Promoted", "done", "check_circle", "success")
            if e.promoted
            else ("Not promoted", "stop", "remove_circle", "warning")
        )
        return [
            done,
            ("Running", "done", "check_circle", "success"),
            ("Completed", "done", "check_circle", "success"),
            last,
        ]
    if e.status == "cooldown_skipped":
        return [done, ("Skipped (cooldown)", "stop", "timer", "warning")]
    if e.status == "rejected":
        return [done, ("Rejected", "stop", "cancel", "critical")]
    return [done, ("Failed", "stop", "cancel", "critical")]


def retraining_outcome(e: RetrainingEvent, policy: dict[str, float]) -> str:
    hours = int(policy["retraining_cooldown_hours"])
    if e.status == "completed" and e.promoted:
        return f"The retrained model replaced {e.previous_version or 'the previous version'}."
    if e.status == "completed":
        return "Retraining finished but the new version was not promoted; the previous one stays."
    if e.status == "cooldown_skipped":
        return f"No model was retrained: the {hours} h retraining cooldown was active."
    if e.status == "rejected":
        return "The request was rejected; no model changed."
    if e.status == "failed":
        return "The run failed; no model changed."
    if e.status == "running":
        return "Retraining is in progress; nothing has changed yet."
    return "Waiting to start; nothing has changed yet."


def _error_sentence(d: DriftSummary, policy: dict[str, float]) -> str:
    change = error_change(d)
    limit = policy["performance_degradation_fraction"]
    if change is None:
        return "no reference error was reported."
    return f"recent error is {change:+.1%} versus reference (limit +{limit:.0%})."


def verdict_lines(
    d: DriftSummary, policy: dict[str, float], ranks: list[FeatureRank]
) -> tuple[str, str]:
    """(headline, detail) for the overall verdict, from service fields only."""
    overall = worst_status(d.data_drift_status, d.model_drift_status)
    parts: list[str] = []
    over = [r for r in ranks if r.above]
    if d.data_drift_status == "drift":
        names = f" ({', '.join(r.feature for r in over[:3])})" if over else ""
        parts.append(f"Input data: {len(over)} feature(s) differ from the reference window{names}.")
    elif d.data_drift_status == "stable":
        parts.append("Input data: recent features still resemble the reference window.")
    elif d.data_drift_status == "insufficient_data":
        parts.append("Input data: not enough samples to compare feature distributions.")
    if d.model_drift_status in ("drift", "stable"):
        parts.append("Forecast error: " + _error_sentence(d, policy))
    elif d.model_drift_status == "insufficient_data":
        need = max(d.min_matured_samples - d.matured_samples, 0)
        parts.append(
            f"Forecast error: only {d.matured_samples:,} of {d.min_matured_samples:,} matured "
            f"samples exist ({need:,} more needed), so error drift cannot be judged yet."
        )
    head = {
        "drift": "Drift detected",
        "insufficient_data": "Not enough evidence to judge drift yet",
        "stable": "No drift detected",
    }.get(overall, "Drift status not reported")
    return head, " ".join(parts)


# ----------------------------------------------------------------------------- sections


def _verdict(
    d: DriftSummary,
    now: datetime,
    tz: str,
    policy: dict[str, float],
    p: Palette,
    ranks: list[FeatureRank],
) -> None:
    overall = worst_status(d.data_drift_status, d.model_drift_status)
    _, tone, glyph = _STATUS[overall]
    head, detail = verdict_lines(d, policy, ranks)
    html(
        f'<div class="aw-dr-verdict" role="status" style="{tone_style(p, tone)}">'
        f"{icon(glyph, size=22)}<div>"
        f'<div class="aw-dr-verdict-title">{esc(head)}</div>'
        f"<p>{esc(detail)}</p>"
        '<div class="aw-dr-verdict-rule">Rule: overall status is the worst of data drift and '
        "model drift (drift, then insufficient data, then not reported, then stable).</div>"
        "</div></div>"
    )
    enough = d.matured_samples >= d.min_matured_samples
    data_t, _, data_g = _STATUS[d.data_drift_status]
    model_t, _, model_g = _STATUS[d.model_drift_status]
    change = error_change(d)
    limit = policy["performance_degradation_fraction"]
    if change is None:
        err_value, err_sub = esc("—"), "No reference error reported"
    else:
        over = change >= limit
        err_value = (
            f"{icon('cancel' if over else 'check_circle', size=16)} "
            f"{esc(fmt_number(d.recent_error, 3))} vs {esc(fmt_number(d.reference_error, 3))}"
        )
        err_sub = (
            f"{esc(d.error_metric or 'error')} {change:+.1%} · "
            f"{'above' if over else 'within'} the +{limit:.0%} limit"
        )
    hours = int(policy["retraining_cooldown_hours"])
    if d.cooldown_until is not None and d.cooldown_until > now:
        cool_v = f"{icon('timer', size=16)} {esc(fmt_duration(d.cooldown_until - now))} left"
        cool_s = f"until {esc(fmt_local(d.cooldown_until, tz))} · {hours} h policy"
    else:
        cool_v = f"{icon('check_circle', size=16)} None active"
        cool_s = f"{hours} h policy after a retraining"
    missing = max(d.min_matured_samples - d.matured_samples, 0)
    stat_strip(
        [
            ("Data drift", f"{icon(data_g, size=16)} {esc(data_t)}", "Feature distributions"),
            ("Model drift", f"{icon(model_g, size=16)} {esc(model_t)}", "Forecast error"),
            (
                "Matured samples",
                f"{icon('check_circle' if enough else 'error', size=16)} "
                f"{d.matured_samples:,} / {d.min_matured_samples:,}",
                "Enough to judge" if enough else f"{missing:,} more needed",
            ),
            ("Recent vs reference error", err_value, err_sub),
            ("Retraining cooldown", cool_v, cool_s),
        ]
    )


def _what_it_means(d: DriftSummary, policy: dict[str, float], p: Palette) -> None:
    ks = policy["feature_ks_threshold"]
    limit = policy["performance_degradation_fraction"]
    callout(
        p,
        "Drift means today's conditions or the model's mistakes have moved away from what the "
        "model learned. The system looks for two signs: input data whose distribution shifts "
        f"(KS statistic at or above {ks:g}) and forecast error rising {limit:.0%} or more above "
        f"its validation level. It only judges once at least {d.min_matured_samples:,} "
        "forecasts have matured against real observations.",
        tone="info",
        title="What this means",
    )
    with st.expander("What the drift policy says, and what is active today"):
        cool = int(policy["retraining_cooldown_hours"])
        promo = promotion_min_improvement()
        html(
            '<div class="aw-dr-policy">'
            "<section><h3>Policy (configs/drift.yaml)</h3><ul>"
            f"<li>Compares the last {int(policy['recent_days'])} days of each feature with a "
            f"{int(policy['reference_days'])}-day reference window.</li>"
            f"<li>Flags data drift at KS ≥ {ks:g} and model drift at error ≥ +{limit:.0%}.</li>"
            "<li>Reports “insufficient data” instead of guessing when samples are too few.</li>"
            "<li>Intends to request retraining when drift is found, unless one ran within the last "
            f"{cool} h, and to replace a model only if the new one is at least {promo:.0%} better."
            "</li></ul></section>"
            "<section><h3>Not active, and not claimed</h3><ul>"
            "<li>Automatic retraining and promotion are currently blocked in the backend. Any "
            "retraining shown in demonstration mode is sample data.</li>"
            "<li>Explain why the data moved: a new season, a sensor change and a real "
            "regime shift look the same here.</li>"
            "<li>Train models for cities that have none, or judge cities without enough "
            "matured history.</li></ul></section></div>"
        )


def _ranking_figure(ranks: list[FeatureRank], threshold: float, p: Palette) -> go.Figure:
    scored = [r for r in ranks if r.ks is not None]
    fig = go.Figure(
        go.Bar(
            x=[r.ks for r in scored],
            y=[r.feature for r in scored],
            orientation="h",
            marker={"color": [p.critical if r.above else p.accent for r in scored]},
            hovertemplate="%{y}<br>KS %{x:.3f} · threshold " + f"{threshold:g}<extra></extra>",
        )
    )
    top = max([r.ks for r in scored if r.ks is not None] + [threshold])
    # Verdicts sit in one column right of every bar and of the threshold line, so they never
    # meet the line on narrow screens.
    fig.add_trace(
        go.Scatter(
            x=[top * 1.12] * len(scored),
            y=[r.feature for r in scored],
            mode="text",
            text=[f"{'▲ above' if r.above else '✓ within'} · {r.ks:.3f}" for r in scored],
            textposition="middle right",
            cliponaxis=False,
            hoverinfo="skip",
        )
    )
    fig.add_vline(
        x=threshold,
        line={"color": p.warning, "width": 1.5, "dash": "dash"},
        annotation_text=f"Policy threshold {threshold:g}",
        annotation_position="top",
        annotation_font={"color": p.warning, "size": 11},
    )
    fig.update_xaxes(title_text="KS statistic (0 to 1)", range=[0, top * 2.2])
    fig.update_yaxes(autorange="reversed", title_text="Feature")
    apply_theme(fig, p, height=max(CHART_HEIGHT["compact"], 52 * len(scored) + 120), legend=False)
    fig.update_layout(hovermode="closest", margin={"t": 44})
    return fig


def _features_section(d: DriftSummary, policy: dict[str, float], p: Palette) -> None:
    section("Which features moved?", "Reference window versus recent window")
    if not d.distributions:
        empty_state(
            p,
            "No distribution snapshots",
            "None were reported for this city.",
            icon_name="bar_chart",
        )
        return
    thr = policy["feature_ks_threshold"]
    ranks = rank_features(d.distributions, thr)
    if any(r.ks is not None for r in ranks):
        _chart(_ranking_figure(ranks, thr, p), "ranking")
    _takeaway(ranking_takeaway(ranks))

    by_name = {x.feature: x for x in d.distributions}
    names = [r.feature for r in ranks]
    if st.session_state.get("drift_feature") not in names:
        st.session_state.pop("drift_feature", None)
    ks_of = {r.feature: r for r in ranks}
    pick = st.selectbox(
        "Compare distributions for",
        names,
        key="drift_feature",
        format_func=lambda n: f"{n} · KS {ks_of[n].ks:.3f}" if ks_of[n].ks is not None else n,
    )
    dist = by_name[pick]
    if not dist.reference or not dist.recent:
        empty_state(p, "Insufficient samples to compare", icon_name="bar_chart")
        return
    lo = min(min(dist.reference), min(dist.recent))
    hi = max(max(dist.reference), max(dist.recent))
    size = (hi - lo) / 30 if hi > lo else 1.0
    bins = {"start": lo, "end": hi + size if hi > lo else lo + 1, "size": size}
    fig = go.Figure()
    for name, vals, color in (
        (f"Reference (n={len(dist.reference):,})", dist.reference, p.accent_2),
        (f"Recent (n={len(dist.recent):,})", dist.recent, p.accent),
    ):
        fig.add_trace(
            go.Histogram(
                x=vals,
                xbins=bins,
                histnorm="probability density",
                name=name,
                opacity=0.55,
                marker={"color": color},
                hovertemplate="%{x}<br>density %{y:.4f}<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=f"{pick} (feature value)")
    fig.update_yaxes(title_text="Density")
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    fig.update_layout(hovermode="closest")
    _chart(fig, "distribution")
    r = ks_of[pick]
    if r.ks is None:
        _takeaway(f"KS statistic not reported for {pick}; threshold {thr:g}.")
    else:
        shift = (
            "The recent window overlaps the reference closely."
            if not r.above
            else "The recent window differs enough from the reference to count as drift."
        )
        _takeaway(f"KS {r.ks:.3f} against a {thr:g} threshold ({r.state_text.lower()}). {shift}")


def _threshold_figure(checks: list[DriftCheckView], kind: str, tz: str, p: Palette) -> go.Figure:
    fig = go.Figure()
    keys = sorted({c.metric_key for c in checks})
    drift_pts: list[tuple[datetime, float, str]] = []
    open_pts: list[tuple[datetime, float, str]] = []

    def hover(c: DriftCheckView) -> str:
        return (
            f"{local_hover([c.checked_at], tz)[0]}<br>{esc(c.metric_key)}"
            f"<br>Score {fmt_number(c.score, 3)} · threshold {fmt_number(c.threshold, 3)}"
            f"<br>Samples {c.sample_count:,} · {_STATUS[c.status][0]}"
        )

    for i, key in enumerate(keys):
        series = sorted(
            (c for c in checks if c.metric_key == key and c.score is not None),
            key=lambda c: c.checked_at,
        )
        if not series:
            continue
        color = p.series[i % len(p.series)]
        stable = [c for c in series if c.status == "stable"]
        fig.add_trace(
            go.Scatter(
                x=local_series([c.checked_at for c in series], tz),
                y=[c.score for c in series],
                mode="lines",
                name=key,
                line={"color": color, "width": 1.8},
                legendgroup=key,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=local_series([c.checked_at for c in stable], tz),
                y=[c.score for c in stable],
                mode="markers",
                marker={"color": color, "size": 7},
                legendgroup=key,
                showlegend=False,
                text=[hover(c) for c in stable],
                hovertemplate="%{text}<extra></extra>",
            )
        )
        drift_pts += [(c.checked_at, c.score, hover(c)) for c in series if c.status == "drift"]
        open_pts += [
            (c.checked_at, c.score, hover(c)) for c in series if c.status == "insufficient_data"
        ]
    if drift_pts:
        fig.add_trace(
            go.Scatter(
                x=local_series([t for t, _, _ in drift_pts], tz),
                y=[s for _, s, _ in drift_pts],
                mode="markers+text",
                name="Drift (threshold crossed)",
                text=["drift"] * len(drift_pts),
                textposition="top center",
                textfont={"color": p.critical, "size": 11},
                marker={
                    "symbol": "x",
                    "size": 11,
                    "color": p.critical,
                    "line": {"width": 2, "color": p.critical},
                },
                customdata=[h for _, _, h in drift_pts],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
    if open_pts:
        fig.add_trace(
            go.Scatter(
                x=local_series([t for t, _, _ in open_pts], tz),
                y=[s for _, s, _ in open_pts],
                mode="markers",
                name="Insufficient data",
                marker={
                    "symbol": "circle-open",
                    "size": 10,
                    "color": p.warning,
                    "line": {"width": 2, "color": p.warning},
                },
                text=[h for _, _, h in open_pts],
                hovertemplate="%{text}<extra></extra>",
            )
        )
    for thr in sorted({c.threshold for c in checks}):
        fig.add_hline(
            y=thr,
            line={"color": p.warning, "width": 1.5, "dash": "dash"},
            annotation_text=f"Threshold {thr:g}",
            annotation_position="top left",
            annotation_font={"color": p.warning, "size": 11},
        )
    fig.update_xaxes(title_text="Check time (city-local)")
    fig.update_yaxes(title_text=_SCORE_TITLE[kind], rangemode="tozero")
    # Headroom so the label above the highest drift marker is not clipped by the plot area.
    peak = max(
        [s for _, s, _ in drift_pts + open_pts]
        + [c.score or 0.0 for c in checks]
        + [c.threshold for c in checks],
        default=1.0,
    )
    fig.update_yaxes(range=[0, peak * 1.18])
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    fig.update_layout(hovermode="closest")
    return fig


def timeline_takeaway(subset: list[DriftCheckView], tz: str) -> str:
    drift = [c for c in subset if c.status == "drift"]
    open_ = [c for c in subset if c.status == "insufficient_data"]
    first, last = min(c.checked_at for c in subset), max(c.checked_at for c in subset)
    text = (
        f"{len(subset)} checks between {fmt_local(first, tz, '%d %b')} and "
        f"{fmt_local(last, tz, '%d %b %Y')}: {len(drift)} crossed the threshold"
    )
    if drift:
        text += f" (latest {fmt_local(max(c.checked_at for c in drift), tz, '%d %b %H:%M')})"
    if open_:
        text += f", {len(open_)} lacked enough data to score"
    return text + "."


def _timeline_section(d: DriftSummary, tz: str, p: Palette) -> None:
    section("Check history", "Each evaluation against its policy threshold")
    kinds = [k for k in ("feature", "performance") if any(c.kind == k for c in d.checks)]
    kind = kinds[0]
    if len(kinds) > 1:
        picked = st.segmented_control(
            "Check type",
            kinds,
            default=kinds[0],
            format_func=lambda k: _KIND_LABEL[k],
            key="drift_check_kind",
            label_visibility="collapsed",
        )
        kind = picked or kinds[0]
    subset = [c for c in d.checks if c.kind == kind]
    scored = [c for c in subset if c.score is not None]
    if not scored:
        empty_state(
            p,
            f"No scored {kind} checks",
            "Evaluations without a score are listed under technical details.",
            icon_name="monitoring",
        )
        return
    _chart(_threshold_figure(subset, kind, tz, p), f"threshold_{kind}")
    _takeaway(timeline_takeaway(subset, tz))
    unscored = len(subset) - len(scored)
    if unscored:
        st.caption(f"{unscored} evaluation(s) had no score and are not plotted.")


def _lifecycle_html(p: Palette, e: RetrainingEvent, tz: str, policy: dict[str, float]) -> str:
    steps = "".join(
        f'<li class="aw-dr-step" data-state="{esc(state)}" style="{tone_style(p, tone)}" '
        f'aria-label="{esc(label)}: {esc(state)}">{icon(glyph, size=14)}{esc(label)}</li>'
        for label, state, glyph, tone in retraining_steps(e)
    )
    done = f" · finished {esc(fmt_local(e.completed_at, tz))}" if e.completed_at else ""
    versions = ""
    if e.previous_version or e.new_version:
        versions = (
            f"<br><b>Version:</b> {safe(e.previous_version, 40) or '—'} → "
            f"{safe(e.new_version, 40) or '—'}"
        )
    return (
        '<div class="aw-dr-req" role="listitem">'
        '<div class="aw-dr-req-head">'
        f'<span class="aw-dr-req-title">{esc(_output_label(e.output))} · '
        f"{esc(_RETRAIN_STATUS[e.status])}</span>"
        f'<span class="aw-dr-req-meta">{esc(e.request_id)} · requested '
        f"{esc(fmt_local(e.requested_at, tz))}{done}</span></div>"
        f'<ol class="aw-dr-steps" aria-label="Retraining lifecycle">{steps}</ol>'
        f'<div class="aw-dr-req-detail"><b>Trigger:</b> {safe(e.reason, 160)}<br>'
        f"<b>Outcome:</b> {esc(retraining_outcome(e, policy))}{versions}</div></div>"
    )


def _version_timeline(promoted: list[RetrainingEvent], tz: str, p: Palette) -> go.Figure:
    fig = go.Figure()
    outputs = sorted({e.output for e in promoted}, key=lambda o: _output_label(o))
    for i, out in enumerate(outputs):
        evs = sorted(
            (e for e in promoted if e.output == out), key=lambda e: e.completed_at or e.requested_at
        )
        times = [e.completed_at or e.requested_at for e in evs]
        label = _output_label(out)
        fig.add_trace(
            go.Scatter(
                x=local_series(times, tz),
                y=[label] * len(evs),
                mode="lines+markers+text",
                name=label,
                text=[sanitize_text(e.new_version, 40) for e in evs],
                textposition="top center",
                line={"color": p.series[i % len(p.series)], "width": 1.5},
                marker={"symbol": "diamond", "size": 11, "color": p.series[i % len(p.series)]},
                customdata=[
                    f"{local_hover([t], tz)[0]}<br>{safe(e.previous_version)}"
                    f" → {safe(e.new_version)}"
                    f"<br>{safe(e.reason, 80)}"
                    for e, t in zip(evs, times, strict=True)
                ],
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
    all_times = [e.completed_at or e.requested_at for e in promoted]
    fig.update_xaxes(title_text="Promotion time (city-local)", tickformat="%d %b %Y")
    if all_times and len({t.date() for t in local_series(all_times, tz)}) < 2:
        centre = local_series([min(all_times)], tz)[0]
        fig.update_xaxes(
            range=[centre - timedelta(days=1), centre + timedelta(days=1)], dtick=86400000
        )
    fig.update_yaxes(title_text="Output", type="category")
    apply_theme(fig, p, height=max(CHART_HEIGHT["compact"], 90 * len(outputs) + 120))
    fig.update_layout(hovermode="closest")
    return fig


def _retraining_section(d: DriftSummary, tz: str, policy: dict[str, float], p: Palette) -> None:
    section("Retraining requests", "What drift led to, and what actually changed")
    if not d.retraining:
        empty_state(
            p,
            "No retraining requests",
            "No drift-triggered retraining is recorded for this city.",
            icon_name="model_training",
        )
        return
    rows = sorted(d.retraining, key=lambda e: e.requested_at, reverse=True)
    html(
        '<div class="aw-dr-lifecycle" role="list" aria-label="Retraining requests">'
        + "".join(_lifecycle_html(p, e, tz, policy) for e in rows)
        + "</div>"
    )
    promoted = [e for e in rows if e.promoted]
    _takeaway(
        f"{len(rows)} request(s): {len(promoted)} produced a promoted model, "
        f"{sum(e.status == 'cooldown_skipped' for e in rows)} skipped for cooldown, "
        f"{sum(e.status in ('rejected', 'failed') for e in rows)} rejected or failed."
    )


def _technical(d: DriftSummary, tz: str, policy: dict[str, float], p: Palette) -> None:
    with st.expander("Technical details: event history, model versions and policy"):
        events = sorted(
            (c for c in d.checks if c.status != "stable"), key=lambda c: c.checked_at, reverse=True
        )
        st.markdown("**Drift events** (evaluations that detected drift or lacked data)")
        if events:
            df = pd.DataFrame(
                {
                    "Checked (local)": [fmt_local(c.checked_at, tz) for c in events],
                    "Kind": [_KIND_LABEL[c.kind] for c in events],
                    "Metric": [c.metric_key for c in events],
                    "Output": [_output_label(c.output) for c in events],
                    "Score": [c.score for c in events],
                    "Threshold": [c.threshold for c in events],
                    "Samples": [c.sample_count for c in events],
                    "Status": [_STATUS[c.status][0] for c in events],
                    "Retraining request": [c.retraining_request_id or "—" for c in events],
                }
            )
            st.dataframe(
                df,
                hide_index=True,
                width="stretch",
                height=min(420, 38 + 35 * len(df)),
                column_config={
                    "Score": st.column_config.NumberColumn(format="%.3f"),
                    "Threshold": st.column_config.NumberColumn(format="%.3f"),
                    "Samples": st.column_config.NumberColumn(format="%d"),
                },
            )
        else:
            st.caption("No drift events: every evaluation was stable.")
        promoted = [e for e in d.retraining if e.promoted]
        if promoted:
            st.markdown("**Model version changes**")
            _chart(_version_timeline(promoted, tz, p), "versions")
        st.markdown("**Policy in force** (configs/drift.yaml)")
        st.dataframe(
            pd.DataFrame({"Setting": list(policy), "Value": [f"{v:g}" for v in policy.values()]}),
            hide_index=True,
            width="stretch",
        )


def render() -> None:
    ctx = view_context()
    p = ctx.palette
    if ctx.city is None:
        no_city_state(p, ctx.service.mode)
        return
    data = ctx.service.get_drift_events(ctx.city.city_id)
    if not guard(p, data.availability, subject="Drift monitoring"):
        render_drift(ctx)
        return
    demo_note = " · demonstration records, no real drift events or retraining"
    html(
        '<div class="aw-dr-meta">'
        f"{origin_badge(p, data.origin)}"
        f"<span>Policy: configs/drift.yaml"
        f"{demo_note if data.origin == 'demo' else ''}</span></div>"
    )
    if not data.checks:
        empty_state(
            p,
            "No drift evaluations yet",
            "Drift checks appear once enough matured observations have been evaluated.",
            icon_name="monitoring",
        )
        return
    policy = _policy()
    tz = ctx.tz
    ranks = rank_features(data.distributions, policy["feature_ks_threshold"])
    section("Drift status", "Is the model still seeing the world it was trained on?")
    _verdict(data, ctx.now, tz, policy, p, ranks)
    _what_it_means(data, policy, p)
    _features_section(data, policy, p)
    _timeline_section(data, tz, p)
    _retraining_section(data, tz, policy, p)
    _technical(data, tz, policy, p)
    footnote(
        "Drift flags are statistical signals about data and error; they do not diagnose a cause."
    )


if __name__ == "__main__":
    render()
