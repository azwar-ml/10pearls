"""System Health view: an operational command center.

Global page (not city-specific) except where noted. Every status, count and message comes
from ``SystemHealth`` / ``AgentActivity`` / ``ModelPerformance`` / ``CacheStatus``. The overall
status is a transparent worst-of rule shown next to the result, never a score. Suggested
checks appear only when they follow directly from a recorded status.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from statistics import median

import plotly.graph_objects as go
import streamlit as st

from dashboard.components.attribution import about_panel
from dashboard.components.charts import render as render_chart
from dashboard.components.charts import tz_abbr
from dashboard.components.empty_states import empty_state, guard
from dashboard.components.intelligence import insight_list, readiness_row, stat_strip
from dashboard.components.layout import html, icon, kv_list, section, tone_style
from dashboard.components.navigation import view_context
from dashboard.components.status_panel import badge, cache_badge, origin_badge
from dashboard.services.contracts import (
    AgentActivity,
    CacheStats,
    LogEntry,
    ModelPerformance,
    Output,
    PipelineRun,
    ProviderHealth,
    SystemHealth,
)
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette, Tone, tone_color
from dashboard.utils.formatting import (
    MISSING,
    OUTPUT_META,
    esc,
    fmt_ago,
    fmt_duration,
    fmt_ms,
    fmt_number,
    fmt_pct,
    fmt_run_id,
    md,
    safe,
    sanitize_text,
)
from dashboard.utils.insights import Insight, output_readiness
from dashboard.utils.timezones import fmt_local, to_local

PROVIDER_STATUS: dict[str, tuple[str, Tone, str]] = {
    "operational": ("Operational", "success", "check_circle"),
    "degraded": ("Degraded", "warning", "warning"),
    "down": ("Down", "critical", "cloud_off"),
    "not_configured": ("Not configured", "neutral", "settings"),
    "unknown": ("Unknown", "neutral", "help"),
}

RUN_STATUS: dict[str, tuple[str, Tone, str]] = {
    "succeeded": ("Succeeded", "success", "check_circle"),
    "partial": ("Partial", "warning", "rule"),
    "failed": ("Failed", "critical", "error"),
    "running": ("Running", "accent", "sync"),
    "skipped": ("Skipped", "neutral", "skip_next"),
}

AGENT_OUTCOME: dict[str, tuple[str, Tone, str]] = {
    "completed": ("Completed", "success", "check_circle"),
    "skipped": ("Skipped", "neutral", "skip_next"),
    "failed": ("Failed", "critical", "error"),
    "pending": ("Pending", "info", "hourglass_top"),
    "never_run": ("Never run", "neutral", "do_not_disturb_on"),
}
AGENT_LABEL = {
    "forecast": "Forecast agent",
    "alert": "Alert agent",
    "weather_report": "Report agent",
    "drift": "Drift agent",
}
OVERALL: dict[int, tuple[str, Tone, str]] = {
    0: ("Operational", "success", "check_circle"),
    1: ("Degraded", "warning", "warning"),
    2: ("Attention required", "critical", "error"),
}
STATUS_RULE = (
    "Overall status is the worst of: provider status (down → attention required, degraded → "
    "degraded) and the latest run of each job type (failed → attention required, partial → "
    "degraded). Not configured, unknown, skipped and running items are not counted. "
    "It is a display rule, not a score."
)
PROVIDER_LEVEL = {"operational": 0, "degraded": 1, "down": 2}
RUN_LEVEL = {"succeeded": 0, "partial": 1, "failed": 2}

JOB_ORDER: tuple[str, ...] = ("ingestion", "features", "training", "inference", "agents", "drift")
LOG_LEVELS: tuple[str, ...] = ("ERROR", "WARNING", "INFO", "DEBUG")
LOG_CSS_CLASS: dict[str, str] = {level: f"lv-{level}" for level in LOG_LEVELS}
LOG_LINE_LIMIT = 300
FINISHED_STATUSES = ("succeeded", "partial", "failed")
PRODUCT_LABEL = {
    "ml_forecast": "ML forecast",
    "provider_forecast": "Provider forecast",
    "observation": "Observation",
    "hazard": "Hazard alerts",
}
TABS = (
    "Overview",
    "Providers & data",
    "Pipelines",
    "Agents & models",
    "Failures & logs",
)


# --------------------------------------------------------------------------- helpers


def _end(run: PipelineRun, now: datetime) -> datetime:
    """Completed instant, or the reference time for runs still in progress."""
    end = run.completed_at or now
    return max(end, run.started_at)


def _latest_by_job(runs: list[PipelineRun]) -> dict[str, PipelineRun]:
    latest: dict[str, PipelineRun] = {}
    for run in sorted(runs, key=lambda r: r.started_at):
        latest[run.job_type] = run
    return latest


def _table(headers: list[str], rows: list[str], *, label: str) -> str:
    """Accessible table. Row cells are pre-escaped markup supplied by the caller."""
    head = "".join(f'<th scope="col">{esc(h)}</th>' for h in headers)
    return (
        f'<div class="aw-table-wrap" role="region" aria-label="{esc(label)}" tabindex="0">'
        f'<table class="aw-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _status_badge(p: Palette, table: dict, key: str) -> str:
    label, tone, glyph = table.get(key, ("Unknown", "neutral", "help"))
    return badge(p, label, tone, glyph)


def overall_status(health: SystemHealth) -> tuple[int | None, list[str]]:
    """Worst-of level over providers and latest runs, plus the items that set it."""
    items: list[tuple[int, str]] = []
    for prov in health.providers:
        level = PROVIDER_LEVEL.get(prov.status)
        if level is not None:
            items.append((level, f"{prov.provider} {prov.status}"))
    for job, run in _latest_by_job(health.pipeline_runs).items():
        level = RUN_LEVEL.get(run.status)
        if level is not None:
            items.append((level, f"{job} run {run.status}"))
    if not items:
        return None, []
    worst = max(level for level, _ in items)
    return worst, [text for level, text in items if level == worst and worst > 0]


def _attention_items(
    health: SystemHealth, activity: AgentActivity, cache_states: Counter, now: datetime, tz: str
) -> list[Insight]:
    out: list[Insight] = []
    for prov in health.providers:
        if prov.status in ("degraded", "down"):
            bits = [
                f"failure rate {fmt_pct(prov.failure_rate_pct, 1)}",
                f"latency {fmt_ms(prov.latency_ms)}",
                f"last success {fmt_ago(prov.last_success_at, now)}",
            ]
            detail = ", ".join(bits) + "."
            if prov.quota_note:
                detail += f" {sanitize_text(prov.quota_note, 160)}."
            if prov.status == "down":
                detail += " Check the provider's status and quota."
            out.append(
                Insight(
                    key=f"prov:{prov.provider}",
                    tone="critical" if prov.status == "down" else "warning",
                    icon="cloud_off" if prov.status == "down" else "warning",
                    title=f"{prov.provider} is {prov.status}",
                    detail=detail,
                    evidence=(f"ProviderHealth.status = {prov.status}",),
                    rank=5 if prov.status == "down" else 20,
                )
            )
        elif prov.status == "not_configured":
            out.append(
                Insight(
                    key=f"prov:{prov.provider}",
                    tone="neutral",
                    icon="settings",
                    title=f"{prov.provider} is not configured",
                    detail="The backend reports no configuration for this provider.",
                    evidence=("ProviderHealth.status = not_configured",),
                    rank=60,
                )
            )
    for job, run in _latest_by_job(health.pipeline_runs).items():
        if run.status in ("failed", "partial"):
            out.append(
                Insight(
                    key=f"run:{job}",
                    tone="critical" if run.status == "failed" else "warning",
                    icon="error" if run.status == "failed" else "rule",
                    title=f"Latest {job} run {run.status}",
                    detail=(
                        f"{run.failures:,} failure(s) across {run.cities:,} cities, started "
                        f"{fmt_local(run.started_at, tz, '%d %b %H:%M')}. Filter the logs by run "
                        f"ID {fmt_run_id(run.run_id)} for details."
                    ),
                    evidence=(f"PipelineRun.status = {run.status}",),
                    rank=8 if run.status == "failed" else 22,
                )
            )
    for st_ in activity.statuses:
        if st_.last_outcome == "failed" or st_.failures_24h > 0:
            out.append(
                Insight(
                    key=f"agent:{st_.agent.value}",
                    tone="critical" if st_.last_outcome == "failed" else "warning",
                    icon="hub",
                    title=f"{AGENT_LABEL.get(st_.agent.value, st_.agent.value)}: "
                    f"{st_.failures_24h} failure(s) in 24h",
                    detail=f"{st_.calls_24h} call(s) in 24h; last outcome {st_.last_outcome}.",
                    evidence=("AgentStatus.failures_24h",),
                    rank=25,
                )
            )
    if not activity.statuses and activity.last_run_id:
        # Stage-level telemetry: report failed stages of the latest recorded run.
        last = [e for e in activity.events if e.run_id == activity.last_run_id]
        failed = [e for e in last if e.status == "failed"]
        if failed:
            stages = ", ".join(
                f"{sanitize_text(e.decision_type, 40).capitalize()} "
                f"({sanitize_text(e.decision, 80)})"
                for e in failed
            )
            when = fmt_local(max(e.decided_at for e in last), tz, "%d %b %H:%M")
            out.append(
                Insight(
                    key="agent-stage",
                    tone="warning",
                    icon="hub",
                    title=f"Latest agent run had {len(failed)} failed "
                    f"stage{'s' if len(failed) != 1 else ''}",
                    detail=f"{stages}, recorded {when}. Open Agent Observability for the route.",
                    evidence=("AgentEvent.status = failed",),
                    rank=25,
                )
            )
    stale = {k: v for k, v in cache_states.items() if k in ("stale", "expired", "unavailable")}
    if stale:
        parts = ", ".join(f"{n} {k}" for k, n in sorted(stale.items()))
        out.append(
            Insight(
                key="cache",
                tone="warning",
                icon="history",
                title="Some city caches are not fresh",
                detail=f"Across registered cities: {parts}. See Providers & data.",
                evidence=("CacheStatus.state per city and product",),
                rank=30,
            )
        )
    errors = sum(1 for e in health.logs if e.level == "ERROR")
    if errors:
        out.append(
            Insight(
                key="logs",
                tone="critical",
                icon="bug_report",
                title=f"{errors} ERROR log entr{'y' if errors == 1 else 'ies'} recorded",
                detail="Grouped by component under Failures & logs.",
                evidence=("LogEntry.level = ERROR",),
                rank=15,
            )
        )
    return sorted(out, key=lambda i: i.rank)


def _training_state(runs: list[PipelineRun], health: SystemHealth) -> tuple[str, str, str]:
    """Short training state keyword, tone and sanitized detail sentence."""
    detail = sanitize_text(health.training_status, 160) if health.training_status else ""
    training = sorted((r for r in runs if r.job_type == "training"), key=lambda r: r.started_at)
    if training:
        status = training[-1].status
        state = {
            "running": ("Running", "accent"),
            "failed": ("Failed", "critical"),
            "partial": ("Partial", "warning"),
            "succeeded": ("Idle", "success"),
            "skipped": ("Idle", "neutral"),
        }.get(status, ("Unknown", "neutral"))
        return state[0], state[1], detail
    low = detail.lower()
    for key, label, tone in (
        ("fail", "Failed", "critical"),
        ("running", "Running", "accent"),
        ("progress", "Running", "accent"),
        ("idle", "Idle", "neutral"),
        ("not ", "Idle", "neutral"),
        ("no ", "Idle", "neutral"),
    ):
        if key in low:
            return label, tone, detail
    return "Unknown", "neutral", detail


# --------------------------------------------------------------------------- charts


def _latency_figure(p: Palette, providers: list[ProviderHealth]) -> go.Figure | None:
    pts = [(pr.provider, pr.latency_ms) for pr in providers if pr.latency_ms is not None]
    if not pts:
        return None
    fig = go.Figure(
        go.Bar(
            x=[name for name, _ in pts],
            y=[ms for _, ms in pts],
            marker={"color": p.accent},
            text=[f"{ms:.0f} ms" for _, ms in pts],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}<br>%{y:.0f} ms<extra></extra>",
            name="Latency",
        )
    )
    apply_theme(fig, p, height=CHART_HEIGHT["compact"], legend=False)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title_text="Latency (ms)", rangemode="tozero")
    fig.update_xaxes(title_text="Provider")
    return fig


def _cache_figure(p: Palette, cache: CacheStats) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            labels=["Hits", "Misses"],
            values=[cache.hits, cache.misses],
            hole=0.62,
            sort=False,
            marker={"colors": [p.accent, p.warning], "line": {"color": p.surface, "width": 2}},
            textinfo="label+percent",
            hovertemplate="%{label}: %{value:,} lookups (%{percent})<extra></extra>",
        )
    )
    ratio = cache.hit_ratio
    center = "—" if ratio is None else f"{ratio * 100:.1f}%"
    apply_theme(fig, p, height=CHART_HEIGHT["compact"], legend=False)
    fig.update_layout(
        margin={"l": 8, "r": 8, "t": 12, "b": 12},
        annotations=[
            {
                "text": f"<b>{center}</b><br><span style='font-size:11px'>hit ratio</span>",
                "showarrow": False,
                "font": {"size": 18, "color": p.text},
                "x": 0.5,
                "y": 0.5,
            }
        ],
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return fig


def _timeline_figure(p: Palette, runs: list[PipelineRun], now: datetime, tz: str) -> go.Figure:
    t0 = min(r.started_at for r in runs)
    t1 = max(max(_end(r, now) for r in runs), t0 + timedelta(minutes=1))
    span_h = (t1 - t0).total_seconds() / 3600
    min_w = span_h * 0.004
    present = [j for j in JOB_ORDER if any(r.job_type == j for r in runs)]
    fig = go.Figure()
    for status, (label, tone, _) in RUN_STATUS.items():
        group = [r for r in runs if r.status == status]
        if not group:
            continue
        ends = [_end(r, now) for r in group]
        fig.add_trace(
            go.Bar(
                orientation="h",
                name=label,
                y=[r.job_type for r in group],
                x=[
                    max((e - r.started_at).total_seconds() / 3600, min_w)
                    for r, e in zip(group, ends, strict=True)
                ],
                base=[(r.started_at - t0).total_seconds() / 3600 for r in group],
                marker={"color": tone_color(p, tone)},
                customdata=[
                    [
                        fmt_run_id(r.run_id),
                        r.job_type,
                        fmt_local(r.started_at, tz, "%d %b %H:%M"),
                        fmt_local(e, tz, "%d %b %H:%M"),
                        fmt_duration(e - r.started_at),
                        f"{r.cities:,}",
                        f"{r.records:,}",
                        f"{r.failures:,}",
                    ]
                    for r, e in zip(group, ends, strict=True)
                ],
                hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                "%{customdata[2]} → %{customdata[3]} (%{customdata[4]})<br>"
                "Cities %{customdata[5]} · Records %{customdata[6]} · "
                f"Failures %{{customdata[7]}}<extra>{label}</extra>",
            )
        )
    tick_h = [span_h * i / 4 for i in range(5)]
    tick_text = [to_local(t0 + timedelta(hours=h), tz).strftime("%d %b %H:%M") for h in tick_h]
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    fig.update_layout(barmode="overlay", hovermode="closest")
    fig.update_xaxes(
        range=[0, span_h],
        tickmode="array",
        tickvals=tick_h,
        ticktext=tick_text,
        title_text=f"Local time ({tz_abbr(t1, tz)})",
    )
    fig.update_yaxes(
        title_text="Job type",
        categoryorder="array",
        categoryarray=present,
        autorange="reversed",
    )
    return fig


# --------------------------------------------------------------------------- tab: overview


def _status_line(p: Palette, health: SystemHealth) -> None:
    level, drivers = overall_status(health)
    if level is None:
        label, tone, glyph = "Status unknown", "neutral", "help"
        why = "No countable provider or pipeline status was reported."
    else:
        label, tone, glyph = OVERALL[level]
        why = (
            "Set by: " + "; ".join(drivers) + "."
            if drivers
            else "No provider is down or degraded and no latest run failed or was partial."
        )
    html(
        f'<section class="aw-sh-status" style="{tone_style(p, tone)}" aria-label="Overall status">'
        f'<div class="aw-sh-status-main">{icon(glyph, size=28)}'
        f'<div><div class="aw-sh-status-label">{esc(label)}</div>'
        f'<div class="aw-sh-status-why">{esc(why)}</div></div></div>'
        f'<div class="aw-sh-rule"><b>Rule.</b> {esc(STATUS_RULE)}</div></section>'
    )


def _overview(
    p: Palette,
    ctx,
    health: SystemHealth,
    activity: AgentActivity,
    cache_states: Counter,
) -> None:
    _status_line(p, health)
    providers = health.providers
    ok = sum(1 for pr in providers if pr.status == "operational")
    deg = sum(1 for pr in providers if pr.status == "degraded")
    down = sum(1 for pr in providers if pr.status == "down")
    latest = _latest_by_job(health.pipeline_runs)
    succeeded = sum(1 for r in latest.values() if r.status == "succeeded")
    errors = sum(1 for e in health.logs if e.level == "ERROR")
    warns = sum(1 for e in health.logs if e.level == "WARNING")
    ratio = health.cache.hit_ratio if health.cache else None
    fresh = health.forecast_freshness_min
    stat_strip(
        [
            (
                "Providers",
                f"{ok} of {len(providers)}" if providers else esc(MISSING),
                f"operational · {deg} degraded · {down} down" if providers else None,
            ),
            (
                "Pipelines",
                f"{succeeded} of {len(latest)}" if latest else esc(MISSING),
                "succeeded · latest recorded run per job type",
            ),
            (
                "Forecast freshness",
                f"{esc(fmt_number(fresh, 0))} min" if fresh is not None else esc(MISSING),
                "As reported by the backend",
            ),
            (
                "Cache hit ratio",
                esc(fmt_pct(ratio * 100 if ratio is not None else None, 1)),
                "Hits ÷ lookups",
            ),
            ("Log signals", f"{errors} errors", f"{warns} warnings recorded"),
            (
                "Cities",
                f"{health.managed_cities:,} managed",
                f"{health.on_demand_cities:,} on-demand",
            ),
        ]
    )
    section("Needs attention", "Ordered by severity; each item shows the record behind it")
    items = _attention_items(health, activity, cache_states, ctx.now, ctx.tz)
    insight_list(
        p,
        items,
        empty_text="No problems were flagged in the available records.",
    )
    train_state, _tone, train_detail = _training_state(health.pipeline_runs, health)
    st.caption(
        f"Training state: {train_state}."
        + (f" Backend note: {md(train_detail.rstrip('.'))}." if train_detail else "")
    )


# --------------------------------------------------------------------------- tab: providers


def _providers_tab(p: Palette, ctx, health: SystemHealth) -> None:
    section("Provider health", "Status, latency, failure rate and quota as reported by the backend")
    if not health.providers:
        empty_state(
            p,
            "No provider telemetry",
            "No provider health records were reported.",
            icon_name="cloud_sync",
        )
    else:
        rows = []
        for prov in health.providers:
            quota = safe(prov.quota_note, 200) if prov.quota_note else "Not reported"
            rows.append(
                f"<tr><th scope='row'>{esc(prov.provider)}</th>"
                f"<td>{_status_badge(p, PROVIDER_STATUS, prov.status)}</td>"
                f"<td class='num'>{esc(fmt_ms(prov.latency_ms))}</td>"
                f"<td class='num'>{esc(fmt_pct(prov.failure_rate_pct, 1))}</td>"
                f"<td>{esc(fmt_ago(prov.last_success_at, ctx.now))}</td>"
                f"<td class='num'>{esc(fmt_number(prov.requests_24h, 0))}</td>"
                f"<td class='aw-sh-wrap'>{quota}</td></tr>"
            )
        html(
            _table(
                [
                    "Provider",
                    "Status",
                    "Latency",
                    "Failure rate",
                    "Last success",
                    "Requests 24h",
                    "Quota note",
                ],
                rows,
                label="Provider health",
            )
        )
        fig = _latency_figure(p, health.providers)
        if fig is not None:
            with st.container(border=True):
                st.caption("Provider latency (single latest figure per provider).")
                render_chart(fig, key="health_latency")

    section("Data freshness and cache", "Backend persistent cache is authoritative")
    cache = health.cache
    if cache is None:
        empty_state(p, "Cache telemetry not reported", icon_name="database_off")
    else:
        utilisation = cache.entries / cache.capacity * 100 if cache.capacity else None
        left, right = st.columns([3, 2], gap="medium")
        with left, st.container(border=True):
            if cache.hits + cache.misses == 0:
                empty_state(p, "No cache lookups recorded", icon_name="inbox")
            else:
                render_chart(_cache_figure(p, cache), key="health_cache")
        with right:
            html(
                '<div class="aw-card">'
                + kv_list(
                    [
                        ("Hits", esc(fmt_number(cache.hits, 0))),
                        ("Misses", esc(fmt_number(cache.misses, 0))),
                        ("Stale served", esc(fmt_number(cache.stale_served, 0))),
                        ("Expired entries", esc(fmt_number(cache.expired_entries, 0))),
                        ("Entries", esc(fmt_number(cache.entries, 0))),
                        ("Capacity", esc(fmt_number(cache.capacity, 0))),
                        ("Utilization", esc(fmt_pct(utilisation, 1))),
                    ]
                )
                + '<div class="aw-card-sub">Read-only counters. '
                "The dashboard runs no cache.</div></div>"
            )
    _city_cache_matrix(p, ctx)


def _city_cache_states(ctx) -> tuple[list[tuple[str, dict[str, str]]], Counter]:
    rows: list[tuple[str, dict[str, str]]] = []
    counts: Counter = Counter()
    for city in ctx.service.list_cities():
        states = {s.product: s.state for s in ctx.service.get_cache_status(city.city_id)}
        rows.append((f"{city.name}, {city.country_code}", states))
        counts.update(states.values())
    return rows, counts


def _city_cache_matrix(p: Palette, ctx) -> None:
    rows, _ = _city_cache_states(ctx)
    section("Cache state by city", "Registered cities only; recorded states, not predictions")
    if not rows:
        empty_state(p, "No registered cities reported", icon_name="location_city")
        return
    body = []
    for name, states in rows:
        cells = "".join(
            f"<td>{cache_badge(p, states[prod], prod) if prod in states else esc(MISSING)}</td>"
            for prod in PRODUCT_LABEL
        )
        body.append(f"<tr><th scope='row'>{esc(name)}</th>{cells}</tr>")
    html(_table(["City", *PRODUCT_LABEL.values()], body, label="Cache state by city"))


# --------------------------------------------------------------------------- tab: pipelines


def _pipelines_tab(p: Palette, ctx, health: SystemHealth) -> None:
    runs = health.pipeline_runs
    section("Job summary", "Latest run and recent history per job type")
    if not runs:
        empty_state(p, "No pipeline runs recorded", icon_name="history")
        return
    rows = []
    for job in JOB_ORDER:
        job_runs = [r for r in runs if r.job_type == job]
        if not job_runs:
            rows.append(
                f"<tr><th scope='row'>{esc(job.capitalize())}</th>"
                f"<td colspan='6' class='aw-muted'>No runs recorded</td></tr>"
            )
            continue
        last = max(job_runs, key=lambda r: r.started_at)
        finished = [r for r in job_runs if r.status in FINISHED_STATUSES]
        ok = sum(1 for r in finished if r.status == "succeeded")
        durations = [
            (r.completed_at - r.started_at).total_seconds()
            for r in finished
            if r.completed_at is not None
        ]
        med = fmt_duration(timedelta(seconds=median(durations))) if durations else MISSING
        rows.append(
            f"<tr><th scope='row'>{esc(job.capitalize())}</th>"
            f"<td>{_status_badge(p, RUN_STATUS, last.status)}</td>"
            f"<td>{esc(fmt_local(last.started_at, ctx.tz, '%d %b %H:%M'))}</td>"
            f"<td class='num'>{esc(fmt_duration(_end(last, ctx.now) - last.started_at))}</td>"
            f"<td class='num'>{esc(med)}</td>"
            f"<td class='num'>{ok} of {len(finished)}</td>"
            f"<td class='num'>{sum(r.failures for r in job_runs):,}</td></tr>"
        )
    html(
        _table(
            [
                "Job",
                "Latest status",
                "Started",
                "Duration",
                "Median duration",
                "Succeeded",
                "Failures",
            ],
            rows,
            label="Pipeline job summary",
        )
    )
    st.caption("Durations use completed runs; running jobs show time since start.")

    section("Execution timeline", "Times shown in the selected city's local zone")
    f1, f2 = st.columns(2, gap="medium")
    with f1:
        status_sel = st.multiselect(
            "Run status",
            options=list(RUN_STATUS),
            default=list(RUN_STATUS),
            format_func=lambda s: RUN_STATUS[s][0],
            key="health_status",
        )
    with f2:
        job_options = [j for j in JOB_ORDER if any(r.job_type == j for r in runs)]
        job_sel = st.multiselect(
            "Job type",
            options=job_options,
            default=job_options,
            format_func=lambda j: j.capitalize(),
            key="health_job",
        )
    filtered = [r for r in runs if r.status in status_sel and r.job_type in job_sel]
    if not filtered:
        empty_state(p, "No runs match the filters", icon_name="filter_alt_off")
        return
    with st.container(border=True):
        render_chart(_timeline_figure(p, filtered, ctx.now, ctx.tz), key="health_timeline")
    with st.expander("Run table", expanded=False, icon=":material/table_rows:"):
        table_rows = [
            {
                "Run ID": fmt_run_id(r.run_id),
                "Job": r.job_type,
                "Started": fmt_local(r.started_at, ctx.tz, "%d %b %H:%M"),
                "Duration": fmt_duration(_end(r, ctx.now) - r.started_at),
                "Status": RUN_STATUS[r.status][0],
                "Cities": r.cities,
                "Records": r.records,
                "Failures": r.failures,
            }
            for r in sorted(filtered, key=lambda r: r.started_at, reverse=True)
        ]
        st.dataframe(
            table_rows,
            hide_index=True,
            key="health_runs_table",
            column_config={
                "Cities": st.column_config.NumberColumn(format="%d"),
                "Records": st.column_config.NumberColumn(format="%d"),
                "Failures": st.column_config.NumberColumn(format="%d"),
            },
        )


# --------------------------------------------------------------------------- tab: agents & models


def _agents_section(p: Palette, ctx, activity: AgentActivity) -> None:
    section("Agent execution health", "All cities, from the agent activity record")
    if not activity.availability.ok or not (
        activity.statuses or activity.events or activity.llm_calls
    ):
        empty_state(
            p,
            "Agent activity unavailable",
            activity.availability.reason or "No agent status records were reported.",
            icon_name="hub",
        )
        return
    rows = []
    for s in activity.statuses:
        label, tone, glyph = AGENT_OUTCOME.get(s.last_outcome, AGENT_OUTCOME["never_run"])
        rate = fmt_pct(s.failures_24h / s.calls_24h * 100, 0) if s.calls_24h else MISSING
        rows.append(
            f"<tr><th scope='row'>{esc(AGENT_LABEL.get(s.agent.value, s.agent.value))}</th>"
            f"<td>{badge(p, label, tone, glyph)}</td>"
            f"<td>{esc(fmt_ago(s.last_run_at, ctx.now))}</td>"
            f"<td class='num'>{esc(fmt_ms(s.runtime_ms))}</td>"
            f"<td class='num'>{s.calls_24h:,}</td><td class='num'>{s.failures_24h:,}</td>"
            f"<td class='num'>{esc(rate)}</td></tr>"
        )
    if rows:
        html(
            _table(
                [
                    "Agent",
                    "Last outcome",
                    "Last run",
                    "Last runtime",
                    "Calls 24h",
                    "Failures 24h",
                    "Failure share",
                ],
                rows,
                label="Agent execution health",
            )
        )
    elif activity.events:
        counts = Counter(
            "partial" if event.outcome == "partial" else event.status for event in activity.events
        )
        st.caption(
            f"{len(activity.events):,} local stage records · "
            + " · ".join(f"{count:,} {outcome}" for outcome, count in sorted(counts.items()))
        )
    calls = activity.llm_calls
    if calls:
        st.caption(
            "Language-model calls in the recorded window; fallback wording is deterministic."
        )
        by = Counter(c.status for c in calls)
        lat = [c.latency_ms for c in calls if c.latency_ms is not None]
        stat_strip(
            [
                ("Model calls", f"{len(calls):,}", "In the recorded window"),
                ("Succeeded", f"{by.get('success', 0):,}", None),
                ("Failed", f"{by.get('failed', 0):,}", None),
                ("Fallback", f"{by.get('fallback', 0):,}", "Recorded attempt status"),
                ("Median latency", esc(fmt_ms(median(lat))) if lat else esc(MISSING), None),
            ]
        )
    else:
        st.caption("No language-model calls were recorded.")


def _models_section(p: Palette, ctx, perf: ModelPerformance | None) -> None:
    city = ctx.city.name if ctx.city else "the selected city"
    section("Model availability", f"Champion readiness for {city}")
    if perf is None or not perf.availability.ok:
        empty_state(
            p,
            "Model evidence unavailable",
            (perf.availability.reason if perf else None) or "No city is selected.",
            icon_name="model_training",
        )
        return
    rows = [readiness_row(p, output_readiness(perf, o), OUTPUT_META[o]["label"]) for o in Output]
    html(
        '<div class="aw-table-wrap" role="region" aria-label="Model readiness" tabindex="0">'
        '<table class="aw-table"><thead><tr><th scope="col">Output</th><th scope="col">Verdict</th>'
        '<th scope="col">Mean skill</th><th scope="col">Horizons ahead</th>'
        '<th scope="col">Champion</th><th scope="col">Notes</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
    pending = [v for v in perf.versions if v.validation_status != "passed"]
    if pending:
        names = "; ".join(
            f"{OUTPUT_META[v.output]['label']} {v.role} {v.model_family} ({v.validation_status})"
            for v in pending
        )
        st.caption(f"Versions not yet validated: {md(names)}.")
    st.caption("Skill = 1 − model error ÷ seasonal-naive error, from recorded validation metrics.")


# --------------------------------------------------------------------------- tab: failures & logs


def _log_lines(entries: list[LogEntry], tz: str) -> str:
    lines = []
    for e in entries:
        level = e.level if e.level in LOG_CSS_CLASS else "DEBUG"
        lines.append(
            f'<span class="ts">{esc(fmt_local(e.at, tz, "%d %b %H:%M:%S"))}</span> '
            f'<span class="{LOG_CSS_CLASS[level]}">{esc(level):<7}</span> '
            f"<span>{safe(e.component, 80)}</span> "
            f'<span class="ts">{safe(e.city_id or MISSING, 40)}</span> '
            f'<span class="ts">{esc(fmt_run_id(e.run_id))}</span> '
            f"<span>{safe(e.message, 400)}</span>"
        )
    return "\n".join(lines)


def _diagnostics(p: Palette, ctx, health: SystemHealth) -> None:
    section("Failure diagnostics", "Failed and partial runs, with the log entries tied to them")
    bad = [r for r in health.pipeline_runs if r.status in ("failed", "partial")]
    run_logs = Counter(
        e.run_id for e in health.logs if e.level in ("ERROR", "WARNING") and e.run_id
    )
    if not bad:
        empty_state(
            p,
            "No failed or partial runs",
            "Every recorded run succeeded, is running or was skipped.",
            icon_name="task_alt",
            tone="success",
        )
    else:
        rows = [
            f"<tr><th scope='row' class='aw-mono'>{esc(fmt_run_id(r.run_id))}</th>"
            f"<td>{esc(r.job_type.capitalize())}</td>"
            f"<td>{_status_badge(p, RUN_STATUS, r.status)}</td>"
            f"<td>{esc(fmt_local(r.started_at, ctx.tz, '%d %b %H:%M'))}</td>"
            f"<td class='num'>{r.failures:,}</td>"
            f"<td class='num'>{run_logs.get(r.run_id, 0)}</td></tr>"
            for r in sorted(bad, key=lambda r: r.started_at, reverse=True)
        ]
        html(
            _table(
                ["Run", "Job", "Status", "Started", "Failures", "Warning/error logs"],
                rows,
                label="Failed and partial runs",
            )
        )
        st.caption("Warning/error logs counts entries that carry the same run ID.")

    groups: dict[str, Counter] = {}
    latest: dict[str, LogEntry] = {}
    for e in health.logs:
        if e.level in ("ERROR", "WARNING"):
            groups.setdefault(e.component, Counter())[e.level] += 1
            if e.component not in latest or e.at > latest[e.component].at:
                latest[e.component] = e
    section("Errors and warnings by component", "Sanitized; newest message per component")
    if not groups:
        empty_state(
            p,
            "No warnings or errors logged",
            icon_name="check_circle",
            tone="success",
        )
        return
    rows = []
    for comp, cnt in sorted(groups.items(), key=lambda kv: (-kv[1]["ERROR"], -kv[1]["WARNING"])):
        last = latest[comp]
        rows.append(
            f"<tr><th scope='row'>{safe(comp, 60)}</th>"
            f"<td class='num'>{cnt['ERROR']}</td><td class='num'>{cnt['WARNING']}</td>"
            f"<td>{esc(fmt_ago(last.at, ctx.now))}</td>"
            f"<td class='aw-sh-wrap'>{safe(last.message, 200)}</td></tr>"
        )
    html(
        _table(
            ["Component", "Errors", "Warnings", "Latest", "Latest message"],
            rows,
            label="Errors and warnings by component",
        )
    )


def _logs(p: Palette, ctx, health: SystemHealth) -> None:
    logs = health.logs
    section("Logging and monitoring", "Sanitized logs, newest first")
    if logs:
        newest = max(e.at for e in logs)
        oldest = min(e.at for e in logs)
        by = Counter(e.level for e in logs)
        stat_strip(
            [
                ("Entries", f"{len(logs):,}", f"{len({e.component for e in logs})} components"),
                (
                    "Window",
                    esc(fmt_duration(newest - oldest)),
                    esc(
                        f"{fmt_local(oldest, ctx.tz, '%d %b %H:%M')} → "
                        f"{fmt_local(newest, ctx.tz, '%H:%M')}"
                    ),
                ),
                ("Newest entry", esc(fmt_ago(newest, ctx.now)), None),
                (
                    "By level",
                    f"{by['ERROR']} errors",
                    f"{by['WARNING']} warnings · {by['INFO']} info · {by['DEBUG']} debug",
                ),
            ]
        )
    st.caption(
        "API keys, authorization headers, tokens, secret config, sensitive URLs and raw LLM "
        "inputs are never displayed. Every field is redacted before rendering."
    )
    components = sorted({e.component for e in logs})
    lc1, lc2, lc3 = st.columns([2, 1, 1], gap="medium")
    with lc1:
        query = st.text_input(
            "Search logs",
            placeholder="Message, component, city or run ID",
            key="health_log_query",
        )
    with lc2:
        level_sel = st.multiselect(
            "Level", options=list(LOG_LEVELS), default=list(LOG_LEVELS), key="health_log_level"
        )
    with lc3:
        component_sel = st.multiselect(
            "Component", options=components, default=components, key="health_log_component"
        )
    needle = query.strip().lower()

    def _matches(e: LogEntry) -> bool:
        if e.level not in level_sel or e.component not in component_sel:
            return False
        if not needle:
            return True
        haystack = " ".join([e.message, e.component, e.city_id or "", e.run_id or ""])
        return needle.rstrip("…") in haystack.lower()

    matched = sorted((e for e in logs if _matches(e)), key=lambda e: e.at, reverse=True)
    if not logs:
        empty_state(p, "No log entries recorded", icon_name="article")
    elif not matched:
        empty_state(p, "No log entries match the filters", icon_name="filter_alt_off")
    else:
        note = f" · showing the latest {LOG_LINE_LIMIT}" if len(matched) > LOG_LINE_LIMIT else ""
        st.caption(f"{len(matched):,} of {len(logs):,} entries{note}")
        html(
            '<div class="aw-log" role="log" aria-label="Sanitized logs" tabindex="0">'
            f"{_log_lines(matched[:LOG_LINE_LIMIT], ctx.tz)}</div>"
        )


# --------------------------------------------------------------------------- render


def render() -> None:
    _status()
    about_panel()


def _status() -> None:
    ctx = view_context()
    p = ctx.palette
    health = ctx.service.get_system_health()
    if not guard(p, health.availability, subject="System health"):
        return

    if health.origin == "demo":
        st.caption("Demonstration operational metrics — not live telemetry.")
    else:
        origin = "private_telemetry" if health.origin == "unavailable" else health.origin
        html(f"<div>{origin_badge(p, origin)}</div>")
        st.caption(
            "Local telemetry covers recorded activity. Cloud uptime and quotas are unverified."
        )

    activity = ctx.service.get_agent_activity(None)
    _, cache_counts = _city_cache_states(ctx)
    perf = ctx.service.get_model_performance(ctx.city.city_id) if ctx.city else None

    tabs = st.tabs(list(TABS))
    with tabs[0]:
        _overview(p, ctx, health, activity, cache_counts)
    with tabs[1]:
        _providers_tab(p, ctx, health)
    with tabs[2]:
        _pipelines_tab(p, ctx, health)
    with tabs[3]:
        _agents_section(p, ctx, activity)
        _models_section(p, ctx, perf)
    with tabs[4]:
        _diagnostics(p, ctx, health)
        _logs(p, ctx, health)


if __name__ == "__main__":
    render()
