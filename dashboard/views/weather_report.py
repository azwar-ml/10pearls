"""AI Weather Report view: an intelligence briefing with explicit generation provenance.

Sections (only where the ``WeatherReport`` / forecast / agent contracts support them):
executive summary, significant changes (stated vs derived), risk assessment, supporting
evidence, forecast limitations, data sources, agent contributions, generation status and
audience guidance. Nothing is invented: every statement is either report text, a contract
field or a derivation from ``dashboard.utils.insights``.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import streamlit as st

from dashboard.components.alerts import AUDIENCE_LABEL, alert_card
from dashboard.components.empty_states import empty_state, guard, no_city_state
from dashboard.components.intelligence import (
    callout,
    factor_grid,
    insight_list,
    readiness_row,
)
from dashboard.components.layout import html, icon, kv_list, tone_style
from dashboard.components.navigation import view_context
from dashboard.components.retro_review import without_review
from dashboard.components.status_panel import badge, cache_badge, origin_badge, primary_cache
from dashboard.services.contracts import (
    AgentActivity,
    AgentEvent,
    Audience,
    CacheStatus,
    ForecastBundle,
    LlmCall,
    Output,
    WeatherReport,
)
from dashboard.theme.tokens import Palette, Tone
from dashboard.utils.formatting import (
    MISSING,
    OUTPUT_META,
    esc,
    fmt_ago,
    fmt_ms,
    fmt_output,
    fmt_run_id,
    safe,
)
from dashboard.utils.insights import (
    merge_audiences,
    output_readiness,
    ranked_alerts,
    reliability_factors,
    significant_changes,
    source_kind_label,
)
from dashboard.utils.timezones import fmt_local, fmt_local_time, utc_offset_label

UNSUPPORTED_GUIDANCE = "Not supported until validated alert rules are available."
GUIDANCE_ORDER: tuple[Audience, ...] = (
    "general_public",
    "sensitive_groups",
    "outdoor_workers",
)
SECTIONS: tuple[tuple[str, str], ...] = (
    ("summary", "Executive summary"),
    ("changes", "Significant changes"),
    ("risk", "Risk assessment"),
    ("evidence", "Supporting evidence"),
    ("limits", "Forecast limitations"),
    ("sources", "Data sources"),
    ("agents", "Agent contributions"),
    ("generation", "Generation status"),
    ("guidance", "Audience guidance"),
)
AGENT_LABEL = {
    "forecast": "Forecast agent",
    "alert": "Alert agent",
    "weather_report": "Report agent",
    "drift": "Drift agent",
}
PRODUCT_LABEL = {
    "ml_forecast": "ML forecast",
    "provider_forecast": "Provider forecast",
    "observation": "Observation",
    "hazard": "Hazard alerts",
}
STATUS_TONE: dict[str, Tone] = {
    "completed": "success",
    "skipped": "neutral",
    "failed": "critical",
    "success": "success",
    "fallback": "warning",
}
GENERATION_TEXT = {
    "llm": (
        "AI-generated wording",
        "accent",
        "auto_awesome",
        "The wording of this briefing was written by a language model. Numbers and facts are "
        "cited in Supporting evidence; check them there before relying on the prose.",
    ),
    "deterministic_fallback": (
        "Template wording (deterministic fallback)",
        "warning",
        "rule_settings",
        "This briefing was rendered from validated facts with fixed template wording. No "
        "language model wrote it, so the prose is plainer but the facts are unchanged.",
    ),
    "demo": (
        "Demonstration content",
        "demo",
        "science",
        "This briefing is sample text from a fixed snapshot. It illustrates the layout only "
        "and is not a real forecast, report or advice.",
    ),
}


# --------------------------------------------------------------------------- structure

# Record identifiers (fact refs, run and report ids) may legitimately be long; they render
# verbatim only with a known record prefix and nothing credential-like in them.
_IDENT = re.compile(
    r"^(?:forecast|alert|observation|report|run|wr|fr|pf|agrun|al)[:\-][A-Za-z0-9_\-:.]{1,110}$"
)
_CREDENTIAL_HINT = re.compile(
    r"(?i)(key|token|secret|passw|bearer|auth)|\b(?:sk|gsk|pk|rk|hf|ghp|xox[bp])[-_]"
)


def _ident(text: str | None) -> str:
    """Record identifiers render verbatim when identifier-shaped; anything else is sanitized.

    The shared sanitizer redacts long opaque strings, which would hide legitimate ids.
    """
    if text and _IDENT.match(text) and not _CREDENTIAL_HINT.search(text):
        return esc(text)
    return safe(text, 120)


def _section(key: str, caption: str | None = None) -> None:
    index = [k for k, _ in SECTIONS].index(key) + 1
    title = dict(SECTIONS)[key]
    cap = f'<span class="aw-cap">{esc(caption)}</span>' if caption else ""
    html(
        f'<div class="aw-section aw-rp-sec" id="aw-rp-{key}">'
        f'<h2><span class="aw-rp-num" aria-hidden="true">{index:02d}</span>{esc(title)}</h2>'
        f"{cap}</div>"
    )


def _toc(available: list[str]) -> None:
    items = "".join(
        f'<li><a href="#aw-rp-{key}">{esc(title)}</a></li>'
        for key, title in SECTIONS
        if key in available
    )
    html(
        '<nav class="aw-rp-toc" aria-label="Briefing contents"><span>Contents</span>'
        f"<ol>{items}</ol></nav>"
    )


def _table(headers: list[str], rows: list[str], *, label: str) -> str:
    head = "".join(f'<th scope="col">{esc(h)}</th>' for h in headers)
    return (
        f'<div class="aw-table-wrap" role="region" aria-label="{esc(label)}" tabindex="0">'
        f'<table class="aw-table"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody>'
        "</table></div>"
    )


def _statement_list(items: list[str], *, icon_name: str, tone: Tone, p: Palette) -> str:
    rows = "".join(
        f'<li style="{tone_style(p, tone)}">{icon(icon_name, size=16)}'
        f"<span>{safe(i, 400)}</span></li>"
        for i in items
        if i
    )
    return f'<ul class="aw-rp-list">{rows}</ul>'


# --------------------------------------------------------------------------- header


def _generation_chip(p: Palette, report: WeatherReport) -> str:
    label, tone, glyph, _ = GENERATION_TEXT.get(
        report.generation or "", ("Generation source not recorded", "neutral", "help", "")
    )
    out = badge(p, label, tone, glyph)
    if report.generation == "llm":
        model = safe(report.model_identifier, 80) or "model not recorded"
        out += f' <span class="aw-chip aw-mono">{model}</span>'
    return out


def _byline(report: WeatherReport, tz: str) -> str:
    gen = fmt_local(report.generated_at, tz)
    off = utc_offset_label(report.generated_at, tz) if report.generated_at else ""
    period = (
        f"{fmt_local(report.period_start, tz, '%d %b %H:%M')} → "
        f"{fmt_local(report.period_end, tz, '%d %b %H:%M')}"
        if report.period_start and report.period_end
        else MISSING
    )
    return (
        '<div class="byline">'
        f"<span>Generated <b>{esc(gen)}</b> {esc(off)}</span>"
        f"<span>Covers <b>{esc(period)}</b></span>"
        "</div>"
    )


def _headline_card(p: Palette, report: WeatherReport, city_label: str, tz: str) -> None:
    html(
        '<article class="aw-report aw-rp-card">'
        f'<div class="kicker">{icon("article", size=14)} '
        f"Weather briefing · {esc(city_label)}</div>"
        f"<h2>{safe(report.headline, 200) or esc(MISSING)}</h2>"
        f'<div class="aw-rp-prov">{_generation_chip(p, report)}</div>'
        f"{_byline(report, tz)}</article>"
    )


def _summary(p: Palette, report: WeatherReport) -> None:
    if report.summary:
        html(f'<p class="aw-rp-dek">{safe(report.summary, 800)}</p>')
        if len(report.summary) > 800:
            with st.expander("Read more of the briefing"):
                html(f'<p class="aw-rp-dek">{safe(report.summary, 8000)}</p>')
                if len(report.summary) > 8000:
                    st.caption("The briefing preview is limited to 8,000 characters.")
    if report.highlights:
        html(
            '<h3 class="aw-rp-h3">Highlights</h3>'
            + _statement_list(report.highlights, icon_name="check_small", tone="accent", p=p)
        )
    callout(
        p,
        "The headline gives the situation, the summary the context. Later sections show which "
        "statements are stated in the report, derived from forecast values, or evidenced.",
        tone="info",
        title="How to read this briefing",
    )


# --------------------------------------------------------------------------- sections


def _changes(
    p: Palette, report: WeatherReport, bundle: ForecastBundle | None, tz: str, *, demo: bool
) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        html(
            '<h3 class="aw-rp-h3">Stated in the report</h3>'
            '<p class="aw-rp-note">Wording from the briefing itself.</p>'
        )
        if report.expected_changes:
            html(_statement_list(report.expected_changes, icon_name="schedule", tone="accent", p=p))
        else:
            empty_state(
                p, "No expected changes stated", "The report records none.", icon_name="remove"
            )
    with right:
        if bundle is not None and bundle.origin == "provider_forecast" and not demo:
            empty_state(
                p,
                "Provider forecast intervals",
                "The evidence panel shows the available native forecast points and units.",
                icon_name="query_stats",
            )
            return
        html(
            '<h3 class="aw-rp-h3">Derived from forecast values</h3>'
            '<p class="aw-rp-note">Computed by the dashboard from the forecast series, with the '
            "rule behind each item. Independent of the report wording.</p>"
        )
        derived = significant_changes(bundle, tz)
        labels = {i.key: fmt_local_time(i.at, tz) for i in derived if i.at}
        insight_list(
            p,
            derived,
            limit=5,
            time_labels=labels,
            empty_text="No threshold crossings or notable swings in the forecast window."
            if bundle is not None and bundle.series
            else "No forecast series is available to derive changes from.",
        )


def _risk(
    p: Palette, report: WeatherReport, alerts: list, tz: str, now: datetime, *, demo: bool
) -> None:
    html(
        '<h3 class="aw-rp-h3">Hazards stated in the report</h3>'
        + (
            _statement_list(report.hazards, icon_name="warning", tone="warning", p=p)
            if report.hazards
            else '<p class="aw-rp-note">The report text lists no hazards. '
            "This is not an all-clear; see the alerts below.</p>"
        )
    )
    ranked = ranked_alerts(alerts, now)
    html(
        '<h3 class="aw-rp-h3">Alerts, ranked</h3>'
        '<p class="aw-rp-note">Active first, then upcoming; each by severity. Expired alerts '
        "are never shown as active.</p>"
    )
    if ranked:
        html(
            "".join(
                alert_card(p, a, tz, now, state=s, audiences=audiences)
                for a, s, audiences in merge_audiences(ranked)
            )
        )
    else:
        empty_state(
            p,
            "No alert records returned",
            "This is not an all-clear. Check the significant changes above."
            if demo
            else "No current screening alert was returned. Check official local advisories.",
            icon_name="notifications_off",
            tone="neutral",
        )


def _fact_rows(
    report: WeatherReport, bundle: ForecastBundle | None, alerts: list, tz: str
) -> list[str]:
    """Resolve each fact reference against returned records; unresolved refs say so."""
    by_alert = {a.alert_id: a for a in alerts}
    rows = []
    for ref in report.fact_refs:
        parts = ref.split(":")
        reads, value = "Reference not interpreted", MISSING
        if len(parts) == 4 and parts[0] == "forecast" and parts[3].startswith("h"):
            try:
                out = Output(parts[2])
                hour = int(parts[3][1:])
            except ValueError:
                out, hour = None, 0
            if out is not None:
                reads = f"{OUTPUT_META[out]['label']}, +{hour}h"
                series = bundle.series.get(out) if bundle is not None else None
                if (
                    series is not None
                    and bundle is not None
                    and bundle.run_id == parts[1]
                    and bundle.forecast_origin is not None
                ):
                    target = bundle.forecast_origin + timedelta(hours=hour)
                    pt = next((x for x in series.forecast if x.at == target), None)
                    if pt is not None and pt.value is not None:
                        value = (
                            f"{fmt_output(out, pt.value, with_unit=False)} "
                            f"{series.unit} at {fmt_local_time(pt.at, tz)}"
                        )
                    else:
                        value = "Not in the current forecast"
                else:
                    value = "Run not loaded"
        elif len(parts) == 2 and parts[0] == "alert":
            alert = by_alert.get(parts[1])
            reads = "Alert"
            value = safe(alert.title, 120) if alert else "Alert not in current records"
            rows.append(
                f"<tr><td class='aw-mono'>{_ident(ref)}</td><td>{esc(reads)}</td>"
                f"<td>{value}</td></tr>"
            )
            continue
        rows.append(
            f"<tr><td class='aw-mono'>{_ident(ref)}</td><td>{esc(reads)}</td>"
            f"<td>{esc(value)}</td></tr>"
        )
    return rows


def _evidence(
    p: Palette, report: WeatherReport, bundle: ForecastBundle | None, alerts: list, tz: str
) -> None:
    origin = origin_badge(p, bundle.origin, bundle.provider) if bundle is not None else esc(MISSING)
    html(
        '<div class="aw-card aw-rp-kv">'
        + kv_list(
            [
                (
                    "Report ID",
                    f'<span class="aw-mono">{esc(fmt_run_id(report.report_id))}</span>',
                ),
                (
                    "Forecast run",
                    f'<span class="aw-mono">{esc(fmt_run_id(report.forecast_run_id))}</span>',
                ),
                ("Forecast source", origin),
                (
                    "Forecast issued",
                    esc(fmt_local(bundle.issued_at, tz)) if bundle is not None else esc(MISSING),
                ),
            ]
        )
        + "</div>"
    )
    if bundle is not None and report.forecast_run_id and bundle.run_id != report.forecast_run_id:
        callout(
            p,
            "The report was built from a different forecast run than the one now loaded, so "
            "fact references cannot all be re-checked against current values.",
            tone="warning",
            icon_name="sync_problem",
        )
    html('<h3 class="aw-rp-h3">Facts the briefing cites</h3>')
    if report.fact_refs:
        html(
            _table(
                ["Reference", "Reads as", "Value in the loaded forecast"],
                _fact_rows(
                    report,
                    bundle
                    if bundle is not None and bundle.run_id == report.forecast_run_id
                    else None,
                    alerts,
                    tz,
                ),
                label="Fact references",
            )
        )
        st.caption(
            "Values are looked up in the forecast and alert records, not read from the prose."
        )
    else:
        empty_state(
            p,
            "No fact references returned",
            "The report response does not include fact reference identifiers.",
            icon_name="fact_check",
        )

    with st.expander("Loaded forecast value ranges", expanded=False, icon=":material/table_chart:"):
        rows = []
        if bundle is not None:
            for out in Output:
                series = bundle.series.get(out)
                pts = [x for x in (series.forecast if series else []) if x.value is not None]
                if not pts:
                    continue
                lo = min(pts, key=lambda x: x.value or 0)
                hi = max(pts, key=lambda x: x.value or 0)
                unit = esc(series.unit)
                rows.append(
                    f"<tr><th scope='row'>{esc(OUTPUT_META[out]['label'])}</th>"
                    f"<td class='num'>{esc(fmt_output(out, lo.value, with_unit=False))} {unit}</td>"
                    f"<td>{esc(fmt_local_time(lo.at, tz))}</td>"
                    f"<td class='num'>{esc(fmt_output(out, hi.value, with_unit=False))} {unit}</td>"
                    f"<td>{esc(fmt_local_time(hi.at, tz))}</td></tr>"
                )
        if rows:
            html(
                _table(
                    ["Output", "Low", "At", "High", "At"],
                    rows,
                    label="Forecast value ranges",
                )
            )
        else:
            st.caption("No forecast series available.")


def _limits(p: Palette, ctx, bundle: ForecastBundle | None, primary: CacheStatus | None) -> None:
    perf = ctx.service.get_model_performance(ctx.city.city_id)
    factors = reliability_factors(bundle, primary, ctx.now, perf)
    factor_grid(
        p,
        factors,
        note="Factors are shown separately; they are deliberately not combined into a score.",
    )
    if not perf.availability.ok:
        callout(
            p,
            without_review(
                perf.availability,
                "No operational model evidence applies to this report. Any archived evaluation for "
                "this city is on Model Performance.",
            ).reason
            or "Model validation is not available for this city.",
            tone="neutral",
            icon_name="model_training",
            title="Model readiness unavailable",
        )
        return
    rows, weak = [], []
    for out in Output:
        r = output_readiness(perf, out)
        label = OUTPUT_META[out]["label"]
        rows.append(readiness_row(p, r, label))
        if r.verdict in ("underperforming", "marginal", "unvalidated"):
            weak.append((label, r))
    if weak:
        names = "; ".join(
            f"{label} ({'below baseline' if r.verdict == 'underperforming' else r.verdict})"
            for label, r in weak
        )
        callout(
            p,
            f"These outputs are not yet dependable against the seasonal-naive baseline: {names}. "
            "Treat statements about them as indicative.",
            tone="warning",
            icon_name="rule",
            title="What this means",
        )
    with st.expander(
        "Champion model readiness by output", expanded=False, icon=":material/model_training:"
    ):
        html(
            '<div class="aw-table-wrap" role="region" aria-label="Model readiness" tabindex="0">'
            '<table class="aw-table"><thead><tr><th scope="col">Output</th>'
            '<th scope="col">Verdict</th><th scope="col">Mean skill</th>'
            '<th scope="col">Horizons ahead of baseline</th><th scope="col">Champion</th>'
            f'<th scope="col">Notes</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
        st.caption(
            "Skill = 1 − model error ÷ seasonal-naive error. Provider forecasts are not "
            "validated by these models."
        )


def _sources(p: Palette, ctx, statuses: list[CacheStatus]) -> None:
    if not statuses:
        empty_state(
            p, "No cache entries reported", "No source freshness is recorded.", icon_name="database"
        )
        return
    current = ctx.service.get_current_conditions(ctx.city.city_id)
    kind_for = {
        "ml_forecast": ("AgentWeather model output", "Produced and validated by AgentWeather"),
        "provider_forecast": source_kind_label("external_forecast"),
        "observation": source_kind_label(current.source_kind if current.availability.ok else None),
        "hazard": ("Rule-based alerts", "Evaluated against configured alert rules"),
    }
    rows = []
    for s in statuses:
        kind, tip = kind_for.get(s.product, source_kind_label(None))
        fresh_until = (
            esc(fmt_local(s.fresh_until, ctx.tz, "%d %b %H:%M")) if s.fresh_until else esc(MISSING)
        )
        rows.append(
            f"<tr><th scope='row'>{esc(PRODUCT_LABEL.get(s.product, s.product))}</th>"
            f"<td>{safe(s.provider, 60)}</td>"
            f"<td>{origin_badge(p, s.origin)}</td>"
            f"<td title='{esc(tip)}'>{esc(kind)}</td>"
            f"<td>{cache_badge(p, s.state, s.product)}</td>"
            f"<td>{esc(fmt_ago(s.last_updated_at, ctx.now))}</td><td>{fresh_until}</td></tr>"
        )
    html(
        _table(
            ["Product", "Provider", "Origin", "Source type", "State", "Updated", "Fresh until"],
            rows,
            label="Data sources and freshness",
        )
    )
    st.caption("Freshness is as recorded by the service cache at the reference time.")


def _events_for(
    activity: AgentActivity, report: WeatherReport
) -> tuple[list[AgentEvent], str, bool]:
    """Events for this report's run when the run id matches, otherwise the latest run."""
    matched = [
        e for e in activity.events if report.forecast_run_id and e.run_id == report.forecast_run_id
    ]
    if matched:
        return matched, report.forecast_run_id or "", True
    run_id = activity.last_run_id
    return [e for e in activity.events if e.run_id == run_id], run_id or "", False


def _agents(p: Palette, ctx, report: WeatherReport, activity: AgentActivity) -> list[LlmCall]:
    if not activity.availability.ok:
        empty_state(
            p,
            "Agent activity unavailable",
            activity.availability.reason or "No agent decisions are recorded for this city.",
            icon_name="hub",
        )
        return []
    # The latest run can give separate context. Only this report's calls can explain its wording.
    report_calls = [call for call in activity.llm_calls if call.run_id == report.forecast_run_id]
    events, run_id, matched = _events_for(activity, report)
    if not events:
        empty_state(p, "No agent decisions recorded", icon_name="hub")
        return report_calls
    scope = f"{'Run' if matched else 'Latest run'} {fmt_run_id(run_id)}"
    html(
        f'<p class="aw-rp-note">{esc(scope)}. '
        + (
            ""
            if matched
            else "No matching report-run decisions are available. This is separate context "
            "from the most recent run recorded for the city. "
        )
        + "Observable decisions only; private reasoning is never recorded.</p>"
    )
    rows = []
    for e in sorted(events, key=lambda e: e.decided_at):
        tone = STATUS_TONE.get(e.status, "neutral")
        mine = " class='aw-rp-self'" if e.agent.value == "weather_report" else ""
        rows.append(
            f"<tr{mine}><th scope='row'>{esc(AGENT_LABEL.get(e.agent.value, e.agent.value))}</th>"
            f"<td>{badge(p, e.status.capitalize(), tone)}</td>"
            f"<td>{safe(e.decision, 220)}<div class='aw-footnote'>{esc(e.decision_type)} · rule "
            f"<span class='aw-mono'>{esc(e.rule_id)}</span></div></td>"
            f"<td>{esc(fmt_local(e.decided_at, ctx.tz, '%H:%M'))}</td>"
            f"<td class='num'>{esc(fmt_ms(e.duration_ms))}</td></tr>"
        )
    html(
        _table(
            ["Agent", "Status", "Recorded decision", "At", "Runtime"],
            rows,
            label="Agent contributions",
        )
    )
    return report_calls


def _generation(p: Palette, report: WeatherReport, calls: list[LlmCall], ctx) -> None:
    label, tone, glyph, text = GENERATION_TEXT.get(
        report.generation or "",
        (
            "Generation source not recorded",
            "neutral",
            "help",
            "The report record does not say how it was produced.",
        ),
    )
    html(
        f'<div class="aw-rp-gen" style="{tone_style(p, tone)}">'
        f'<div class="aw-rp-gen-head">{badge(p, label, tone, glyph)}'
        + (
            f'<span class="aw-chip aw-mono">{safe(report.model_identifier, 80)}</span>'
            if report.generation == "llm" and report.model_identifier
            else ""
        )
        + f"</div><p>{esc(text)}</p></div>"
    )
    if report.generation == "deterministic_fallback":
        failed = [c for c in calls if c.status in ("failed", "fallback")]
        if failed:
            codes = ", ".join(sorted({c.safe_error_code or c.status for c in failed}))
            why = f"Recorded model-call outcome for this run: {codes}."
        else:
            why = "The cause of the fallback is not recorded in the service contract."
        callout(
            p,
            "Fallback exists so a briefing is always available when the language model is "
            "unavailable or its draft does not pass validation. " + why,
            tone="warning",
            icon_name="info",
            title="Why a fallback?",
        )
    if calls:
        with st.expander(
            "Language-model calls for the run", expanded=False, icon=":material/smart_toy:"
        ):
            rows = [
                f"<tr><td>{esc(fmt_local(c.called_at, ctx.tz, '%d %b %H:%M'))}</td>"
                f"<td>{safe(c.provider, 40)} · "
                f"<span class='aw-mono'>{safe(c.model, 60)}</span></td>"
                f"<td>{badge(p, c.status.capitalize(), STATUS_TONE.get(c.status, 'neutral'))}</td>"
                f"<td class='num'>{esc(fmt_ms(c.latency_ms))}</td>"
                f"<td>{safe(c.safe_error_code, 40) or esc(MISSING)}</td></tr>"
                for c in sorted(calls, key=lambda c: c.called_at)
            ]
            html(
                _table(
                    ["At", "Model", "Outcome", "Latency", "Error code"], rows, label="Model calls"
                )
            )
            st.caption("Token counts and prompts are never displayed.")


def _guidance(p: Palette, report: WeatherReport, demo: bool) -> None:
    if demo:
        callout(
            p,
            "Guidance below comes from demonstration data. Do not act on it.",
            tone="demo",
            icon_name="warning",
            title="Illustrative only — not safety advice",
        )
    cells = []
    for aud in GUIDANCE_ORDER:
        text = report.guidance.get(aud)
        label = AUDIENCE_LABEL.get(aud, aud)
        if text:
            tag = badge(p, "Illustrative", "demo", "science") if demo else ""
            body = f"<p>{safe(text, 500)}</p>"
        else:
            tag = ""
            body = f'<p class="aw-rp-note">{esc(UNSUPPORTED_GUIDANCE)}</p>'
        cells.append(
            f'<div class="aw-rp-aud"><div class="aw-rp-aud-head"><b>{esc(label)}</b>{tag}</div>'
            f"{body}</div>"
        )
    html(f'<div class="aw-rp-auds">{"".join(cells)}</div>')


def _unavailable_context(p: Palette, ctx, statuses: list[CacheStatus]) -> None:
    """When no report exists, still explain what data does exist and why."""
    if not statuses:
        return
    html(
        '<div class="aw-section aw-rp-sec"><h2>What is available instead</h2>'
        '<span class="aw-cap">Source freshness recorded for this city</span></div>'
    )
    _sources(p, ctx, statuses)


# --------------------------------------------------------------------------- render


def _report_forecast(bundle: ForecastBundle, now: datetime, *, demo: bool) -> ForecastBundle | None:
    if not bundle.availability.ok:
        return None
    if demo or bundle.origin != "provider_forecast":
        return bundle
    end = now + timedelta(hours=24)
    products = {}
    for output, series in bundle.series.items():
        points = [
            point for point in series.forecast if point.value is not None and now < point.at <= end
        ]
        if points and series.availability.ok:
            products[output] = series.model_copy(update={"forecast": points})
    return bundle.model_copy(update={"series": products}) if products else None


def render() -> None:
    ctx = view_context()
    p = ctx.palette
    if ctx.city is None:
        no_city_state(p, ctx.service.mode)
        return
    city_id = ctx.city.city_id
    report = ctx.service.get_weather_report(city_id)
    statuses = ctx.service.get_cache_status(city_id)
    if not guard(p, report.availability, subject="Weather report"):
        _unavailable_context(p, ctx, statuses)
        return
    if not (report.headline or report.summary or report.highlights):
        empty_state(
            p,
            "Report is empty",
            "The report record contains no narrative content.",
            icon_name="article",
        )
        return

    tz = ctx.tz
    demo = ctx.service.mode == "demo" or report.generation == "demo"
    bundle = _report_forecast(ctx.service.get_forecast(city_id), ctx.now, demo=demo)
    alerts = ctx.service.get_alerts(city_id)
    activity = ctx.service.get_agent_activity(city_id)

    _headline_card(p, report, f"{ctx.city.name}, {ctx.city.country_code}", tz)
    if report.generation == "demo" or demo:
        st.caption("Demonstration report: sample text from a fixed snapshot, not a real briefing.")
    else:
        st.caption("Private decision support. Official local advisories remain authoritative.")
    _toc([k for k, _ in SECTIONS])

    _section("summary", "Narrative and highlights as stated in the report")
    _summary(p, report)

    _section("changes", "What moves during the forecast window, attributed by origin")
    _changes(p, report, bundle, tz, demo=demo)

    _section("risk", "Hazards and alerts by priority")
    _risk(p, report, alerts, tz, ctx.now, demo=demo)

    _section("evidence", "Records the briefing is grounded on")
    _evidence(p, report, bundle, alerts, tz)

    _section("limits", "How far to trust the numbers")
    _limits(p, ctx, bundle, primary_cache(statuses))

    _section("sources", "Where the data came from and how fresh it is")
    _sources(p, ctx, statuses)

    _section("agents", "Which agents ran and what they recorded")
    calls = _agents(p, ctx, report, activity)

    _section("generation", "How this text was produced")
    _generation(p, report, calls, ctx)

    _section("guidance", "Per-audience advice backed by validated alert rules")
    _guidance(p, report, demo)

    st.caption(f"Reference time {fmt_local(ctx.now, tz)} {utc_offset_label(ctx.now, tz)}.")


if __name__ == "__main__":
    render()
