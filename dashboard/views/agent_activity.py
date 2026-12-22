"""Agent Observability: workflow walkthrough, failure paths, decisions and LLM metadata.

Everything shown is a recorded contract field (``AgentActivity``) or labelled documentation
("Per backend design", from ``docs/AGENT_DESIGN.md``). No private reasoning, prompts or
provider payloads are displayed. Interaction uses native widgets (step slider, previous /
next, node selector) so the walkthrough is fully keyboard accessible.
"""

# ruff: noqa: E501  (inline HTML markup strings)
from __future__ import annotations

import statistics
from collections import Counter
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import charts
from dashboard.components.agent_graph import (
    NODE_DOCS,
    STAGE_DOCS,
    STATUS_GLYPH,
    edge_rows,
    edge_state,
    execution_path,
    graph_svg,
    node_doc,
    node_status_text,
)
from dashboard.components.empty_states import empty_state, guard
from dashboard.components.intelligence import callout, chip, stat_strip, summary_panel
from dashboard.components.layout import html, kv_list, section, tone_style
from dashboard.components.navigation import view_context
from dashboard.components.status_panel import badge, origin_badge
from dashboard.services.contracts import (
    AgentActivity,
    AgentEvent,
    GraphEdge,
    GraphNode,
    LlmCall,
)
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette, Tone
from dashboard.utils.formatting import (
    MISSING,
    esc,
    fmt_ago,
    fmt_ms,
    fmt_pct,
    fmt_run_id,
    md,
    safe,
    sanitize_text,
)
from dashboard.utils.timezones import (
    fmt_local,
    local_hover,
    local_series,
    utc_offset_label,
    zone,
)

AGENT_LABEL = {
    "forecast": "Forecast Agent",
    "alert": "Alert Agent",
    "weather_report": "Weather Report Agent",
    "drift": "Drift Agent",
}
STATUS_TONE: dict[str, Tone] = {
    "completed": "success",
    "partial": "warning",
    "skipped": "neutral",
    "failed": "critical",
    "pending": "warning",
    "idle": "neutral",
    "never_run": "neutral",
    "success": "success",
    "fallback": "warning",
}
STATUS_ICON = {
    "completed": "check_circle",
    "partial": "rule",
    "skipped": "skip_next",
    "failed": "cancel",
    "pending": "hourglass_top",
    "idle": "radio_button_unchecked",
    "never_run": "radio_button_unchecked",
    "success": "check_circle",
    "fallback": "rule",
}
STATUS_SYMBOL = {"completed": "circle", "skipped": "diamond-open", "failed": "x"}
KIND_LABEL = {"terminal": "Start / end point", "agent": "Agent", "router": "Conditional router"}
CODE_EXPLAIN = {
    "timeout": "The provider did not answer within the time limit.",
    "rate_limited": "The provider rate limit was reached.",
    "rate_limit": "The provider rate limit was reached.",
    "invalid_candidate": "The LLM answer was not an allowed style ID, so it was rejected.",
    "llm_candidate_rejected": "The LLM answer was not an allowed style ID, so it was rejected.",
    "network": "A network error interrupted the call.",
    "server": "The provider returned a server error.",
    "authentication": "The provider rejected the credentials.",
    "missing_credentials": "No LLM credentials are configured.",
    "budget": "The configured request budget was used up.",
    "disabled": "The LLM call is disabled by configuration.",
    "unsupported_configuration": "The LLM configuration is not supported.",
}
ALL = "All"


def _label(agent: object) -> str:
    key = getattr(agent, "value", str(agent))
    return AGENT_LABEL.get(key, str(key).replace("_", " ").title())


def _status_color(p: Palette, status: str) -> str:
    return {
        "completed": p.success,
        "partial": p.warning,
        "failed": p.critical,
        "pending": p.warning,
        "skipped": p.text_subtle,
        "success": p.success,
        "fallback": p.warning,
    }.get(status, p.border_strong)


def _status_badge(p: Palette, status: str, text: str | None = None) -> str:
    word = text or STATUS_GLYPH.get(status, ("", status.replace("_", " ").title()))[1]
    return badge(p, word, STATUS_TONE.get(status, "neutral"), STATUS_ICON.get(status))


# --------------------------------------------------------------------------- run model


class _Run:
    """The recorded last run: graph, execution path and its events / LLM calls."""

    def __init__(self, activity: AgentActivity, tz_by_city: dict[str, str], names: dict[str, str]):
        self.activity = activity
        self.nodes: list[GraphNode] = activity.graph_nodes
        self.edges: list[GraphEdge] = activity.graph_edges
        self.by_id = {n.node_id: n for n in self.nodes}
        self.path = execution_path(self.nodes, self.edges)
        self.run_id = activity.last_run_id
        self.events: list[AgentEvent] = sorted(
            (e for e in activity.events if self.run_id and e.run_id == self.run_id),
            key=lambda e: e.decided_at,
        )
        self.calls: list[LlmCall] = sorted(
            (c for c in activity.llm_calls if self.run_id and c.run_id == self.run_id),
            key=lambda c: c.called_at,
        )
        self.city_id = self.events[0].city_id if self.events else None
        self.tz = tz_by_city.get(self.city_id or "", "UTC")
        self.city_name = names.get(self.city_id or "", self.city_id or MISSING)

    @property
    def recorded_backend(self) -> bool:
        """True for backend telemetry (stage graph); False for the demonstration graph."""
        return self.activity.origin in ("private_telemetry", "unavailable")

    def kind_label(self, node: GraphNode) -> str:
        if not self.recorded_backend:
            return KIND_LABEL.get(node.kind, node.kind)
        events = self.events_for(node.node_id)
        return f"Stage of the {_label(events[-1].agent)}" if events else "Backend stage"

    def events_for(self, node_id: str) -> list[AgentEvent]:
        if self.recorded_backend:
            return [e for e in self.events if e.decision_type == node_id]
        return [e for e in self.events if getattr(e.agent, "value", e.agent) == node_id]

    def incoming(self, node_id: str) -> list[GraphEdge]:
        return [e for e in self.edges if e.target == node_id]

    def outgoing(self, node_id: str) -> list[GraphEdge]:
        return [e for e in self.edges if e.source == node_id]

    def label(self, node_id: str) -> str:
        n = self.by_id.get(node_id)
        return sanitize_text(n.label, 60) if n else node_id

    def not_on_path(self) -> list[GraphNode]:
        return [n for n in self.nodes if n.node_id not in self.path]

    def bypassed(self, node_id: str) -> bool:
        return any(e.taken is False for e in self.incoming(node_id))


ROUTE_TEXT = {
    "acquire": "live request",
    "forecast": "historical replay, which skips provider data and alert screening",
    "report": "unresolved request, sent straight to the report",
}


def _summary_lines(run: _Run) -> list[str]:
    backend = run.recorded_backend
    agents = [n for n in run.nodes if n.kind == "agent" or (backend and n.kind == "router")]
    counts = Counter(_recorded_status(run, n) for n in agents)
    unit = "stages" if backend else "agents"
    ran = f"{counts.get('completed', 0)} of {len(agents)} {unit} completed"
    extras = [
        f"{counts[s]} {s}" for s in ("partial", "skipped", "failed", "pending") if counts.get(s)
    ]
    when = fmt_local(run.events[-1].decided_at, run.tz, "%d %b %H:%M") if run.events else MISSING
    lines = [
        f"Last recorded run {fmt_run_id(run.run_id)} for {run.city_name} ended {when}: "
        + ran
        + (f" ({', '.join(extras)})." if extras else ".")
    ]
    failed = [n for n in agents if n.status == "failed"]
    for n in failed:
        ev = run.events_for(n.node_id)
        why = f" Recorded outcome: {sanitize_text(ev[-1].outcome, 60)}." if ev else ""
        down = [run.label(m.node_id) for m in run.not_on_path() if m.kind != "terminal"]
        lines.append(
            f"Failure path: {run.label(n.node_id)} failed.{why}"
            + (f" Not reached afterwards: {', '.join(down)}." if down else "")
            + _continued(run, n)
        )
    if backend and len(run.path) > 1 and run.path[0] == "supervisor":
        route = ROUTE_TEXT.get(run.path[1])
        if route:
            lines.append(f"Recorded route: {route}.")
    router = next((n for n in run.nodes if n.kind == "router"), None)
    if not backend and router and router.node_id in run.path:
        taken = [e for e in run.outgoing(router.node_id) if e.taken is True]
        if taken:
            e = taken[0]
            skipped = [
                run.label(o.target) for o in run.outgoing(router.node_id) if o.taken is False
            ]
            lines.append(
                f"Routing: \u201c{sanitize_text(router.label, 60)}\u201d answered "
                f"{sanitize_text(e.label or 'continue', 20)}, so the run continued to "
                f"{run.label(e.target)}"
                + (f"; the branch to {', '.join(skipped)} was not taken." if skipped else ".")
            )
    stage_ms = sum(n.duration_ms or 0 for n in run.nodes if n.node_id in run.path)
    if stage_ms:
        lines.append(f"Sum of recorded stage durations: {fmt_ms(stage_ms)}.")
    if run.calls:
        lines.append(_llm_verdict(run.calls))
    return lines


def _continued(run: _Run, node: GraphNode) -> str:
    """What the record shows after a failed stage, when later stages still ran."""
    if node.node_id not in run.path or run.path[-1] == node.node_id:
        return ""
    return f" The run continued to {run.label(run.path[run.path.index(node.node_id) + 1])}."


def _llm_verdict(calls: list[LlmCall]) -> str:
    last = calls[-1]
    n = len(calls)
    attempts = f"{n} LLM attempt{'s' if n != 1 else ''}"
    if last.status == "success":
        return (
            f"Report wording: {attempts}; the final attempt succeeded, so the LLM only "
            "selected the report style. Facts stay deterministic."
        )
    code = f" ({sanitize_text(last.safe_error_code, 40)})" if last.safe_error_code else ""
    return f"Report wording: {attempts}; the final attempt recorded {last.status}{code}."


def _recorded_status(run: _Run, node: GraphNode) -> str:
    events = run.events_for(node.node_id)
    return "partial" if events and events[-1].outcome == "partial" else node.status


# --------------------------------------------------------------------------- state sync


def _seed_walkthrough(run: _Run, scope_key: str) -> None:
    ss = st.session_state
    path = run.path
    sig = f"{scope_key}|{run.run_id}|{'>'.join(path)}"
    ss["agents_path"] = path
    if ss.get("agents_sig") != sig:
        ss["agents_sig"] = sig
        failed = next((i for i, nid in enumerate(path) if run.by_id[nid].status == "failed"), None)
        start = (failed if failed is not None else 0) + 1
        ss["agents_step"] = start
        ss["agents_node"] = path[start - 1]
    ids = [n.node_id for n in run.nodes]
    if ss.get("agents_node") not in ids:
        ss["agents_node"] = path[0]
    if not isinstance(ss.get("agents_step"), int) or not 1 <= ss["agents_step"] <= len(path):
        ss["agents_step"] = 1


def _cb_step() -> None:
    ss = st.session_state
    path = ss["agents_path"]
    ss["agents_node"] = path[ss["agents_step"] - 1]


def _cb_move(delta: int) -> None:
    ss = st.session_state
    path = ss["agents_path"]
    new = min(max(ss["agents_step"] + delta, 1), len(path))
    ss["agents_step"] = new
    ss["agents_node"] = path[new - 1]


def _cb_node() -> None:
    ss = st.session_state
    path = ss["agents_path"]
    if ss["agents_node"] in path:
        ss["agents_step"] = path.index(ss["agents_node"]) + 1


# --------------------------------------------------------------------------- walkthrough


def _legend(recorded_backend: bool) -> None:
    items = [
        ("✓", "Completed", "solid border"),
        ("↷", "Skipped", "dashed border"),
        ("✕", "Failed", "heavy border"),
        ("○", "Not run", "dotted border"),
    ]
    status = "".join(
        f'<li><span class="aw-ag-lg-glyph" aria-hidden="true">{g}</span>{esc(w)}'
        f'<span class="aw-ag-lg-sub"> · {esc(s)}</span></li>'
        for g, w, s in items
    )
    taken = (
        '<li><svg width="34" height="10" aria-hidden="true"><line class="aw-ag-edge aw-ag-e-taken" '
        'x1="1" y1="5" x2="33" y2="5"/></svg>Taken</li>'
    )
    edges = taken + (
        '<li><svg width="34" height="10" aria-hidden="true"><line class="aw-ag-edge aw-ag-e-skipped" '
        'x1="1" y1="5" x2="33" y2="5"/></svg>Conditional, not taken</li>'
        '<li><svg width="34" height="10" aria-hidden="true"><line class="aw-ag-edge aw-ag-e-unreached" '
        'x1="1" y1="5" x2="33" y2="5"/></svg>Not reached</li>'
    )
    if recorded_backend:
        # The record holds only the stages and edges that ran, so do not explain other states.
        edges = taken
        shapes = (
            "<li>Rounded box = stage</li><li>Hexagon = stage that picks the route</li>"
            "<li>Number = recorded execution order</li><li>Branches not taken are not recorded</li>"
        )
        html(f'<ul class="aw-ag-legend" aria-label="Graph legend">{status}{edges}{shapes}</ul>')
        return
    shapes = (
        "<li>Rounded box = agent</li><li>Hexagon = conditional router</li>"
        "<li>Pill = start / end</li><li>Number = recorded execution order</li>"
    )
    html(f'<ul class="aw-ag-legend" aria-label="Graph legend">{status}{edges}{shapes}</ul>')


def _graph_block(run: _Run, active: str, replay: bool) -> None:
    h = graph_svg(run.nodes, run.edges, run.path, active, vertical=False, replay=replay)
    v = graph_svg(run.nodes, run.edges, run.path, active, vertical=True, replay=replay)
    html(
        f'<div class="aw-ag-graph{" aw-ag-replaying" if replay else ""}" '
        f'role="group" aria-label="Agent workflow graph for the last recorded run">'
        f'<div class="aw-ag-h">{h}</div><div class="aw-ag-v">{v}</div></div>'
    )


def _unreached_note(run: _Run, node: GraphNode) -> str | None:
    if node.node_id in run.path:
        return None
    if run.bypassed(node.node_id):
        return (
            "A conditional branch routed the run elsewhere, so this stage was bypassed "
            "in the recorded run."
        )
    upstream = [
        run.label(e.source)
        for e in run.incoming(node.node_id)
        if run.by_id.get(e.source) and run.by_id[e.source].status == "failed"
    ]
    if upstream:
        return f"Not reached: the upstream stage {', '.join(upstream)} failed first."
    return "Not reached in the recorded run: no incoming path was taken."


def _llm_table(p: Palette, calls: list[LlmCall], tz: str) -> str:
    rows = []
    for i, c in enumerate(calls, 1):
        code = sanitize_text(c.safe_error_code, 40)
        why = CODE_EXPLAIN.get(code, "Safe error code reported by the service." if code else "")
        rows.append(
            f"<tr><td class='num'>{i}</td><td>{_status_badge(p, c.status)}</td>"
            f"<td>{safe(code) or MISSING}</td><td class='aw-muted'>{esc(why) or MISSING}</td>"
            f"<td class='num'>{esc(fmt_ms(c.latency_ms))}</td>"
            f"<td>{esc(fmt_local(c.called_at, tz, '%H:%M:%S'))}</td></tr>"
        )
    return (
        '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="LLM attempts for '
        'this run"><table class="aw-table"><thead><tr><th>#</th><th>Result</th><th>Code</th>'
        '<th>Meaning</th><th class="num">Latency</th><th>Time</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _node_panel(p: Palette, run: _Run, node: GraphNode, tz_fallback: str) -> None:
    doc = node_doc(node.node_id, recorded_backend=run.recorded_backend)
    n_steps = len(run.path)
    pos = (
        f"Step {run.path.index(node.node_id) + 1} of {n_steps}"
        if node.node_id in run.path
        else ("Not on the executed path")
    )
    dur = (
        chip(p, f"Stage latency {fmt_ms(node.duration_ms)}", icon_name="timer")
        if node.duration_ms is not None
        else ""
    )
    title = doc.title if doc and node.kind == "terminal" else sanitize_text(node.label, 60)
    html(
        f'<div class="aw-ag-head" style="{tone_style(p, STATUS_TONE.get(node.status, "neutral"))}">'
        f'<div class="aw-ag-pos">{esc(pos)}</div>'
        f'<h3 class="aw-ag-title">{esc(title)}</h3>'
        f'<div class="aw-ag-chips">{_status_badge(p, _recorded_status(run, node))}'
        f"{chip(p, run.kind_label(node))}{dur}</div></div>"
    )
    left, right = st.columns(2, gap="large")
    with left:
        html(
            '<div class="aw-ag-sub">What it does <span class="aw-ag-src">Per backend design</span></div>'
        )
        if doc:
            ins = "".join(f"<li>{esc(x)}</li>" for x in doc.inputs)
            outs = "".join(f"<li>{esc(x)}</li>" for x in doc.outputs)
            html(
                f'<p class="aw-ag-text">{esc(doc.responsibility)}</p>'
                f'<div class="aw-ag-io"><div><div class="aw-ag-sub2">Inputs</div><ul>{ins}</ul></div>'
                f'<div><div class="aw-ag-sub2">Outputs</div><ul>{outs}</ul></div></div>'
            )
            if doc.note:
                callout(p, doc.note, tone="neutral", icon_name="info")
        else:
            html('<p class="aw-ag-text">No design documentation is available for this node.</p>')
    with right:
        html(
            '<div class="aw-ag-sub">Recorded in this run <span class="aw-ag-src">Run data</span></div>'
        )
        _recorded(p, run, node)
    note = _unreached_note(run, node)
    if note:
        callout(p, note, tone="neutral", icon_name="alt_route", title="Path:")
    if node.status == "failed" and node.kind == "agent":
        down = [run.label(m.node_id) for m in run.not_on_path() if m.kind != "terminal"]
        callout(
            p,
            "This stage failed in the recorded run."
            + (f" Stages after it were not reached: {', '.join(down)}." if down else "")
            + (_continued(run, node) or " No later stage was recorded."),
            tone="critical",
            icon_name="error",
            title="Failure path",
        )
    if node.node_id in ("weather_report", "report") and run.calls:
        html(
            '<div class="aw-ag-sub">LLM attempts for this report <span class="aw-ag-src">Run data</span></div>'
        )
        html(_llm_table(p, run.calls, run.tz or tz_fallback))
        callout(
            p,
            _llm_verdict(run.calls)
            + " A failed or rejected LLM call never blocks the report: deterministic wording "
            "is the fallback.",
            tone="success" if run.calls[-1].status == "success" else "warning",
            icon_name="rule_settings",
            title="Fallback",
        )


def _recorded(p: Palette, run: _Run, node: GraphNode) -> None:
    events = run.events_for(node.node_id)
    if node.kind == "router" and not run.recorded_backend:
        _router_detail(p, run, node)
        events = []
    elif node.kind == "terminal":
        word = STATUS_GLYPH.get(node.status, ("", node.status))[1].lower()
        html(
            f'<p class="aw-ag-text">{esc(node.label)} was recorded as <b>{esc(word)}</b>. '
            "Terminal nodes carry no agent decision.</p>"
        )
    elif not events:
        html(
            '<p class="aw-ag-text aw-muted">No decision was recorded for this node in the run.</p>'
        )
    for i, e in enumerate(events):
        status = "partial" if e.outcome == "partial" else e.status
        head = f"{md(sanitize_text(e.decision_type, 50).replace('_', ' '))} · {status}"
        with st.expander(head, expanded=i == 0):
            html(
                kv_list(
                    [
                        ("Decision", safe(e.decision, 300)),
                        ("Outcome", safe(e.outcome, 120)),
                        ("Status", _status_badge(p, status)),
                        ("Duration", esc(fmt_ms(e.duration_ms))),
                        (
                            "Decided at",
                            esc(
                                f"{fmt_local(e.decided_at, run.tz, '%d %b %H:%M:%S')} "
                                f"({utc_offset_label(e.decided_at, run.tz)})"
                            ),
                        ),
                    ]
                )
                + '<div class="aw-ag-evidence" aria-label="Evidence">'
                + chip(p, f"rule: {sanitize_text(e.rule_id, 60)}", icon_name="rule")
                + chip(p, f"type: {sanitize_text(e.decision_type, 50)}", icon_name="category")
                + chip(p, f"run: {fmt_run_id(e.run_id)}", icon_name="tag")
                + "</div>"
            )


def _router_detail(p: Palette, run: _Run, node: GraphNode) -> None:
    outs = run.outgoing(node.node_id)
    rows = []
    for e in outs:
        state = edge_state(e)
        word = {"taken": "Taken", "skipped": "Not taken", "unreached": "Not reached"}[state]
        tone: Tone = {"taken": "success", "skipped": "neutral", "unreached": "neutral"}[state]
        glyph = {"taken": "check_circle", "skipped": "do_not_disturb_on", "unreached": "block"}[
            state
        ]
        rows.append(
            f"<tr><td>{safe(e.label or 'continue', 20)}</td><td>{esc(run.label(e.target))}</td>"
            f"<td>{badge(p, word, tone, glyph)}</td></tr>"
        )
    html(
        '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="Router branches">'
        '<table class="aw-table"><thead><tr><th>Answer</th>'
        f"<th>Goes to</th><th>This run</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
    taken = [e for e in outs if e.taken is True]
    if taken:
        target = taken[0].target
        rep = (
            run.events_for("weather_report")
            if any(o.target == "weather_report" for o in outs)
            else []
        )
        reason = (
            f" Recorded by {_label(rep[-1].agent)}: {sanitize_text(rep[-1].decision, 200)}"
            if rep
            else ""
        )
        html(
            f'<p class="aw-ag-text">Branch taken: <b>{esc(taken[0].label or "continue")}</b> → '
            f"{esc(run.label(target))}.{esc(reason)}</p>"
        )
    else:
        html('<p class="aw-ag-text aw-muted">The router was not reached in this run.</p>')


def _walkthrough(p: Palette, run: _Run, origin: str, scope_key: str) -> None:
    section(
        "Workflow walkthrough",
        "Last recorded run · step through each stage, or inspect any node",
    )
    if not run.nodes or not run.path:
        empty_state(p, "No graph run recorded", "No graph execution is available.")
        return
    _seed_walkthrough(run, scope_key)
    ss = st.session_state
    n = len(run.path)
    c1, c2 = st.columns([3, 2], gap="medium")
    with c1:
        if n > 1:
            st.select_slider(
                "Step through the recorded run",
                options=list(range(1, n + 1)),
                format_func=lambda i: f"Step {i}",
                key="agents_step",
                on_change=_cb_step,
                help="Moves the highlight along the recorded execution order.",
            )
        else:
            html('<div class="aw-ag-sub2">Single recorded step</div>')
    with c2:
        ids = [x.node_id for x in run.nodes]
        st.selectbox(
            "Inspect a node",
            ids,
            format_func=lambda i: (
                run.label(i) + ("" if i in run.path else " (not on executed path)")
            ),
            key="agents_node",
            on_change=_cb_node,
        )
    b1, b2, b3 = st.columns([1, 1, 2], gap="small")
    b1.button(
        "‹ Previous",
        key="agents_prev",
        on_click=_cb_move,
        args=(-1,),
        disabled=ss["agents_step"] <= 1 or ss["agents_node"] not in run.path,
        width="stretch",
    )
    b2.button(
        "Next ›",
        key="agents_next",
        on_click=_cb_move,
        args=(1,),
        disabled=ss["agents_step"] >= n or ss["agents_node"] not in run.path,
        width="stretch",
    )
    replay = b3.toggle(
        "Replay recorded order",
        key="agents_replay",
        help="Animates the recorded execution order once. It replays stored data; "
        "it is not live activity.",
    )
    active = ss["agents_node"]
    with st.container(border=True):
        _graph_block(run, active, bool(replay))
        _legend(run.recorded_backend)
        if replay:
            label = "demonstration data" if origin == "demo" else "recorded data"
            st.caption(
                f"Replay of the recorded execution order for run {md(fmt_run_id(run.run_id))} "
                f"({label}). Not live activity; reduced-motion settings show the final state."
            )
    if not run.recorded_backend:
        st.caption(
            "Demonstration graph. It follows the planned design, including a report router that the "
            "current backend does not have. Recorded backend runs show the eight stages that ran."
        )
    with st.container(border=True):
        _node_panel(p, run, run.by_id[active], run.tz)
    with st.expander("Text version of the workflow"):
        rows = "".join(
            f"<tr><td>{esc(a)}</td><td>{esc(b)}</td><td>{esc(k)}</td><td>{esc(s)}</td></tr>"
            for a, b, k, s in edge_rows(run.nodes, run.edges)
        )
        order = " → ".join(run.label(i) for i in run.path)
        html(
            f'<p class="aw-ag-text">Executed order: {esc(order)}.</p>'
            '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="Workflow edges">'
            '<table class="aw-table"><thead><tr><th>From</th><th>To</th><th>Edge</th>'
            f"<th>This run</th></tr></thead><tbody>{rows}</tbody></table></div>"
        )
        node_rows = "".join(
            f"<tr><td>{esc(sanitize_text(x.label, 60))}</td><td>{esc(run.kind_label(x))}"
            f"</td><td>{esc(node_status_text(x))}</td></tr>"
            for x in run.nodes
        )
        html(
            '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="Workflow nodes">'
            '<table class="aw-table"><thead><tr><th>Node</th><th>Kind</th><th>Status</th></tr>'
            f"</thead><tbody>{node_rows}</tbody></table></div>"
        )


# --------------------------------------------------------------------------- agent status


def _status_table(activity: AgentActivity, p: Palette, tz: str, now) -> None:
    section("Agent status", "Last execution and 24-hour activity")
    if not activity.statuses:
        text = (
            "This source records stages, not per-agent totals. See Decision history below."
            if activity.events
            else "No agent has reported status."
        )
        empty_state(p, "No per-agent status", text)
        return
    rows = []
    for s in activity.statuses:
        outcome = "pending" if s.pending else s.last_outcome
        rows.append(
            f"<tr><th scope='row'>{esc(_label(s.agent))}</th>"
            f"<td>{_status_badge(p, outcome)}</td>"
            f"<td>{esc(fmt_ago(s.last_run_at, now))}"
            f"<span class='aw-muted'> · {esc(fmt_local(s.last_run_at, tz, '%d %b %H:%M'))}</span></td>"
            f"<td class='num'>{esc(fmt_ms(s.runtime_ms))}</td>"
            f"<td class='num'>{s.calls_24h}</td>"
            f"<td class='num'>{s.failures_24h}</td></tr>"
        )
    html(
        '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="Agent status table">'
        '<table class="aw-table"><thead><tr><th>Agent</th><th>Last outcome</th><th>Last run</th>'
        '<th class="num">Runtime</th><th class="num">Calls 24h</th><th class="num">Failures 24h'
        f"</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


# --------------------------------------------------------------------------- explorer


def _events_frame(events: list[AgentEvent], tz: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Time": fmt_local(e.decided_at, tz, "%d %b %H:%M:%S"),
                "City": e.city_id,
                "Agent": _label(e.agent),
                "Decision type": sanitize_text(e.decision_type, 60),
                "Observable decision": sanitize_text(e.decision, 300),
                "Rule": sanitize_text(e.rule_id, 80),
                "Outcome": sanitize_text(e.outcome, 120),
                "Status": e.status,
                "Run ID": fmt_run_id(e.run_id),
                "Duration": fmt_ms(e.duration_ms),
            }
            for e in events
        ]
    )


def _timeline_figure(events: list[AgentEvent], p: Palette, tz: str) -> go.Figure:
    fig = go.Figure()
    order = [_label(a) for a in AGENT_LABEL]
    for status in ("completed", "skipped", "failed"):
        sel = [e for e in events if e.status == status]
        if not sel:
            continue
        ats = [e.decided_at for e in sel]
        fig.add_trace(
            go.Scatter(
                x=local_series(ats, tz),
                y=[_label(e.agent) for e in sel],
                mode="markers",
                name=status.title(),
                marker={
                    "symbol": STATUS_SYMBOL[status],
                    "size": 11,
                    "color": _status_color(p, status),
                    "line": {"width": 1.5, "color": _status_color(p, status)},
                },
                customdata=[
                    [
                        h,
                        sanitize_text(e.decision, 120),
                        sanitize_text(e.rule_id, 60),
                        sanitize_text(e.outcome, 80),
                    ]
                    for h, e in zip(local_hover(ats, tz), sel, strict=True)
                ],
                hovertemplate=(
                    "%{customdata[0]}<br>%{y} · " + status + "<br>Decision: %{customdata[1]}"
                    "<br>Rule: %{customdata[2]}<br>Outcome: %{customdata[3]}<extra></extra>"
                ),
            )
        )
    apply_theme(fig, p, height=CHART_HEIGHT["compact"])
    fig.update_layout(
        hovermode="closest",
        legend={"orientation": "h", "x": 0, "y": 1.04, "yanchor": "bottom"},
    )
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], title_text="Agent")
    fig.update_xaxes(title_text=f"Decision time ({tz})")
    times = local_series([e.decided_at for e in events], tz)
    if times and max(times) - min(times) < timedelta(seconds=10):
        # One short run would otherwise get fractions of a millisecond as axis labels.
        fig.update_xaxes(
            range=[min(times) - timedelta(seconds=30), max(times) + timedelta(seconds=30)],
            tickformat="%H:%M:%S",
        )
    return fig


def _explorer(
    activity: AgentActivity, p: Palette, scope_tz: str, city_label: str, scope_name: str
) -> None:
    section("Decision history", "Observable decisions only · no prompts or reasoning")
    events = activity.events
    if not events:
        empty_state(p, "No agent events", "No decisions were recorded for this scope.")
        return
    tzinfo = zone(scope_tz)
    local_dates = sorted({e.decided_at.astimezone(tzinfo).date() for e in events})
    lo, hi = local_dates[0], local_dates[-1]
    agent_opts = [
        a for a in AGENT_LABEL if any(getattr(e.agent, "value", e.agent) == a for e in events)
    ]
    type_opts = sorted({e.decision_type for e in events})
    scope_key = f"{scope_name}|{city_label}"
    reseed = st.session_state.get("agents_scope") != scope_key
    st.session_state["agents_scope"] = scope_key
    for key, opts in (
        ("agents_f_agent", [ALL, *agent_opts]),
        ("agents_f_status", [ALL, "completed", "skipped", "failed"]),
        ("agents_f_type", [ALL, *type_opts]),
    ):
        if reseed or st.session_state.get(key) not in opts:
            st.session_state[key] = ALL
    cur_dates = st.session_state.get("agents_dates")
    if (
        reseed
        or not isinstance(cur_dates, tuple | list)
        or not cur_dates
        or any(d < lo or d > hi for d in cur_dates)
    ):
        st.session_state["agents_dates"] = (lo, hi)

    f1, f2 = st.columns([1, 2], gap="medium")
    sel_agent = f1.selectbox(
        "Agent",
        [ALL, *agent_opts],
        format_func=lambda a: "All agents" if a == ALL else _label(a),
        key="agents_f_agent",
    )
    sel_status = f2.segmented_control(
        "Status",
        [ALL, "completed", "skipped", "failed"],
        format_func=lambda s: "All" if s == ALL else s.title(),
        key="agents_f_status",
        selection_mode="single",
    )
    with st.expander("More filters"):
        m1, m2 = st.columns(2)
        sel_type = m1.selectbox(
            "Decision type",
            [ALL, *type_opts],
            format_func=lambda t: "All types" if t == ALL else t.replace("_", " "),
            key="agents_f_type",
        )
        dates = m2.date_input(
            f"Date range ({scope_name})", min_value=lo, max_value=hi, key="agents_dates"
        )
    if isinstance(dates, tuple | list):
        start, end = (dates[0], dates[-1]) if dates else (lo, hi)
    else:
        start = end = dates
    sel_status = sel_status or ALL
    picked = [
        e
        for e in events
        if (sel_agent == ALL or getattr(e.agent, "value", e.agent) == sel_agent)
        and (sel_status == ALL or e.status == sel_status)
        and (sel_type == ALL or e.decision_type == sel_type)
        and start <= e.decided_at.astimezone(tzinfo).date() <= end
    ]
    picked.sort(key=lambda e: e.decided_at, reverse=True)
    counts = Counter(e.status for e in picked)
    st.caption(
        f"{len(picked)} of {len(events)} decisions · {counts.get('completed', 0)} completed · "
        f"{counts.get('skipped', 0)} skipped · {counts.get('failed', 0)} failed · "
        f"times in {md(city_label)} ({utc_offset_label(events[0].decided_at, scope_tz)})"
    )
    if not picked:
        empty_state(
            p,
            "No decisions match the filters",
            "Widen the filters to see events.",
            icon_name="filter_alt_off",
        )
        return
    with st.container(border=True):
        charts.render(_timeline_figure(picked, p, scope_tz), key="agents_timeline")
    st.caption(
        "Each marker is one recorded decision: filled circle = completed, open diamond = "
        "skipped, cross = failed. Decisions recorded at the same moment overlap. The table below "
        "has the same data as text."
    )
    frame = _events_frame(picked, scope_tz)
    if scope_name != "UTC" and city_label != "All cities":
        frame = frame.drop(columns=["City"])
    with st.expander(f"Decision log table ({len(frame)} rows)"):
        st.dataframe(
            frame,
            hide_index=True,
            width="stretch",
            height=min(420, 38 + 35 * len(frame)),
            column_config={"Observable decision": st.column_config.TextColumn(width="large")},
            key="agents_table",
        )


# --------------------------------------------------------------------------- LLM


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))]


def _llm_section(calls: list[LlmCall], p: Palette, tz: str) -> None:
    section("LLM observability", "Operational metadata only · the LLM is optional")
    if not calls:
        empty_state(
            p,
            "No LLM calls recorded",
            "Reports use the deterministic fallback when the LLM is disabled or not called.",
            icon_name="smart_toy",
        )
        return
    n = len(calls)
    ok = sum(c.status == "success" for c in calls)
    fb = sum(c.status == "fallback" for c in calls)
    failed = sum(c.status == "failed" for c in calls)
    # Fallback is a per-report outcome: a run used deterministic wording only when its
    # final LLM attempt did not succeed (a retried call that then succeeded did not).
    final: dict[str, LlmCall] = {}
    for c in sorted(calls, key=lambda c: c.called_at):
        final[c.run_id] = c
    reports = len(final)
    final_fallback = sum(c.status == "fallback" for c in final.values())
    lat = [c.latency_ms for c in calls if c.latency_ms is not None]
    prompt = [c.prompt_tokens for c in calls if c.prompt_tokens is not None]
    completion = [c.completion_tokens for c in calls if c.completion_tokens is not None]
    measured = sum(c.prompt_tokens is not None and c.completion_tokens is not None for c in calls)
    token_counts = [
        f"{label} {sum(values):,} ({len(values)} recorded)"
        for label, values in (("prompt", prompt), ("completion", completion))
        if values
    ]
    models = sorted({sanitize_text(f"{c.provider}/{c.model}", 80) for c in calls})
    stat_strip(
        [
            ("Requests", esc(str(n)), f"across {reports} report{'s' if reports != 1 else ''}"),
            ("Success rate", esc(fmt_pct(100 * ok / n)), f"{ok} of {n} attempts"),
            (
                "Final fallback status",
                esc(fmt_pct(100 * final_fallback / reports)),
                f"{final_fallback} of {reports} recorded runs",
            ),
            (
                "Median latency",
                esc(fmt_ms(statistics.median(lat)) if lat else MISSING),
                f"p95 {esc(fmt_ms(_p95(lat)))}",
            ),
        ]
    )
    st.caption(
        "This counts runs whose final attempt recorded fallback. Failed attempts and report "
        "publication are separate outcomes."
    )
    callout(
        p,
        "A failed LLM call never blocks a report. The LLM only picks a report style; if it "
        "fails or its answer is rejected, the report is published with deterministic wording "
        "and the facts are unchanged.",
        tone="info",
        icon_name="rule_settings",
        title="What this means",
    )
    with st.expander("Technical details: latency, tokens and error codes"):
        stat_strip(
            [
                ("API failures", esc(str(failed)), "provider errors per attempt"),
                ("Validation fallbacks", esc(str(fb)), "candidates rejected by validation"),
                (
                    "Measured token counts",
                    f"Both fields: {measured}/{n}" if token_counts else esc(MISSING),
                    " · ".join(token_counts) or "Token counts were not reported.",
                ),
                ("Model", safe(", ".join(models), 80), None),
            ]
        )
        _llm_charts(calls, p, tz)
    st.caption(
        "No prompts, responses, private reasoning or chain-of-thought are displayed or stored "
        "here. Only operational metadata (provider, model, latency, tokens, status)."
    )


def _llm_charts(calls: list[LlmCall], p: Palette, tz: str) -> None:
    ordered = sorted(calls, key=lambda c: c.called_at)
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for status in ("success", "fallback", "failed"):
            sel = [c for c in ordered if c.status == status and c.latency_ms is not None]
            if not sel:
                continue
            ats = [c.called_at for c in sel]
            fig.add_trace(
                go.Scatter(
                    x=local_series(ats, tz),
                    y=[c.latency_ms for c in sel],
                    mode="markers",
                    name=status.title(),
                    marker={
                        "color": _status_color(p, status),
                        "size": 9,
                        "symbol": {"success": "circle", "fallback": "diamond", "failed": "x"}[
                            status
                        ],
                    },
                    customdata=local_hover(ats, tz),
                    hovertemplate="%{customdata}<br>%{y:.0f} ms · " + status + "<extra></extra>",
                )
            )
        apply_theme(fig, p, height=CHART_HEIGHT["compact"])
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title_text=f"Call time ({tz})")
        fig.update_yaxes(title_text="Latency (ms)")
        st.caption("Latency over time")
        charts.render(fig, key="agents_llm_latency")
    with right:
        tok = [c for c in ordered if c.prompt_tokens is not None or c.completion_tokens is not None]
        st.caption("Token usage per call")
        if not tok:
            empty_state(p, "No token data", "Token counts were not recorded.")
        else:
            ats = [c.called_at for c in tok]
            x = [fmt_local(a, tz, "%d %b %H:%M:%S") for a in ats]
            hov = local_hover(ats, tz)
            fig = go.Figure()
            for name, vals, color in (
                ("Prompt tokens", [c.prompt_tokens for c in tok], p.accent),
                ("Completion tokens", [c.completion_tokens for c in tok], p.accent_2),
            ):
                fig.add_trace(
                    go.Bar(
                        x=x,
                        y=vals,
                        name=name,
                        marker_color=color,
                        customdata=hov,
                        hovertemplate="%{customdata}<br>%{y:,} tokens<extra>" + name + "</extra>",
                    )
                )
            apply_theme(fig, p, height=CHART_HEIGHT["compact"])
            fig.update_layout(barmode="stack", hovermode="closest")
            fig.update_xaxes(
                title_text=f"Call time ({tz})",
                type="category",
                categoryorder="array",
                categoryarray=x,
                tickangle=-45,
            )
            fig.update_yaxes(title_text="Tokens")
            charts.render(fig, key="agents_llm_tokens")
    codes = Counter(sanitize_text(c.safe_error_code, 40) for c in calls if c.safe_error_code)
    st.caption("Failure and fallback codes")
    if not codes:
        empty_state(
            p,
            "No error codes",
            "No failed or fallback call reported a code.",
            icon_name="task_alt",
            tone="success",
        )
        return
    rows = "".join(
        f"<tr><td>{esc(code)}</td><td class='num'>{count}</td>"
        f"<td class='aw-muted'>{esc(CODE_EXPLAIN.get(code, 'Safe error code reported by the service.'))}</td></tr>"
        for code, count in codes.most_common()
    )
    html(
        '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="LLM error codes">'
        '<table class="aw-table"><thead><tr><th>Error code</th>'
        f'<th class="num">Calls</th><th>Meaning</th></tr></thead><tbody>{rows}</tbody></table></div>'
    )


# --------------------------------------------------------------------------- design reference


def _design_reference(p: Palette, *, demo: bool) -> None:
    with st.expander("How the workflow is designed (per backend design)"):
        rows = "".join(
            f"<tr><th scope='row'>{esc(d.title)}</th><td>{esc(d.responsibility)}</td></tr>"
            for d in (NODE_DOCS if demo else STAGE_DOCS).values()
        )
        html(
            '<div class="aw-table-wrap" tabindex="0" role="region" aria-label="Workflow design">'
            '<table class="aw-table"><thead><tr><th>Node</th>'
            f"<th>Responsibility</th></tr></thead><tbody>{rows}</tbody></table></div>"
        )
        st.caption("Documentation, not run data. Source: docs/AGENT_DESIGN.md.")


# --------------------------------------------------------------------------- page


def render() -> None:
    ctx = view_context()
    p = ctx.palette
    cities = ctx.service.list_cities()
    if not cities:
        empty_state(p, "No cities available", "No registered cities to show activity for.")
        return
    names = {c.city_id: f"{c.name}, {c.country_code}" for c in cities}
    tz_by_city = {c.city_id: c.timezone for c in cities}
    options = ["All cities", *names]
    default = ctx.city_id if ctx.city_id in names else "All cities"
    if st.session_state.get("agents_city_for") != ctx.city_id:
        st.session_state["agents_city"] = default
        st.session_state["agents_city_for"] = ctx.city_id
    if st.session_state.get("agents_city") not in options:
        st.session_state["agents_city"] = default
    choice = st.selectbox(
        "City scope",
        options,
        format_func=lambda v: v if v == "All cities" else names[v],
        key="agents_city",
    )
    city_id = None if choice == "All cities" else choice
    activity = ctx.service.get_agent_activity(city_id)
    if not guard(p, activity.availability, subject="Agent activity"):
        if activity.availability.state == "not_initialized" or ctx.service.mode == "live":
            _design_reference(p, demo=ctx.service.mode == "demo")
        return
    scope_tz = tz_by_city.get(city_id or "", "UTC")
    city_label = "All cities" if city_id is None else names[city_id]
    scope_name = "UTC" if city_id is None else scope_tz
    run = _Run(activity, tz_by_city, names)
    origin = "private_telemetry" if activity.origin == "unavailable" else activity.origin
    html(
        '<div class="aw-card-sub">Scope: '
        f"<b>{safe(city_label)}</b> · {origin_badge(p, origin)} · last run "
        f'<span style="font-family:var(--aw-font-mono)">'
        f"{esc(fmt_run_id(activity.last_run_id))}</span>"
        "</div>"
    )
    if run.nodes and run.path:
        failed = any(n.status == "failed" and n.kind == "agent" for n in run.nodes)
        summary_panel(
            p,
            _summary_lines(run),
            title="What happened in the last run",
            provenance="Derived from the recorded run",
            tone="critical" if failed else "accent",
        )
    _walkthrough(p, run, origin, f"{scope_name}|{city_label}")
    _status_table(activity, p, scope_tz, ctx.now)
    _explorer(activity, p, scope_tz, city_label, scope_name)
    _llm_section(activity.llm_calls, p, scope_tz)


if __name__ == "__main__":
    render()
