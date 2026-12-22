"""Agent workflow visualisation: pure SVG generation and static agent documentation.

The graph is drawn from the service contract (``GraphNode`` / ``GraphEdge``): node status,
stage duration, conditional edge labels and taken / not-taken / not-reached edge state all
come from the recorded run. Nothing here invents execution state. Status is encoded by
shape + border style + icon glyph + text, never colour alone. Interaction (step, node
selection) is handled with native Streamlit widgets by the view.

``NODE_DOCS`` and ``STAGE_DOCS`` are *documentation*, not run data: responsibilities, inputs and outputs are
written from ``docs/AGENT_DESIGN.md`` and ``src/agentweather/agents`` and are always shown
under a "Per backend design" label.
"""

# ruff: noqa: E501  (inline SVG markup strings)
from __future__ import annotations

import textwrap
from dataclasses import dataclass

from dashboard.services.contracts import GraphEdge, GraphNode
from dashboard.utils.formatting import esc, fmt_ms, sanitize_text

STATUS_GLYPH = {
    "completed": ("✓", "Completed"),
    "skipped": ("↷", "Skipped"),
    "failed": ("✕", "Failed"),
    "pending": ("…", "Pending"),
    "idle": ("○", "Not run"),
}
EDGE_STATE_TEXT = {"taken": "taken", "skipped": "not taken", "unreached": "not reached"}


@dataclass(frozen=True)
class NodeDoc:
    title: str
    responsibility: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    note: str | None = None


# Per backend design (docs/AGENT_DESIGN.md, src/agentweather/agents/workflow.py).
NODE_DOCS: dict[str, NodeDoc] = {
    "start": NodeDoc(
        "Run entry",
        "A run request enters the graph for one city. The request is validated before any "
        "agent acts, and every run has isolated state and a unique execution ID.",
        ("City ID and run mode (live or historical replay)",),
        ("Validated run context passed to the Forecast agent",),
    ),
    "forecast": NodeDoc(
        "Forecast agent",
        "Owns request supervision, data acquisition, quality checks, scoring and "
        "verification. Produces the 24-hour outlook for the eight forecast outputs.",
        (
            "City scope and trusted coordinates / timezone",
            "Provider observations that passed freshness and bounds checks",
            "Champion model for each city and output",
        ),
        ("Verified 24-horizon forecast for 8 outputs", "Safe issue codes when a stage fails"),
        "Operational model promotion is gated in the current backend; the recorded decision "
        "below is what the service reported for this run.",
    ),
    "alert": NodeDoc(
        "Alert agent",
        "Screens current evidence against the project alert thresholds. Provider outlook "
        "points produce no screening flags and provider estimates are capped at advisory "
        "severity. Suppressing repeats of the same alert across runs is planned, not implemented.",
        ("Accepted current observations", "Alert rules (configs/alert_rules.yaml)"),
        ("Risk flags with value, threshold, source and expiry", "Emit or suppress decision"),
    ),
    "route": NodeDoc(
        "Conditional router",
        "Target design (PRD F07), not in the current backend graph. It would decide whether the "
        "Weather report agent runs or is bypassed on the way to the Drift agent.",
        ("Daily-report trigger", "Whether an alert is new or escalated"),
        ("One branch: yes → Weather report agent, no → Drift agent",),
        "The current backend runs Alert, then Drift, then Report, and always writes a report. Its "
        "only branches are live, historical replay and unavailable.",
    ),
    "weather_report": NodeDoc(
        "Weather report agent",
        "Renders validated facts into a versioned, non-official report. Wording is "
        "deterministic by default. When the optional Groq call is enabled it may only choose "
        "a fixed style ID (plain or brief); it receives no provider data and has no tools.",
        ("Validated observations, outlook and risk flags", "Freshness of each source"),
        ("Report with headline, facts and wording mode (deterministic or LLM style)",),
        "If the LLM call fails or its answer is rejected, the report is still published with "
        "deterministic wording.",
    ),
    "drift": NodeDoc(
        "Drift agent",
        "Checks whether input or error distributions have moved. With no eligible operational "
        "forecast / outcome pairs it records a skipped decision, which is what the current "
        "backend always does. Retraining requests are policy intent and are blocked today.",
        ("Matured forecast and actual pairs", "Drift policy (configs/drift.yaml)"),
        ("Drift decision: stable, retrain requested or skipped",),
    ),
    "end": NodeDoc(
        "Run exit",
        "The run is closed and its trace and decisions are recorded for observability.",
        ("Decisions from every stage that ran",),
        ("Run record: stage outcomes, durations and issue codes",),
    ),
}


# The stages the backend graph actually runs (src/agentweather/agents/workflow.py). Used for
# recorded backend runs; NODE_DOCS above describes the demonstration graph.
STAGE_DOCS: dict[str, NodeDoc] = {
    "supervisor": NodeDoc(
        "Supervisor",
        "Checks the request and resolves the city, then picks the route: live request, "
        "historical replay, or straight to the report when the city cannot be resolved.",
        ("City ID, request time and mode",),
        ("Trusted city, coordinates and timezone", "Chosen route"),
    ),
    "acquire": NodeDoc(
        "Acquire",
        "Calls the approved provider adapters for the city. A provider failure is recorded and "
        "the run continues with whatever was returned.",
        ("Approved source adapters", "Trusted city"),
        ("Provider samples", "Safe issue code for each failed source"),
        "This stage is recorded as failed when no source is approved for the run.",
    ),
    "quality": NodeDoc(
        "Quality",
        "Keeps only samples with the right city, source, units, bounds and freshness. "
        "Conflicting or invalid samples are rejected, never repaired.",
        ("Provider samples",),
        ("Accepted observations and provider outlook points", "Rejected-sample issue codes"),
    ),
    "forecast": NodeDoc(
        "Forecast",
        "On a live request it is always skipped, because no model has been promoted for "
        "operational use. On a historical replay it runs the archived experimental model.",
        ("Request mode", "Archived model (replay only)"),
        ("Skipped decision, or an experimental 24-hour replay",),
    ),
    "verify": NodeDoc(
        "Verify",
        "Checks an experimental replay for the exact city, origin, timezone and 24 hourly "
        "points. On a live request it records that there was no forecast to check.",
        ("Experimental replay, when there is one",),
        ("Verified replay, a rejection, or nothing to verify",),
    ),
    "alert": NodeDoc(
        "Alert screening",
        "Compares accepted current observations with the project thresholds. Provider outlook "
        "points raise no flags. Nothing is sent to anyone.",
        ("Accepted current observations", "Thresholds (configs/alert_rules.yaml)"),
        ("Non-official risk flags with source, threshold and expiry",),
        "A completed stage with no accepted observations is not an all-clear.",
    ),
    "drift": NodeDoc(
        "Drift gate",
        "Always records a skipped decision today, because there are no operational forecasts "
        "with matching outcomes to compare.",
        ("Matured operational forecast and outcome pairs (none exist yet)",),
        ("Skipped decision",),
    ),
    "report": NodeDoc(
        "Report",
        "Writes the versioned, non-official report from the facts that are still fresh. The "
        "facts use fixed wording. An optional Groq call may only choose between two styles.",
        ("Fresh observations, outlook, risk flags and any verified replay",),
        ("Report status, headline and facts",),
        "If the optional call fails or its answer is rejected, the fixed wording is used.",
    ),
}


def node_doc(node_id: str, *, recorded_backend: bool) -> NodeDoc | None:
    """Documentation that matches the graph on screen: backend stages or demonstration nodes."""
    return (STAGE_DOCS if recorded_backend else NODE_DOCS).get(node_id)


def edge_state(e: GraphEdge) -> str:
    return "taken" if e.taken is True else "skipped" if e.taken is False else "unreached"


def execution_path(nodes: list[GraphNode], edges: list[GraphEdge]) -> list[str]:
    """Node IDs in recorded execution order: follow taken edges from the entry node."""
    ids = [n.node_id for n in nodes]
    if not ids:
        return []
    targets = {e.target for e in edges}
    start = next((i for i in ids if i not in targets), ids[0])
    path, seen = [start], {start}
    while True:
        nxt = next((e.target for e in edges if e.source == path[-1] and e.taken is True), None)
        if nxt is None or nxt in seen or nxt not in ids:
            break
        path.append(nxt)
        seen.add(nxt)
    return path


# ------------------------------------------------------------------------------- layout

_FIXED: dict[str, tuple[int, int]] = {  # (column along the flow, lane across it)
    "start": (0, 0),
    "forecast": (1, 0),
    "alert": (2, 0),
    "route": (3, 0),
    "weather_report": (4, 1),
    "drift": (5, 0),
    "end": (6, 0),
}


def _grid(nodes: list[GraphNode], edges: list[GraphEdge]) -> dict[str, tuple[int, int]]:
    ids = [n.node_id for n in nodes]
    if set(ids) <= set(_FIXED):
        return {i: _FIXED[i] for i in ids}
    depth = dict.fromkeys(ids, 0)
    for _ in range(len(ids)):
        for e in edges:
            if e.source in depth and e.target in depth and depth[e.target] <= depth[e.source]:
                depth[e.target] = depth[e.source] + 1
    lane_of: dict[int, int] = {}
    out: dict[str, tuple[int, int]] = {}
    for i in ids:
        lane = lane_of.get(depth[i], 0)
        lane_of[depth[i]] = lane + 1
        out[i] = (depth[i], lane)
    return out


def _size(kind: str, vertical: bool) -> tuple[int, int]:
    if kind == "terminal":
        return (112, 52) if vertical else (84, 54)
    if kind == "router":
        return (170, 78) if vertical else (152, 78)
    return (160, 76) if vertical else (130, 76)


def _rounded(points: list[tuple[float, float]], r: float = 10.0) -> str:
    """SVG path through ``points`` (orthogonal) with rounded corners."""
    if len(points) < 3:
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
    d = [f"M{points[0][0]:.1f},{points[0][1]:.1f}"]
    for i in range(1, len(points) - 1):
        (x0, y0), (x1, y1), (x2, y2) = points[i - 1], points[i], points[i + 1]
        l1 = abs(x1 - x0) + abs(y1 - y0)
        l2 = abs(x2 - x1) + abs(y2 - y1)
        rr = min(r, l1 / 2, l2 / 2)
        ax = x1 - (x1 - x0) / (l1 or 1) * rr
        ay = y1 - (y1 - y0) / (l1 or 1) * rr
        bx = x1 + (x2 - x1) / (l2 or 1) * rr
        by = y1 + (y2 - y1) / (l2 or 1) * rr
        d.append(f"L{ax:.1f},{ay:.1f} Q{x1:.1f},{y1:.1f} {bx:.1f},{by:.1f}")
    d.append(f"L{points[-1][0]:.1f},{points[-1][1]:.1f}")
    return " ".join(d)


def _hexagon(x: float, y: float, w: float, h: float, inset: float) -> str:
    o, cy = 16 + inset, y + h / 2
    pts = (
        (x + o, y - inset),
        (x + w - o, y - inset),
        (x + w + inset, cy),
        (x + w - o, y + h + inset),
        (x + o, y + h + inset),
        (x - inset, cy),
    )
    return " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)


def _wrap(text: str, width: int, lines: int = 2) -> list[str]:
    parts = textwrap.wrap(sanitize_text(text, 60).replace("/", "/ "), width=width) or [""]
    if len(parts) > lines:
        parts = [*parts[: lines - 1], parts[lines - 1][: width - 1] + "…"]
    return parts


def node_status_text(n: GraphNode) -> str:
    glyph, word = STATUS_GLYPH.get(n.status, ("○", n.status.title()))
    dur = f" · {fmt_ms(n.duration_ms)}" if n.duration_ms is not None else ""
    return f"{glyph} {word}{dur}"


def graph_svg(
    nodes: list[GraphNode],
    edges: list[GraphEdge],
    path: list[str],
    active: str | None,
    *,
    vertical: bool = False,
    replay: bool = False,
) -> str:
    """Single-line SVG markup (no blank lines, so Markdown keeps it as one HTML block)."""
    grid = _grid(nodes, edges)
    by_id = {n.node_id: n for n in nodes}
    max_lane = max((g[1] for g in grid.values()), default=0)
    max_col = max((g[0] for g in grid.values()), default=0)
    step = {nid: i + 1 for i, nid in enumerate(path)}

    # Abstract coordinates: F along the flow, L across it (lane). Map to screen at the end.
    flow_gap, lane_gap = (148, 112) if not vertical else (106, 176)
    f0, l0 = (72, 58) if not vertical else (46, 92)
    centre: dict[str, tuple[float, float]] = {}
    half: dict[str, tuple[float, float]] = {}
    for nid, (col, lane) in grid.items():
        w, h = _size(by_id[nid].kind, vertical)
        hf, hl = (h / 2, w / 2) if vertical else (w / 2, h / 2)
        half[nid] = (hf, hl)
        lane_pos = l0 + lane * lane_gap if vertical else l0 + (max_lane - lane) * lane_gap
        centre[nid] = (f0 + col * flow_gap, lane_pos)

    def scr(f: float, ln: float) -> tuple[float, float]:
        return (ln, f) if vertical else (f, ln)

    max_hf = max((hf for hf, _ in half.values()), default=40)
    max_hl = max((hl for _, hl in half.values()), default=40)
    total_f = f0 + max_col * flow_gap + max_hf + 14
    total_l = l0 + max_lane * lane_gap + max_hl + 14
    width, height = (total_l, total_f) if vertical else (total_f, total_l)
    vid = "v" if vertical else "h"

    parts: list[str] = [
        f'<svg class="aw-ag-svg" viewBox="0 0 {width:.0f} {height:.0f}" role="img" '
        f'aria-label="{esc(_aria(nodes, edges, path))}" preserveAspectRatio="xMidYMid meet">'
    ]
    parts.append(
        "<defs>"
        + "".join(
            f'<marker id="aw-ag-arrow-{vid}-{state}" class="aw-ag-arrowhead aw-ag-e-{state}" '
            'viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" '
            'orient="auto" markerUnits="userSpaceOnUse">'
            '<path d="M0,0 L10,5 L0,10 z"/></marker>'
            for state in ("taken", "skipped", "unreached")
        )
        + "</defs>"
    )

    # ---- edges (drawn first so nodes sit on top)
    labels: list[str] = []
    for e in edges:
        if e.source not in centre or e.target not in centre:
            continue
        (f1, l1), (f2, l2) = centre[e.source], centre[e.target]
        (hf1, hl1), (hf2, hl2) = half[e.source], half[e.target]
        state = edge_state(e)
        pts: list[tuple[float, float]]
        first_along_flow = True
        if abs(l2 - l1) < 1:
            pts = [scr(f1 + hf1, l1), scr(f2 - hf2, l2)]
        elif (l2 > l1) == vertical:  # target lane lies further "up" (H) / "right" (V)
            sgn = 1 if l2 > l1 else -1
            pts = [scr(f1, l1 + sgn * hl1), scr(f1, l2), scr(f2 - hf2, l2)]
            first_along_flow = False
        else:
            sgn = 1 if l2 > l1 else -1
            pts = [scr(f1 + hf1, l1), scr(f2, l1), scr(f2, l2 - sgn * hl2)]
        d = _rounded(pts)
        in_path = e.taken is True
        delay = ""
        if replay and in_path and e.target in step:
            delay = f' style="--aw-ag-d:{(step[e.target] - 1) * 0.7 - 0.35:.2f}s"'
        parts.append(
            f'<path class="aw-ag-edge aw-ag-e-{state}{" aw-ag-replay-item" if delay else ""}" '
            f'd="{d}" fill="none" marker-end="url(#aw-ag-arrow-{vid}-{state})"{delay}>'
            f"<title>{esc(_edge_title(e, by_id))}</title></path>"
        )
        if e.label:
            text = f"{sanitize_text(e.label, 16)} · {EDGE_STATE_TEXT[state]}"
            pw = 7.0 * len(text) * 0.86 + 16
            ax, ay = pts[0]
            bx, by = pts[1]
            mx, my = (ax + bx) / 2, (ay + by) / 2
            if not first_along_flow:
                if vertical:
                    my -= 15
                else:
                    mx -= pw / 2 + 7
            labels.append(
                f'<g class="aw-ag-elabel aw-ag-e-{state}">'
                f'<rect x="{mx - pw / 2:.1f}" y="{my - 9:.1f}" width="{pw:.1f}" height="18" rx="9"/>'
                f'<text x="{mx:.1f}" y="{my + 4:.1f}" text-anchor="middle">{esc(text)}</text></g>'
            )
    parts.extend(labels)

    # ---- nodes
    for n in nodes:
        if n.node_id not in centre:
            continue
        f, ln = centre[n.node_id]
        cx, cy = scr(f, ln)
        w, h = _size(n.kind, vertical)
        x, y = cx - w / 2, cy - h / 2
        glyph_status = n.status if n.status in STATUS_GLYPH else "idle"
        is_active = n.node_id == active
        on_path = n.node_id in step
        cls = f"aw-ag-node aw-ag-s-{glyph_status} aw-ag-k-{n.kind}"
        if is_active:
            cls += " aw-ag-active"
        if not on_path:
            cls += " aw-ag-off-path"
        style = ""
        if replay and on_path:
            cls += " aw-ag-replay-item"
            style = f' style="--aw-ag-d:{(step[n.node_id] - 1) * 0.7:.2f}s"'
        if n.kind == "terminal":
            shape = f'<rect class="aw-ag-shape" x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="{h / 2:.0f}"/>'
            ring = (
                f'<rect class="aw-ag-ring" x="{x - 5:.1f}" y="{y - 5:.1f}" width="{w + 10}" '
                f'height="{h + 10}" rx="{h / 2 + 5:.0f}"/>'
            )
        elif n.kind == "router":
            shape = f'<polygon class="aw-ag-shape" points="{_hexagon(x, y, w, h, 0)}"/>'
            ring = f'<polygon class="aw-ag-ring" points="{_hexagon(x, y, w, h, 5)}"/>'
        else:
            shape = f'<rect class="aw-ag-shape" x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="10"/>'
            ring = (
                f'<rect class="aw-ag-ring" x="{x - 5:.1f}" y="{y - 5:.1f}" width="{w + 10}" '
                f'height="{h + 10}" rx="15"/>'
            )
        name_lines = (
            _wrap(n.label, (18 if n.kind == "router" else 15) if not vertical else 21)
            if n.kind != "terminal"
            else [sanitize_text(n.label, 14)]
        )
        stat = node_status_text(n)
        if n.kind == "terminal":
            ty = [cy - 3]
            sy = cy + 13
        else:
            block = len(name_lines) * 14
            first = cy - h / 2 + (h - 18 - block) / 2 + 12
            ty = [first + 14 * k for k in range(len(name_lines))]
            sy = cy + h / 2 - 11
        name_svg = "".join(
            f'<text class="aw-ag-name" x="{cx:.1f}" y="{yy:.1f}" text-anchor="middle">{esc(t)}</text>'
            for t, yy in zip(name_lines, ty, strict=True)
        )
        badge = ""
        if on_path:
            bx, by = x + 2, y + 2
            badge = (
                f'<g class="aw-ag-num"><circle cx="{bx:.1f}" cy="{by:.1f}" r="9"/>'
                f'<text x="{bx:.1f}" y="{by + 3.5:.1f}" text-anchor="middle">{step[n.node_id]}</text></g>'
            )
        title = f"{n.label}: {STATUS_GLYPH.get(n.status, ('', n.status))[1].lower()}" + (
            f", {fmt_ms(n.duration_ms)}" if n.duration_ms is not None else ""
        )
        parts.append(
            f'<g class="{cls}"{style}><title>{esc(title)}</title>{ring}{shape}{name_svg}'
            f'<text class="aw-ag-stat" x="{cx:.1f}" y="{sy:.1f}" text-anchor="middle">{esc(stat)}</text>'
            f"{badge}</g>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _edge_title(e: GraphEdge, by_id: dict[str, GraphNode]) -> str:
    src = by_id[e.source].label if e.source in by_id else e.source
    dst = by_id[e.target].label if e.target in by_id else e.target
    kind = "conditional" if e.conditional else "direct"
    cond = f" [{sanitize_text(e.label, 30)}]" if e.label else ""
    return f"{src} → {dst}{cond}: {kind}, {EDGE_STATE_TEXT[edge_state(e)]}"


def _aria(nodes: list[GraphNode], edges: list[GraphEdge], path: list[str]) -> str:
    by_id = {n.node_id: n for n in nodes}
    order = " → ".join(f"{by_id[i].label} ({by_id[i].status})" for i in path if i in by_id)
    return (
        f"Agent workflow graph with {len(nodes)} nodes and {len(edges)} edges. "
        f"Recorded execution order: {sanitize_text(order, 400)}."
    )


def edge_rows(nodes: list[GraphNode], edges: list[GraphEdge]) -> list[tuple[str, str, str, str]]:
    """(from, to, kind, state) rows: the text equivalent of the drawn graph."""
    by_id = {n.node_id: n.label for n in nodes}
    return [
        (
            sanitize_text(by_id.get(e.source, e.source), 40),
            sanitize_text(by_id.get(e.target, e.target), 40),
            ("conditional" + (f" · {sanitize_text(e.label, 20)}" if e.label else ""))
            if e.conditional
            else "direct",
            EDGE_STATE_TEXT[edge_state(e)],
        )
        for e in edges
    ]
