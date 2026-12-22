"""Agent Observability: walkthrough, node selection, failure paths, live and degraded states."""

from __future__ import annotations

import pytest

from dashboard.components.agent_graph import execution_path, graph_svg
from dashboard.services.contracts import GraphEdge, GraphNode
from tests.dashboard.conftest import DUBAI, LONDON, SYDNEY, TORONTO, goto, page_text, raw_markup

MODULE = "agent_activity"


def _open(make_app, city=LONDON, mode="demo"):
    return goto(make_app(mode, city), MODULE)


def test_page_renders_without_exception(make_app):
    at = _open(make_app)
    assert not at.exception
    text = page_text(at)
    assert "What happened in the last run" in text
    assert "Workflow walkthrough" in text
    assert "Per backend design" in raw_markup(at)


def test_walkthrough_step_changes_active_node(make_app):
    at = _open(make_app)
    assert at.select_slider(key="agents_step").value == 1
    assert at.selectbox(key="agents_node").value == "start"
    at.select_slider(key="agents_step").set_value(2).run()
    assert not at.exception
    assert at.selectbox(key="agents_node").value == "forecast"
    assert "Step 2 of" in page_text(at)


def test_next_and_previous_buttons(make_app):
    at = _open(make_app)
    at.button(key="agents_next").click().run()
    assert at.select_slider(key="agents_step").value == 2
    at.button(key="agents_prev").click().run()
    assert at.select_slider(key="agents_step").value == 1
    assert at.button(key="agents_prev").disabled


def test_native_node_selection_syncs_step(make_app):
    at = _open(make_app)
    at.selectbox(key="agents_node").set_value("weather_report").run()
    assert not at.exception
    path = at.session_state["agents_path"]
    assert at.select_slider(key="agents_step").value == path.index("weather_report") + 1
    text = page_text(at)
    assert "LLM attempts for this report" in text
    assert "Fallback" in text


def test_router_shows_branch_taken(make_app):
    at = _open(make_app)
    at.selectbox(key="agents_node").set_value("route").run()
    text = page_text(at)
    assert "Branch taken" in text
    assert "Not taken" in text or "Taken" in text


def test_failed_run_opens_on_failure_and_explains_path(make_app):
    at = _open(make_app, TORONTO)
    assert not at.exception
    assert at.selectbox(key="agents_node").value == "forecast"
    text = page_text(at)
    assert "Failure path" in text
    assert "not reached" in text.lower() or "Not reached" in text


def test_unreached_node_is_explained(make_app):
    at = _open(make_app, TORONTO)
    at.selectbox(key="agents_node").set_value("drift").run()
    assert not at.exception
    assert "Not on the executed path" in page_text(at)


def test_replay_is_labelled_as_demonstration(make_app):
    at = _open(make_app)
    at.toggle(key="agents_replay").set_value(True).run()
    assert not at.exception
    assert "demonstration data" in page_text(at)
    assert "aw-ag-replaying" in raw_markup(at)


def test_filters_work_and_no_decisions_state(make_app):
    at = _open(make_app)
    at.selectbox(key="agents_f_agent").set_value("forecast").run()
    assert not at.exception
    assert "decisions" in page_text(at)


@pytest.mark.parametrize("city", [DUBAI, SYDNEY])
def test_degraded_cities_render(make_app, city):
    at = _open(make_app, city)
    assert not at.exception


def test_live_mode_is_unavailable_without_synthetic_data(make_app, monkeypatch):
    from agentweather.dashboard_adapter import LiveDashboardDataService

    def unavailable(*_args, **_kwargs):
        raise ImportError("Backend import unavailable")

    monkeypatch.setattr(LiveDashboardDataService, "from_settings", unavailable)
    at = _open(make_app, None, mode="live")
    assert not at.exception
    text = page_text(at)
    assert "no cities available" in text.lower() or "unavailable" in text.lower()
    assert "agrun-" not in text
    assert "Workflow walkthrough" not in text


def test_no_secrets_or_prompts_rendered(make_app):
    text = raw_markup(_open(make_app)).lower()
    assert "api_key" not in text and "bearer" not in text


def test_graph_svg_encodes_state_without_colour_alone():
    nodes = [
        GraphNode(node_id="a", label="A", kind="terminal", status="completed"),
        GraphNode(node_id="b", label="B", kind="agent", status="failed", duration_ms=1200),
        GraphNode(node_id="c", label="C", kind="router", status="idle"),
    ]
    edges = [
        GraphEdge(source="a", target="b", taken=True),
        GraphEdge(source="b", target="c", label="yes", conditional=True),
    ]
    path = execution_path(nodes, edges)
    assert path == ["a", "b"]
    svg = graph_svg(nodes, edges, path, "b")
    assert "✕ Failed · 1.2 s" in svg and "not reached" in svg and "aw-ag-active" in svg
    assert "\n\n" not in svg
    assert "<script" not in svg
