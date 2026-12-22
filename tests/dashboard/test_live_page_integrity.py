"""Offline regression checks for live-page data attribution and isolation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from dashboard.components import city_selector
from dashboard.services.contracts import (
    AgentActivity,
    AgentEvent,
    Availability,
    CitySearchResult,
    ForecastBundle,
    GraphNode,
    LlmCall,
    Output,
    OutputSeries,
    SeriesPoint,
    WeatherReport,
)
from dashboard.theme.tokens import palette
from dashboard.views import agent_activity, global_locations, weather_report

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_search_memo_is_bounded_and_service_session_scoped(monkeypatch):
    class Search:
        def __init__(self):
            self.calls = 0

        def search_cities(self, query, country):
            self.calls += 1
            return CitySearchResult(query=query, candidates=[], message=country)

    first, second = Search(), Search()
    monkeypatch.setattr(city_selector.st, "session_state", {})
    assert city_selector._cached_search(first, "London", "GB", 0).message == "GB"
    city_selector._cached_search(first, "london", "GB", 1)
    assert first.calls == 1
    city_selector._cached_search(first, "London", "CA", 2)
    city_selector._cached_search(first, "London", "GB", city_selector.SEARCH_TTL_S)
    assert first.calls == 3
    city_selector._cached_search(second, "London", "GB", city_selector.SEARCH_TTL_S)
    assert second.calls == 1
    for i in range(city_selector.MAX_MEMO + 1):
        city_selector._cached_search(second, str(i), None, city_selector.SEARCH_TTL_S)
    assert len(city_selector.st.session_state[city_selector.SEARCH_MEMO_KEY][1]) == (
        city_selector.MAX_MEMO
    )
    monkeypatch.setattr(city_selector.st, "session_state", {})
    city_selector._cached_search(first, "London", "GB", 1)
    assert first.calls == 4


def test_provider_comparison_uses_valid_time_and_native_unit(monkeypatch):
    from contextlib import nullcontext

    cities = [
        SimpleNamespace(city_id="lahore", name="Lahore", timezone="Asia/Karachi"),
        SimpleNamespace(city_id="london", name="London", timezone="Europe/London"),
    ]
    points = [SeriesPoint(at=NOW + timedelta(hours=h), value=1) for h in (3, 6)]
    outside = [SeriesPoint(at=NOW + timedelta(hours=h), value=99) for h in (-3, 0, 27)]

    def forecast(city_id):
        return ForecastBundle(
            city_id=city_id,
            origin="provider_forecast",
            provider="OpenWeather",
            availability=Availability(state="partial"),
            series={
                Output.PRECIPITATION: OutputSeries(
                    output=Output.PRECIPITATION, unit="mm / 3 h", forecast=outside + points
                )
            },
        )

    figures = []
    monkeypatch.setattr(global_locations.st, "segmented_control", lambda *a, **kw: "Precipitation")
    monkeypatch.setattr(global_locations.st, "container", lambda **kw: nullcontext())
    monkeypatch.setattr(global_locations.st, "caption", lambda *a, **kw: None)
    monkeypatch.setattr(global_locations, "render_chart", lambda chart, **kw: figures.append(chart))
    ctx = SimpleNamespace(
        palette=palette("dark"),
        now=NOW,
        service=SimpleNamespace(mode="live", get_forecast=forecast),
    )
    global_locations._compare_chart(ctx, cities)
    chart = figures[0]
    assert list(chart.data[0].x) == [point.at for point in points]
    assert "UTC+05:00" in chart.data[0].customdata[0]
    assert "mm / 3 h" in chart.layout.yaxis.title.text
    filtered = weather_report._report_forecast(forecast("lahore"), NOW, demo=False)
    assert filtered.series[Output.PRECIPITATION].forecast == points


def test_missing_private_screening_does_not_imply_safe_conditions(monkeypatch):
    states = []
    monkeypatch.setattr(weather_report, "html", lambda *args: None)
    monkeypatch.setattr(
        weather_report, "empty_state", lambda *args, **kwargs: states.append((args, kwargs))
    )
    weather_report._risk(
        palette("dark"),
        WeatherReport(city_id="lahore", availability=Availability(state="partial")),
        [],
        "Asia/Karachi",
        NOW,
        demo=False,
    )
    arguments, options = states[0]
    assert "official local advisories" in arguments[-1]
    assert options["tone"] == "neutral"


def test_private_agent_stage_uses_stage_identity_and_preserves_partial_outcome():
    node = GraphNode(node_id="quality", label="Quality", kind="agent", status="completed")
    stage = AgentEvent(
        decided_at=NOW,
        run_id="review",
        city_id="lahore",
        agent="forecast",
        decision_type="quality",
        rule_id="partial",
        decision="Partial inputs",
        outcome="partial",
        status="completed",
    )
    other = stage.model_copy(update={"decision_type": "forecast", "outcome": "completed"})
    run = agent_activity._Run(
        AgentActivity(
            availability=Availability(state="partial"),
            origin="unavailable",
            last_run_id="review",
            graph_nodes=[node],
            events=[stage, other],
        ),
        {},
        {},
    )
    assert run.events_for("quality") == [stage]
    assert agent_activity._recorded_status(run, node) == "partial"
    assert "1 partial" in agent_activity._summary_lines(run)[0]


def test_partial_token_telemetry_and_failed_attempts_stay_distinct(monkeypatch):
    from contextlib import nullcontext

    call = LlmCall(
        called_at=NOW,
        run_id="review",
        provider="groq",
        model="configured model",
        prompt_tokens=3,
        status="failed",
    )
    strips = []
    monkeypatch.setattr(agent_activity, "section", lambda *a: None)
    monkeypatch.setattr(agent_activity, "stat_strip", strips.append)
    monkeypatch.setattr(agent_activity, "callout", lambda *a, **kw: None)
    monkeypatch.setattr(agent_activity, "_llm_charts", lambda *a: None)
    monkeypatch.setattr(agent_activity.st, "caption", lambda *a: None)
    monkeypatch.setattr(agent_activity.st, "expander", lambda *a: nullcontext())
    agent_activity._llm_section([call], palette("dark"), "UTC")
    totals = {row[0]: row[1:] for strip in strips for row in strip}
    assert totals["Final fallback status"][0] == "0%"
    assert totals["Measured token counts"] == ("Both fields: 0/1", "prompt 3 (1 recorded)")
    assert "published" not in agent_activity._llm_verdict([call])
