"""AI Weather Report and System Health: briefing structure, provenance, diagnostics, live mode."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
from conftest import DUBAI, LAHORE, LONDON, SYDNEY, TORONTO, goto, page_text, raw_markup

from dashboard.components.attribution import PORTFOLIO_URL
from dashboard.services.contracts import LlmCall, SystemHealth, WeatherReport
from dashboard.services.demo_service import DemoDashboardDataService
from dashboard.theme.tokens import palette
from dashboard.views import system_health as sh
from dashboard.views import weather_report as wr

SECTION_TITLES = [t for _, t in wr.SECTIONS]


def _exceptions(at) -> list[str]:
    return [str(e.value) for e in at.exception]


def _report(make_app, city=LONDON):
    at = make_app("demo", city)
    goto(at, "weather_report")
    assert not _exceptions(at)
    return at


# ----------------------------------------------------------------- weather report


def test_report_has_all_sections_and_toc(make_app):
    at = _report(make_app)
    blob = raw_markup(at)
    for key, title in wr.SECTIONS:
        assert f'id="aw-rp-{key}"' in blob, key
        assert title in blob
    assert 'aria-label="Briefing contents"' in blob


def test_report_attributes_changes_by_origin(make_app):
    text = page_text(_report(make_app))
    assert "Stated in the report" in text
    assert "Derived from forecast values" in text
    assert "Alert policy" in text or "Display rule" in text


def test_report_generation_only_uses_exactly_linked_llm_calls(monkeypatch):
    service = DemoDashboardDataService()
    activity = service.get_agent_activity(LONDON)
    call = LlmCall(
        called_at=service.now(),
        run_id=activity.last_run_id,
        provider="Groq",
        model="test",
        status="failed",
        safe_error_code="timeout",
    )
    activity = activity.model_copy(update={"llm_calls": [call]})
    report = service.get_weather_report(LONDON)
    messages = []
    monkeypatch.setattr(wr, "html", messages.append)
    ctx = SimpleNamespace(tz="UTC")

    missing = report.model_copy(update={"forecast_run_id": "outside-retained-window"})
    assert wr._agents(palette("dark"), ctx, missing, activity) == []
    assert any("separate context" in message for message in messages)

    linked = report.model_copy(update={"forecast_run_id": call.run_id})
    assert wr._agents(palette("dark"), ctx, linked, activity) == [call]


def test_long_report_has_a_sanitized_expanded_view(make_app, monkeypatch):
    original = DemoDashboardDataService.get_weather_report

    def long_report(service, city_id):
        return original(service, city_id).model_copy(
            update={"summary": "Briefing context. " * 95 + "Final verified detail. sk-secret123"}
        )

    monkeypatch.setattr(DemoDashboardDataService, "get_weather_report", long_report)
    at = _report(make_app)
    assert any(exp.label == "Read more of the briefing" for exp in at.expander)
    text = page_text(at)
    assert "Final verified detail" in text
    assert "sk-secret123" not in text


def test_report_demo_generation_is_labelled(make_app):
    blob = raw_markup(_report(make_app))
    assert "Demonstration content" in blob
    assert "Illustrative" in blob
    assert "not safety advice" in blob


@pytest.mark.parametrize(
    ("generation", "needle"),
    [
        ("llm", "AI-generated wording"),
        ("deterministic_fallback", "Template wording (deterministic fallback)"),
        ("demo", "Demonstration content"),
    ],
)
def test_generation_chip_distinguishes_types(generation, needle):
    from dashboard.theme.tokens import DARK

    report = WeatherReport(
        city_id="x",
        availability={"state": "available"},
        generation=generation,
        model_identifier="openai/gpt-oss-20b" if generation == "llm" else None,
    )
    out = wr._generation_chip(DARK, report)
    assert needle in out
    if generation == "llm":
        assert "openai/gpt-oss-20b" in out
    else:
        assert "gpt-oss" not in out


def test_fact_refs_resolve_against_forecast(make_app):
    blob = raw_markup(_report(make_app))
    assert "Temperature, +6h" in blob
    assert "alert:al-london-gb-humidity_high" in blob  # ids are not redacted
    assert "[redacted]" not in blob


def test_report_limitations_state_uv_below_baseline(make_app):
    text = page_text(_report(make_app))
    assert "UV index (below baseline)" in text
    assert "not combined into a score" in text


def test_report_sources_and_agents_present(make_app):
    blob = raw_markup(_report(make_app))
    assert "Provider forecast" in blob
    assert "Report agent" in blob
    assert "Latest run agrun-london-gb" in page_text(_report(make_app))


@pytest.mark.parametrize("city", [DUBAI, SYDNEY])
def test_report_unavailable_cities_explain_and_show_sources(make_app, city):
    at = _report(make_app, city)
    text = page_text(at)
    assert "Weather report:" in text
    assert "What is available instead" in text
    assert "Executive summary" not in text


def test_report_partial_city_renders_with_notice(make_app):
    at = _report(make_app, TORONTO)
    text = page_text(at)
    assert "partially available" in text
    assert "Executive summary" in text


def test_report_lahore_has_no_exception(make_app):
    at = _report(make_app, LAHORE)
    assert "Risk assessment" in page_text(at)


def test_report_live_mode_unavailable(make_app):
    at = make_app("live", LONDON)
    goto(at, "weather_report")
    assert not _exceptions(at)
    text = page_text(at)
    assert "No city available" in text or "Weather report:" in text
    assert "Demonstration content" not in text
    assert "Executive summary" not in text


def test_ident_does_not_redact_ids_but_sanitizes_secrets():
    assert wr._ident("alert:al-london-gb-humidity_high-2026031416").endswith("2026031416")
    assert "secret123" not in wr._ident("api_key=secret123")


# ----------------------------------------------------------------- system health


def _health(make_app, city=LONDON):
    at = make_app("demo", city)
    goto(at, "system_health")
    assert not _exceptions(at)
    return at


def test_health_has_command_center_tabs(make_app):
    at = _health(make_app)
    assert [t.label for t in at.tabs] == list(sh.TABS)


def test_health_status_shows_worst_of_rule(make_app):
    blob = raw_markup(_health(make_app))
    assert "Degraded" in blob  # AQICN degraded in the demo snapshot
    assert "Set by: AQICN degraded" in blob
    assert "worst of" in blob
    assert "not a score" in blob


def test_overall_status_unit_rules(make_app):
    at = _health(make_app)  # ensures service importable
    del at
    from dashboard.services.demo_service import DemoDashboardDataService

    health = DemoDashboardDataService().get_system_health()
    level, drivers = sh.overall_status(health)
    assert level == 1 and drivers == ["AQICN degraded"]
    down = health.model_copy(
        update={"providers": [health.providers[0].model_copy(update={"status": "down"})]}
    )
    assert sh.overall_status(down)[0] == 2
    empty = SystemHealth(availability=health.availability, origin="demo")
    assert sh.overall_status(empty) == (None, [])


def test_health_needs_attention_is_evidence_backed(make_app):
    text = page_text(_health(make_app))
    assert "AQICN is degraded" in text
    assert "ERROR log entries recorded" in text
    assert "Check the provider" not in text  # only appears for a down provider


def test_health_diagnostics_group_logs_by_component(make_app):
    blob = raw_markup(_health(make_app))
    assert "Errors and warnings by component" in blob
    assert "forecast_agent" in blob
    assert "Failure diagnostics" in blob
    assert "Failed" in blob  # failed ingestion run in the snapshot


def test_health_models_and_agents_sections(make_app):
    blob = raw_markup(_health(make_app))
    assert "Agent execution health" in blob
    assert "Forecast agent" in blob
    assert "Below baseline" in blob  # UV champion readiness
    assert "Versions not yet validated" in page_text(_health(make_app))


def test_health_cache_matrix_covers_registered_cities(make_app):
    blob = raw_markup(_health(make_app))
    assert "Cache state by city" in blob
    for name in ("Lahore", "Sydney", "Dubai"):
        assert name in blob


def test_health_filters_still_work(make_app):
    at = _health(make_app)
    at.multiselect(key="health_log_level").set_value(["ERROR"]).run()
    assert not _exceptions(at)
    assert "5 of 80 entries" in page_text(at)
    at.multiselect(key="health_status").set_value(["failed"]).run()
    assert not _exceptions(at)


def test_health_no_credentials_or_urls(make_app):
    blob = raw_markup(_health(make_app)).replace(PORTFOLIO_URL, "")  # the one allowed author link
    assert not re.search(r"(?i)(appid|api[_-]?key|token|secret|password)\s*[=:]\s*\S", blob)
    assert "http://" not in blob and "https://" not in blob


@pytest.mark.parametrize("city", [DUBAI, SYDNEY, TORONTO])
def test_health_renders_for_degraded_cities(make_app, city):
    at = _health(make_app, city)
    assert "Model availability" in page_text(at)


def test_health_live_mode_unavailable_is_clean(make_app, monkeypatch):
    from agentweather.dashboard_adapter import LiveDashboardDataService

    def unavailable(*_args, **_kwargs):
        raise ImportError("Backend import unavailable")

    monkeypatch.setattr(LiveDashboardDataService, "from_settings", unavailable)
    at = make_app("live", LONDON)
    goto(at, "system_health")
    assert not _exceptions(at)
    text = page_text(at)
    assert "System health:" in text
    assert "Operational" not in text
    assert not list(at.tabs)
