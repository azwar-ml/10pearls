"""Service-layer and contract tests (no Streamlit runtime)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dashboard.fixtures import demo_data as dd
from dashboard.services import contracts as c
from dashboard.services.data_service import (
    DashboardDataService,
    UnavailableDashboardDataService,
    create_service,
    resolve_mode,
)
from dashboard.services.demo_service import DemoDashboardDataService

REGISTERED = [x.city_id for x in dd.registered_cities()]
ALL_IDS = [x.city_id for x in dd.catalogue()]
UNKNOWN = "no-such-city"


@pytest.fixture(scope="module")
def demo():
    return DemoDashboardDataService()


def test_demo_satisfies_protocol(demo):
    assert isinstance(demo, DashboardDataService)
    assert isinstance(UnavailableDashboardDataService(), DashboardDataService)
    assert demo.mode == "demo"


def test_registered_city_count_and_states(demo):
    assert len(demo.list_cities()) == len(REGISTERED) == 7
    assert dd.get_city("demo-dubai-ae").lifecycle == "initializing"
    assert dd.get_city("demo-sydney-au").lifecycle == "insufficient_data"


@pytest.mark.parametrize("city_id", REGISTERED)
def test_every_method_returns_contract_types(demo, city_id):
    assert isinstance(demo.get_city_metadata(city_id), c.CitySummary)
    assert isinstance(demo.get_current_conditions(city_id), c.CurrentConditions)
    assert isinstance(demo.get_forecast(city_id), c.ForecastBundle)
    assert isinstance(demo.get_air_quality(city_id), c.AirQualityReport)
    assert isinstance(demo.get_weather_report(city_id), c.WeatherReport)
    assert all(isinstance(a, c.AlertView) for a in demo.get_alerts(city_id))
    assert isinstance(demo.get_agent_activity(city_id), c.AgentActivity)
    assert isinstance(demo.get_model_performance(city_id), c.ModelPerformance)
    assert isinstance(demo.get_historical_analytics(city_id), c.HistoricalAnalytics)
    for out in c.Output:
        assert isinstance(demo.get_explanations(city_id, out), c.ExplanationBundle)
    assert isinstance(demo.get_drift_events(city_id), c.DriftSummary)
    assert all(isinstance(s, c.CacheStatus) for s in demo.get_cache_status(city_id))
    assert isinstance(demo.request_refresh(city_id), c.RefreshResult)
    assert isinstance(demo.get_system_health(), c.SystemHealth)
    assert isinstance(demo.get_agent_activity(None), c.AgentActivity)


@pytest.mark.parametrize("city_id", ["demo-london-gb", "demo-lahore-pk", "demo-tokyo-jp"])
def test_forecast_has_24_hourly_points_after_origin(demo, city_id):
    from datetime import timedelta

    fc = demo.get_forecast(city_id)
    assert fc.availability.ok
    assert fc.forecast_origin is not None
    assert set(fc.series) == set(c.Output)
    for out, series in fc.series.items():
        assert len(series.forecast) == 24, out
        expected = [fc.forecast_origin + timedelta(hours=h) for h in range(1, 25)]
        assert [p.at for p in series.forecast] == expected, out
        assert all(p.at <= fc.forecast_origin for p in series.history), out


def test_dubai_forecast_is_provider_never_ml(demo):
    fc = demo.get_forecast("demo-dubai-ae")
    assert fc.origin == "provider_forecast"
    assert fc.origin != "agentweather_ml"
    statuses = demo.get_cache_status("demo-dubai-ae")
    assert all(s.origin != "agentweather_ml" for s in statuses)


def test_no_demo_bundle_claims_agentweather_ml(demo):
    for cid in ALL_IDS + [UNKNOWN]:
        bundles = [
            demo.get_forecast(cid),
            demo.get_air_quality(cid),
            demo.get_current_conditions(cid),
            demo.get_model_performance(cid),
            demo.get_historical_analytics(cid),
            demo.get_drift_events(cid),
            demo.get_agent_activity(cid),
            demo.get_explanations(cid, c.Output.TEMPERATURE),
        ]
        for b in bundles:
            assert b.origin != "agentweather_ml", (cid, type(b).__name__)
        for a in demo.get_alerts(cid):
            assert a.origin != "agentweather_ml"
    assert demo.get_system_health().origin != "agentweather_ml"


@pytest.mark.parametrize("city_id", ["demo-berlin-de", "demo-london-ca-on", UNKNOWN])
def test_unregistered_and_unknown_cities_have_no_data(demo, city_id):
    assert not demo.get_forecast(city_id).availability.ok
    assert not demo.get_current_conditions(city_id).availability.ok
    assert not demo.get_air_quality(city_id).availability.ok
    assert demo.get_alerts(city_id) == []
    assert demo.request_refresh(city_id).accepted is False
    assert not demo.get_model_performance(city_id).availability.ok


def test_unknown_city_metadata_none(demo):
    assert demo.get_city_metadata(UNKNOWN) is None
    assert demo.get_cache_status(UNKNOWN) == []


def test_sydney_insufficient_data_models_unavailable(demo):
    perf = demo.get_model_performance("demo-sydney-au")
    assert perf.availability.state == "not_initialized"
    assert perf.metrics == []


def test_search_is_read_only_and_bounded(demo):
    before = [x.city_id for x in demo.list_cities()]
    res = demo.search_cities("London", "CA")
    assert [x.city_id for x in res.candidates] == ["demo-london-ca-on"]
    assert "demo-london-ca-on" not in res.registered_ids
    assert [x.city_id for x in demo.list_cities()] == before
    assert demo.search_cities("   ").candidates == []
    assert demo.search_cities("zzzzzz").candidates == []
    assert len(demo.search_cities("a" * 500).query) <= 80


def test_refresh_never_trains_model(demo):
    r = demo.request_refresh("demo-dubai-ae")
    assert r.accepted is False
    assert "never trains" in r.message
    assert demo.request_refresh("demo-london-gb").city_id == "demo-london-gb"


def test_unavailable_service_never_returns_data():
    svc = UnavailableDashboardDataService()
    assert svc.mode == "unavailable"
    assert svc.list_cities() == []
    assert svc.get_city_metadata("demo-london-gb") is None
    assert svc.get_alerts("x") == []
    assert svc.get_cache_status("x") == []
    assert svc.search_cities("London").candidates == []
    for b in (
        svc.get_current_conditions("x"),
        svc.get_forecast("x"),
        svc.get_air_quality("x"),
        svc.get_weather_report("x"),
        svc.get_agent_activity("x"),
        svc.get_model_performance("x"),
        svc.get_historical_analytics("x"),
        svc.get_explanations("x", c.Output.AQI),
        svc.get_drift_events("x"),
        svc.get_system_health(),
    ):
        assert b.availability.state == "unavailable"
        assert getattr(b, "origin", "unavailable") == "unavailable"
    fc = svc.get_forecast("x")
    assert fc.series == {}
    assert svc.get_air_quality("x").pollutants == []
    r = svc.request_refresh("x")
    assert r.accepted is False and r.state == "unavailable"


def test_create_service_modes(monkeypatch):
    assert isinstance(create_service("unavailable"), UnavailableDashboardDataService)
    assert create_service("live").mode == "live"
    assert create_service("demo").mode == "demo"
    monkeypatch.setenv("AGENTWEATHER_DASHBOARD_MODE", "live")
    assert create_service().mode == "live"
    monkeypatch.delenv("AGENTWEATHER_DASHBOARD_MODE")
    assert create_service().mode == "live"


def test_live_settings_failure_is_sanitized(monkeypatch):
    monkeypatch.setenv("FORECAST_HORIZON_HOURS", "invalid-private-value")
    service = create_service("live")
    assert service.mode == "unavailable"
    assert "invalid-private-value" not in service.get_forecast("unknown").availability.reason


def test_public_profile_never_constructs_live_service(monkeypatch):
    from agentweather.dashboard_adapter import LiveDashboardDataService

    def reject(*args, **kwargs):
        raise AssertionError("private adapter started in the public profile")

    monkeypatch.setattr(LiveDashboardDataService, "from_settings", reject)
    monkeypatch.setenv("AGENTWEATHER_PUBLIC_DEMO", "true")
    assert create_service("live").mode == "unavailable"
    assert create_service("demo").mode == "demo"
    monkeypatch.setenv("AGENTWEATHER_PUBLIC_DEMO", "invalid")
    assert create_service("demo").mode == "unavailable"


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, "live"),
        ("", "unavailable"),
        ("demo", "demo"),
        ("garbage", "unavailable"),
        ("production", "unavailable"),
        ("live", "live"),
        (" LIVE ", "live"),
        ("Live", "live"),
    ],
)
def test_resolve_mode(raw, expected, monkeypatch):
    monkeypatch.delenv("AGENTWEATHER_DASHBOARD_MODE", raising=False)
    assert resolve_mode(raw) == expected


# ------------------------------------------------------------------ contracts


def test_frozen_models_reject_mutation(demo):
    city = demo.list_cities()[0]
    with pytest.raises(ValidationError):
        city.name = "x"  # type: ignore[misc]
    fc = demo.get_forecast("demo-london-gb")
    with pytest.raises(ValidationError):
        fc.origin = "agentweather_ml"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        c.AVAILABLE.state = "unavailable"  # type: ignore[misc]


def test_contract_rejects_nan_and_out_of_range():
    with pytest.raises(ValidationError):
        c.SeriesPoint(at=dd.DEMO_NOW, value=float("nan"))
    with pytest.raises(ValidationError):
        c.CurrentConditions(
            city_id="x",
            availability=c.AVAILABLE,
            origin="demo",
            provider="p",
            humidity_pct=120,
        )


def test_has_uncertainty_only_with_bounds():
    t = dd.DEMO_NOW
    plain = c.OutputSeries(
        output=c.Output.TEMPERATURE, unit="°C", forecast=[c.SeriesPoint(at=t, value=1.0)]
    )
    assert plain.has_uncertainty is False
    half = c.OutputSeries(
        output=c.Output.TEMPERATURE,
        unit="°C",
        forecast=[c.SeriesPoint(at=t, value=1.0, lower=0.0)],
    )
    assert half.has_uncertainty is False
    full = c.OutputSeries(
        output=c.Output.TEMPERATURE,
        unit="°C",
        forecast=[c.SeriesPoint(at=t, value=1.0, lower=0.0, upper=2.0)],
    )
    assert full.has_uncertainty is True
    assert c.OutputSeries(output=c.Output.AQI, unit="").has_uncertainty is False
