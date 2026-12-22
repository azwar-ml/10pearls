"""Offline page acceptance through the actual live adapter."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from conftest import goto, page_text

from agentweather.agents.contracts import Request, SourceTerms
from agentweather.agents.policy import load_risk_policy
from agentweather.agents.workflow import Source, WeatherWorkflow
from agentweather.core.settings import Settings
from agentweather.dashboard_adapter import LiveDashboardDataService
from agentweather.data.sources.records import SourceRecord
from agentweather.schemas.cities import City
from agentweather.schemas.weather import SourceKind
from dashboard.services.contracts import (
    AVAILABLE,
    ForecastBundle,
    Output,
    OutputSeries,
    SeriesPoint,
)
from dashboard.views.overview import _upcoming_provider_points

NOW = datetime(2026, 12, 22, 10, tzinfo=UTC)
LAHORE = "ow-2232adbc036f53fd6a87dda3"
LONDON = "ow-3691ebd2f5c15ef52bdfe014"


def test_native_window_filters_past_and_late_points_without_filling_gaps():
    hours = [-1, 0, 3, 9, 24, 30]
    bundle = ForecastBundle(
        city_id=LAHORE,
        availability=AVAILABLE,
        origin="provider_forecast",
        provider="OpenWeather",
        series={
            Output.TEMPERATURE: OutputSeries(
                output=Output.TEMPERATURE,
                unit="°C",
                forecast=[SeriesPoint(at=NOW + timedelta(hours=h), value=20) for h in hours],
            )
        },
    )
    result = _upcoming_provider_points(bundle, NOW)
    assert [point.at for point in result.series[Output.TEMPERATURE].forecast] == [
        NOW + timedelta(hours=h) for h in (3, 9, 24)
    ]
    later = _upcoming_provider_points(bundle, NOW + timedelta(hours=31))
    assert not later.availability.ok and not later.series


def test_native_forecast_uses_valid_times_and_accumulation_unit(make_app, monkeypatch, tmp_path):
    service = LiveDashboardDataService.from_settings(
        Settings(_env_file=None, log_directory=tmp_path),
        ledger_path=tmp_path / "ledger.sqlite",
        clock=lambda: NOW,
    )
    summary = service.get_city_metadata(LAHORE)
    city = City(
        city_id=LAHORE,
        name=summary.name,
        country_code=summary.country_code,
        latitude=summary.latitude,
        longitude=summary.longitude,
        timezone=summary.timezone,
    )
    future = NOW + timedelta(hours=3)
    sample = SourceRecord(
        city_id=LAHORE,
        provider="openweather",
        source_ref="weather",
        source_kind=SourceKind.MODEL_ESTIMATE,
        valid_at=NOW,
        source_at=NOW,
        retrieved_at=NOW,
        temperature_c=30,
        feels_like_c=32,
    )
    forecast = sample.model_copy(
        update={
            "source_ref": "forecast",
            "source_kind": SourceKind.EXTERNAL_FORECAST,
            "valid_at": future,
            "source_at": future,
            "precipitation_mm": 6,
            "precipitation_interval_hours": 3,
        }
    )
    graph = WeatherWorkflow(
        resolve_city=lambda _: city,
        policy=load_risk_policy(Path("configs")),
        clock=lambda: NOW,
        sources=(
            Source(
                SourceTerms(
                    provider="openweather",
                    attribution="OpenWeather",
                    license_url="https://openweathermap.org/faq",
                ),
                lambda _: [sample, forecast],
            ),
        ),
    )
    response = graph.invoke(
        Request(request_id="dashboard-weather", city_id=LAHORE, requested_at=NOW)
    )
    service._snapshot = lambda _: response
    service._clock = lambda: NOW + timedelta(seconds=1)
    monkeypatch.setattr("dashboard.components.layout.create_service", lambda: service)
    at = make_app("live", LAHORE)
    assert not at.exception
    text = page_text(at)
    assert "Explore the provider forecast" in text
    assert "Feels like 32" in text
    assert "Today (estimated) high / low" not in text
    assert "No active or upcoming alerts" not in text
    assert "icons derived from rain" not in text
    assert not at.select_slider

    at.selectbox(key="overview_provider_output").select("precipitation_mm").run()
    assert not at.exception
    assert "provider accumulation interval (mm / 3 h)" in page_text(at)
    assert any(
        "mm / 3 h" in json.loads(chart.proto.spec)["layout"]["yaxis"]["title"]["text"]
        for chart in at.get("plotly_chart")
    )

    goto(at, "weather_report")
    assert not at.exception
    assert response.report.headline in page_text(at)
    assert "Template wording (deterministic fallback)" in page_text(at)
    assert "Official local advisories remain authoritative" in page_text(at)
    assert "Demonstration report" not in page_text(at)

    at.sidebar.selectbox(key="aw_sidebar_city").select(LONDON).run()
    assert response.report.headline not in page_text(at)
    goto(at, "overview")
    assert "Explore the provider forecast" not in page_text(at)

    at.sidebar.selectbox(key="aw_sidebar_city").select(LAHORE).run()
    service._clock = lambda: future
    at.run()
    assert "Explore the provider forecast" not in page_text(at)


def test_air_quality_historical_rejection_is_not_current_measurement(make_app, monkeypatch):
    service = LiveDashboardDataService.from_settings(Settings(_env_file=None), clock=lambda: NOW)
    service.get_aqicn_diagnostics = lambda city_id: {
        "state": "unavailable",
        "city_id": LAHORE,
        "historical_checks": [
            {"checked_at": NOW.isoformat(), "reason": "station_outside_radius"},
            {"checked_at": NOW.isoformat(), "reason": "stale_observation"},
        ],
    }
    monkeypatch.setattr("dashboard.components.layout.create_service", lambda: service)
    at = make_app("live", LAHORE)
    goto(at, "air_quality")
    assert not at.exception
    text = page_text(at)
    assert "Air quality: data unavailable" in text
    assert "Past connectivity checks" in text
    assert "Station outside the permitted radius" in text
    assert "Reading failed the freshness check" in text
    assert "Modeled estimates" not in text
    assert len(at.get("plotly_chart")) == 0
    at.sidebar.selectbox(key="aw_sidebar_city").select(LONDON).run()
    assert "Station outside the permitted radius" not in page_text(at)
