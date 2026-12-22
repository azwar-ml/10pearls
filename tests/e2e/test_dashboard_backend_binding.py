"""Backend-owned acceptance for the existing dashboard service protocol."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from agentweather.agents.contracts import Request, SourceTerms
from agentweather.agents.policy import load_risk_policy
from agentweather.agents.workflow import Source, WeatherWorkflow
from agentweather.core.settings import Settings
from agentweather.dashboard_adapter import LiveDashboardDataService
from agentweather.dashboard_sources import private_weather_review
from agentweather.data.sources.records import SourceRecord
from agentweather.llm.groq import Generation, Usage
from agentweather.schemas.cities import City
from agentweather.schemas.weather import Output, SourceKind

NOW = datetime(2026, 12, 22, 10, tzinfo=UTC)
LAHORE = "ow-2232adbc036f53fd6a87dda3"
LONDON = "ow-3691ebd2f5c15ef52bdfe014"


def _service(tmp_path, **ports):
    return LiveDashboardDataService.from_settings(
        Settings(_env_file=None, log_directory=tmp_path),
        ledger_path=tmp_path / "ledger.sqlite",
        clock=lambda: NOW,
        **ports,
    )


def _weather(city, **changes):
    return SourceRecord.model_validate(
        {
            "city_id": city.city_id,
            "provider": "openweather",
            "source_ref": "weather",
            "source_kind": SourceKind.MODEL_ESTIMATE,
            "valid_at": NOW,
            "source_at": NOW,
            "retrieved_at": NOW,
            "temperature_c": 41,
            "feels_like_c": 42.5,
            "humidity_pct": 53,
            "wind_speed_kmh": 6,
        }
        | changes
    )


def test_live_default_no_demo_and_city_scoped_reads(tmp_path):
    service = _service(tmp_path)
    assert service.mode == "live"
    assert {city.city_id for city in service.list_cities()} == {LAHORE, LONDON}
    assert service.search_cities("london").candidates[0].city_id == LONDON
    assert service.search_cities("invented").candidates == []
    assert service.get_city_metadata("phase02c-synthetic-lahore") is None
    assert service.get_forecast(LAHORE).origin == "unavailable"
    assert not service.request_refresh(LAHORE).accepted
    assert service.get_review_evidence(LONDON) is None
    assert service.get_drift_events(LAHORE).model_drift_status == "insufficient_data"
    assert not (tmp_path / "ledger.sqlite").exists()


def test_private_health_cache_expiry_and_file_revision(tmp_path, monkeypatch):
    service = _service(tmp_path)
    log = tmp_path / "agentweather.jsonl"
    log.write_text("first", encoding="utf-8")
    clock = [0]
    calls = []
    monkeypatch.setattr("agentweather.dashboard_adapter.monotonic", lambda: clock[0])

    def read(path):
        calls.append(path)
        return [path.read_text(encoding="utf-8")]

    monkeypatch.setattr(service, "_read_diagnostics", read)
    assert service._diagnostics() == service._diagnostics() == ["first"]
    assert len(calls) == 1
    clock[0] = 15
    assert service._diagnostics() == ["first"]
    assert len(calls) == 2
    log.write_text("modified", encoding="utf-8")
    assert service._diagnostics() == ["modified"]
    assert len(calls) == 3


def test_replay_model_cache_keys_family_files_and_expiry(tmp_path, monkeypatch):
    from agentweather import dashboard_adapter as adapter
    from agentweather.models import inference
    from agentweather.models.reference import SUPPORTED

    service = _service(tmp_path, artifact_root=tmp_path)
    city = service.get_city_metadata(LAHORE)
    root = tmp_path / "phase04" / LAHORE / adapter._RUN
    dataset = tmp_path / "phase03" / "datasets" / adapter._DATASET / "manifest.json"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("fixture", encoding="utf-8")
    root.mkdir(parents=True)
    (root / "evaluation.json").write_text("fixture", encoding="utf-8")
    for output in SUPPORTED:
        for family in ("random_forest", "sarimax"):
            target = root / output / family
            target.mkdir(parents=True)
            for name in ("model.json", "model.pkl"):
                (target / name).write_text("fixture", encoding="utf-8")

    clock = [0]
    monkeypatch.setattr(adapter, "monotonic", lambda: clock[0])
    monkeypatch.setattr(inference, "LocalReferenceModels", lambda *args, **kwargs: object())
    monkeypatch.setattr(inference, "ReferenceInference", lambda *args, **kwargs: object())
    rf = service._replay_engine(city, "random_forest")
    assert service._replay_engine(city, "random_forest") is rf
    clock[0] = 300
    assert (fresh := service._replay_engine(city, "random_forest")) is not rf
    dataset.write_text("updated fixture", encoding="utf-8")
    assert service._replay_engine(city, "random_forest") is not fresh
    sarimax = service._replay_engine(city, "sarimax")
    assert service._replay_engine(city, "sarimax") is sarimax
    assert service._replay_engine(city, "random_forest") is not fresh


def test_production_boundary_never_reads_private_artifacts_or_calls_ports(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("private read or callback ran in production")

    monkeypatch.setattr("agentweather.dashboard_adapter._read", forbidden)
    service = LiveDashboardDataService.from_settings(
        Settings(_env_file=None, app_env="production", dashboard_ledger_path=tmp_path / "ledger"),
        registry=forbidden,
        search=forbidden,
        snapshot=forbidden,
        refresh=forbidden,
    )
    monkeypatch.setattr(service, "_diagnostics", forbidden)
    assert not service.list_cities()
    assert not service.search_cities("Lahore").candidates
    assert not service.get_forecast(LAHORE).availability.ok
    assert not service.request_refresh(LAHORE).accepted
    assert not service.get_system_health().availability.ok
    assert not service.get_agent_activity().events
    assert not service.get_aqicn_diagnostics(LAHORE)["historical_checks"]
    assert service.get_review_evidence(LAHORE) is None
    assert service.replay(LAHORE, NOW) is None
    assert not (tmp_path / "ledger").exists()


def test_validated_graph_projection_freshness_and_optional_groq_metadata(tmp_path):
    service = _service(tmp_path)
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
    terms = SourceTerms(
        provider="openweather",
        attribution="OpenWeather",
        license_url="https://openweathermap.org/faq",
    )
    graph = WeatherWorkflow(
        resolve_city=lambda _: city,
        policy=load_risk_policy(Path("configs")),
        clock=lambda: NOW,
        sources=(
            Source(
                terms,
                lambda item: [
                    _weather(item),
                    _weather(
                        item,
                        source_ref="forecast",
                        source_kind=SourceKind.EXTERNAL_FORECAST,
                        valid_at=future,
                        source_at=future,
                        precipitation_mm=6,
                        precipitation_interval_hours=3,
                        rain_probability_pct=45,
                    ),
                ],
            ),
        ),
        wording=lambda *_: Generation(
            model="openai/gpt-oss-20b",
            text="brief",
            status="ok",
            latency_ms=3,
            usage=Usage(prompt_tokens=20, completion_tokens=5),
        ),
        telemetry=service._ledger.append,
    )
    response = graph.invoke(Request(request_id="test", city_id=LAHORE, requested_at=NOW))
    service._snapshot = lambda _: response
    service._clock = lambda: NOW + timedelta(seconds=1)
    assert service.get_current_conditions(LAHORE).feels_like_c == 42.5
    assert service.get_current_conditions(LAHORE).high_c is None
    forecast = service.get_forecast(LAHORE)
    assert forecast.origin == "provider_forecast" and forecast.forecast_origin is None
    assert forecast.series[Output.PRECIPITATION].unit == "mm / 3 h"
    assert len(forecast.series[Output.PRECIPITATION].forecast) == 1
    assert all(
        risk.valid_from == NOW and risk.valid_until == future and risk.issued_at == NOW
        for risk in service.get_alerts(LAHORE)
    )
    assert service.get_alerts(LAHORE)
    activity = service.get_agent_activity(LAHORE)
    assert len(activity.events) == 8 and activity.llm_calls[0].prompt_tokens == 20
    report = service.get_weather_report(LAHORE)
    assert response.report.mode == "groq_template"
    assert report.generation is None
    assert "Groq selected a fixed template style" in report.availability.reason
    assert report.summary == " ".join(response.report.facts)
    assert report.report_id == report.forecast_run_id == forecast.run_id == response.execution_id
    assert {event.run_id for event in activity.events} == {report.forecast_run_id}
    with ThreadPoolExecutor(2) as executor:
        lahore, london = list(executor.map(service.get_current_conditions, [LAHORE, LONDON]))
    assert lahore.availability.ok and not london.availability.ok
    service._clock = lambda: future
    assert service.get_alerts(LAHORE) == [] and not service.get_forecast(LAHORE).availability.ok


def test_malformed_bindings_fail_closed(tmp_path):
    service = _service(tmp_path, snapshot=lambda _: {}, search=lambda *_: [{}])
    assert not service.get_current_conditions(LAHORE).availability.ok
    assert service.search_cities("other").message.startswith("Geocoding unavailable")
    service._registry = lambda: [{}]
    assert service.list_cities() == []


def test_private_provider_review_without_credentials_is_structured(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network attempted without credentials")

    monkeypatch.setattr(httpx.Client, "request", forbidden)
    settings = Settings(_env_file=None, openweather_api_key="", aqicn_api_token="")
    city = City(
        city_id=LAHORE,
        name="Lahore",
        country_code="PK",
        timezone="Asia/Karachi",
        latitude=31.5204,
        longitude=74.3587,
    )
    response = private_weather_review(
        settings,
        city,
        openweather_grant=SourceTerms(
            provider="openweather",
            attribution="OpenWeather",
            license_url="https://openweathermap.org/faq",
        ),
        aqicn_grant=SourceTerms(
            provider="aqicn",
            attribution="Private synthetic entitlement test",
            license_url="https://aqicn.org/api/tos/",
        ),
    )
    assert response.status == "unavailable"
    assert [issue.code for issue in response.issues] == ["authentication"] * 4
