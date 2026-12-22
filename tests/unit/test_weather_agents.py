import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
from pydantic import ValidationError

from agentweather.agents.contracts import Request, Response, SourceTerms
from agentweather.agents.policy import load_risk_policy
from agentweather.agents.workflow import Source, WeatherWorkflow
from agentweather.core.http import ErrorCategory, ProviderError
from agentweather.data.sources.records import SourceRecord
from agentweather.llm.groq import Generation
from agentweather.models.inference import ReferenceForecast
from agentweather.schemas.cities import City
from agentweather.schemas.forecast import ForecastPoint
from agentweather.schemas.weather import AqiScale, Output, SourceKind

NOW = datetime(2026, 12, 22, 9, tzinfo=UTC)
ORIGIN = datetime(2025, 12, 1, tzinfo=UTC)
TERMS = SourceTerms(
    provider="openweather",
    license_url="https://openweathermap.org/faq",
    attribution="OpenWeather",
)
POLICY = load_risk_policy(Path("configs"))
CITIES = {
    key: City(
        city_id=key,
        name=key.title(),
        country_code=country,
        timezone=zone,
        latitude=latitude,
        longitude=longitude,
    )
    for key, country, zone, latitude, longitude in (
        ("lahore", "PK", "Asia/Karachi", 31.52, 74.35),
        ("london", "GB", "Europe/London", 51.51, -0.12),
    )
}


def record(city, *, external=False, offset=0, **updates):
    valid = NOW + timedelta(hours=offset)
    data = dict(
        city_id=city.city_id,
        provider="openweather",
        source_ref="forecast" if external else "weather",
        source_kind=SourceKind.EXTERNAL_FORECAST if external else SourceKind.MODEL_ESTIMATE,
        source_at=valid,
        valid_at=valid,
        retrieved_at=NOW,
        temperature_c=41 if city.city_id == "lahore" else 10,
        humidity_pct=50,
        wind_speed_kmh=25,
        attribution=["<script>private-provider-marker</script>"],
    )
    return SourceRecord.model_validate(data | updates)


def workflow(**kwargs):
    return WeatherWorkflow(
        **{"resolve_city": CITIES.get, "policy": POLICY, "clock": lambda: NOW} | kwargs
    )


def request(city="lahore", *, replay=False):
    return Request(
        request_id="shared-request-id",
        city_id=city,
        requested_at=NOW,
        mode="replay" if replay else "live",
        replay_origin=ORIGIN if replay else None,
    )


def replay(origin, city_id):
    points = [
        ForecastPoint(
            horizon_hours=hour,
            valid_at=origin + timedelta(hours=hour),
            temperature_c=21,
            humidity_pct=70,
            wind_speed_kmh=4,
            wind_direction_deg=222,
            precipitation_mm=30,
            rain_probability_pct=98,
            model_versions={
                item: "fixture" for item in Output if item not in (Output.AQI, Output.UV)
            },
        )
        for hour in range(1, 25)
    ]
    return ReferenceForecast(
        city_id=city_id,
        timezone=CITIES[city_id].timezone,
        dataset_version="fixture",
        family="lstm",
        run_id="fixture",
        origin=origin,
        fit_cutoff=origin - timedelta(days=5),
        generated_at=NOW,
        points=points,
    )


def test_available_private_graph_and_provenance_with_closed_style_and_no_export():
    calls = []
    checkpoints = []

    def source(city):
        assert not tracing_is_enabled()
        return [
            record(city),
            record(
                city,
                external=True,
                offset=2,
                precipitation_mm=200,
                precipitation_interval_hours=3,
                rain_probability_pct=100,
            ),
        ]

    def wording(instructions, text):
        assert not tracing_is_enabled()
        calls.append(text)
        return Generation(text="brief", status="ok", latency_ms=0)

    with tracing_context(enabled=True):
        response = workflow(
            sources=(Source(TERMS, source),),
            wording=wording,
            checkpoint=lambda *args: checkpoints.append(args),
        ).invoke(request())
    assert response.status == "available" and response.report.mode == "groq_template"
    assert [x.stage for x in response.trace] == [
        "supervisor",
        "acquire",
        "quality",
        "forecast",
        "verify",
        "alert",
        "drift",
        "report",
    ]
    assert response.promotion == "blocked" and response.operational_forecast is None
    assert [risk.rule_id for risk in response.risks] == ["heat"]
    assert response.risks[0].severity == "advisory"
    assert response.external_forecasts[0].precipitation_interval_hours == 3
    assert response.external_forecasts[0].issued_at is None
    assert response.external_forecasts[0].usable_until == NOW + timedelta(hours=2)
    assert len(calls) == 1 and "private-provider-marker" not in str((calls, checkpoints))
    assert "private-provider-marker" not in response.model_dump_json()
    assert Response.model_validate_json(response.model_dump_json()) == response


def test_rain_risk_replay_separation_and_forged_reference():
    def forbidden(*_):
        pytest.fail("live provider or wording ran during replay")

    response = workflow(
        replay=replay,
        sources=(Source(TERMS, forbidden),),
        wording=forbidden,
    ).invoke(request(replay=True))
    assert response.status == "experimental" and not response.risks
    assert not response.observations and not response.external_forecasts
    assert len(response.reference_forecast.points) == 24
    assert "14 wet hours" in response.report.facts[1]
    assert all(
        point.aqi is None and point.uv_index is None for point in response.reference_forecast.points
    )
    hostile = workflow(replay=lambda origin, _: replay(origin, "london")).invoke(
        request(replay=True)
    )
    assert hostile.status == "unavailable" and hostile.issues[-1].code == "reference_rejected"


def test_live_provider_and_llm_failures_return_isolated_partial_results():
    def unavailable(_):
        raise ProviderError(ErrorCategory.RATE_LIMIT)

    response = workflow(
        sources=(Source(TERMS, unavailable), Source(TERMS, lambda city: [record(city)])),
        wording=lambda *_: Generation(
            text="<script>private-llm-marker</script>", status="ok", latency_ms=0
        ),
    ).invoke(request())
    assert response.status == "partial" and response.report.mode == "deterministic"
    assert {item.code for item in response.issues} == {"rate_limit", "llm_candidate_rejected"}
    assert "private-llm-marker" not in response.model_dump_json()
    complete = workflow(
        sources=(
            Source(TERMS, lambda city: [record(city), record(city, external=True, offset=2)]),
        ),
        wording=lambda *_: Generation(text="fallback", status="rate_limit", latency_ms=0),
    ).invoke(request())
    assert complete.status == "available" and complete.report.mode == "deterministic"
    assert complete.issues[-1].code == "rate_limit"


def test_quality_rejects_wrong_city_stale_uv_and_incompatible_aqi():
    response = workflow(
        sources=(
            Source(
                TERMS,
                lambda city: [
                    record(CITIES["london"]),
                    record(city, offset=-5),
                    record(city, uv_index=12),
                    record(
                        city,
                        source_ref="air_pollution",
                        aqi=151,
                        aqi_scale=AqiScale.US_EPA,
                        temperature_c=None,
                        humidity_pct=None,
                        wind_speed_kmh=None,
                    ),
                ],
            ),
        )
    ).invoke(request())
    assert response.status == "unavailable" and not response.risks
    assert response.issues[0].code == "sample_rejected"
    assert response.reference_forecast is None


def test_expiry_during_reporting_removes_unusable_risk_and_forecast():
    clock = [NOW]

    def wording(*_):
        clock[0] += timedelta(minutes=2)
        return Generation(text="brief", status="ok", latency_ms=0)

    city = CITIES["lahore"]
    stamp = NOW - timedelta(hours=3) + timedelta(minutes=1)
    response = workflow(
        clock=lambda: clock[0],
        wording=wording,
        sources=(
            Source(
                TERMS,
                lambda _: [
                    record(city, valid_at=stamp, source_at=stamp),
                    record(city, external=True, valid_at=NOW + timedelta(minutes=1)),
                ],
            ),
        ),
    ).invoke(request())
    assert response.status == "unavailable" and response.report.mode == "deterministic"
    assert not response.observations and not response.risks and not response.external_forecasts


def test_same_request_id_concurrent_city_isolation_and_synthetic_denial():
    graph = workflow(sources=(Source(TERMS, lambda city: [record(city)]),))
    with ThreadPoolExecutor(4) as pool:
        outputs = list(pool.map(graph.invoke, [request("lahore"), request("london")] * 4))
    assert len({item.execution_id for item in outputs}) == len(outputs)
    for item in outputs:
        assert all(row.city_id == item.city.city_id for row in item.observations)
        assert bool(item.risks) == (item.city.city_id == "lahore")
    with pytest.raises(ValidationError):
        request("phase02b-synthetic-lahore")
    assert [item.stage for item in graph.invoke(request("unknown")).trace] == [
        "supervisor",
        "report",
    ]


def test_consumer_contract_schemas_and_examples_are_current():
    root = Path("docs/contracts")
    for name, model in (("request", Request), ("response", Response)):
        schema = json.loads((root / f"weather-{name}-v1.schema.json").read_text(encoding="utf-8"))
        assert schema.pop("$schema") == "https://json-schema.org/draft/2020-12/schema"
        assert schema == model.model_json_schema()
    fixtures = json.loads((root / "weather-response-v1.examples.json").read_text(encoding="utf-8"))
    assert fixtures["example_only"] is True
    examples = {name: Response.model_validate(body) for name, body in fixtures["examples"].items()}
    assert {item.status for item in examples.values()} == {
        "available",
        "partial",
        "unavailable",
        "experimental",
    }
