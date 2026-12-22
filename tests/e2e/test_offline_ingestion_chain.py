"""Offline provider-to-feature integration with explicitly synthetic inputs."""

from datetime import UTC, datetime, timedelta

import httpx

from agentweather.core.http import JsonTransport
from agentweather.data.feature_pipeline import feature_rows, target_rows
from agentweather.data.quality import PipelinePolicy, normalize
from agentweather.data.sources import openweather
from agentweather.schemas.cities import City
from agentweather.schemas.weather import Output, SourceKind


def test_mock_http_acquisition_preserves_exact_feature_and_mature_label_boundaries(monkeypatch):
    start = datetime(2025, 1, 1, tzinfo=UTC)
    hour = timedelta(hours=1)
    provider_times = iter(start + i * hour for i in range(29))
    retrieved_at = start
    city = City(
        city_id="audit-lahore-fixture",
        name="Lahore test fixture",
        country_code="PK",
        timezone="Asia/Karachi",
        latitude=31.52,
        longitude=74.35,
    )

    class SimulatedClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return retrieved_at if tz is not None else retrieved_at.replace(tzinfo=None)

    def respond(request):
        nonlocal retrieved_at
        assert request.url.path == "/data/2.5/weather"
        assert request.url.params["units"] == "metric"
        retrieved_at = next(provider_times)
        elapsed = int((retrieved_at - start) / hour)
        return httpx.Response(
            200,
            json={
                "dt": int(retrieved_at.timestamp()),
                "main": {"temp": 20 + elapsed, "humidity": 70},
                "wind": {"speed": 2, "deg": 360},
            },
        )

    monkeypatch.setattr(openweather, "datetime", SimulatedClock)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        adapter = openweather.OpenWeather(JsonTransport(client), "synthetic-fixture-token")
        raw = [adapter.current_weather(city) for _ in range(29)]
    assert raw[0].wind_speed_kmh == 7.2 and raw[0].wind_direction_deg == 0
    assert all(item.source_kind == SourceKind.MODEL_ESTIMATE for item in raw)
    policy = PipelinePolicy(
        retention={"openweather": "synthetic fixture only"},
        label_references={Output.TEMPERATURE: ("openweather", SourceKind.MODEL_ESTIMATE)},
    )
    cutoff = start + 28 * hour
    cross_city = raw[0].model_copy(update={"city_id": "audit-london-fixture"})
    measures, quality = normalize(
        [*raw, cross_city], city_id=city.city_id, as_of=cutoff, policy=policy, live=False
    )
    assert quality["openweather", "record", "accepted"] == 29
    assert quality["openweather", "record", "wrong_city"] == 1
    origin = start + 2 * hour
    inputs = feature_rows(city, measures, start=origin, end=origin, policy=policy)
    values = {row["feature"]: row["value"] for row in inputs}
    assert values["temperature_c"] == 22
    assert values["temperature_c_lag_1h"] == 21
    assert values["temperature_c_mean_3h"] == 21
    assert values["local_hour"] == 7
    labels = target_rows(
        city, measures, origins=[origin, origin + hour], as_of=cutoff, policy=policy
    )
    assert [row["horizon_hours"] for row in labels] == list(range(1, 25))
    last = labels[-1]
    assert (last["origin"], last["valid_at"], last["value"]) == (origin, origin + 24 * hour, 46)
    assert {row["city_id"] for row in labels} == {city.city_id}
