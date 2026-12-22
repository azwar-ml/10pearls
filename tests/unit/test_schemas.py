from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from agentweather.schemas.forecast import Forecast
from agentweather.schemas.weather import Observation, WeatherValues

ORIGIN = datetime(2026, 10, 31, 12, tzinfo=UTC)


def forecast_data():
    return {
        "city_id": "city-1",
        "run_id": "unit-test",
        "issued_at": ORIGIN,
        "origin": ORIGIN,
        "status": "partial",
        "unavailable_reason": "Weather outputs unavailable",
        "points": [
            {
                "horizon_hours": hour,
                "valid_at": ORIGIN + timedelta(hours=hour),
                "aqi": 50,
                "aqi_scale": "us_epa",
                "model_versions": {"aqi": "v1"},
            }
            for hour in range(1, 25)
        ],
    }


def test_exact_24_hours_across_dst():
    forecast = Forecast.model_validate(forecast_data())
    target = forecast.points[-1].valid_at
    zone = ZoneInfo("America/New_York")
    assert target - forecast.origin == timedelta(hours=24)
    assert target.astimezone(zone).hour == 7
    assert forecast.origin.astimezone(zone).hour == 8


def test_rejects_misaligned_target():
    data = forecast_data()
    data["points"][-1]["valid_at"] += timedelta(minutes=1)
    with pytest.raises(ValidationError, match="origin plus the horizon"):
        Forecast.model_validate(data)


def test_rejects_missing_horizon():
    data = forecast_data()
    data["points"].pop()
    with pytest.raises(ValidationError, match="expected horizons"):
        Forecast.model_validate(data)


def test_unavailable_forecast_carries_no_values():
    data = forecast_data()
    data.update(status="unavailable", points=[])
    assert Forecast.model_validate(data).points == []


@pytest.mark.parametrize(
    "values",
    [{"aqi": 5}, {"aqi": 6, "aqi_scale": "openweather_1_to_5"}, {"wind_direction_deg": 360}],
)
def test_weather_constraints(values):
    with pytest.raises(ValidationError):
        WeatherValues.model_validate(values)


def test_observation_normalizes_offset_to_utc():
    observation = Observation(
        city_id="city-1", observed_at="2026-10-31T17:00:00+05:00", provenance={}
    )
    assert observation.observed_at == ORIGIN
    assert observation.observed_at.tzinfo == UTC


def test_observation_rejects_external_forecast():
    with pytest.raises(ValidationError, match="external forecasts"):
        Observation(
            city_id="city-1",
            observed_at=ORIGIN,
            temperature_c=25,
            provenance={
                "temperature_c": {
                    "provider": "unit-test",
                    "source_kind": "external_forecast",
                    "source_ref": "record",
                    "available_at": ORIGIN,
                }
            },
        )
