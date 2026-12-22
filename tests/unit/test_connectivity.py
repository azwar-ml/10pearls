from datetime import UTC, datetime, timedelta
from json import loads

import httpx
import pytest

from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError
from agentweather.core.settings import Settings
from agentweather.data.connectivity import local_settings, run_probes, save_report
from agentweather.data.sources.aqicn import AQICN
from agentweather.data.sources.open_meteo import OpenMeteo
from agentweather.data.sources.openweather import OpenWeather
from agentweather.llm.groq import GroqGenerator
from agentweather.schemas.cities import City
from agentweather.schemas.weather import AqiScale, SourceKind

STAMP = datetime(2025, 5, 1, 12, tzinfo=UTC)
CITY = City(
    city_id="lahore",
    name="Lahore",
    country_code="PK",
    latitude=31.52,
    longitude=74.35,
    timezone="Asia/Karachi",
)
SECRET = "not-a-real-provider-secret"


def transport(handler, **kwargs):
    return JsonTransport(httpx.Client(transport=httpx.MockTransport(handler)), **kwargs)


def response(status, payload):
    return transport(lambda _: httpx.Response(status, json=payload))


@pytest.mark.parametrize(
    ("status", "category"),
    [
        (401, "authentication"),
        (403, "authentication"),
        (404, "unavailable"),
        (422, "invalid_request"),
        (429, "rate_limit"),
        (503, "server"),
        (302, "invalid_request"),
    ],
)
def test_http_status_redaction(status, category, caplog):
    caplog.set_level("DEBUG")
    http = response(status, {"secret": SECRET})
    with pytest.raises(ProviderError, match=f"^{category}$") as error:
        http.request(
            "GET", "https://example.test", endpoint="safe", params={"token": SECRET}, retry=False
        )
    assert SECRET not in caplog.text and SECRET not in str(error.value)


@pytest.mark.parametrize(
    ("exception", "category"),
    [(httpx.ReadTimeout, "timeout"), (httpx.ConnectError, "network")],
)
def test_transport_errors(exception, category):
    def handler(request):
        raise exception(f"Sensitive URL {request.url}", request=request)

    with pytest.raises(ProviderError) as error:
        transport(handler, attempts=1).request(
            "GET",
            f"https://example.test/?token={SECRET}",
            endpoint="safe",
        )
    assert error.value.category == category
    assert error.value.__context__ is None


def test_invalid_json():
    http = transport(lambda _: httpx.Response(200, content=b"<html>"))
    with pytest.raises(ProviderError, match="invalid_response"):
        http.request("GET", "https://example.test", endpoint="safe")


def test_retry_after_and_cap(monkeypatch):
    seen = []
    delays = []

    def handler(_):
        seen.append(1)
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, json={})

    monkeypatch.setattr("agentweather.core.http.time.sleep", delays.append)
    assert transport(handler).request("GET", "https://example.test", endpoint="safe") == {}
    assert len(seen) == 2 and delays == [3]
    seen.clear()
    with pytest.raises(ProviderError, match="rate_limit"):
        transport(handler, max_wait=2).request("GET", "https://example.test", endpoint="safe")
    assert len(seen) == 1


def test_openweather_current_missing_values_and_units():
    def handler(request):
        assert request.url.params["units"] == "metric"
        return httpx.Response(
            200,
            json={
                "dt": int(STAMP.timestamp()),
                "main": {"temp": 32, "feels_like": 34, "pressure": 1000},
                "wind": {"speed": 5, "deg": 90},
                "clouds": {"all": 30},
            },
        )

    result = OpenWeather(transport(handler), SECRET).current_weather(CITY)
    assert result.temperature_c == 32 and result.wind_speed_kmh == 18
    assert result.valid_at == STAMP and result.precipitation_mm is None and result.uv_index is None
    assert result.humidity_pct is None and result.feels_like_c == 34 and result.cloud_pct == 30
    assert result.observation().city_id == CITY.city_id


def test_openweather_forecast_never_coerces_to_observation():
    result = OpenWeather(
        response(
            200,
            {
                "list": [
                    {
                        "dt": int(STAMP.timestamp()),
                        "rain": {"3h": 0.5},
                        "pop": 0.4,
                    }
                ]
            },
        ),
        SECRET,
    ).forecast(CITY)[0]
    assert result.rain_probability_pct == 40 and result.precipitation_interval_hours == 3
    assert result.source_kind == SourceKind.EXTERNAL_FORECAST
    with pytest.raises(ValueError):
        result.observation()


def test_openweather_pollution_scale_and_empty_forecast():
    http = response(
        200,
        {
            "list": [
                {"dt": int(STAMP.timestamp()), "main": {"aqi": 3}, "components": {"pm2_5": 52}},
            ]
        },
    )
    result = OpenWeather(http, SECRET).pollution(CITY)[0]
    assert result.aqi_scale == AqiScale.OPENWEATHER_1_TO_5
    assert result.concentrations_ug_m3 == {"pm2_5": 52}
    assert OpenWeather(response(200, {"list": []}), SECRET).forecast(CITY) == []


def test_openweather_history_bounds():
    http = response(
        200,
        {
            "list": [
                {"dt": int((STAMP + timedelta(hours=hour)).timestamp()), "main": {"aqi": 3}}
                for hour in (0, 1, 2)
            ]
        },
    )
    results = OpenWeather(http, SECRET).pollution_history(
        CITY,
        start=STAMP,
        end=STAMP + timedelta(hours=2),
    )
    assert len(results) == 2
    with pytest.raises(ValueError):
        OpenWeather(http, SECRET).pollution_history(
            CITY,
            start=STAMP,
            end=STAMP + timedelta(days=2),
        )


def station():
    return {
        "status": "ok",
        "data": {
            "idx": 42,
            "aqi": "132",
            "city": {"geo": [31.51, 74.36]},
            "time": {"iso": "2025-05-01T17:00:00+05:00"},
            "dominentpol": "pm25",
            "iaqi": {"pm25": {"v": 130}, "t": {"v": 29}},
            "attributions": [{"name": "Station authority"}],
        },
    }


def test_aqicn_index_and_utc():
    result = AQICN(response(200, station()), SECRET).coordinate_feed(CITY, as_of=STAMP)
    assert result.valid_at == STAMP and result.station_id == "42"
    assert result.aqi_scale == AqiScale.AQICN_REPORTED
    assert result.pollutant_indices == {"pm25": 130} and not result.concentrations_ug_m3
    assert "Station authority" in result.attribution


def test_aqicn_known_station_uses_same_quality_checks():
    def handler(request):
        assert request.url.path == "/feed/@42/"
        return httpx.Response(200, json=station())

    api = AQICN(transport(handler), SECRET)
    assert api.station_feed(CITY, 42, as_of=STAMP).station_id == "42"
    with pytest.raises(ProviderError, match="unavailable"):
        api.station_feed(CITY, 42, as_of=STAMP + timedelta(hours=7))


@pytest.mark.parametrize(
    "message,category",
    [
        ("Invalid key", "authentication"),
        ("Overusage", "rate_limit"),
        ("Unknown station", "unavailable"),
    ],
)
def test_aqicn_api_errors(message, category):
    with pytest.raises(ProviderError, match=category):
        AQICN(response(200, {"status": "error", "data": message}), SECRET).city_feed(
            CITY,
            as_of=STAMP,
        )


@pytest.mark.parametrize("mode", ["stale", "distance", "missing", "future"])
def test_aqicn_quality_rejection(mode):
    payload = station()
    cutoff = STAMP
    if mode == "stale":
        cutoff += timedelta(hours=7)
    elif mode == "future":
        cutoff -= timedelta(hours=1)
    elif mode == "distance":
        payload["data"]["city"]["geo"] = [42, 75]
    else:
        payload["data"].pop("aqi")
    with pytest.raises(ProviderError) as error:
        AQICN(response(200, payload), SECRET).coordinate_feed(CITY, as_of=cutoff)
    assert error.value.category == ErrorCategory.UNAVAILABLE
    assert (
        error.value.evidence["reason"]
        == {
            "stale": "stale_observation",
            "distance": "station_outside_radius",
            "missing": "missing_aqi",
            "future": "future_observation",
        }[mode]
    )


def test_meteo_archive_units_and_distinct_provenance():
    def handler(request):
        assert request.url.params["timezone"] == "GMT"
        weather = request.url.path.endswith("archive")
        units = {"temperature_2m": "°C"} if weather else {"us_aqi": "USAQI", "uv_index": ""}
        hourly = dict.fromkeys(units, [5, None])
        return httpx.Response(
            200,
            json={
                "hourly_units": units,
                "hourly": {
                    "time": [int(STAMP.timestamp()), int(STAMP.timestamp()) + 3600],
                    **hourly,
                },
            },
        )

    api = OpenMeteo(transport(handler))
    for action, kind in [
        (api.weather_history, SourceKind.REANALYSIS),
        (api.air_archive, SourceKind.EXTERNAL_FORECAST),
    ]:
        results = action(CITY, start=STAMP, end=STAMP + timedelta(hours=2))
        assert len(results) == 2 and results[0].source_kind == kind
        assert results[1].temperature_c is None and results[1].uv_index is None


def test_groq_structured_and_instance_budget():
    settings = Settings(_env_file=None, llm_enabled=True, groq_api_key=SECRET)
    api = GroqGenerator(
        settings,
        response(
            200,
            {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"text":"ok"}'}}],
                "usage": {"total_tokens": 50},
            },
        ),
    )
    assert (
        api.generate_with_metadata(instructions="test", input_text="test").usage.total_tokens == 50
    )
    assert api.generate_with_metadata(instructions="test", input_text="test").status == "budget"


@pytest.mark.parametrize(
    ("enabled", "status", "payload", "expected"),
    [
        (False, 200, {}, "disabled"),
        (True, 429, {}, "rate_limit"),
        (True, 200, {"choices": []}, "invalid_response"),
    ],
)
def test_groq_fallback(enabled, status, payload, expected):
    api = GroqGenerator(
        Settings(_env_file=None, llm_enabled=enabled, groq_api_key=SECRET),
        response(status, payload),
    )
    generated = api.generate_with_metadata(instructions="test", input_text="test", fallback="safe")
    assert generated.text == "safe" and generated.status == expected


def test_report_skips_missing_dotenv_and_omits_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENWEATHER_API_KEY", SECRET)
    env = tmp_path / ".env"
    env.write_text("OPENWEATHER_API_KEY=\n")
    settings = local_settings(env)
    results = run_probes(settings, ["openweather", "geocoding", "aqicn", "hopsworks", "groq"])
    path = save_report(results, tmp_path)
    assert len(results) == 17 and all(r.error_category == "missing_credentials" for r in results)
    saved = path.read_text(encoding="utf-8")
    assert SECRET not in saved and len(loads(saved)) == 17
