"""Composition helpers for the supervised Phase 02 command line."""

import os
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from agentweather.core.exceptions import AgentWeatherError
from agentweather.core.http import JsonTransport
from agentweather.core.settings import Settings
from agentweather.data.hourly_pipeline import Source
from agentweather.data.quality import floor_hour
from agentweather.data.sources.aqicn import AQICN
from agentweather.data.sources.open_meteo import OpenMeteo
from agentweather.data.sources.openweather import OpenWeather
from agentweather.locations.geocoding import city_id_for
from agentweather.schemas.cities import Location


def default_location(settings: Settings) -> Location:
    return Location(
        city_id=city_id_for(
            settings.default_city_country,
            settings.default_city_latitude,
            settings.default_city_longitude,
        ),
        city_name=settings.default_city_name,
        country_code=settings.default_city_country,
        latitude=settings.default_city_latitude,
        longitude=settings.default_city_longitude,
        timezone=settings.default_city_timezone,
    )


@contextmanager
def writer_lock(path: Path = Path("artifacts/phase02/writer.lock")):
    """Single supervised writer on this checkout. Cross-host scheduling is deferred."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise AgentWeatherError("workspace_writer_busy") from None
    try:
        os.close(descriptor)
        yield
    finally:
        path.unlink(missing_ok=True)


@contextmanager
def sources(settings: Settings, *, supplementary: bool = False):
    with httpx.Client(
        limits=httpx.Limits(max_connections=2, max_keepalive_connections=2)
    ) as client:
        http = JsonTransport(client, timeout=settings.provider_timeout_seconds, attempts=2)
        weather = OpenWeather(http, settings.openweather_api_key.get_secret_value())
        aqicn = AQICN(
            http,
            settings.aqicn_api_token.get_secret_value(),
            max_distance_km=settings.aqicn_max_distance_km,
            max_age=timedelta(hours=settings.aqicn_max_age_hours),
        )

        def current_weather(city):
            settings.require_credentials("openweather")
            return [weather.current_weather(city)]

        def current_pollution(city):
            settings.require_credentials("openweather")
            return weather.pollution(city)

        def station(city):
            settings.require_credentials("aqicn")
            return [aqicn.coordinate_feed(city, as_of=datetime.now(UTC))]

        def reanalysis(city):
            day = floor_hour(datetime.now(UTC)).replace(hour=0) - timedelta(days=7)
            return OpenMeteo(http).weather_history(city, start=day, end=day + timedelta(days=1))

        adapters = [
            Source("current_weather", "openweather", current_weather),
            Source("current_pollution", "openweather", current_pollution),
            Source("station", "aqicn", station),
        ]
        if supplementary:
            adapters.append(Source("era5_sample", "open_meteo", reanalysis, historical=True))
        yield adapters
