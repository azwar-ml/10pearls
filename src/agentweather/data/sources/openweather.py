"""OpenWeather weather, forecast and pollution endpoints."""

from datetime import UTC, datetime

from agentweather.core.http import JsonTransport, invalid_response
from agentweather.data.sources.records import (
    SourceRecord,
    aware_utc,
    bounded_window,
    nonnegative_measurements,
    object_payload,
    record,
    rows_payload,
    utc_epoch,
)
from agentweather.schemas.cities import City
from agentweather.schemas.weather import AqiScale, SourceKind


class OpenWeather:
    def __init__(self, http: JsonTransport, key: str):
        self.http = http
        self.key = key

    def _get(self, city: City, path: str, *, historical_weather: bool = False, **extra):
        host = "history.openweathermap.org" if historical_weather else "api.openweathermap.org"
        return self.http.request(
            "GET",
            f"https://{host}/data/2.5/{path}",
            endpoint=f"openweather.{path}",
            params={"lat": city.latitude, "lon": city.longitude, "appid": self.key, **extra},
        )

    def current_weather(self, city: City) -> SourceRecord:
        payload = object_payload(self._get(city, "weather", units="metric"))
        return _weather(city, payload, "weather", SourceKind.MODEL_ESTIMATE, datetime.now(UTC))

    def forecast(self, city: City) -> list[SourceRecord]:
        rows = rows_payload(self._get(city, "forecast", units="metric"), "list")
        now = datetime.now(UTC)
        return [_weather(city, row, "forecast", SourceKind.EXTERNAL_FORECAST, now) for row in rows]

    def pollution(self, city: City) -> list[SourceRecord]:
        return self._pollution(city, "air_pollution")

    def pollution_history(
        self, city: City, *, start: datetime, end: datetime
    ) -> list[SourceRecord]:
        start, end = bounded_window(start, end)
        records = self._pollution(
            city,
            "air_pollution/history",
            start=int(start.timestamp()),
            end=int(end.timestamp()),
        )
        return [item for item in records if start <= item.valid_at < end]

    def weather_history(self, city: City, *, start: datetime, end: datetime) -> list[SourceRecord]:
        """Explicit subscription-dependent call. Phase 01 probes do not call it."""
        start, end = bounded_window(start, end)
        rows = rows_payload(
            self._get(
                city,
                "history/city",
                historical_weather=True,
                units="metric",
                type="hour",
                start=int(start.timestamp()),
                end=int(end.timestamp()),
            ),
            "list",
        )
        now = datetime.now(UTC)
        records = [
            _weather(city, row, "history/city", SourceKind.MODEL_ESTIMATE, now) for row in rows
        ]
        return [item for item in records if start <= item.valid_at < end]

    def _pollution(self, city: City, path: str, **extra) -> list[SourceRecord]:
        rows = rows_payload(self._get(city, path, **extra), "list")
        now = datetime.now(UTC)
        records = []
        for row in rows:
            stamp = utc_epoch(row.get("dt"))
            aqi = object_payload(row.get("main", {})).get("aqi")
            components = object_payload(row.get("components", {}))
            records.append(
                record(
                    city_id=city.city_id,
                    provider="openweather",
                    source_ref=path,
                    source_kind=SourceKind.MODEL_ESTIMATE,
                    source_at=stamp,
                    valid_at=stamp,
                    retrieved_at=now,
                    aqi=aqi,
                    aqi_scale=AqiScale.OPENWEATHER_1_TO_5 if aqi is not None else None,
                    concentrations_ug_m3=nonnegative_measurements(
                        components,
                        {"pm2_5", "pm10", "co", "no2", "so2", "o3", "no", "nh3"},
                    ),
                )
            )
        return records

    def fetch_live(self, city: City, *, as_of: datetime):
        cutoff = aware_utc(as_of)
        return [
            item.observation()
            for item in [self.current_weather(city), *self.pollution(city)]
            if item.valid_at <= cutoff
        ]

    def fetch_history(self, city: City, *, start: datetime, end: datetime):
        return [item.observation() for item in self.pollution_history(city, start=start, end=end)]


def _weather(city: City, row: dict, path: str, kind: SourceKind, now: datetime) -> SourceRecord:
    stamp = utc_epoch(row.get("dt"))
    main = object_payload(row.get("main", {}))
    wind = object_payload(row.get("wind", {}))
    rain = object_payload(row.get("rain", {}))
    hour = "3h" if kind == SourceKind.EXTERNAL_FORECAST else "1h"
    amount = rain.get(hour)
    speed = wind.get("speed")
    probability = row.get("pop") if kind == SourceKind.EXTERNAL_FORECAST else None
    direction = wind.get("deg")
    if any(type(value) not in (int, float) for value in (speed, probability) if value is not None):
        raise invalid_response()
    return record(
        city_id=city.city_id,
        provider="openweather",
        source_ref=path,
        source_kind=kind,
        source_at=stamp,
        valid_at=stamp,
        retrieved_at=now,
        temperature_c=main.get("temp"),
        feels_like_c=main.get("feels_like"),
        humidity_pct=main.get("humidity"),
        pressure_hpa=main.get("pressure"),
        cloud_pct=object_payload(row.get("clouds", {})).get("all"),
        precipitation_mm=amount,
        precipitation_interval_hours=int(hour[0]) if amount is not None else None,
        wind_speed_kmh=speed * 3.6 if speed is not None else None,
        wind_direction_deg=0 if direction == 360 else direction,
        uv_index=row.get("uvi"),
        rain_probability_pct=probability * 100 if probability is not None else None,
    )
