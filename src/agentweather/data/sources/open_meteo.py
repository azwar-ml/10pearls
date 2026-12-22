"""Small Open-Meteo weather reanalysis and archived air-quality forecast windows."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from agentweather.core.http import JsonTransport, invalid_response
from agentweather.data.sources.records import (
    aware_utc,
    bounded_window,
    nonnegative_measurements,
    object_payload,
    record,
    utc_epoch,
)
from agentweather.schemas.cities import City, Coordinates
from agentweather.schemas.weather import AqiScale, SourceKind

_WEATHER = {
    "temperature_2m": ("temperature_c", "°C"),
    "relative_humidity_2m": ("humidity_pct", "%"),
    "precipitation": ("precipitation_mm", "mm"),
    "wind_speed_10m": ("wind_speed_kmh", "km/h"),
    "wind_direction_10m": ("wind_direction_deg", "°"),
    "surface_pressure": ("pressure_hpa", "hPa"),
    "cloud_cover": ("cloud_pct", "%"),
}
_POLLUTANTS = {
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
}
_AIR = dict.fromkeys(sorted(_POLLUTANTS), "μg/m³") | {"uv_index": "", "us_aqi": "USAQI"}


class OpenMeteo:
    def __init__(self, http: JsonTransport, *, now: Callable[[], datetime] | None = None):
        self.http = http
        self.now = now if now is not None else lambda: datetime.now(UTC)

    def weather_history(self, city: City, *, start: datetime, end: datetime):
        start, end = bounded_window(start, end)
        return self._era5(city, start, end, source_ref="weather_archive")

    def era5_history(self, city: City, *, start: datetime, end: datetime):
        """Fetch at most two weeks of native hourly ERA5 data in UTC."""
        start, end = aware_utc(start), aware_utc(end)
        if not timedelta(0) < end - start <= timedelta(days=14):
            raise ValueError("ERA5 chunks must contain at most fourteen days")
        return self._era5(city, start, end, source_ref="era5")

    def _era5(self, city, start, end, *, source_ref):
        points = self._get(
            city,
            "https://archive-api.open-meteo.com/v1/archive",
            "weather_archive",
            {key: unit for key, (_, unit) in _WEATHER.items()},
            start,
            end,
            models="era5",
            temperature_unit="celsius",
            wind_speed_unit="kmh",
            precipitation_unit="mm",
            require_grid=source_ref == "era5",
        )
        return [
            record(
                **self._metadata(city, source_ref, stamp, SourceKind.REANALYSIS, retrieved),
                **{
                    field: 0 if key == "wind_direction_10m" and row[key] == 360 else row[key]
                    for key, (field, _) in _WEATHER.items()
                },
                precipitation_interval_hours=1 if row["precipitation"] is not None else None,
                attribution=[
                    "Open-Meteo (https://open-meteo.com/)",
                    "Copernicus Climate Change Service ERA5 (doi:10.24381/cds.adbb2d47)",
                    "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
                ]
                if source_ref == "era5"
                else [],
            )
            for stamp, row, retrieved in points
        ]

    def air_archive(self, city: City, *, start: datetime, end: datetime):
        start, end = bounded_window(start, end)
        points = self._get(
            city,
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            "air_archive",
            _AIR,
            start,
            end,
        )
        return [
            record(
                **self._metadata(city, "air_archive", stamp, SourceKind.EXTERNAL_FORECAST, now),
                aqi=row["us_aqi"],
                aqi_scale=AqiScale.US_EPA if row["us_aqi"] is not None else None,
                uv_index=row["uv_index"],
                concentrations_ug_m3=nonnegative_measurements(row, _POLLUTANTS),
            )
            for stamp, row, now in points
        ]

    def _get(self, city, url, endpoint, units, start, end, *, require_grid=False, **extra):
        payload = object_payload(
            self.http.request(
                "GET",
                url,
                endpoint=f"open_meteo.{endpoint}",
                params={
                    "latitude": city.latitude,
                    "longitude": city.longitude,
                    "start_date": start.date().isoformat(),
                    "end_date": (end - timedelta(microseconds=1)).date().isoformat(),
                    "timezone": "GMT",
                    "timeformat": "unixtime",
                    "hourly": ",".join(units),
                    **extra,
                },
            )
        )
        if require_grid:
            try:
                point = Coordinates(latitude=payload["latitude"], longitude=payload["longitude"])
                offset = payload["utc_offset_seconds"]
            except (ValueError, KeyError, TypeError):
                raise invalid_response() from None
            longitude_gap = abs((point.longitude - city.longitude + 180) % 360 - 180)
            if offset != 0 or abs(point.latitude - city.latitude) > 0.6 or longitude_gap > 0.6:
                raise invalid_response()
        hourly = object_payload(payload.get("hourly"))
        reported_units = object_payload(payload.get("hourly_units"))
        times = hourly.get("time")
        if not isinstance(times, list):
            raise invalid_response()
        series = {}
        for key, unit in units.items():
            values = hourly.get(key)
            if values is None:
                series[key] = [None] * len(times)
            elif (
                not isinstance(values, list)
                or len(values) != len(times)
                or str(reported_units.get(key)).replace("µ", "μ") != unit
            ):
                raise invalid_response()
            else:
                series[key] = values
        now = aware_utc(self.now())
        result = []
        for index, value in enumerate(times):
            stamp = utc_epoch(value)
            if require_grid and (stamp.minute or stamp.second or stamp.microsecond):
                raise invalid_response()
            if start <= stamp < end:
                result.append((stamp, {key: values[index] for key, values in series.items()}, now))
        return result

    @staticmethod
    def _metadata(city, endpoint, stamp, kind, retrieved):
        return {
            "city_id": city.city_id,
            "provider": "open_meteo",
            "source_ref": endpoint,
            "source_kind": kind,
            "source_at": stamp,
            "valid_at": stamp,
            "retrieved_at": retrieved,
        }
