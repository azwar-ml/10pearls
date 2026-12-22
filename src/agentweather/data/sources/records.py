"""Normalized provider records, including forecast data kept outside Observation."""

from datetime import UTC, datetime

from pydantic import Field, ValidationError

from agentweather.core.http import invalid_response
from agentweather.schemas.cities import CityId, Coordinates
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import Observation, Output, Provenance, SourceKind, WeatherValues


class SourceRecord(WeatherValues):
    city_id: CityId
    provider: str
    source_ref: str
    source_kind: SourceKind
    source_at: UtcTimestamp
    valid_at: UtcTimestamp
    retrieved_at: UtcTimestamp
    issued_at: UtcTimestamp | None = None
    feels_like_c: float | None = None
    pressure_hpa: float | None = Field(default=None, gt=0)
    cloud_pct: float | None = Field(default=None, ge=0, le=100)
    rain_probability_pct: float | None = Field(default=None, ge=0, le=100)
    precipitation_interval_hours: int | None = None
    concentrations_ug_m3: dict[str, float] = Field(default_factory=dict)
    pollutant_indices: dict[str, float] = Field(default_factory=dict)
    station_id: str | None = None
    station_coordinates: Coordinates | None = None
    dominant_pollutant: str | None = None
    attribution: list[str] = Field(default_factory=list)

    def observation(self) -> Observation:
        if self.source_kind == SourceKind.EXTERNAL_FORECAST:
            raise ValueError("external forecasts cannot be stored as observations")
        values = self.model_dump(include=set(WeatherValues.model_fields))
        return Observation(
            **values,
            city_id=self.city_id,
            observed_at=self.valid_at,
            provenance={
                output: Provenance(
                    provider=self.provider,
                    source_ref=self.source_ref,
                    source_kind=self.source_kind,
                    available_at=self.retrieved_at,
                )
                for output in Output
                if values.get(output.value) is not None
            },
        )


def record(**values) -> SourceRecord:
    try:
        return SourceRecord(**values)
    except ValidationError:
        raise invalid_response() from None


def utc_epoch(value) -> datetime:
    try:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError
        return datetime.fromtimestamp(value, UTC)
    except (ValueError, TypeError, OSError, OverflowError):
        raise invalid_response() from None


def aware_utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("expected an aware timestamp")
    return value.astimezone(UTC)


def bounded_window(start: datetime, end: datetime):
    start_utc, end_utc = aware_utc(start), aware_utc(end)
    if end_utc <= start_utc or (end_utc - start_utc).total_seconds() > 86400:
        raise ValueError("provider probes require a positive window of at most 24 hours")
    return start_utc, end_utc


def object_payload(payload) -> dict:
    if not isinstance(payload, dict):
        raise invalid_response()
    return payload


def rows_payload(payload, key: str) -> list[dict]:
    rows = object_payload(payload).get(key)
    if not isinstance(rows, list):
        raise invalid_response()
    return [object_payload(row) for row in rows]


def nonnegative_measurements(payload: dict, allowed: set[str]) -> dict[str, float]:
    values = {}
    for key in allowed & payload.keys():
        value = payload[key]
        if value is None:
            continue
        if type(value) not in (float, int) or not 0 <= value < float("inf"):
            raise invalid_response()
        values[key] = float(value)
    return values
