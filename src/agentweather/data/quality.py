"""Canonical, source-specific measurements and fixed-window quality policy."""

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from math import isfinite
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from agentweather.core.config import load_policies
from agentweather.data.sources.records import SourceRecord, aware_utc
from agentweather.schemas.weather import AqiScale, Output, SourceKind

HOUR = timedelta(hours=1)
UNITS = {
    "temperature_c": "celsius",
    "humidity_pct": "percent",
    "pressure_hpa": "hpa",
    "feels_like_c": "celsius",
    "cloud_pct": "percent",
    "wind_speed_kmh": "km/h",
    "wind_direction_deg": "degrees",
    "precipitation_mm": "mm/hour",
    "uv_index": "index",
    "aqi_aqicn": "aqicn_reported",
    "aqi_openweather": "openweather_1_to_5",
    "aqi_modeled": "us_epa",
} | dict.fromkeys(("pm2_5", "pm10", "co", "no2", "so2", "o3", "no", "nh3"), "ug/m3")
_AQI = {
    AqiScale.AQICN_REPORTED: "aqi_aqicn",
    AqiScale.OPENWEATHER_1_TO_5: "aqi_openweather",
    AqiScale.US_EPA: "aqi_modeled",
}
_POLLUTANT_NAMES = {
    "carbon_monoxide": "co",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "ozone": "o3",
}


class PipelinePolicy(BaseModel):
    schema_version: Literal[1] = 1
    retention: dict[str, str] = Field(default_factory=dict)
    priority: tuple[str, ...] = ("openweather", "open_meteo", "aqicn")
    feature_kinds: frozenset[SourceKind] = frozenset(
        {
            SourceKind.MODEL_ESTIMATE,
            SourceKind.STATION_MEASUREMENT,
            SourceKind.HISTORICAL_OBSERVATION,
        }
    )
    max_age_hours: dict[str, int] = Field(
        default_factory=lambda: {"openweather": 3, "aqicn": 6, "open_meteo": 48}
    )
    max_forward_fill_hours: int = Field(default=2, ge=0, le=12)
    source_degradation_fraction: float = Field(default=0.5, gt=0, le=1)
    recovery_hours: int = Field(default=24, ge=1, le=72)
    label_delay_hours: int = Field(default=2, ge=0, le=72)
    feature_presence_hours: int = Field(default=25, ge=1, le=180)
    calendar_only_origins: bool = False
    allow_reanalysis_precipitation: bool = False
    calm_threshold_kmh: float = Field(default=0, ge=0, le=5)
    physical_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)
    label_references: dict[Output, tuple[str, SourceKind]] = Field(default_factory=dict)
    lags_hours: tuple[int, ...] = (1, 3, 6, 12, 24, 48, 168)
    rolling_windows_hours: tuple[int, ...] = (3, 6, 12, 24, 72)
    rain_event_threshold_mm: float = Field(default=0.1, ge=0)
    canonical_aqi_scale: AqiScale = AqiScale.AQICN_REPORTED

    @model_validator(mode="after")
    def check_policy(self):
        if (
            set(self.retention) - self.max_age_hours.keys()
            or any(not value.strip() for value in self.retention.values())
            or any(not 0 < age <= 168 for age in self.max_age_hours.values())
            or len(set(self.priority)) != len(self.priority)
            or any(
                key not in UNITS or not lo < hi for key, (lo, hi) in self.physical_ranges.items()
            )
        ):
            raise ValueError("invalid source approval, priority or quality limits")
        if any(
            not windows
            or len(set(windows)) != len(windows)
            or any(not 0 < size <= 168 for size in windows)
            for windows in (self.lags_hours, self.rolling_windows_hours)
        ):
            raise ValueError("feature windows must be unique and at most 168 hours")
        if any(
            provider not in self.max_age_hours or kind == SourceKind.EXTERNAL_FORECAST
            for provider, kind in self.label_references.values()
        ):
            raise ValueError("invalid target reference")
        for output in (Output.RAIN_PROBABILITY, Output.PRECIPITATION, Output.AQI):
            reference = self.label_references.get(output)
            kinds = {
                SourceKind.STATION_MEASUREMENT,
                SourceKind.HISTORICAL_OBSERVATION,
            }
            if self.allow_reanalysis_precipitation and output != Output.AQI:
                kinds.add(SourceKind.REANALYSIS)
            if reference and reference[1] not in kinds:
                raise ValueError("station or historical observations required for rain and AQI")
        return self

    @property
    def context_hours(self) -> int:
        return max(*self.lags_hours, *self.rolling_windows_hours) + self.max_forward_fill_hours + 1

    @property
    def aqi_metric(self) -> str:
        return _AQI[self.canonical_aqi_scale]

    def permits(self, provider: str) -> bool:
        return bool(self.retention.get(provider, "").strip())


def read_pipeline_policy(config: Path) -> PipelinePolicy:
    documents = load_policies(config)
    features = documents["features"]
    selected = {
        key: features[key]
        for key in (
            "lags_hours",
            "rolling_windows_hours",
            "rain_event_threshold_mm",
            "canonical_aqi_scale",
        )
    }
    return PipelinePolicy.model_validate(documents["pipeline"] | selected)


def floor_hour(instant: datetime) -> datetime:
    return aware_utc(instant).replace(minute=0, second=0, microsecond=0)


def require_hour(instant: datetime) -> datetime:
    aligned = floor_hour(instant)
    if aligned != instant:
        raise ValueError("expected exact UTC hour")
    return aligned


def epoch(instant: datetime) -> int:
    return int(aware_utc(instant).timestamp() * 1000)


def instant(milliseconds: int) -> datetime:
    return datetime.fromtimestamp(milliseconds / 1000, UTC)


@dataclass(frozen=True)
class Measure:
    city_id: str
    source_at: datetime
    available_at: datetime
    provider: str
    source_ref: str
    source_kind: SourceKind
    metric: str
    value: float
    attribution: tuple[str, ...] = ()
    station_id: str = ""
    issued_at: datetime | None = None
    interval_hours: int | None = None
    provider_at: datetime | None = None

    @property
    def hour(self) -> datetime:
        start = floor_hour(self.source_at)
        return start if start == self.source_at else start + HOUR

    @property
    def identity(self) -> tuple:
        return (
            self.city_id,
            self.provider,
            self.source_ref,
            self.source_at,
            self.metric,
            self.station_id,
        )


def _extract(record: SourceRecord) -> dict:
    values = {key: getattr(record, key, None) for key in UNITS if not key.startswith("aqi_")}
    if record.aqi_scale:
        values[_AQI[record.aqi_scale]] = record.aqi
    for key, value in record.concentrations_ug_m3.items():
        canonical = _POLLUTANT_NAMES.get(key, key)
        if UNITS.get(canonical) == "ug/m3":
            values[canonical] = value
    return values


def normalize(
    records: Iterable[SourceRecord],
    *,
    city_id: str,
    as_of: datetime,
    policy: PipelinePolicy,
    live: bool,
    availability: Callable[[SourceRecord], datetime] | None = None,
) -> tuple[list[Measure], Counter]:
    result = {}
    quality = Counter()
    as_of = aware_utc(as_of)
    for record in records:
        provider = record.provider if record.provider in policy.max_age_hours else "unknown"
        reason = _reject(record, city_id, as_of, provider, policy, live)
        if reason:
            quality[(provider, "record", reason)] += 1
            continue
        available_at = aware_utc(availability(record)) if availability else record.retrieved_at
        if not max(record.source_at, record.valid_at) <= available_at <= record.retrieved_at:
            quality[(provider, "record", "invalid_availability")] += 1
            continue
        count = 0
        for metric, value in _extract(record).items():
            if value is None:
                quality[(provider, metric, "missing")] += 1
                continue
            lo, hi = policy.physical_ranges.get(metric, (-float("inf"), float("inf")))
            if not isfinite(value) or not lo <= value <= hi:
                quality[(provider, metric, "invalid_range")] += 1
            elif metric == "precipitation_mm" and record.precipitation_interval_hours != 1:
                quality[(provider, metric, "unsupported_interval")] += 1
            else:
                item = Measure(
                    city_id,
                    record.valid_at,
                    available_at,
                    provider,
                    record.source_ref,
                    record.source_kind,
                    metric,
                    value,
                    tuple(record.attribution),
                    record.station_id or "",
                    record.issued_at,
                    record.precipitation_interval_hours if metric == "precipitation_mm" else None,
                    record.source_at,
                )
                prior = result.get(item.identity)
                if prior is not None:
                    reason = "duplicate" if prior.value == item.value else "source_conflict"
                    quality[(provider, metric, reason)] += 1
                if prior is None or item.available_at < prior.available_at:
                    result[item.identity] = item
                count += 1
        quality[(provider, "record", "accepted" if count else "no_usable_fields")] += 1
    return list(result.values()), quality


def _reject(record, city_id, as_of, provider, policy, live) -> str | None:
    if record.city_id != city_id:
        return "wrong_city"
    if record.source_kind == SourceKind.EXTERNAL_FORECAST:
        return "external_forecast"
    if not policy.permits(provider):
        return "retention_unapproved"
    if (
        record.valid_at > record.retrieved_at
        or record.retrieved_at > as_of
        or record.source_at > record.retrieved_at
        or (record.issued_at is not None and record.issued_at > record.retrieved_at)
    ):
        return "invalid_timestamp"
    if live and as_of - record.valid_at > HOUR * policy.max_age_hours[provider]:
        return "stale"
    return None
