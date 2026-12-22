"""Allowlisted provider projections and deterministic risk rules."""

from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agentweather.agents.contracts import Risk, Sample, SourceTerms
from agentweather.core.config import load_policies
from agentweather.data.sources.records import SourceRecord
from agentweather.models.inference import BOUNDS
from agentweather.schemas.alerts import Audience, Severity
from agentweather.schemas.weather import AqiScale, Output, SourceKind


class Rule(BaseModel):
    category: Literal["air_quality", "temperature", "precipitation", "humidity", "uv", "wind"]
    output: Output
    operator: Literal["gte"]
    threshold: float = Field(allow_inf_nan=False)
    severity: Severity


class RiskPolicy(BaseModel):
    schema_version: Literal[1] = 1
    audiences: list[Audience] = Field(min_length=1, max_length=3)
    rules: dict[str, Rule]


def load_risk_policy(path: Path) -> RiskPolicy:
    return RiskPolicy.model_validate(load_policies(path)["alert_rules"])


KINDS = {
    ("openweather", "weather"): SourceKind.MODEL_ESTIMATE,
    ("openweather", "air_pollution"): SourceKind.MODEL_ESTIMATE,
    ("openweather", "forecast"): SourceKind.EXTERNAL_FORECAST,
    ("aqicn", "station_feed"): SourceKind.STATION_MEASUREMENT,
}
FRESH_HOURS = {"aqicn": 6, "openweather": 3}
PRODUCT_FIELDS = {
    "air_pollution": frozenset({Output.AQI}),
    "station_feed": frozenset({Output.AQI}),
    "weather": frozenset(
        {
            Output.TEMPERATURE,
            Output.HUMIDITY,
            Output.PRECIPITATION,
            Output.WIND_SPEED,
            Output.WIND_DIRECTION,
        }
    ),
    "forecast": frozenset(
        {
            Output.TEMPERATURE,
            Output.HUMIDITY,
            Output.PRECIPITATION,
            Output.RAIN_PROBABILITY,
            Output.WIND_SPEED,
            Output.WIND_DIRECTION,
        }
    ),
}
UNITS = {
    Output.TEMPERATURE: "°C",
    Output.HUMIDITY: "%",
    Output.PRECIPITATION: "mm",
    Output.RAIN_PROBABILITY: "%",
    Output.UV: "UV index",
    Output.AQI: "AQI",
    Output.WIND_SPEED: "km/h",
    Output.WIND_DIRECTION: "°",
}


def project(record: SourceRecord, source: SourceTerms, city_id: str, now: datetime) -> Sample:
    """Allowlist numeric facts. Provider text, payloads and references never leave this boundary."""
    kind = KINDS.get((source.provider, record.source_ref))
    if (
        record.city_id != city_id
        or record.provider != source.provider
        or kind != record.source_kind
    ):
        raise ValueError("ineligible provenance")
    if not now - timedelta(hours=FRESH_HOURS[source.provider]) <= record.retrieved_at <= now:
        raise ValueError("invalid retrieval timestamp")
    if record.issued_at and record.issued_at > min(record.valid_at, record.retrieved_at):
        raise ValueError("invalid issuance timestamp")
    fresh_until = record.valid_at + timedelta(hours=FRESH_HOURS[source.provider])
    if kind == SourceKind.EXTERNAL_FORECAST:
        if not now < record.valid_at <= now + timedelta(hours=24):
            raise ValueError("external valid time outside outlook")
        # Forecast validity is the end of serving freshness for a future point.
        if record.issued_at and now - record.issued_at > timedelta(hours=12):
            raise ValueError("stale forecast issuance")
        fresh_until = min(record.valid_at, record.retrieved_at + timedelta(hours=3))
        if record.issued_at:
            fresh_until = min(fresh_until, record.issued_at + timedelta(hours=12))
    elif not record.source_at <= record.valid_at <= record.retrieved_at or fresh_until <= now:
        raise ValueError("stale or invalid observation time")
    if record.aqi is not None:
        expected = (
            AqiScale.AQICN_REPORTED if source.provider == "aqicn" else AqiScale.OPENWEATHER_1_TO_5
        )
        if record.aqi_scale != expected or kind == SourceKind.EXTERNAL_FORECAST:
            raise ValueError("incompatible AQI provenance")
    if record.rain_probability_pct is not None and kind != SourceKind.EXTERNAL_FORECAST:
        raise ValueError("probability is not a current condition")
    values = {out.value: getattr(record, out.value) for out in Output}
    if any(
        value is not None and Output(out) not in PRODUCT_FIELDS[record.source_ref]
        for out, value in values.items()
    ) or (
        record.precipitation_mm is not None
        and record.precipitation_interval_hours
        != (3 if kind == SourceKind.EXTERNAL_FORECAST else 1)
    ):
        raise ValueError("field or duration outside approved product")
    limits = BOUNDS | {Output.RAIN_PROBABILITY: (0, 100), Output.UV: (0, 30)}
    for out, (low, high) in limits.items():
        if (value := values[out.value]) is not None and not low <= value <= high:
            raise ValueError("value outside project quality bounds")
    if not any(value is not None for value in values.values()):
        raise ValueError("no weather fields")
    return Sample(
        **values,
        city_id=city_id,
        source=source,
        product=record.source_ref,
        source_kind=kind,
        valid_at=record.valid_at,
        retrieved_at=record.retrieved_at,
        issued_at=record.issued_at,
        usable_until=fresh_until,
        aqi_scale=record.aqi_scale,
        feels_like_c=record.feels_like_c if record.source_ref == "weather" else None,
        precipitation_interval_hours=record.precipitation_interval_hours,
        station_id=record.station_id if source.provider == "aqicn" else None,
    )


def risks(observations: list[Sample], policy: RiskPolicy, now: datetime) -> list[Risk]:
    results = {}
    for item in observations:
        if not item.valid_at <= now < item.usable_until:
            continue
        if item.source_kind not in (SourceKind.STATION_MEASUREMENT, SourceKind.MODEL_ESTIMATE):
            continue
        for key, rule in policy.rules.items():
            value = getattr(item, rule.output.value)
            if value is None or value < rule.threshold:
                continue
            if rule.output == Output.AQI and item.aqi_scale != AqiScale.US_EPA:
                continue
            if rule.output == Output.RAIN_PROBABILITY or (
                rule.output == Output.PRECIPITATION and item.precipitation_interval_hours != 1
            ):
                continue
            basis = (
                "observed"
                if item.source_kind == SourceKind.STATION_MEASUREMENT
                else "provider_estimate"
            )
            key_data = f"{item.city_id}|{key}|{item.source.provider}|{item.valid_at.isoformat()}"
            risk_id = sha256(key_data.encode()).hexdigest()[:24]
            severity = rule.severity if basis == "observed" else "advisory"
            results[risk_id] = Risk(
                risk_id=risk_id,
                rule_id=key,
                basis=basis,
                output=rule.output,
                source=item.source,
                product=item.product,
                value=value,
                threshold=rule.threshold,
                severity=severity,
                audiences=policy.audiences,
                valid_at=item.valid_at,
                expires_at=item.usable_until,
                aqi_scale=item.aqi_scale,
                precipitation_interval_hours=item.precipitation_interval_hours,
                limitation="Project screening only. Conditions may vary by site and time.",
            )
    return list(results.values())
