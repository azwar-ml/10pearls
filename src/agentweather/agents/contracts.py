"""Versioned public response and internal graph state."""

from datetime import timedelta
from typing import Literal, Self, TypedDict

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, model_validator

from agentweather.data.sources.records import SourceRecord
from agentweather.models.inference import ReferenceForecast
from agentweather.schemas.alerts import Audience, Severity
from agentweather.schemas.cities import City, CityId, is_synthetic_city
from agentweather.schemas.forecast import UtcHour
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import Output, SourceKind, WeatherValues

Provider = Literal["openweather", "aqicn"]
Stage = Literal[
    "supervisor", "acquire", "quality", "forecast", "verify", "alert", "drift", "report"
]
Outcome = Literal["completed", "skipped", "partial", "failed"]


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request_id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    city_id: CityId
    requested_at: UtcTimestamp
    mode: Literal["live", "replay"] = "live"
    replay_origin: UtcHour | None = None

    @model_validator(mode="after")
    def validate_mode(self) -> Self:
        if is_synthetic_city(self.city_id) or (self.mode == "replay") != (
            self.replay_origin is not None
        ):
            raise ValueError("invalid city or mode")
        return self


class SourceTerms(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    provider: Provider
    license_url: AnyHttpUrl
    attribution: str = Field(min_length=1, max_length=160, pattern=r"^[^<>\x00-\x1f\x7f]+$")
    scope: Literal["private_session_only"] = "private_session_only"
    retention: Literal["disabled"] = "disabled"


class Sample(WeatherValues):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    city_id: CityId
    source: SourceTerms
    product: Literal["weather", "air_pollution", "forecast", "station_feed"]
    source_kind: SourceKind
    valid_at: UtcTimestamp
    retrieved_at: UtcTimestamp
    issued_at: UtcTimestamp | None = None
    usable_until: UtcTimestamp
    rain_probability_pct: float | None = Field(default=None, ge=0, le=100)
    feels_like_c: float | None = Field(default=None, ge=-100, le=100)
    precipitation_interval_hours: Literal[1, 3] | None = None
    station_id: str | None = Field(default=None, pattern=r"^[0-9]{1,16}$")

    @model_validator(mode="after")
    def validate_times(self) -> Self:
        if (
            self.usable_until <= self.retrieved_at
            or (
                self.source_kind == SourceKind.EXTERNAL_FORECAST
                and self.usable_until > self.valid_at
            )
            or (
                self.source_kind != SourceKind.EXTERNAL_FORECAST
                and self.usable_until <= self.valid_at
            )
            or (self.issued_at is not None and self.issued_at > self.retrieved_at)
            or (self.precipitation_mm is None) != (self.precipitation_interval_hours is None)
            or (self.feels_like_c is not None and self.product != "weather")
        ):
            raise ValueError("invalid sample timing or accumulation")
        return self


class Issue(BaseModel):
    stage: Stage
    code: str
    source: Provider | None = None


class Trace(BaseModel):
    stage: Stage
    outcome: Outcome
    code: str
    at: UtcTimestamp


class Risk(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    risk_id: str
    rule_id: str
    basis: Literal["observed", "provider_estimate", "external_forecast"]
    output: Output
    source: SourceTerms
    product: Literal["weather", "air_pollution", "forecast", "station_feed"]
    value: float
    threshold: float
    severity: Severity
    audiences: list[Audience]
    valid_at: UtcTimestamp
    expires_at: UtcTimestamp
    precipitation_interval_hours: Literal[1, 3] | None = None
    aqi_scale: str | None = None
    limitation: str


class Report(BaseModel):
    headline: str
    facts: list[str]
    explanation: str
    mode: Literal["deterministic", "groq_template"]
    official_warning: Literal[False] = False


class Response(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    request_id: str
    execution_id: str
    city: City | None
    requested_at: UtcTimestamp
    evaluated_at: UtcTimestamp
    status: Literal["available", "partial", "unavailable", "experimental"]
    promotion: Literal["blocked"] = "blocked"
    operational_forecast: Literal[None] = None
    disabled_ml_targets: tuple[Literal["aqi"], Literal["uv_index"]] = ("aqi", "uv_index")
    observations: list[Sample] = Field(default_factory=list)
    external_forecasts: list[Sample] = Field(default_factory=list)
    reference_forecast: ReferenceForecast | None = None
    risks: list[Risk] = Field(default_factory=list)
    missing_observation_outputs: list[Output]
    uncertainty: list[str]
    issues: list[Issue] = Field(default_factory=list)
    trace: list[Trace]
    report: Report

    @model_validator(mode="after")
    def verify_scope(self) -> Self:
        if self.city is not None and is_synthetic_city(self.city.city_id):
            raise ValueError("reserved fixture city")
        for item in [*self.observations, *self.external_forecasts]:
            if self.city is None or self.city.city_id != item.city_id:
                raise ValueError("sample belongs to another city")
        if any(
            item.source_kind not in (SourceKind.STATION_MEASUREMENT, SourceKind.MODEL_ESTIMATE)
            or not item.valid_at <= item.retrieved_at <= self.evaluated_at < item.usable_until
            for item in self.observations
        ):
            raise ValueError("invalid observation collection")
        if any(
            item.source_kind != SourceKind.EXTERNAL_FORECAST
            or not item.retrieved_at <= self.evaluated_at < item.usable_until <= item.valid_at
            or item.valid_at > self.evaluated_at + timedelta(hours=24)
            for item in self.external_forecasts
        ):
            raise ValueError("invalid external forecast collection")
        for risk in self.risks:
            if (
                (risk.basis == "provider_estimate" and risk.severity != "advisory")
                or risk.value < risk.threshold
                or not any(
                    risk.source == sample.source
                    and risk.valid_at == sample.valid_at
                    and risk.product == sample.product
                    and risk.expires_at == sample.usable_until
                    and risk.expires_at > self.evaluated_at
                    and risk.value == getattr(sample, risk.output.value)
                    and risk.precipitation_interval_hours == sample.precipitation_interval_hours
                    and risk.aqi_scale == sample.aqi_scale
                    and risk.basis
                    == (
                        "observed"
                        if sample.source_kind == SourceKind.STATION_MEASUREMENT
                        else "provider_estimate"
                    )
                    for sample in self.observations
                )
            ):
                raise ValueError("risk lacks current observation evidence")
        if (self.reference_forecast is not None) != (self.status == "experimental"):
            raise ValueError("invalid retrospective response status")
        if self.reference_forecast is not None and (
            self.city is None
            or self.reference_forecast.city_id != self.city.city_id
            or self.observations
            or self.external_forecasts
            or self.risks
        ):
            raise ValueError("retrospective data crossed a live boundary")
        return self


class State(TypedDict, total=False):
    request: Request
    execution_id: str
    city: City | None
    records: list[tuple[SourceTerms, SourceRecord]]
    observations: list[Sample]
    external_forecasts: list[Sample]
    reference: ReferenceForecast | None
    risks: list[Risk]
    issues: list[Issue]
    trace: list[Trace]
    response: Response
    stage_durations: dict[Stage, float]
    quality_counts: dict[str, int]
    llm_metric: dict | None
