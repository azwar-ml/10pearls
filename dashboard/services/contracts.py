"""Typed, versioned view-model contracts between dashboard pages and data services.

These are presentation contracts. They reuse backend enums and literals from
``agentweather.schemas`` so that a live adapter can map backend records directly.
Every bundle carries an ``Availability`` and a ``DataOrigin`` so pages can always say
where a value came from and never present demonstration or provider data as
AgentWeather ML output.

Schema version: ``DASHBOARD_CONTRACT_VERSION``. Bump on incompatible change.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentweather.schemas.agents import AgentName
from agentweather.schemas.alerts import Audience, Severity
from agentweather.schemas.cities import CityMode, OnboardingStatus
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import AqiScale, Output, SourceKind

DASHBOARD_CONTRACT_VERSION = "1.0.0"

__all__ = [
    "AgentName",
    "Audience",
    "AqiScale",
    "CityMode",
    "OnboardingStatus",
    "Output",
    "Severity",
    "SourceKind",
]

DataMode = Literal["demo", "live", "unavailable"]
"""Service mode. ``demo`` = deterministic fixtures; ``live`` = backend adapters."""

DataOrigin = Literal[
    "demo",  # Deterministic demonstration fixture. Never real.
    "agentweather_ml",  # AgentWeather champion model output.
    "provider_forecast",  # External provider forecast, identified by provider name.
    "observation",  # Measured / model-estimated observation from a provider.
    "retrospective_reference",  # Experimental ERA5 evidence.
    "private_telemetry",  # Bounded local run or attempt records.
    "unavailable",
]

AvailabilityState = Literal["available", "partial", "pending", "not_initialized", "unavailable"]

LifecycleState = Literal[
    "initializing",
    "forecast_ready",
    "insufficient_data",
    "temporarily_unavailable",
]

CacheState = Literal[
    "fresh",
    "cached",
    "refresh_required",
    "refresh_in_progress",
    "stale",
    "expired",
    "unavailable",
    "model_not_initialized",
]

ModelFamily = Literal["seasonal_naive", "sarimax", "random_forest", "lstm"]

AlertCategory = Literal["aqi", "temperature", "precipitation", "humidity", "uv", "wind"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)


class Availability(_Frozen):
    state: AvailabilityState
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.state in ("available", "partial")


AVAILABLE = Availability(state="available")


def unavailable(reason: str) -> Availability:
    return Availability(state="unavailable", reason=reason)


# --------------------------------------------------------------------------- cities


class CitySummary(_Frozen):
    city_id: str
    name: str
    country_code: str
    country_name: str
    region: str | None = None
    latitude: float
    longitude: float
    timezone: str
    mode: CityMode
    active: bool
    onboarding_status: OnboardingStatus
    lifecycle: LifecycleState
    source_capabilities: dict[str, Literal["available", "unavailable", "disabled"]] = Field(
        default_factory=dict
    )
    has_trained_models: bool = False


class CitySearchResult(_Frozen):
    """A read-only search candidate. Selecting it never registers or trains a city."""

    query: str
    candidates: list[CitySummary]
    registered_ids: list[str] = Field(default_factory=list)
    message: str | None = None


# --------------------------------------------------------------------------- cache


class CacheStatus(_Frozen):
    city_id: str
    state: CacheState
    product: Literal["observation", "provider_forecast", "ml_forecast", "hazard"]
    provider: str
    origin: DataOrigin
    model_version: str | None = None
    generated_at: UtcTimestamp | None = None
    last_updated_at: UtcTimestamp | None = None
    fresh_until: UtcTimestamp | None = None
    expires_at: UtcTimestamp | None = None
    note: str | None = None


class RefreshResult(_Frozen):
    """Outcome of an explicit on-demand refresh request from the header action."""

    city_id: str
    accepted: bool
    state: CacheState
    message: str


# --------------------------------------------------------------------------- weather


class CurrentConditions(_Frozen):
    city_id: str
    availability: Availability
    origin: DataOrigin
    provider: str
    source_kind: SourceKind | None = None
    observed_at: UtcTimestamp | None = None
    condition: str | None = None
    condition_icon: str = "partly_cloudy_day"  # Material Symbols name
    temperature_c: float | None = None
    feels_like_c: float | None = None
    high_c: float | None = None
    low_c: float | None = None
    humidity_pct: float | None = Field(default=None, ge=0, le=100)
    precipitation_mm: float | None = Field(default=None, ge=0)
    rain_probability_pct: float | None = Field(default=None, ge=0, le=100)
    uv_index: float | None = Field(default=None, ge=0)
    wind_speed_kmh: float | None = Field(default=None, ge=0)
    wind_direction_deg: float | None = Field(default=None, ge=0, lt=360)
    aqi: float | None = Field(default=None, ge=0)
    aqi_scale: AqiScale | None = None


class SeriesPoint(_Frozen):
    at: UtcTimestamp
    value: float | None
    lower: float | None = None  # Only when genuine uncertainty estimates exist.
    upper: float | None = None


class OutputSeries(_Frozen):
    output: Output
    unit: str
    history: list[SeriesPoint] = Field(default_factory=list)  # Observed, before origin.
    forecast: list[SeriesPoint] = Field(default_factory=list)  # +1h .. +24h.
    model_version: str | None = None
    availability: Availability = AVAILABLE

    @property
    def has_uncertainty(self) -> bool:
        return any(p.lower is not None and p.upper is not None for p in self.forecast)


class ForecastBundle(_Frozen):
    city_id: str
    availability: Availability
    origin: DataOrigin
    provider: str  # "agentweather" for ML output, provider name otherwise.
    run_id: str | None = None
    forecast_origin: UtcTimestamp | None = None  # UTC hour the forecast is issued from.
    issued_at: UtcTimestamp | None = None
    aqi_scale: AqiScale | None = None
    series: dict[Output, OutputSeries] = Field(default_factory=dict)


# --------------------------------------------------------------------------- air quality

PollutantCode = Literal["pm25", "pm10", "co", "no2", "so2", "o3"]


class PollutantReading(_Frozen):
    code: PollutantCode
    value: float | None
    # "concentration" values are µg/m³; "aqicn_subindex" values are unitless AQICN
    # individual indices. Pages must never mix the two in one chart or table column.
    measure: Literal["concentration", "aqicn_subindex"]
    unit: str


class StationInfo(_Frozen):
    station_id: str
    name: str
    latitude: float
    longitude: float
    distance_km: float | None = None
    attribution: str | None = None


class AirQualityReport(_Frozen):
    city_id: str
    availability: Availability
    origin: DataOrigin
    provider: str
    source_kind: SourceKind | None = None
    observed_at: UtcTimestamp | None = None
    aqi: float | None = None
    aqi_scale: AqiScale | None = None
    # Category label only when produced by validated scale-specific rules, else None.
    category: str | None = None
    dominant_pollutant: PollutantCode | None = None
    pollutants: list[PollutantReading] = Field(default_factory=list)
    station: StationInfo | None = None
    history: list[SeriesPoint] = Field(default_factory=list)
    forecast: list[SeriesPoint] = Field(default_factory=list)
    forecast_origin: DataOrigin | None = None


# --------------------------------------------------------------------------- reports & alerts


class AlertView(_Frozen):
    alert_id: str
    city_id: str
    rule_id: str
    category: AlertCategory
    severity: Severity
    audience: Audience
    title: str
    message: str
    issued_at: UtcTimestamp
    valid_from: UtcTimestamp
    valid_until: UtcTimestamp
    forecast_run_id: str
    origin: DataOrigin

    def is_active(self, now: datetime) -> bool:
        return self.valid_from <= now < self.valid_until


class WeatherReport(_Frozen):
    city_id: str
    availability: Availability
    report_id: str | None = None
    generation: Literal["llm", "deterministic_fallback", "demo"] | None = None
    model_identifier: str | None = None
    generated_at: UtcTimestamp | None = None
    period_start: UtcTimestamp | None = None
    period_end: UtcTimestamp | None = None
    headline: str | None = None
    summary: str | None = None
    highlights: list[str] = Field(default_factory=list)
    hazards: list[str] = Field(default_factory=list)
    expected_changes: list[str] = Field(default_factory=list)
    # Audience guidance only when backed by validated rules; None = not supported.
    guidance: dict[Audience, str | None] = Field(default_factory=dict)
    fact_refs: list[str] = Field(default_factory=list)
    forecast_run_id: str | None = None


# --------------------------------------------------------------------------- agents

AgentOutcome = Literal["completed", "skipped", "failed", "pending", "never_run"]


class AgentStatus(_Frozen):
    agent: AgentName
    last_run_at: UtcTimestamp | None = None
    last_outcome: AgentOutcome = "never_run"
    runtime_ms: float | None = None
    calls_24h: int = 0
    failures_24h: int = 0
    pending: bool = False


class AgentEvent(_Frozen):
    decided_at: UtcTimestamp
    run_id: str
    city_id: str
    agent: AgentName
    decision_type: str
    rule_id: str
    decision: str  # Observable decision summary. Never private reasoning.
    outcome: str
    status: Literal["completed", "skipped", "failed"]
    duration_ms: float | None = None


class GraphNode(_Frozen):
    node_id: str
    label: str
    kind: Literal["terminal", "agent", "router"]
    status: Literal["completed", "skipped", "failed", "pending", "idle"] = "idle"
    duration_ms: float | None = None


class GraphEdge(_Frozen):
    source: str
    target: str
    label: str | None = None
    conditional: bool = False
    taken: bool | None = None


class LlmCall(_Frozen):
    called_at: UtcTimestamp
    run_id: str
    provider: str
    model: str
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    status: Literal["success", "failed", "fallback"]
    safe_error_code: str | None = None


class AgentActivity(_Frozen):
    availability: Availability
    origin: DataOrigin
    last_run_id: str | None = None
    statuses: list[AgentStatus] = Field(default_factory=list)
    events: list[AgentEvent] = Field(default_factory=list)
    graph_nodes: list[GraphNode] = Field(default_factory=list)
    graph_edges: list[GraphEdge] = Field(default_factory=list)
    llm_calls: list[LlmCall] = Field(default_factory=list)


# --------------------------------------------------------------------------- models


class ModelMetric(_Frozen):
    model_family: ModelFamily
    model_version: str
    output: Output
    horizon_hours: int = Field(ge=1, le=24)
    rmse: float | None = None
    mae: float | None = None
    r2: float | None = None
    brier: float | None = None  # rain_probability_pct only, on [0, 1] probabilities.
    circular_mae_deg: float | None = None  # wind_direction_deg only.
    n_samples: int = 0


class ModelVersionInfo(_Frozen):
    model_family: ModelFamily
    model_version: str
    output: Output
    role: Literal["champion", "challenger", "retired"]
    training_start: UtcTimestamp
    training_end: UtcTimestamp
    feature_version: str
    registered_at: UtcTimestamp
    validation_status: Literal["passed", "failed", "pending"]


class TrainingHistoryPoint(_Frozen):
    model_family: ModelFamily
    output: Output
    epoch: int
    train_loss: float
    validation_loss: float


class PredictionSample(_Frozen):
    model_family: ModelFamily
    output: Output
    horizon_hours: int
    valid_at: UtcTimestamp
    actual: float
    predicted: float


class ModelPerformance(_Frozen):
    city_id: str
    availability: Availability
    origin: DataOrigin
    metrics: list[ModelMetric] = Field(default_factory=list)
    versions: list[ModelVersionInfo] = Field(default_factory=list)
    history: list[TrainingHistoryPoint] = Field(default_factory=list)
    predictions: list[PredictionSample] = Field(default_factory=list)


# --------------------------------------------------------------------------- analytics


class HistoricalObservation(_Frozen):
    observed_at: UtcTimestamp
    provider: str
    aqi: float | None = None
    temperature_c: float | None = None
    precipitation_mm: float | None = None
    rain_probability_pct: float | None = None
    humidity_pct: float | None = None
    uv_index: float | None = None
    wind_speed_kmh: float | None = None
    wind_direction_deg: float | None = None
    pm25: float | None = None
    pm10: float | None = None
    no2: float | None = None
    o3: float | None = None
    imputed_fields: list[str] = Field(default_factory=list)


class SourceQuality(_Frozen):
    provider: str
    source_kind: SourceKind
    completeness_pct: float
    rejected_pct: float
    median_latency_min: float | None = None
    records: int


class HistoricalAnalytics(_Frozen):
    city_id: str
    availability: Availability
    origin: DataOrigin
    aqi_scale: AqiScale | None = None
    start: UtcTimestamp | None = None
    end: UtcTimestamp | None = None
    observations: list[HistoricalObservation] = Field(default_factory=list)
    feature_availability_pct: dict[str, float] = Field(default_factory=dict)
    source_quality: list[SourceQuality] = Field(default_factory=list)
    min_required_hours: int | None = Field(default=None, gt=0)


# --------------------------------------------------------------------------- explanations


class FeatureImportance(_Frozen):
    feature: str
    importance: float


class ShapSample(_Frozen):
    feature: str
    shap_value: float
    feature_value_norm: float  # Feature value scaled to [0, 1] for colouring only.


class FeatureContribution(_Frozen):
    feature: str
    feature_value: float | None
    contribution: float


class PredictionExplanation(_Frozen):
    valid_at: UtcTimestamp
    horizon_hours: int
    base_value: float
    predicted_value: float
    contributions: list[FeatureContribution]


class DependencePoint(_Frozen):
    feature: str
    feature_value: float
    shap_value: float


class ExplanationBundle(_Frozen):
    city_id: str
    output: Output
    availability: Availability
    origin: DataOrigin
    model_family: ModelFamily | None = None
    model_version: str | None = None
    feature_version: str | None = None
    method: str | None = None  # e.g. "TreeSHAP", "permutation"
    created_at: UtcTimestamp | None = None
    run_id: str | None = None
    global_importance: list[FeatureImportance] = Field(default_factory=list)
    shap_samples: list[ShapSample] = Field(default_factory=list)
    dependence: list[DependencePoint] = Field(default_factory=list)
    predictions: list[PredictionExplanation] = Field(default_factory=list)
    unsupported_note: str | None = None


# --------------------------------------------------------------------------- drift


class DriftCheckView(_Frozen):
    """Mirror of ``agentweather.schemas.drift.DriftCheck`` with an output label."""

    run_id: str
    checked_at: UtcTimestamp
    kind: Literal["feature", "performance"]
    metric_key: str
    output: Output | None = None
    sample_count: int
    score: float | None
    threshold: float
    status: Literal["stable", "drift", "insufficient_data"]
    retraining_request_id: str | None = None


class RetrainingEvent(_Frozen):
    request_id: str
    requested_at: UtcTimestamp
    output: Output
    reason: str
    status: Literal["requested", "cooldown_skipped", "running", "completed", "rejected", "failed"]
    previous_version: str | None = None
    new_version: str | None = None
    completed_at: UtcTimestamp | None = None
    promoted: bool = False


class FeatureDistribution(_Frozen):
    feature: str
    reference: list[float]
    recent: list[float]
    ks_statistic: float | None = None  # Two-sample KS, policy threshold in configs/drift.yaml


class DriftSummary(_Frozen):
    city_id: str
    availability: Availability
    origin: DataOrigin
    data_drift_status: Literal["stable", "drift", "insufficient_data", "unknown"] = "unknown"
    model_drift_status: Literal["stable", "drift", "insufficient_data", "unknown"] = "unknown"
    error_metric: str | None = None
    recent_error: float | None = None
    reference_error: float | None = None
    matured_samples: int = 0
    min_matured_samples: int = 72  # configs/drift.yaml minimum_samples
    cooldown_until: UtcTimestamp | None = None
    checks: list[DriftCheckView] = Field(default_factory=list)
    retraining: list[RetrainingEvent] = Field(default_factory=list)
    distributions: list[FeatureDistribution] = Field(default_factory=list)


# --------------------------------------------------------------------------- system health

ProviderName = Literal["OpenWeather", "AQICN", "Open-Meteo", "Hopsworks", "Groq"]


class ProviderHealth(_Frozen):
    provider: ProviderName
    status: Literal["operational", "degraded", "down", "not_configured", "unknown"]
    latency_ms: float | None = None
    last_success_at: UtcTimestamp | None = None
    failure_rate_pct: float | None = None
    requests_24h: int | None = None
    quota_note: str | None = None


class PipelineRun(_Frozen):
    run_id: str
    job_type: Literal["ingestion", "features", "training", "inference", "agents", "drift"]
    started_at: UtcTimestamp
    completed_at: UtcTimestamp | None = None
    status: Literal["succeeded", "partial", "failed", "running", "skipped"]
    cities: int = 0
    records: int = 0
    failures: int = 0


class CacheStats(_Frozen):
    hits: int
    misses: int
    stale_served: int
    expired_entries: int
    entries: int
    capacity: int

    @property
    def hit_ratio(self) -> float | None:
        total = self.hits + self.misses
        return None if total == 0 else self.hits / total


class LogEntry(_Frozen):
    at: UtcTimestamp
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    component: str
    message: str  # Must already be sanitized by the backend; re-sanitized for display.
    city_id: str | None = None
    run_id: str | None = None


class SystemHealth(_Frozen):
    availability: Availability
    origin: DataOrigin
    providers: list[ProviderHealth] = Field(default_factory=list)
    pipeline_runs: list[PipelineRun] = Field(default_factory=list)
    cache: CacheStats | None = None
    logs: list[LogEntry] = Field(default_factory=list)
    managed_cities: int = 0
    on_demand_cities: int = 0
    forecast_freshness_min: float | None = None
    training_status: str | None = None
