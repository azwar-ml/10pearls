"""Dashboard-facing contract for aggregate private Phase 06 evidence."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentweather.models.reference import SUPPORTED
from agentweather.monitoring.drift import FEATURE_NAMES, Windows
from agentweather.monitoring.telemetry import DECISION_CODES, SAFE_CODES, Domain, RunKind, RunStatus
from agentweather.schemas.cities import CityId, is_synthetic_city
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import Output


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Latency(Contract):
    sample_count: int
    p50_ms: float | None
    p95_ms: float | None
    max_ms: float | None


class StageHealth(Latency):
    outcomes: dict[str, int]
    decisions: dict[str, int]

    @model_validator(mode="after")
    def closed_decisions(self) -> Self:
        if not set(self.decisions) <= DECISION_CODES:
            raise ValueError("unrecognized stage decision")
        return self


class CounterHealth(Contract):
    total: int | None
    measured_runs: int


class ExecutionHealth(Contract):
    kind: RunKind
    domain: Domain
    start: UtcTimestamp
    end_exclusive: UtcTimestamp
    truncated: bool
    state: Literal["observed", "unavailable"]
    status_counts: dict[RunStatus, int]
    issue_counts: dict[str, int]
    latency: Latency
    stage_metrics: dict[str, StageHealth]
    wording_counts: dict[str, int]
    counts: dict[str, CounterHealth]
    latest_execution_at: UtcTimestamp | None

    @model_validator(mode="after")
    def closed_scope(self) -> Self:
        if not set(self.issue_counts) <= SAFE_CODES or not self.start < self.end_exclusive:
            raise ValueError("unrecognized health scope")
        return self


class FeatureShift(Contract):
    feature: str
    reference_count: int
    recent_count: int
    ks_distance: float | None
    threshold: float
    status: Literal["stable", "drift", "insufficient_data"]


class PerformanceWindow(Contract):
    issued: int
    paired: int
    pending: int
    missing_label: int
    missing_prediction: int
    wet_events: int | None
    eligible_for_drift: bool
    metrics: dict[str, float | None]


class Performance(Contract):
    output: Output
    horizon_hours: int = Field(ge=1, le=24)
    primary_metric: str
    reference: PerformanceWindow
    recent: PerformanceWindow
    relative_degradation: float | None
    threshold: float
    status: Literal["stable", "drift", "insufficient_data"]


class Coverage(Contract):
    status: Literal["observed", "unavailable"]
    expected_hours: int
    released_hours: int
    pending_hours: int
    missing_hours: int
    coverage_fraction: float | None


class Contribution(Contract):
    valid_at: UtcTimestamp
    raw_prediction: float
    contributions: dict[str, float]


class Explanation(Contract):
    status: Literal["explained", "unsupported"]
    reason: str | None = None
    method: Literal["tree_shap_path_dependent"] | None = None
    scale: Literal["raw_probability_fraction", "raw_target_unit"] | None = None
    count: int | None = None
    expected_value: float | None = None
    maximum_additivity_error: float | None = None
    sample_mean_absolute: dict[str, float] | None = None
    points: list[Contribution] | None = None

    @model_validator(mode="after")
    def consistent_availability(self) -> Self:
        fields = (
            self.method,
            self.scale,
            self.count,
            self.expected_value,
            self.maximum_additivity_error,
            self.sample_mean_absolute,
            self.points,
        )
        if self.status == "unsupported":
            if not self.reason or any(value is not None for value in fields):
                raise ValueError("unsupported outputs cannot contain explanation values")
        elif (
            any(value is None for value in fields)
            or self.reason
            or self.count != len(self.points)
            or not 1 <= self.count <= 24
            or set(self.sample_mean_absolute) != set(FEATURE_NAMES)
            or any(set(point.contributions) != set(FEATURE_NAMES) for point in self.points)
        ):
            raise ValueError("explanation is incomplete")
        return self


class ReferenceEvidence(Contract):
    domain: Literal["retrospective_era5_reference"] = "retrospective_era5_reference"
    attribution: Literal["Open-Meteo ERA5 / Copernicus Climate Change Service"] = (
        "Open-Meteo ERA5 / Copernicus Climate Change Service"
    )
    dataset_version: str
    city_id: CityId
    run_id: str
    family: Literal["random_forest"] = "random_forest"
    feature_signature: str
    policy_sha256: str
    report_sha256: str
    dataset_manifest_sha256: str
    version: str
    windows: Windows
    feature_drift: list[FeatureShift]
    performance: list[Performance]
    coverage: dict[Output, Coverage]
    explanation_origin: UtcTimestamp
    explanations: dict[Output, Explanation]
    unsupported_explanation_families: tuple[Literal["sarimax"], Literal["lstm"]] = (
        "sarimax",
        "lstm",
    )

    @model_validator(mode="after")
    def approved_outputs(self) -> Self:
        if (
            any(item.output not in SUPPORTED for item in self.performance)
            or any(
                target not in SUPPORTED and record.status != "unsupported"
                for target, record in self.explanations.items()
            )
            or any(
                target not in SUPPORTED and record.status != "unavailable"
                for target, record in self.coverage.items()
            )
        ):
            raise ValueError("monitoring includes a disabled model target")
        return self


class MonitoringReport(Contract):
    schema_version: Literal[1] = 1
    city_id: CityId
    generated_at: UtcTimestamp
    scope: Literal["private_review"] = "private_review"
    production_promotion: Literal["blocked"] = "blocked"
    operational_drift: Literal["insufficient_data"] = "insufficient_data"
    retraining_eligible: Literal[False] = False
    disabled_ml_targets: tuple[Literal["aqi"], Literal["uv_index"]] = ("aqi", "uv_index")
    executions: list[ExecutionHealth]
    reference: ReferenceEvidence | None = None

    @model_validator(mode="after")
    def trusted_city(self) -> Self:
        if is_synthetic_city(self.city_id) or (
            self.reference is not None and self.reference.city_id != self.city_id
        ):
            raise ValueError("reserved or conflicting city")
        return self
