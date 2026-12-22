"""Version-one Hopsworks group identities and event-time design.

Provisioning and column serialization are deferred until a target project is approved.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureGroupSpec:
    name: str
    primary_key: tuple[str, ...]
    event_time: str
    version: int = 1


def _city_group(name: str, event_time: str, *keys: str) -> FeatureGroupSpec:
    return FeatureGroupSpec(name, ("city_id", *keys), event_time)


FEATURE_GROUPS = (
    _city_group("city_registry", "updated_at"),
    _city_group("raw_weather", "available_at", "source", "source_ref", "available_at"),
    _city_group("raw_air_quality", "available_at", "source", "source_ref", "available_at"),
    _city_group("weather_observations", "observed_at", "observed_at"),
    _city_group("weather_features", "origin", "origin"),
    _city_group("weather_targets", "valid_at", "origin", "horizon_hours", "output"),
    _city_group("weather_forecasts", "issued_at", "origin", "forecast_revision", "horizon_hours"),
    _city_group("forecast_ledger", "updated_at", "task_key"),
    _city_group("weather_alerts", "valid_at", "alert_id"),
    _city_group("weather_reports", "created_at", "report_id"),
    _city_group("model_evaluations", "evaluated_at", "evaluation_id"),
    _city_group("model_champions", "promoted_at", "output"),
    _city_group("agent_decision_logs", "decided_at", "run_id", "decision_id"),
    _city_group("llm_call_logs", "called_at", "run_id", "attempt_id"),
    _city_group("failure_logs", "failed_at", "run_id", "failure_id"),
    _city_group("drift_logs", "checked_at", "run_id", "kind", "metric_key"),
    _city_group("pipeline_runs", "started_at", "run_id"),
    _city_group("explanation_results", "created_at", "explanation_id"),
)
