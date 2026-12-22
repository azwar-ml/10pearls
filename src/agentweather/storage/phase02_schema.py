"""Versioned Phase 02 tables and projections. Timestamps use UTC epoch milliseconds."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Table:
    name: str
    version: int
    keys: tuple[str, ...]
    time: str
    columns: dict[str, str]


def _table(name, version, keys, time, **columns):
    return Table(name, version, ("city_id", *keys), time, {"city_id": "string", **columns})


CITIES = _table(
    "city_registry",
    1,
    (),
    "updated_at",
    city_name="string",
    english_name="string",
    country_code="string",
    region="string",
    latitude="double",
    longitude="double",
    timezone="string",
    active="boolean",
    onboarding_status="string",
    created_at="bigint",
    updated_at="bigint",
    source_capabilities="string",
)
OBSERVATIONS = _table(
    "weather_observations",
    2,
    ("source_at", "provider", "source_ref", "metric", "station_id"),
    "observed_at",
    observed_at="bigint",
    source_at="bigint",
    provider_at="bigint",
    available_at="bigint",
    issued_at="bigint",
    provider="string",
    source_ref="string",
    source_kind="string",
    station_id="string",
    metric="string",
    value="double",
    unit="string",
    attribution="string",
    interval_hours="bigint",
)
FEATURES = _table(
    "weather_features",
    2,
    ("origin", "feature"),
    "origin",
    origin="bigint",
    feature="string",
    value="double",
    provider="string",
    method="string",
    schema_version="bigint",
)
TARGETS = _table(
    "weather_targets",
    1,
    ("origin", "horizon_hours", "output"),
    "valid_at",
    origin="bigint",
    valid_at="bigint",
    horizon_hours="bigint",
    output="string",
    value="double",
    direction_sin="double",
    direction_cos="double",
    provider="string",
    source_kind="string",
    available_at="bigint",
    unit="string",
    schema_version="bigint",
)
RUNS = _table(
    "pipeline_runs",
    1,
    ("run_id",),
    "started_at",
    run_id="string",
    origin="bigint",
    status="string",
    started_at="bigint",
    completed_at="bigint",
    duration_ms="bigint",
    received="bigint",
    accepted="bigint",
    rejected="bigint",
    persisted="bigint",
    missing="bigint",
    imputed="bigint",
    quality="string",
    latest_feature_origin="bigint",
)
FAILURES = _table(
    "failure_logs",
    1,
    ("run_id", "failure_id"),
    "failed_at",
    run_id="string",
    failure_id="string",
    failed_at="bigint",
    stage="string",
    provider="string",
    error_category="string",
)
TABLES = (CITIES, OBSERVATIONS, FEATURES, TARGETS, RUNS, FAILURES)
CITIES_V2 = Table(CITIES.name, 2, CITIES.keys, CITIES.time, CITIES.columns | {"mode": "string"})
CACHE_STATE = _table(
    "forecast_cache",
    1,
    ("cache_key",),
    "cached_at",
    cache_key="string",
    cached_at="bigint",
    expires_at="bigint",
    product="string",
    provider="string",
    entry="string",
)
# This addendum does not redefine any resource in the approved base plan.
DEMAND_TABLES = (CITIES_V2, CACHE_STATE)


@dataclass(frozen=True)
class View:
    name: str
    table: Table
    columns: tuple[str, ...]
    labels: tuple[str, ...] = ()
    version: int = 1


FEATURE_VALUES = View(
    "weather_feature_inputs",
    FEATURES,
    ("city_id", "origin", "feature", "value"),
)
OBSERVATION_HISTORY = View("weather_observation_history", OBSERVATIONS, tuple(OBSERVATIONS.columns))
TARGET_EVALUATION = View(
    "weather_target_evaluation",
    TARGETS,
    tuple(TARGETS.columns),
    ("value", "direction_sin", "direction_cos"),
)
VIEWS = (FEATURE_VALUES, OBSERVATION_HISTORY, TARGET_EVALUATION)
