"""Explicit input projection and target alignment for offline view consumers."""

from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime

from agentweather.data.feature_pipeline import SERIES
from agentweather.data.quality import HOUR, PipelinePolicy, epoch
from agentweather.schemas.cities import SYNTHETIC_CITY_PREFIX as SYNTHETIC_CITY_PREFIX
from agentweather.schemas.cities import is_synthetic_city
from agentweather.schemas.weather import Output


def input_names(policy: PipelinePolicy) -> frozenset[str]:
    names = {
        "utc_hour",
        "local_hour",
        "local_weekday",
        "local_monthday",
        "local_month",
        "local_fold",
        "utc_offset_minutes",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "month_sin",
        "month_cos",
        "temperature_humidity_interaction",
    }
    for metric in SERIES:
        names.update(
            f"{metric}{suffix}"
            for suffix in (
                "",
                "_missing",
                "_fallback",
                "_age_hours",
                "_delta_1h",
            )
        )
        names.update(f"{metric}_lag_{lag}h" for lag in policy.lags_hours)
        names.update(
            f"{metric}_{stat}_{width}h"
            for width in policy.rolling_windows_hours
            for stat in ("mean", "min", "max", "std")
        )
    return frozenset(names)


def inputs_by_origin(rows: Iterable[dict], city_id: str, policy: PipelinePolicy):
    if is_synthetic_city(city_id):
        return {}
    allowed = input_names(policy)
    result = defaultdict(dict)
    for row in rows:
        if row["city_id"] == city_id and not _eligible_class(row):
            raise ValueError("training input has non-real provenance")
        if row["city_id"] == city_id and row["feature"] in allowed:
            result[row["origin"]][row["feature"]] = row["value"]
    return dict(result)


def _eligible_class(row: dict) -> bool:
    # Legacy Phase 02 rows lack classification. Tagged rows must affirm real lineage.
    return (
        row.get("data_class", "real") == "real"
        and row.get("synthetic", False) is False
        and not row.get("provider", "").startswith(("phase02b_synthetic", "phase02c_synthetic"))
        and row.get("source_kind") != "external_forecast"
    )


def latest_inputs(rows: Iterable[dict], city_id: str, policy: PipelinePolicy):
    indexed = inputs_by_origin(rows, city_id, policy)
    origin = max(indexed, default=None)
    return None if origin is None else (origin, indexed[origin])


def training_rows(
    features: Iterable[dict],
    targets: Iterable[dict],
    *,
    city_id: str,
    output: Output,
    horizon: int,
    split_end: datetime,
    policy: PipelinePolicy,
):
    """Pair one city/output/horizon and purge labels crossing the split cutoff."""
    if not 1 <= horizon <= 24:
        raise ValueError("invalid horizon")
    indexed = inputs_by_origin(features, city_id, policy)
    scoped = [row for row in targets if row["city_id"] == city_id]
    if indexed and any(not _eligible_class(row) for row in scoped):
        raise ValueError("training target has non-real provenance")
    cutoff = epoch(split_end)
    mature = epoch(split_end - policy.label_delay_hours * HOUR)
    return [
        {
            "origin": row["origin"],
            "inputs": indexed[row["origin"]],
            "label": row["value"],
            "direction_sin": row.get("direction_sin"),
            "direction_cos": row.get("direction_cos"),
        }
        for row in scoped
        if row["output"] == output.value
        and row["horizon_hours"] == horizon
        and row["origin"] in indexed
        and row["valid_at"] == row["origin"] + horizon * 3_600_000
        and row["valid_at"] <= mature
        and row["available_at"] <= cutoff
    ]
