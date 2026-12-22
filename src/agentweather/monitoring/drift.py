"""Descriptive drift and exact, release-aware retrospective performance tracking."""

from datetime import UTC, datetime, timedelta
from typing import Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.stats import ks_2samp

from agentweather.models.reference import SUPPORTED, metrics
from agentweather.schemas.cities import is_synthetic_city
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import Output

PAIR_KEY = ["city_id", "origin", "valid_at", "horizon_hours", "output"]
FEATURE_NAMES = (
    "hour_sin",
    "hour_cos",
    "hour_harmonic_sin",
    "hour_harmonic_cos",
    "year_sin",
    "year_cos",
)


class DriftPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1]
    reference_days: int = Field(gt=0, le=90)
    recent_days: int = Field(gt=0, le=30)
    minimum_samples: int = Field(gt=0, le=2000)
    feature_ks_threshold: float = Field(gt=0, le=1)
    performance_degradation_fraction: float = Field(gt=0, le=10)
    retraining_cooldown_hours: int = Field(gt=0)
    minimum_events_per_window: int = Field(default=20, gt=0)


class Windows(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    start: UtcTimestamp
    recent_start: UtcTimestamp
    end: UtcTimestamp
    evaluated_as_of: UtcTimestamp

    @model_validator(mode="after")
    def chronological(self) -> Self:
        if not self.start < self.recent_start < self.end <= self.evaluated_as_of:
            raise ValueError("invalid monitoring windows")
        return self

    @classmethod
    def trailing(cls, end: datetime, as_of: datetime, policy: DriftPolicy) -> Self:
        recent = end - timedelta(days=policy.recent_days)
        return cls(
            start=recent - timedelta(days=policy.reference_days),
            recent_start=recent,
            end=end,
            evaluated_as_of=as_of,
        )

    def partition(self, values, timestamps):
        return (
            values[(timestamps >= self.start) & (timestamps < self.recent_start)],
            values[(timestamps >= self.recent_start) & (timestamps < self.end)],
        )


def feature_drift(frame: pd.DataFrame, windows: Windows, policy: DriftPolicy) -> list[dict]:
    if (
        set(frame.columns) != set(FEATURE_NAMES)
        or not isinstance(frame.index, pd.DatetimeIndex)
        or frame.index.tz is None
        or not frame.index.is_unique
        or not np.isfinite(frame.to_numpy()).all()
    ):
        raise ValueError("invalid calendar feature matrix")
    results = []
    for feature in FEATURE_NAMES:
        reference, recent = windows.partition(frame[feature], frame.index)
        sufficient = min(len(reference), len(recent)) >= policy.minimum_samples
        score = float(ks_2samp(reference, recent).statistic) if sufficient else None
        results.append(
            {
                "feature": feature,
                "reference_count": len(reference),
                "recent_count": len(recent),
                "ks_distance": score,
                "threshold": policy.feature_ks_threshold,
                "status": "insufficient_data"
                if score is None
                else ("drift" if score >= policy.feature_ks_threshold else "stable"),
            }
        )
    return results


def _verify_pairs(frame: pd.DataFrame, *, city_id: str, output: Output, horizon: int) -> None:
    if (
        not frame["city_id"].eq(city_id).fillna(False).all()
        or not frame["output"].eq(output).fillna(False).all()
        or not frame["horizon_hours"].eq(horizon).fillna(False).all()
        or any(
            not isinstance(frame[column].dtype, pd.DatetimeTZDtype)
            for column in ("origin", "valid_at")
        )
        or not frame["origin"].eq(frame["origin"].dt.tz_convert("UTC").dt.floor("h")).all()
        or not frame["valid_at"].eq(frame["origin"] + pd.Timedelta(hours=horizon)).all()
        or frame.duplicated(PAIR_KEY).any()
    ):
        raise ValueError("invalid or mixed evaluation keys")


def track_performance(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    city_id: str,
    output: Output,
    horizon: int,
    windows: Windows,
    policy: DriftPolicy,
) -> dict:
    if is_synthetic_city(city_id) or output not in SUPPORTED or not 1 <= horizon <= 24:
        raise ValueError("unsupported monitoring target or horizon")
    for frame in (predictions, labels):
        _verify_pairs(frame, city_id=city_id, output=output, horizon=horizon)
    if (
        not isinstance(labels["available_at"].dtype, pd.DatetimeTZDtype)
        or not labels["available_at"].ge(labels["valid_at"]).all()
        or not np.isfinite(labels["actual"]).all()
        or np.isinf(predictions["prediction"]).any()
    ):
        raise ValueError("invalid reference availability or values")
    if output == Output.RAIN_PROBABILITY and (
        not labels["actual"].isin((0, 1)).all()
        or not predictions["prediction"].dropna().between(0, 1).all()
    ):
        raise ValueError("expected event labels and probability fractions")
    if output == Output.WIND_DIRECTION and (
        not (labels["actual"].ge(0) & labels["actual"].lt(360)).all()
        or not predictions["prediction"].dropna().map(lambda x: 0 <= x < 360).all()
    ):
        raise ValueError("expected wind bearings in degrees")
    joined = predictions.merge(labels, on=PAIR_KEY, how="left", validate="one_to_one")
    primary = {
        Output.RAIN_PROBABILITY: "brier",
        Output.WIND_DIRECTION: "circular_mae_degrees",
    }.get(output, "rmse")
    old, new = windows.partition(joined, joined["valid_at"])
    counts = {}
    for name, partition in (("reference", old), ("recent", new)):
        pending = partition["available_at"].gt(windows.evaluated_as_of)
        mature = partition["available_at"].le(windows.evaluated_as_of)
        paired = partition.loc[mature & partition["prediction"].notna()]
        events = int(paired["actual"].eq(1).sum()) if output == Output.RAIN_PROBABILITY else None
        enough_events = (
            events is None or min(events, len(paired) - events) >= policy.minimum_events_per_window
        )
        enough = len(paired) >= policy.minimum_samples
        counts[name] = {
            "issued": len(partition),
            "paired": len(paired),
            "pending": int(pending.sum()),
            "missing_label": int(partition["available_at"].isna().sum()),
            "missing_prediction": int((mature & partition["prediction"].isna()).sum()),
            "wet_events": events,
            "eligible_for_drift": enough and enough_events,
            "metrics": metrics(output, paired["actual"].to_numpy(), paired["prediction"].to_numpy())
            if len(paired)
            else {},
        }
    change = None
    if all(result["eligible_for_drift"] for result in counts.values()):
        baseline = counts["reference"]["metrics"][primary]
        if baseline > 0:
            change = counts["recent"]["metrics"][primary] / baseline - 1
    return {
        "output": output.value,
        "horizon_hours": horizon,
        "primary_metric": primary,
        **counts,
        "relative_degradation": change,
        "threshold": policy.performance_degradation_fraction,
        "status": "insufficient_data"
        if change is None
        else ("drift" if change >= policy.performance_degradation_fraction else "stable"),
    }


def hourly_coverage(series: pd.Series, *, start: datetime, end: datetime, as_of: datetime) -> dict:
    """Count unique released UTC hours, preserving the complete expected denominator."""
    if any(value.utcoffset() is None for value in (start, end, as_of)):
        raise ValueError("expected UTC-aware coverage bounds")
    start, end, as_of = (value.astimezone(UTC) for value in (start, end, as_of))
    if (
        any(value != pd.Timestamp(value).floor("h") for value in (start, end))
        or not start < end <= as_of
        or not isinstance(series.index, pd.DatetimeIndex)
        or series.index.tz is None
        or not series.index.is_unique
        or not isinstance(series.dtype, pd.DatetimeTZDtype)
        or not (series.array >= series.index.array).all()
    ):
        raise ValueError("invalid coverage inputs")
    subset = series.loc[(series.index >= start) & (series.index < end)]
    if not (subset.index == subset.index.tz_convert("UTC").floor("h")).all():
        raise ValueError("reference records must be on exact UTC hours")
    expected = int((end - start) / timedelta(hours=1))
    released = int(subset.le(as_of).sum())
    pending = len(subset) - released
    return {
        "expected_hours": expected,
        "released_hours": released,
        "pending_hours": pending,
        "missing_hours": expected - released - pending,
        "coverage_fraction": released / expected,
    }
