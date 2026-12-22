"""Comparable, release-aware metrics for offline reference evaluation."""

import numpy as np
import pandas as pd

from agentweather.models.reference import metrics
from agentweather.schemas.weather import Output


def persistence(
    series: pd.DataFrame, origins: pd.Series, *, clock: pd.DataFrame | None = None
) -> np.ndarray:
    """Carry the latest released valid observation known at each issue time."""
    history = (
        (series if clock is None else clock).reset_index().sort_values(["available_at", "valid_at"])
    )
    history = history.loc[history["valid_at"].eq(history["valid_at"].cummax())]
    requests = pd.DataFrame({"origin": origins.array, "order": np.arange(len(origins))})
    matched = pd.merge_asof(
        requests.sort_values("origin"),
        history,
        left_on="origin",
        right_on="available_at",
        direction="backward",
    ).sort_values("order")
    if clock is None:
        return matched["value"].to_numpy()
    direction = series.reindex(pd.DatetimeIndex(matched["valid_at"]))
    known = direction["available_at"].array <= matched["origin"].array
    return np.where(known, direction["value"], np.nan)


def probability_metrics(actual: np.ndarray, prediction: np.ndarray, *, curve=False) -> dict:
    events = int(np.count_nonzero(actual == 1))
    non_events = len(actual) - events
    predicted_positive = prediction >= 0.5
    positives = int(predicted_positive.sum())
    hits = int(np.count_nonzero(predicted_positive & (actual == 1)))
    bins = np.minimum(np.floor(prediction * 10).astype(int), 9)
    precision = recall = thresholds = np.array([])
    if events and non_events:
        order = np.argsort(-prediction, kind="stable")
        ranked = prediction[order]
        ends = np.r_[np.flatnonzero(np.diff(ranked)), len(actual) - 1]
        cumulative_hits = np.cumsum(actual[order])[ends]
        precision = cumulative_hits / (ends + 1)
        recall = cumulative_hits / events
        thresholds = ranked[ends]
    record = {
        "brier": float(np.mean((actual - prediction) ** 2)),
        "always_dry_brier": events / len(actual),
        "positive_events": events,
        "negative_events": non_events,
        "average_precision": float(np.dot(np.diff(recall, prepend=0), precision))
        if len(recall)
        else None,
        "precision_at_0_5": hits / positives if positives else None,
        "recall_at_0_5": hits / events if events else None,
        "calibration": [
            {
                "lower_inclusive": index / 10,
                "upper": (index + 1) / 10,
                "count": int(mask.sum()),
                "mean_probability": float(prediction[mask].mean()) if mask.any() else None,
                "observed_frequency": float(actual[mask].mean()) if mask.any() else None,
            }
            for index in range(10)
            for mask in [bins == index]
        ],
    }
    if curve and events and non_events:
        record["pr_curve"] = {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": thresholds.tolist(),
        }
    return record


def score_rows(output: Output, rows: pd.DataFrame, predictions: dict[str, np.ndarray]):
    actual = rows["value"].to_numpy()
    horizons = rows["horizon_hours"].to_numpy()
    primary = (
        "brier"
        if output == Output.RAIN_PROBABILITY
        else "circular_mae_degrees"
        if output == Output.WIND_DIRECTION
        else "rmse"
    )
    for horizon in (0, *range(1, 25)):
        scope = np.ones(len(actual), dtype=bool) if not horizon else horizons == horizon
        shared = scope & np.logical_and.reduce([np.isfinite(item) for item in predictions.values()])
        for name, values in predictions.items():
            available = scope & np.isfinite(values)
            summary = {
                "horizon": "all" if not horizon else horizon,
                "model": name,
                "expected": int(scope.sum()),
                "available": int(available.sum()),
                "common": int(shared.sum()),
            }
            if output == Output.RAIN_PROBABILITY and scope.any():
                summary["observed_events"] = int((actual[scope] == 1).sum())
                summary["unique_observed_wet_hours"] = int(
                    rows.loc[scope & (actual == 1), "valid_at"].nunique()
                )
            if shared.any():
                result = (
                    probability_metrics(actual[shared], values[shared], curve=horizon == 24)
                    if output == Output.RAIN_PROBABILITY
                    else metrics(output, actual[shared], values[shared])
                )
                summary.update(result)
            for baseline_name in ("seasonal_naive", "persistence"):
                base = predictions[baseline_name]
                pair = available & np.isfinite(base)
                summary[f"{baseline_name}_pair"] = int(pair.sum())
                if pair.any():
                    candidate = metrics(output, actual[pair], values[pair])[primary]
                    benchmark = metrics(output, actual[pair], base[pair])[primary]
                    summary[f"{baseline_name}_candidate_{primary}"] = candidate
                    summary[f"{baseline_name}_{primary}"] = benchmark
                    summary[f"{baseline_name}_skill"] = (
                        1 - candidate / benchmark if benchmark else None
                    )
            yield summary
