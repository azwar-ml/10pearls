"""Scoped TreeSHAP explanations for preserved scalar Random Forest outputs."""

import numpy as np
import pandas as pd

from agentweather.models.candidates import FittedCalendarModel
from agentweather.models.reference import calendar
from agentweather.monitoring.drift import FEATURE_NAMES
from agentweather.schemas.weather import Output


def explain_random_forest(model: FittedCalendarModel, times: pd.DatetimeIndex) -> dict:
    if model.name != "random_forest" or model.output in (
        Output.WIND_DIRECTION,
        Output.AQI,
        Output.UV,
    ):
        return {"status": "unsupported", "reason": "unsupported_model_or_output_transform"}
    if (
        not len(times)
        or len(times) > 24
        or times.tz is None
        or not times.is_unique
        or not times.is_monotonic_increasing
        or times.min() <= model.trained_through
    ):
        raise ValueError("invalid explanation window")
    import shap

    inputs = calendar(times, model.zone)
    explainer = shap.TreeExplainer(
        model.model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
        feature_names=list(FEATURE_NAMES),
    )
    values = np.asarray(explainer.shap_values(inputs, check_additivity=True))
    if values.shape != inputs.shape:
        raise ValueError("unexpected scalar SHAP shape")
    scale = float(model.scale[0])
    offset = float(model.mean[0])
    baseline = float(np.asarray(explainer.expected_value).item()) * scale + offset
    contributions = values * scale
    prediction = np.asarray(model.model.predict(inputs)).reshape(-1) * scale + offset
    residual = float(np.max(np.abs(prediction - baseline - contributions.sum(axis=1))))
    if not np.isfinite(residual) or residual > 1e-6:
        raise ValueError("SHAP additivity check failed")
    mean_abs = np.mean(np.abs(contributions), axis=0)
    return {
        "status": "explained",
        "method": "tree_shap_path_dependent",
        "scale": "raw_probability_fraction"
        if model.output == Output.RAIN_PROBABILITY
        else "raw_target_unit",
        "count": len(times),
        "expected_value": baseline,
        "maximum_additivity_error": residual,
        "sample_mean_absolute": dict(zip(FEATURE_NAMES, map(float, mean_abs), strict=True)),
        "points": [
            {
                "valid_at": when.isoformat(),
                "raw_prediction": float(prediction[idx]),
                "contributions": dict(
                    zip(FEATURE_NAMES, map(float, contributions[idx]), strict=True)
                ),
            }
            for idx, when in enumerate(times)
        ],
    }
