import numpy as np
import pandas as pd
import pytest

from agentweather.models.reference import (
    BASELINE_LAG,
    EvaluationWindow,
    baseline,
    calendar,
    metrics,
    references,
)
from agentweather.schemas.weather import Output

ORIGIN = pd.Timestamp("2025-08-01T00:00Z")


def test_seasonal_baseline_requires_release_at_each_forecast_origin():
    times = pd.date_range(ORIGIN + pd.Timedelta(hours=1), periods=3, freq="h")
    history = pd.DataFrame(
        {"value": [11, 88], "available_at": [ORIGIN, ORIGIN + pd.Timedelta(hours=1)]},
        index=times[:2] - BASELINE_LAG,
    )
    rows = pd.DataFrame({"origin": [ORIGIN] * 3, "valid_at": times})
    result = baseline(history, rows)
    assert result[0] == 11 and np.isnan(result[1:]).all()


def test_reference_collapses_horizons_but_rejects_conflicting_truth():
    rows = pd.DataFrame(
        {
            "output": [Output.TEMPERATURE.value] * 2,
            "valid_at": [ORIGIN] * 2,
            "available_at": [ORIGIN] * 2,
            "value": [1.0, 1.0],
        }
    )
    assert len(references(rows, Output.TEMPERATURE)) == 1
    rows.loc[1, "value"] = 2
    with pytest.raises(ValueError, match="conflicting"):
        references(rows, Output.TEMPERATURE)


def test_common_scoring_window_purges_last_twenty_four_hours():
    end = ORIGIN + pd.Timedelta(days=2)
    rows = pd.DataFrame({"origin": pd.date_range(ORIGIN, end, freq="h", inclusive="left")})
    selected = EvaluationWindow("fold", ORIGIN, ORIGIN, end).score_rows(rows)
    assert len(selected) == 24
    assert (selected["origin"] + pd.Timedelta(hours=24) < end).all()


def test_circular_and_probability_metrics_use_output_domains():
    assert metrics(Output.WIND_DIRECTION, np.array([359]), np.array([1])) == {
        "circular_mae_degrees": 2.0,
    }
    assert metrics(Output.RAIN_PROBABILITY, np.array([1, 0]), np.array([0.5, 0.5])) == {
        "brier": 0.25,
    }
    assert metrics(Output.TEMPERATURE, np.array([2.0, 2.0]), np.array([2.0, 2.0]))["r2"] is None


def test_calendar_features_use_local_hour():
    times = pd.DatetimeIndex([ORIGIN, ORIGIN + pd.Timedelta(hours=24)])
    features = calendar(times, "Asia/Karachi")
    np.testing.assert_allclose(features[0, :4], features[1, :4])
    assert not np.allclose(features[0, :4], calendar(times, "UTC")[0, :4])
