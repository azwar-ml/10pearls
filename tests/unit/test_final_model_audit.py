import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agentweather.models.evaluation import persistence, probability_metrics, score_rows
from agentweather.models.inference import ReferenceInference, constrain
from agentweather.schemas.weather import Output

START = pd.Timestamp("2025-09-01T00:00:00Z")


def test_persistence_respects_publication_revision_and_calm_clock():
    first, second, third = pd.date_range(START, periods=3, freq="h")
    sources = pd.DataFrame(
        {"value": [300.0, 20.0], "available_at": [second, third]}, index=[first, second]
    ).rename_axis("valid_at")
    times = pd.Series([first, second, third])
    assert np.isnan(persistence(sources, times)[0])
    np.testing.assert_array_equal(persistence(sources, times)[1:], [300, 20])
    speed = pd.DataFrame(
        {"value": [2.0, 2.0, 0.0], "available_at": [second, third, third]},
        index=[first, second, third],
    ).rename_axis("valid_at")
    assert np.isnan(persistence(sources, times, clock=speed)[2])


def test_probability_bins_ap_and_baselines_use_matched_rows():
    truth = np.array([0, 1, 1, 0])
    prediction = np.array([0.9, 0.8, 0.8, 0.1])
    stats = probability_metrics(truth, prediction, curve=True)
    assert stats["average_precision"] == pytest.approx(2 / 3)
    assert stats["precision_at_0_5"] == pytest.approx(2 / 3)
    assert stats["recall_at_0_5"] == 1
    assert stats["calibration"][8]["count"] == 2
    assert stats["pr_curve"]["thresholds"] == [0.9, 0.8, 0.1]
    assert probability_metrics(np.zeros(4), prediction)["average_precision"] is None
    rows = pd.DataFrame(
        {
            "value": truth,
            "horizon_hours": [24] * 4,
            "valid_at": pd.date_range(START, periods=4, freq="h"),
        }
    )
    scores = list(
        score_rows(
            Output.RAIN_PROBABILITY,
            rows,
            {
                "candidate": prediction,
                "seasonal_naive": np.array([1, 1, 1, 0]),
                "persistence": np.array([0, np.nan, 1, 0]),
            },
        )
    )
    row = next(
        score for score in scores if score["model"] == "candidate" and score["horizon"] == 24
    )
    assert row["persistence_pair"] == 3 and row["seasonal_naive_pair"] == 4
    assert row["common"] == 3 and row["unique_observed_wet_hours"] == 2


def test_physical_guardrails_fail_closed_on_infinity():
    assert constrain(Output.TEMPERATURE, np.array([-120, 500])).tolist() == [-100, 70]
    assert constrain(Output.PRECIPITATION, np.array([-2, 900])).tolist() == [0, 500]
    assert constrain(Output.WIND_DIRECTION, np.array([-1, 361])).tolist() == [359, 1]
    with pytest.raises(ValueError, match="nonfinite"):
        constrain(Output.HUMIDITY, np.array([np.inf]))
    with pytest.raises(ValueError, match="unavailable"):
        constrain(Output.AQI, np.array([100]))


def test_reference_envelope_scope_horizons_percent_and_calm(tmp_path):
    values = {
        Output.RAIN_PROBABILITY: 0.25,
        Output.WIND_SPEED: 0.4,
        Output.WIND_DIRECTION: 120,
        Output.PRECIPITATION: -5,
    }
    inventory = SimpleNamespace(
        city_id="lahore",
        report={"label_sha256": "label", "dataset": "version", "run_id": "run"},
        fit_cutoff=lambda _: START,
        load=lambda output, *_args, **_kwargs: SimpleNamespace(
            predict=lambda times: np.full(len(times), values.get(output, 20.0)),
        ),
    )
    manifest = {
        "city_id": "lahore",
        "data_class": "real",
        "dataset_version": "version",
        "checksums_sha256": {"labels.csv.gz": "label"},
        "splits": {
            "validation": {
                "start": START.isoformat(),
                "end_exclusive": (START + pd.Timedelta(days=5)).isoformat(),
            },
            "test": {
                "start": (START + pd.Timedelta(days=5)).isoformat(),
                "end_exclusive": (START + pd.Timedelta(days=10)).isoformat(),
            },
        },
    }
    path = tmp_path / "manifest.json"
    content = json.dumps(manifest).encode()
    path.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    engine = ReferenceInference(
        inventory,
        family="lstm",
        timezone="Asia/Karachi",
        dataset_manifest=path,
        dataset_manifest_sha256=digest,
    )
    result = engine.predict(START, city_id="lahore")
    assert result.promotion == "blocked"
    assert [point.horizon_hours for point in result.points] == list(range(1, 25))
    assert result.points[-1].valid_at == START + pd.Timedelta(hours=24)
    assert all(
        point.rain_probability_pct == 25
        and point.precipitation_mm == 0
        and point.aqi is None
        and point.uv_index is None
        and point.wind_direction_deg is None
        and Output.WIND_DIRECTION not in point.model_versions
        for point in result.points
    )
    with pytest.raises(ValueError, match="outside"):
        engine.predict(START + pd.Timedelta(days=4), city_id="lahore")
    with pytest.raises(ValueError, match="outside"):
        engine.predict(START, city_id="london")
    path.write_bytes(content + b" ")
    with pytest.raises(ValueError, match="untrusted"):
        ReferenceInference(
            inventory,
            family="lstm",
            timezone="Asia/Karachi",
            dataset_manifest=path,
            dataset_manifest_sha256=digest,
        )
