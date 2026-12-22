import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from agentweather.agents.contracts import Request
from agentweather.agents.policy import load_risk_policy
from agentweather.agents.workflow import WeatherWorkflow
from agentweather.models.candidates import FittedCalendarModel
from agentweather.monitoring.contracts import Explanation, MonitoringReport
from agentweather.monitoring.drift import (
    FEATURE_NAMES,
    DriftPolicy,
    Windows,
    feature_drift,
    hourly_coverage,
    track_performance,
)
from agentweather.monitoring.explain import explain_random_forest
from agentweather.monitoring.ledger import LedgerError, LocalLedger
from agentweather.monitoring.telemetry import RunMetric, summarize
from agentweather.schemas.cities import City
from agentweather.schemas.weather import Output

NOW = datetime(2026, 12, 22, 9, tzinfo=UTC)
POLICY = DriftPolicy(
    schema_version=1,
    reference_days=1,
    recent_days=1,
    minimum_samples=2,
    feature_ks_threshold=0.25,
    performance_degradation_fraction=0.2,
    retraining_cooldown_hours=24,
    minimum_events_per_window=2,
)
WINDOWS = Windows(
    start=NOW - timedelta(days=2),
    recent_start=NOW - timedelta(days=1),
    end=NOW,
    evaluated_as_of=NOW + timedelta(hours=3),
)


def _event(**changes):
    return RunMetric.model_validate(
        {
            "kind": "agents",
            "domain": "private_review",
            "city_id": "lahore",
            "execution_id": "a" * 32,
            "at": NOW,
            "status": "unavailable",
            "duration_ms": 5,
            "issue_codes": ["private_source_policy_disabled"],
        }
        | changes
    )


def test_local_ledger_restart_city_and_time_scope_idempotence_and_conflicts(tmp_path):
    location = tmp_path / "metadata.sqlite3"
    ledger = LocalLedger(location)
    query = dict(
        city_id="lahore",
        kind="agents",
        domain="private_review",
        start=NOW - timedelta(hours=1),
        end=NOW + timedelta(hours=1),
    )
    assert ledger.read(**query) == ([], False) and not location.exists()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(ledger.append, [_event()] * 4))
    ledger.append(_event(city_id="london"))
    ledger.append(_event(execution_id="b" * 32))
    assert len(LocalLedger(location).read(**query)[0]) == 2
    assert ledger.read(**query, limit=1)[1]
    assert ledger.read(**(query | {"end": NOW}))[0] == []
    with pytest.raises(ValueError, match="conflicts"):
        ledger.append(_event(status="partial"))
    assert ledger.read(**query)[0][0].status == "unavailable"
    with pytest.raises(LedgerError, match="local telemetry"):
        LocalLedger(tmp_path).append(_event())


def test_telemetry_scope_unmeasured_counters_and_failure_codes():
    for changes in (
        {"city_id": "phase02b-synthetic-lahore"},
        {"status": "experimental"},
        {"kind": "ingestion", "domain": "retrospective_reference"},
        {"issue_codes": ["untrusted URI or secret"]},
    ):
        with pytest.raises(ValidationError):
            _event(**changes)
    result = summarize([_event()], city_id="lahore", kind="agents", domain="private_review")
    assert result["issue_counts"] == {"private_source_policy_disabled": 1}
    assert result["counts"]["imputed"] == {"total": None, "measured_runs": 0}
    assert result["latency"]["p95_ms"] == 5
    assert (
        summarize([], city_id="lahore", kind="agents", domain="private_review")["state"]
        == "unavailable"
    )


def test_graph_telemetry_does_not_change_weather_or_persist_untrusted_id(tmp_path):
    city = City(
        city_id="lahore",
        name="Lahore",
        country_code="PK",
        timezone="Asia/Karachi",
        latitude=31.52,
        longitude=74.35,
    )
    metrics = []
    engine = WeatherWorkflow(
        resolve_city=lambda city_id: city if city_id == city.city_id else None,
        policy=load_risk_policy(Path("configs")),
        clock=lambda: NOW,
        telemetry=metrics.append,
    )
    request = Request(request_id="caller_marker", city_id="lahore", requested_at=NOW)
    response = engine.invoke(request)
    engine.invoke(request.model_copy(update={"city_id": "untrusted"}))
    assert len(metrics) == 1
    (evidence,) = metrics
    assert evidence.execution_id == response.execution_id
    assert len(evidence.stages) == 8
    assert evidence.stages[-2].code == "no_eligible_operational_pairs"
    assert "caller_marker" not in evidence.model_dump_json()
    bad = WeatherWorkflow(
        resolve_city=lambda _: city,
        policy=load_risk_policy(Path("configs")),
        clock=lambda: NOW,
        telemetry=LocalLedger(tmp_path).append,
    )
    assert bad.invoke(request).status == response.status


def test_feature_ks_and_dst_coverage():
    stamps = pd.date_range(WINDOWS.start, periods=48, freq="h")
    values = np.repeat(np.r_[np.zeros(24), np.ones(24)][:, None], 6, axis=1)
    frame = pd.DataFrame(values, columns=FEATURE_NAMES, index=stamps)
    assert all(item["ks_distance"] == 1 for item in feature_drift(frame, WINDOWS, POLICY))
    london = ZoneInfo("Europe/London")
    start = datetime(2025, 3, 29, tzinfo=london)
    end = datetime(2025, 3, 31, tzinfo=london)
    valid = pd.date_range(start, end, freq="h", inclusive="left")
    released = pd.Series(valid + pd.Timedelta(hours=1), index=valid)
    assert hourly_coverage(released, start=start, end=end, as_of=end)["released_hours"] == 47
    result = hourly_coverage(released.iloc[:-2], start=start, end=end, as_of=end)
    assert result["expected_hours"] == 47 and result["missing_hours"] == 2


def _pair(output, predictions, labels):
    valid = pd.DatetimeIndex(
        [
            WINDOWS.start,
            WINDOWS.start + timedelta(hours=1),
            WINDOWS.recent_start,
            WINDOWS.recent_start + timedelta(hours=1),
        ]
    )
    keys = pd.DataFrame(
        {
            "city_id": "lahore",
            "output": output.value,
            "horizon_hours": 24,
            "origin": valid - pd.Timedelta(hours=24),
            "valid_at": valid,
        }
    )
    return (
        keys.assign(prediction=predictions),
        keys.assign(actual=labels, available_at=valid + pd.Timedelta(hours=1)),
    )


def test_exact_mature_pairs_circular_scoring_and_sparse_rain():
    output = Output.WIND_DIRECTION
    forecasts, labels = _pair(output, [359, 1, 5, 355], [1, 359, 355, 5])

    def evaluate(pred, observations, *, target=output):
        return track_performance(
            pred,
            observations,
            city_id="lahore",
            output=target,
            horizon=24,
            windows=WINDOWS,
            policy=POLICY,
        )

    result = evaluate(forecasts, labels)
    assert result["status"] == "drift"
    assert result["reference"]["metrics"]["circular_mae_degrees"] == 2
    assert result["recent"]["metrics"]["circular_mae_degrees"] == 10
    labels.loc[3, "available_at"] = NOW + timedelta(days=1)
    recent = evaluate(forecasts, labels)["recent"]
    assert recent["pending"] == 1 and recent["missing_label"] == 0 and recent["paired"] == 1
    with pytest.raises(ValueError, match="mixed evaluation"):
        evaluate(forecasts, labels.assign(city_id="london"))
    rain_pred, rain_labels = _pair(Output.RAIN_PROBABILITY, [0.1, 0.1, 0.2, 0.2], [0, 1, 0, 1])
    rain = evaluate(rain_pred, rain_labels, target=Output.RAIN_PROBABILITY)
    assert "brier" in rain["recent"]["metrics"]
    assert rain["status"] == "insufficient_data"


def test_explanation_rescaling_and_consumer_fail_closed(monkeypatch):
    class FakeModel:
        def predict(self, inputs):
            return np.full(len(inputs), 2.0)

    class FakeExplainer:
        expected_value = 0.5

        def __init__(self, *_args, **_kwargs):
            pass

        def shap_values(self, inputs, **_kwargs):
            return np.full(inputs.shape, 0.25)

    monkeypatch.setitem(sys.modules, "shap", SimpleNamespace(TreeExplainer=FakeExplainer))
    fitted = FittedCalendarModel(
        "random_forest",
        Output.TEMPERATURE,
        "UTC",
        pd.Timestamp(NOW - timedelta(days=1)),
        np.array([20.0]),
        np.array([4.0]),
        FakeModel(),
    )
    times = pd.date_range(NOW, periods=24, freq="h")
    result = Explanation.model_validate(explain_random_forest(fitted, times))
    assert result.expected_value == 22 and result.maximum_additivity_error == 0
    assert result.points[0].raw_prediction == 28
    fitted.output = Output.WIND_DIRECTION
    assert explain_random_forest(fitted, times)["status"] == "unsupported"
    with pytest.raises(ValidationError):
        Explanation(status="unsupported", reason="unavailable", expected_value=1)
    with pytest.raises(ValidationError):
        MonitoringReport(city_id="phase02c-synthetic-lahore", generated_at=NOW, executions=[])
