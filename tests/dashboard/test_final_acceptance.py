"""Regression tests for the final acceptance pass: live wording, escaping and accessibility."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from conftest import goto, page_text

from dashboard.components import agent_graph, layout, retro_review
from dashboard.components.alerts import alert_card
from dashboard.services.contracts import (
    AgentActivity,
    AgentEvent,
    AlertView,
    Availability,
    CacheStatus,
    ForecastBundle,
    GraphEdge,
    GraphNode,
)
from dashboard.services.review_evidence import ModelScores
from dashboard.theme.tokens import palette
from dashboard.utils import formatting as f
from dashboard.utils.insights import (
    merge_audiences,
    ranked_alerts,
    reliability_factors,
)
from dashboard.views import agent_activity, drift_monitoring

NOW = datetime(2026, 1, 1, 6, tzinfo=UTC)
RUN = "9d77a0a745f44b8f93f13d4393c25bce"
ROOT = Path(__file__).resolve().parents[2]
STAGES = ("supervisor", "acquire", "quality", "forecast", "verify", "alert", "drift", "report")
AGENT = {"alert": "alert", "drift": "drift", "report": "weather_report"}


# ------------------------------------------------------------------------ formatting


@pytest.mark.parametrize(
    "hostile",
    ["[x](https://a.example)", "**bold**", "`code`", ":red[x]", "$x$", "# title", "a_b_c"],
)
def test_md_neutralises_markdown(hostile):
    out = f.md(hostile)
    for char in "[]*`$#_:":
        assert not re.search(rf"(?<!\\){re.escape(char)}", out), out


def test_md_flattens_lines_and_redacts_but_escape_keeps_validated_ids():
    assert "SECRET123" not in f.md("appid=SECRET123")
    dataset = "lahore-era5-2025-v1-54fa711c9cc18ec7"
    assert "\n" not in f.md("a\n\n# b")
    assert f.md_escape(dataset).replace("\\", "") == dataset


def test_run_ids_are_shortened_not_redacted():
    assert f.fmt_run_id(RUN) == "9d77a0a7…"
    assert f.fmt_run_id("agrun-london-gb-20260314T06Z") == "agrun-london-gb-20260314T06Z"
    assert f.fmt_run_id(None) == f.MISSING


def test_submillisecond_durations_are_not_zero():
    assert f.fmt_ms(0.4) == "<1 ms"


# ------------------------------------------------------------------------ agent graph


def _activity(failed: str | None = None, spacing_ms: int = 0) -> AgentActivity:
    def status(name: str) -> str:
        return (
            "failed"
            if name == failed
            else "skipped"
            if name in ("forecast", "drift")
            else "completed"
        )

    return AgentActivity(
        availability=Availability(state="partial"),
        origin="private_telemetry",
        graph_nodes=[
            GraphNode(
                node_id=n,
                label=n.title(),
                kind="router" if n == "supervisor" else "agent",
                status=status(n),
                duration_ms=0.05,
            )
            for n in STAGES
        ],
        graph_edges=[
            GraphEdge(source=a, target=b, taken=True)
            for a, b in zip(STAGES, STAGES[1:], strict=False)
        ],
        events=[
            AgentEvent(
                event_id=f"e{i}",
                run_id=RUN,
                city_id="lahore",
                agent=AGENT.get(n, "forecast"),
                decided_at=NOW + timedelta(milliseconds=i * spacing_ms),
                decision_type=n,
                decision="recorded",
                rule_id="rule",
                outcome=status(n),
                status=status(n),
            )
            for i, n in enumerate(STAGES)
        ],
        last_run_id=RUN,
    )


def test_every_backend_stage_is_documented_and_no_other():
    source = (ROOT / "src/agentweather/agents/workflow.py").read_text(encoding="utf-8")
    block = re.search(r"for name in \((.*?)\):", source, re.S)
    assert block, "stage list moved in workflow.py"
    assert set(re.findall(r'"(\w+)"', block[1])) == set(agent_graph.STAGE_DOCS) == set(STAGES)


def test_live_summary_counts_stages_and_states_the_recorded_route():
    run = agent_activity._Run(_activity(failed="acquire"), {}, {"lahore": "Lahore"})
    text = " ".join(agent_activity._summary_lines(run))
    assert "5 of 8 stages completed" in text
    assert "Acquire failed" in text and "continued to Quality" in text
    assert "Recorded route: live request" in text
    assert "answered" not in text and "[redacted]" not in text


def test_timeline_of_one_short_run_has_readable_ticks():
    fig = agent_activity._timeline_figure(_activity(spacing_ms=1).events, palette("dark"), "UTC")
    low, high = fig.layout.xaxis.range
    assert high - low >= timedelta(minutes=1)
    assert fig.layout.xaxis.tickformat == "%H:%M:%S"


# ------------------------------------------------------------------------ archived evidence


def _scores(**rmse: float) -> dict[str, ModelScores]:
    return {
        m: ModelScores(compared=10, common_scores={"rmse": v, "r2": -0.5}) for m, v in rmse.items()
    }


def test_baseline_takeaway_reports_models_behind_the_baseline():
    text, behind = retro_review.baseline_takeaway(
        _scores(seasonal_naive=7.3, random_forest=5.8, lstm=7.9)
    )
    assert behind
    assert "lower for Random Forest" in text and "higher for PyTorch LSTM" in text
    assert "below zero" in text


def test_baseline_takeaway_ignores_nan_and_names_unmatched_models():
    scores = _scores(seasonal_naive=7.3, sarimax=float("nan"), random_forest=5.8, lstm=7.9)
    scores["lstm"] = scores["lstm"].model_copy(update={"compared": 4})
    text, behind = retro_review.baseline_takeaway(scores)
    assert "equal" not in text and "SARIMAX" not in text and not behind
    assert "not compared: PyTorch LSTM" in text
    del scores["random_forest"]
    assert "same pairs" in retro_review.baseline_takeaway(scores)[0]


def test_sample_shares_merge_negative_zero():
    assert retro_review.sample_shares([-0.0001, 0.0001]) == {"0.000": 1.0}


def test_disabled_targets_have_a_plain_explanation():
    assert "_" not in retro_review.UNSUPPORTED_TEXT["ml_target_disabled"]


def test_baseline_takeaway_needs_a_baseline():
    assert retro_review.baseline_takeaway(_scores(random_forest=5.8)) is None


def test_without_review_replaces_only_the_adapter_message():
    other = Availability(state="unavailable", reason="Provider timeout.")
    assert retro_review.without_review(other) is other
    adapter = other.model_copy(update={"reason": retro_review._ADAPTER_REVIEW_TEXT})
    assert "private review view" not in retro_review.without_review(adapter).reason
    assert retro_review.without_review(adapter, "Custom.").reason == "Custom."


# ------------------------------------------------------------------------ provider snapshot


def _alert(audience: str, message: str = "42 °C met the 40 threshold.") -> AlertView:
    return AlertView(
        alert_id=f"a-{audience}",
        city_id="lahore",
        rule_id="heat",
        category="temperature",
        severity="advisory",
        audience=audience,
        title="Current-condition screening",
        message=message,
        issued_at=NOW,
        valid_from=NOW,
        valid_until=NOW + timedelta(hours=3),
        forecast_run_id=RUN,
        origin="provider_forecast",
    )


def test_findings_that_differ_only_by_audience_share_one_card():
    alerts = [
        _alert("general_public"),
        _alert("sensitive_groups"),
        _alert("outdoor_workers", "Different advice."),
    ]
    merged = merge_audiences(ranked_alerts(alerts, NOW))
    assert [m[2] for m in merged] == [("general_public", "sensitive_groups"), ("outdoor_workers",)]
    alert, state, audiences = merged[0]
    card = alert_card(palette("dark"), alert, "UTC", NOW, state=state, audiences=audiences)
    assert "General public, Sensitive groups" in card


def test_provider_forecast_does_not_inherit_model_cache_state():
    bundle = ForecastBundle(
        availability=Availability(state="available"),
        city_id="lahore",
        origin="provider_forecast",
        provider="OpenWeather",
        run_id=RUN,
        series={},
    )
    status = CacheStatus(
        city_id="lahore",
        product="ml_forecast",
        state="model_not_initialized",
        provider="agentweather",
        origin="unavailable",
    )
    factors = {x.key: x for x in reliability_factors(bundle, status, NOW)}
    assert factors["freshness"].value == "Not reported"
    assert "9d77a0a7…" in factors["origin"].evidence


# ------------------------------------------------------------------------ charts, a11y, pages


def test_drift_verdicts_sit_right_of_bars_and_threshold():
    ranks = [
        drift_monitoring.FeatureRank(feature="a", ks=0.10, above=False, threshold=0.25),
        drift_monitoring.FeatureRank(feature="b", ks=0.40, above=True, threshold=0.25),
    ]
    fig = drift_monitoring._ranking_figure(ranks, 0.25, palette("dark"))
    labels = next(t for t in fig.data if t.type == "scatter")
    assert len(set(labels.x)) == 1 and labels.x[0] > 0.40


def test_accessibility_script_adds_landmarks_without_external_input():
    script = layout._A11Y_SCRIPT
    assert '"main"' in script or "'main'" in script
    assert "Dashboard pages" in script and "aria-hidden" in script
    assert "http" not in script and "innerHTML" not in script


def test_live_locations_make_no_worldwide_or_untrained_claim(make_app):

    at = goto(make_app("live", None), "global_locations")
    text = page_text(at)
    assert not at.exception
    assert "orldwide" not in text
    assert "model has been trained" not in text  # archived Lahore models exist
    assert "Trained models" not in text and "Operational models" in text


@pytest.mark.parametrize("points", [0, 3])
def test_aqicn_scale_box_needs_a_range(monkeypatch, points):
    from types import SimpleNamespace

    from dashboard.services.contracts import AirQualityReport, SeriesPoint
    from dashboard.views import air_quality

    shown: list[str] = []
    monkeypatch.setattr(air_quality, "html", shown.append)
    monkeypatch.setattr(air_quality, "section", lambda *a, **k: None)
    monkeypatch.setattr(air_quality, "callout", lambda p, text, **k: shown.append(text))
    report = AirQualityReport(
        city_id="london",
        availability=Availability(state="partial"),
        origin="observation",
        provider="AQICN",
        observed_at=NOW,
        aqi=21,
        aqi_scale="aqicn_reported",
        history=[SeriesPoint(at=NOW - timedelta(hours=i), value=20 + i) for i in range(points)],
    )
    air_quality._meaning(SimpleNamespace(palette=palette("dark")), report)
    text = " ".join(shown)
    assert ("aw-aq-panel" in text) is bool(points)
    assert ("The bar shows" in text) is bool(points)
