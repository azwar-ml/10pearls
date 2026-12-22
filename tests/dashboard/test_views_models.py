"""Model Performance and Explainable AI views: readiness, evidence, states, live isolation."""

from __future__ import annotations

import pytest

from dashboard.services.contracts import (
    Availability,
    ExplanationBundle,
    FeatureContribution,
    Output,
    PredictionExplanation,
)
from dashboard.utils import insights
from dashboard.views.explainability import additivity, driver_lines
from dashboard.views.model_performance import bias_sentence, metric_options
from tests.dashboard.conftest import DUBAI, LAHORE, LONDON, SYDNEY, goto, page_text, raw_markup


def _exceptions(at):
    return list(at.exception)


# ------------------------------------------------------------------ Model Performance


def test_readiness_table_shows_all_outputs_and_problems(make_app):
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    assert not _exceptions(at)
    text = page_text(at)
    for label in (
        "AQI",
        "Temperature",
        "Precipitation",
        "Rain probability",
        "Humidity",
        "UV index",
        "Wind speed",
        "Wind direction",
    ):
        assert label in text, label
    assert "Below baseline" in text  # UV underperforming is not hidden
    assert "Marginal" in text
    assert "Ready" in text
    markup = raw_markup(at)
    # Problems first: the UV row precedes the ready Temperature row.
    assert markup.index("UV index</th>") < markup.index("Temperature</th>")


def test_readiness_verdicts_match_insights(make_app):
    from dashboard.services.demo_service import DemoDashboardDataService

    perf = DemoDashboardDataService().get_model_performance(LONDON)
    assert insights.output_readiness(perf, Output.UV).verdict == "underperforming"
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    assert "not real model results" in page_text(at)


def test_horizon_skill_chart_and_baseline_label(make_app):
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    assert not _exceptions(at)
    charts = at.get("plotly_chart")
    assert len(charts) >= 4
    blob = "".join(str(c.proto) for c in charts)
    assert "Seasonal-naive baseline" in blob
    assert "Promotion threshold" in blob
    assert "Skill vs seasonal-naive baseline" in blob


def test_uv_selection_shows_pending_challenger_and_limitations(make_app):
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    at.selectbox(key="models_output").select(Output.UV).run()
    assert not _exceptions(at)
    text = page_text(at)
    assert "Pending" in text
    assert "pending validation" in text
    assert "worse than the seasonal-naive baseline" in text.lower() or "Worse than" in text


def test_rain_probability_uses_brier_first(make_app):
    assert metric_options(Output.RAIN_PROBABILITY)[0] == "brier"
    assert metric_options(Output.WIND_DIRECTION) == ["circ_mae"]
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    at.selectbox(key="models_output").select(Output.RAIN_PROBABILITY).run()
    assert not _exceptions(at)
    assert "Brier" in page_text(at)


def test_wind_direction_circular_metric(make_app):
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    at.selectbox(key="models_output").select(Output.WIND_DIRECTION).run()
    assert not _exceptions(at)
    assert "Circular MAE" in page_text(at) or "Circular MAE" in raw_markup(at)


def test_error_stats_and_bias_explanation(make_app):
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    text = page_text(at)
    for token in ("Bias (mean error)", "MAE", "RMSE", "90th percentile", "Reading the bias"):
        assert token in text, token
    assert "positive bias" in text.lower() or "balance out" in text.lower()


def test_bias_sentence_sign():
    assert "over-predicts" in bias_sentence(1.2, "°C")
    assert "under-predicts" in bias_sentence(-0.4, "°C")
    assert "balance" in bias_sentence(0.0, "°C")


def test_summarize_errors_stats():
    stats = insights.summarize_errors([1.0, -1.0, 2.0, -2.0])
    assert stats is not None
    assert stats["bias"] == pytest.approx(0.0)
    assert stats["mae"] == pytest.approx(1.5)
    assert stats["n"] == 4


def test_training_history_in_expander(make_app):
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    labels = [e.label for e in at.expander]
    assert any("Training history" in lbl for lbl in labels)


@pytest.mark.parametrize("city_id", [DUBAI, SYDNEY])
def test_not_initialized_or_insufficient_states(make_app, city_id):
    at = make_app("demo", city_id)
    goto(at, "model_performance")
    assert not _exceptions(at)
    text = page_text(at).lower()
    assert "pending training" in text
    assert len(at.get("plotly_chart")) == 0


def test_lahore_renders(make_app):
    at = make_app("demo", LAHORE)
    goto(at, "model_performance")
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) >= 1


def test_live_mode_models_unavailable(make_app):
    at = make_app("unavailable", LONDON)
    goto(at, "model_performance")
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) == 0
    assert "live mode" in page_text(at).lower()
    assert "Below baseline" not in page_text(at)


# ------------------------------------------------------------------ Explainable AI


def _pe(contribs, base=10.0, pred=None):
    total = base + sum(c for _, _, c in contribs)
    return PredictionExplanation(
        valid_at="2026-03-14T07:00:00Z",
        horizon_hours=3,
        base_value=base,
        predicted_value=total if pred is None else pred,
        contributions=[
            FeatureContribution(feature=f, feature_value=v, contribution=c) for f, v, c in contribs
        ],
    )


def test_driver_lines_derived_from_contributions():
    pe = _pe([("lag_1h", 3.5, 0.8), ("hour_sin", 1.0, -0.3), ("lag_24h", 6.0, 0.1)])
    lines = driver_lines(pe, Output.TEMPERATURE)
    joined = " ".join(lines)
    assert "Largest upward contribution: lag_1h +0.80" in joined
    assert "Largest downward contribution: hour_sin -0.30" in joined
    assert "Predicted temperature" in joined


def test_additivity_flags_mismatch():
    assert additivity(_pe([("a", 1.0, 0.5)]))[0]
    assert not additivity(_pe([("a", 1.0, 0.5)], pred=99.0))[0]


def test_xai_page_summary_and_sections(make_app):
    at = make_app("demo", LONDON)
    goto(at, "explainability")
    assert not _exceptions(at)
    text = page_text(at)
    assert "Top drivers for this prediction" in text
    assert "Largest upward contribution" in text or "Largest downward contribution" in text
    assert "not why the weather behaves" in text
    assert "Raises the prediction" in text and "Lowers the prediction" in text
    labels = [e.label for e in at.expander]
    assert any("Technical details" in lbl for lbl in labels)
    assert len(at.get("plotly_chart")) >= 3


def test_xai_never_computes_shap():
    import inspect

    from dashboard.views import explainability

    src = inspect.getsource(explainability)
    assert "import shap" not in src and "TreeExplainer" not in src


def test_xai_wind_direction_unsupported(make_app):
    at = make_app("demo", LONDON)
    goto(at, "explainability")
    at.selectbox(key="xai_output").select(Output.WIND_DIRECTION).run()
    assert not _exceptions(at)
    assert "Explanations not supported for Wind direction" in page_text(at)


def test_xai_not_initialized_dubai(make_app):
    at = make_app("demo", DUBAI)
    goto(at, "explainability")
    assert not _exceptions(at)
    assert "not initialized" in page_text(at).lower()


def test_xai_live_mode_unavailable(make_app):
    at = make_app("unavailable", LONDON)
    goto(at, "explainability")
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) == 0
    assert "live mode" in page_text(at).lower()


def test_xai_empty_bundle_renders_cleanly():
    b = ExplanationBundle(
        city_id="x",
        output=Output.TEMPERATURE,
        availability=Availability(state="available"),
        origin="demo",
    )
    assert b.predictions == []
