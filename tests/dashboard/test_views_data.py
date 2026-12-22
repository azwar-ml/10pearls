"""Data Analytics and Drift Monitoring views: readiness, KS ranking, states, live mode."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest
from conftest import DUBAI, LONDON, SYDNEY, TORONTO, goto, page_text, raw_markup

from dashboard.services.contracts import (
    Availability,
    DriftSummary,
    FeatureDistribution,
    HistoricalAnalytics,
    RetrainingEvent,
)
from dashboard.services.demo_service import DemoDashboardDataService
from dashboard.views import analytics as an
from dashboard.views import drift_monitoring as dr

POLICY = dict(dr._DEFAULTS)
T0 = datetime(2026, 3, 1, tzinfo=UTC)


def _exceptions(at):
    return list(at.exception)


# ------------------------------------------------------------------ analytics derivations


def _blob(**over):
    base = {
        "feature_availability": {"aqi": 96.4, "uv_index": 80.0},
        "source_quality": [
            {
                "provider": "OpenWeather",
                "source_kind": "model_estimate",
                "completeness_pct": 97.0,
                "rejected_pct": 0.4,
                "median_latency_min": 3.0,
                "records": 100,
            },
            {
                "provider": "AQICN",
                "source_kind": "station_measurement",
                "completeness_pct": 0.0,
                "rejected_pct": 100.0,
                "median_latency_min": None,
                "records": 0,
            },
        ],
        "min_required": 720,
        "origin": "demo",
    }
    base.update(over)
    return base


def _df(n: int, imputed_every: int = 0) -> pd.DataFrame:
    times = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    imp = [["pm25"] if imputed_every and i % imputed_every == 0 else [] for i in range(n)]
    return pd.DataFrame({"observed_at": times, "imputed_fields": imp})


def test_readiness_ready_vs_short():
    ready = an.data_readiness(_df(800), _blob())
    assert ready.ready and ready.shortfall == 0 and ready.hours == 800
    short = an.data_readiness(_df(200), _blob())
    assert not short.ready and short.shortfall == 520
    assert "520 h short" in an.readiness_message(short)
    assert "This demonstration uses a history threshold of 720 h" in an.readiness_message(short)
    assert "The history meets this threshold." in an.readiness_message(ready)


def test_analytics_without_threshold_displays_history_without_readiness_claim(monkeypatch):
    analytics = HistoricalAnalytics(
        city_id="city",
        availability=Availability(state="available"),
        origin="observation",
    )
    assert analytics.min_required_hours is None
    readiness = an.data_readiness(
        _df(800), _blob(origin=analytics.origin, min_required=analytics.min_required_hours)
    )
    assert readiness.ready is None and readiness.shortfall is None
    assert "Training eligibility has not been assessed" in an.readiness_message(readiness)
    cells = []
    monkeypatch.setattr(an, "stat_strip", cells.extend)
    an._readiness_strip(readiness)
    assert next(cell[2] for cell in cells if cell[0] == "History") == "33 d span"


def test_readiness_sources_and_imputed_share():
    r = an.data_readiness(_df(100, imputed_every=4), _blob())
    assert r.lowest_feature == ("uv_index", 80.0)
    assert r.imputed_share_pct == pytest.approx(25.0)
    states = {s.provider: s.state for s in r.sources}
    assert states == {"OpenWeather": "good", "AQICN": "unusable"}
    kinds = {s.provider: s.kind_label for s in r.sources}
    assert kinds["AQICN"] == "Station measurement"
    assert "AQICN returned no usable records" in an.readiness_message(r)
    assert an.source_state(90.0, 1.0) == "caution"
    assert an.source_state(99.0, 6.0) == "caution"


def test_correlation_wind_encoded_as_sin_cos():
    n = 60
    df = pd.DataFrame(
        {f: [float(i % 7) + (j % 3) for i in range(n)] for j, f in enumerate(an.ALL_FIELDS)}
    )
    df["wind_direction_deg"] = [(i * 37) % 360 for i in range(n)]
    corr, labels, fields = an.correlation_matrix(df, None)
    assert "wind_dir_sin" in fields and "wind_dir_cos" in fields
    assert "wind_direction_deg" not in fields
    pair = an.strongest_pair(corr, labels)
    assert pair is not None and {pair[0], pair[1]} != {"Wind dir (sin)", "Wind dir (cos)"}


# ------------------------------------------------------------------ analytics page


def test_analytics_london_leads_with_readiness(make_app):
    at = make_app("demo", LONDON)
    goto(at, "analytics")
    assert not _exceptions(at)
    text = page_text(at)
    assert "Data readiness" in text and "What this means" in text
    markup = raw_markup(at)
    assert "aw-an-sources" in markup and "Station measurement" in markup
    assert "Modeled estimate" in markup and "Reanalysis" in markup
    assert "History" in text
    assert len(at.get("plotly_chart")) >= 1


AN_VIEWS = [
    "Time series",
    "Distributions",
    "Seasonality",
    "Correlations",
    "Pollutants",
    "Wind & rain",
    "Data quality",
]


@pytest.mark.parametrize("view", AN_VIEWS)
def test_analytics_each_view_has_takeaway_and_no_errors(make_app, view):
    at = make_app("demo", LONDON)
    goto(at, "analytics")
    at.get("button_group")[0].set_value(view).run()
    assert not _exceptions(at)
    assert "aw-an-take" in raw_markup(at)


def test_analytics_lahore_unusable_source_and_category_scale(make_app):
    at = make_app("demo", "demo-lahore-pk")
    goto(at, "analytics")
    assert not _exceptions(at)
    text = page_text(at)
    assert "AQICN returned no usable records" in text
    assert "Unusable" in raw_markup(at)


def test_analytics_sydney_partial_history_is_short(make_app):
    at = make_app("demo", SYDNEY)
    goto(at, "analytics")
    assert not _exceptions(at)
    text = page_text(at)
    assert "520 h short" in text or "h short" in text
    assert "demo threshold" in text


def test_analytics_filter_by_source_narrows_selection(make_app):
    at = make_app("demo", LONDON)
    goto(at, "analytics")
    key = next(m.key for m in at.multiselect if m.key.startswith("analytics_sources_"))
    at.multiselect(key=key).set_value(["OpenWeather"]).run()
    assert not _exceptions(at)
    assert "OpenWeather" in page_text(at)


def test_analytics_toronto_renders(make_app):
    at = make_app("demo", TORONTO)
    goto(at, "analytics")
    assert not _exceptions(at)
    assert "Data readiness" in page_text(at)


def test_analytics_live_mode_unavailable(make_app):
    at = make_app("unavailable", None)
    goto(at, "analytics")
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) == 0
    assert "Demonstration" not in page_text(at)


# ------------------------------------------------------------------ drift derivations


def test_worst_status_rule():
    assert dr.worst_status("stable", "drift") == "drift"
    assert dr.worst_status("stable", "insufficient_data") == "insufficient_data"
    assert dr.worst_status("stable", "unknown") == "unknown"
    assert dr.worst_status("stable", "stable") == "stable"


def _dist(name, ks):
    return FeatureDistribution(
        feature=name, reference=[1.0, 2.0], recent=[1.0, 3.0], ks_statistic=ks
    )


def test_ks_ranking_with_threshold():
    ranks = dr.rank_features(
        [_dist("a", 0.1), _dist("b", 0.31), _dist("c", None), _dist("d", 0.25)], 0.25
    )
    assert [r.feature for r in ranks] == ["b", "d", "a", "c"]
    assert [r.above for r in ranks] == [True, True, False, False]
    assert ranks[0].state_text == "Above threshold" and ranks[-1].state_text == "KS not reported"
    assert "2 of 3 features" in dr.ranking_takeaway(ranks)
    calm = dr.rank_features([_dist("a", 0.1)], 0.25)
    assert "No feature crosses the threshold" in dr.ranking_takeaway(calm)
    assert "40%" in dr.ranking_takeaway(calm)


def _summary(**over) -> DriftSummary:
    base = {
        "city_id": "x",
        "availability": {"state": "available"},
        "origin": "demo",
        "data_drift_status": "stable",
        "model_drift_status": "stable",
        "error_metric": "MAE",
        "recent_error": 1.3,
        "reference_error": 1.0,
        "matured_samples": 100,
    }
    base.update(over)
    return DriftSummary.model_validate(base)


def test_error_change_and_verdict():
    d = _summary(model_drift_status="drift")
    assert dr.error_change(d) == pytest.approx(0.3)
    head, detail = dr.verdict_lines(d, POLICY, [])
    assert head == "Drift detected" and "+30.0%" in detail and "+20%" in detail
    assert dr.error_change(_summary(reference_error=None)) is None
    head, detail = dr.verdict_lines(
        _summary(model_drift_status="insufficient_data", matured_samples=40), POLICY, []
    )
    assert head == "Not enough evidence to judge drift yet"
    assert "40 of 72" in detail and "32 more needed" in detail


def test_retraining_lifecycle_steps():
    def ev(status, promoted=False):
        return RetrainingEvent(
            request_id="r",
            requested_at=T0,
            output="temperature_c",
            reason="x",
            status=status,
            promoted=promoted,
        )

    labels = lambda e: [s[0] for s in dr.retraining_steps(e)]  # noqa: E731
    assert labels(ev("completed", True)) == ["Requested", "Running", "Completed", "Promoted"]
    assert labels(ev("completed"))[-1] == "Not promoted"
    assert labels(ev("cooldown_skipped")) == ["Requested", "Skipped (cooldown)"]
    assert labels(ev("rejected"))[-1] == "Rejected"
    assert dr.retraining_steps(ev("running"))[1][1] == "current"
    assert "168 h" in dr.retraining_outcome(ev("cooldown_skipped"), POLICY)


# ------------------------------------------------------------------ drift page


def test_drift_london_overview(make_app):
    at = make_app("demo", LONDON)
    goto(at, "drift_monitoring")
    assert not _exceptions(at)
    text = page_text(at)
    assert "No drift detected" in text
    assert "Rule: overall status is the worst" in text
    assert "336 / 72" in text
    assert "What this means" in text
    assert "Which features moved?" in text and "Policy threshold 0.25" not in text  # in chart only
    assert "Promoted" in text
    assert len(at.get("plotly_chart")) >= 3
    assert at.selectbox(key="drift_feature").value == "temperature_c_lag_1h"  # highest KS first


def test_drift_feature_selection_keeps_key(make_app):
    at = make_app("demo", LONDON)
    goto(at, "drift_monitoring")
    at.selectbox(key="drift_feature").select("pm25_lag_1h").run()
    assert not _exceptions(at)
    assert at.selectbox(key="drift_feature").value == "pm25_lag_1h"
    assert "KS 0.139" in page_text(at)


def test_drift_check_kind_switch(make_app):
    at = make_app("demo", LONDON)
    goto(at, "drift_monitoring")
    at.get("button_group")[0].set_value("performance").run()
    assert not _exceptions(at)
    assert "checks between" in page_text(at)


def test_drift_lahore_cooldown_skipped_lifecycle(make_app):
    at = make_app("demo", "demo-lahore-pk")
    goto(at, "drift_monitoring")
    assert not _exceptions(at)
    markup = raw_markup(at)
    assert "Skipped (cooldown)" in markup and "cooldown was active" in markup


def test_drift_tokyo_insufficient_data_is_honest(make_app):
    at = make_app("demo", "demo-tokyo-jp")
    goto(at, "drift_monitoring")
    assert not _exceptions(at)
    text = page_text(at)
    assert "Not enough evidence to judge drift yet" in text
    assert "40 of 72" in text and "32 more needed" in text


@pytest.mark.parametrize("city", [DUBAI, SYDNEY])
def test_drift_uninitialized_cities(make_app, city):
    at = make_app("demo", city)
    goto(at, "drift_monitoring")
    assert not _exceptions(at)
    assert "not initialized" in page_text(at).lower()
    assert len(at.get("plotly_chart")) == 0


def test_drift_toronto_renders(make_app):
    at = make_app("demo", TORONTO)
    goto(at, "drift_monitoring")
    assert not _exceptions(at)
    assert "Drift status" in page_text(at)


def test_drift_detected_state_renders(make_app, monkeypatch):
    real = DemoDashboardDataService.get_drift_events

    def patched(self, city_id):
        d = real(self, city_id)
        dists = [
            x.model_copy(
                update={"ks_statistic": 0.41 if x.feature == "pm25_lag_1h" else x.ks_statistic}
            )
            for x in d.distributions
        ]
        return d.model_copy(
            update={
                "data_drift_status": "drift",
                "model_drift_status": "drift",
                "recent_error": 1.2,
                "reference_error": 0.9,
                "distributions": dists,
            }
        )

    monkeypatch.setattr(DemoDashboardDataService, "get_drift_events", patched)
    at = make_app("demo", LONDON)
    goto(at, "drift_monitoring")
    assert not _exceptions(at)
    text = page_text(at)
    assert "Drift detected" in text and "pm25_lag_1h" in text
    assert "above the +20% limit" in text
    assert at.selectbox(key="drift_feature").value == "pm25_lag_1h"


def test_drift_live_mode_unavailable(make_app):
    at = make_app("unavailable", None)
    goto(at, "drift_monitoring")
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) == 0
    assert "demonstration records" not in page_text(at).lower()
