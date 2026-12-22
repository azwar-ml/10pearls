"""Shared intelligence layer: insight derivations, readiness verdicts and safe rendering."""

from __future__ import annotations

from datetime import timedelta

import pytest

from agentweather.schemas.weather import AqiScale, Output
from dashboard.components import intelligence as ui
from dashboard.components.layout import _css_file
from dashboard.services.contracts import (
    AVAILABLE,
    CacheStatus,
    ForecastBundle,
    OutputSeries,
    SeriesPoint,
)
from dashboard.services.demo_service import DemoDashboardDataService
from dashboard.theme.tokens import DARK, LIGHT
from dashboard.utils import insights as ins

LONDON = "demo-london-gb"
LAHORE = "demo-lahore-pk"
DUBAI = "demo-dubai-ae"
SYDNEY = "demo-sydney-au"


@pytest.fixture(scope="module")
def svc() -> DemoDashboardDataService:
    return DemoDashboardDataService()


def _bundle(series: dict[Output, list[float]], *, scale=AqiScale.AQICN_REPORTED, bands=False):
    svc = DemoDashboardDataService()
    origin = svc.now()
    out = {}
    for output, values in series.items():
        pts = [
            SeriesPoint(
                at=origin + timedelta(hours=i + 1),
                value=v,
                lower=(v - 1) if bands else None,
                upper=(v + 1 + i * 0.1) if bands else None,
            )
            for i, v in enumerate(values)
        ]
        out[output] = OutputSeries(output=output, unit="", forecast=pts)
    return ForecastBundle(
        city_id="t",
        availability=AVAILABLE,
        origin="agentweather_ml",
        provider="agentweather",
        forecast_origin=origin,
        aqi_scale=scale,
        series=out,
    )


# ------------------------------------------------------------------------------ policy


def test_alert_rules_read_from_config():
    rules = {r.rule_id: r for r in ins.alert_rules()}
    assert rules["likely_rain"].threshold == 80
    assert rules["strong_wind"].output == "wind_speed_kmh"
    assert 0 < ins.promotion_min_improvement() < 1


# ------------------------------------------------------------------------------ changes


def test_policy_crossing_reports_first_crossing_and_peak():
    b = _bundle({Output.WIND_SPEED: [20, 40, 56, 60, 30]})
    items = [i for i in ins.significant_changes(b, "UTC") if i.key == "policy:strong_wind"]
    assert len(items) == 1
    item = items[0]
    assert item.basis == "policy" and item.tone == "critical"
    assert "56" in item.detail and "60" in item.detail
    assert any("alert_rules.yaml" in e for e in item.evidence)


def test_near_threshold_is_informational_not_alert():
    b = _bundle({Output.HUMIDITY: [70, 80, 86, 84]})
    keys = {i.key: i for i in ins.significant_changes(b, "UTC")}
    assert "approach:humidity_high" in keys
    assert keys["approach:humidity_high"].tone == "info"
    assert "policy:humidity_high" not in keys


def test_aqi_policy_not_applied_to_openweather_category_scale():
    b = _bundle({Output.AQI: [5, 5, 5]}, scale=AqiScale.OPENWEATHER_1_TO_5)
    assert not [i for i in ins.significant_changes(b, "UTC") if "aqi" in i.key]
    b2 = _bundle({Output.AQI: [100, 160]}, scale=AqiScale.US_EPA)
    assert [i for i in ins.significant_changes(b2, "UTC") if i.key == "policy:aqi_high"]


def test_heuristics_are_labelled_and_wind_rotation_direction():
    b = _bundle(
        {
            Output.TEMPERATURE: [2, 6, 11, 4],
            Output.RAIN_PROBABILITY: [10, 30, 70, 20],
            Output.WIND_DIRECTION: [10, 60, 120, 150],
        }
    )
    items = {i.key: i for i in ins.significant_changes(b, "UTC")}
    assert items["temp_swing"].basis == "heuristic"
    assert items["rain_onset"].basis == "heuristic"
    assert "veers" in items["wind_shift"].title  # 10Â° â†’ 150Â° is clockwise
    b2 = _bundle({Output.WIND_DIRECTION: [150, 10]})
    assert "backs" in next(i for i in ins.significant_changes(b2, "UTC")).title


def test_wind_direction_shift_uses_circular_difference():
    assert ins.circular_diff(350, 10) == 20
    b = _bundle({Output.WIND_DIRECTION: [350, 5, 15]})
    assert not [i for i in ins.significant_changes(b, "UTC") if i.key == "wind_shift"]


def test_no_series_means_no_insights(svc):
    assert ins.significant_changes(None, "UTC") == []
    assert ins.significant_changes(svc.get_forecast(SYDNEY), "Australia/Sydney") == []


# ------------------------------------------------------------------------------ risks


def test_ranked_alerts_orders_active_first_and_drops_expired(svc):
    now = svc.now()
    ranked = ins.ranked_alerts(svc.get_alerts(LONDON), now)
    states = [s for _, s in ranked]
    assert states == sorted(states, key=lambda s: 0 if s == "active" else 1)
    assert all(a.valid_until > now for a, _ in ranked)
    for a, s in ranked:
        assert (a.valid_from <= now) == (s == "active")


# ------------------------------------------------------------------------------ reliability


def test_reliability_factors_never_combine_into_a_score(svc):
    b = svc.get_forecast(LONDON)
    statuses = svc.get_cache_status(LONDON)
    factors = ins.reliability_factors(b, statuses[0], svc.now(), svc.get_model_performance(LONDON))
    assert [f.key for f in factors] == ["origin", "freshness", "uncertainty", "model"]
    assert all(f.state in ("good", "caution", "poor", "unknown") for f in factors)
    assert not any("score" in f.value.lower() for f in factors)


def test_provider_forecast_flagged_as_not_validated(svc):
    f = ins.origin_factor(svc.get_forecast(DUBAI))
    assert f.state == "caution"
    assert "not produced or validated" in f.evidence


def test_uncertainty_factor_does_not_imply_intervals_when_absent(svc):
    f = ins.uncertainty_factor(svc.get_forecast(DUBAI))
    assert f.state == "unknown" and "point values only" in f.evidence


@pytest.mark.parametrize(
    "state,expected",
    [("fresh", "good"), ("stale", "caution"), ("expired", "poor"), ("unavailable", "poor")],
)
def test_freshness_factor_maps_every_cache_state(svc, state, expected):
    s = CacheStatus(
        city_id="t", state=state, product="ml_forecast", provider="agentweather", origin="demo"
    )
    assert ins.freshness_factor(s, svc.now()).state == expected


# ------------------------------------------------------------------------------ models


def test_skill_is_relative_to_seasonal_naive(svc):
    rows = ins.skill_table(svc.get_model_performance(LONDON), Output.TEMPERATURE)
    assert rows and all(r.family != "seasonal_naive" for r in rows)
    r = rows[0]
    assert r.skill == pytest.approx(1 - r.value / r.baseline)


def test_readiness_surfaces_poor_performance(svc):
    perf = svc.get_model_performance(LONDON)
    uv = ins.output_readiness(perf, Output.UV)
    assert uv.verdict == "underperforming"
    assert uv.mean_skill is not None and uv.mean_skill < 0
    temp = ins.output_readiness(perf, Output.TEMPERATURE)
    assert temp.verdict == "ready"
    precip = ins.output_readiness(perf, Output.PRECIPITATION)
    assert precip.verdict == "marginal" and precip.notes


def test_readiness_no_data_for_uninitialized_city(svc):
    r = ins.output_readiness(svc.get_model_performance(DUBAI), Output.TEMPERATURE)
    assert r.verdict == "no_data" and r.mean_skill is None


def test_error_summary_statistics():
    stats = ins.summarize_errors([1.0, -1.0, 2.0, -2.0])
    assert stats["bias"] == 0 and stats["mae"] == 1.5
    assert stats["rmse"] == pytest.approx((10 / 4) ** 0.5)
    assert ins.summarize_errors([]) is None


# ------------------------------------------------------------------------------ summary


def test_executive_summary_uses_returned_values_only(svc):
    city = svc.get_city_metadata(LONDON)
    lines = ins.executive_summary(
        city.name,
        svc.get_current_conditions(LONDON),
        svc.get_forecast(LONDON),
        svc.get_alerts(LONDON),
        svc.now(),
        city.timezone,
    )
    assert lines and "London" in lines[0]
    assert any("alert" in line for line in lines)


def test_executive_summary_without_data_states_no_alerts():
    assert ins.executive_summary("X", None, None, [], DemoDashboardDataService().now(), "UTC") == [
        "No alert records returned for this window."
    ]


# ------------------------------------------------------------------------------ rendering


@pytest.mark.parametrize("p", [DARK, LIGHT])
def test_insight_markup_escapes_text(p):
    item = ins.Insight(
        key="x",
        tone="info",
        icon="info",
        title="<script>alert(1)</script>",
        detail="a & b",
        evidence=("<img src=x onerror=1>",),
    )
    markup = ui.insight_html(p, item)
    assert "<script>" not in markup and "<img" not in markup
    assert "&lt;script&gt;" in markup


def test_readiness_badge_labels_every_verdict():
    for verdict in ("ready", "marginal", "underperforming", "unvalidated", "no_data", "?"):
        assert "aw-chip" in ui.readiness_badge(DARK, verdict)


def test_loaded_css_has_no_raw_angle_brackets(tmp_path):
    css = tmp_path / "x.css"
    css.write_text("/* see pages/<page>.css */ .a{content:'<'}", encoding="utf-8")
    assert "<" not in _css_file(css)
    assert _css_file(tmp_path / "missing.css") == ""


@pytest.mark.parametrize(
    "ref,verbatim",
    [
        ("forecast:fr-london-gb-20260314T06Z:temperature_c:h6", True),
        ("alert:al-london-gb-humidity_high-2026031416", True),
        (("sk-" + "test" * 12), False),
        ("0123456789abcdef0123456789abcdef01234567", False),
        ("forecast:api_key:abcdefghijklmnopqrstuvwxyz0123456789", False),
    ],
)
def test_report_identifier_bypass_never_exposes_credentials(ref, verbatim):
    from dashboard.views.weather_report import _ident

    out = _ident(ref)
    assert (out == ref) is verbatim
    if not verbatim:
        assert "[redacted]" in out or out != ref


# -------------------------------------------------------- independent review regressions


def _champion(perf, output):
    return next(v for v in perf.versions if v.output == output and v.role == "champion")


def test_pending_validation_never_hides_below_baseline_skill(svc):
    perf = svc.get_model_performance(LONDON)
    champ = _champion(perf, Output.UV)
    versions = [
        v.model_copy(update={"validation_status": "pending"}) if v is champ else v
        for v in perf.versions
    ]
    r = ins.output_readiness(perf.model_copy(update={"versions": versions}), Output.UV)
    assert r.mean_skill < 0 and r.verdict == "underperforming"
    assert any("worse than the seasonal-naive baseline" in n for n in r.notes)
    assert any("pending" in n for n in r.notes)


def test_skill_uses_the_champion_version_only(svc):
    perf = svc.get_model_performance(LONDON)
    champ = _champion(perf, Output.TEMPERATURE)
    old = [
        m.model_copy(update={"model_version": "rf-old", "rmse": m.rmse * 10})
        for m in perf.metrics
        if m.output == Output.TEMPERATURE and m.model_family == champ.model_family
    ]
    mixed = perf.model_copy(update={"metrics": [*perf.metrics, *old]})
    before = ins.output_readiness(perf, Output.TEMPERATURE)
    assert ins.output_readiness(mixed, Output.TEMPERATURE) == before


def test_partial_horizon_coverage_is_counted_and_not_ready(svc):
    perf = svc.get_model_performance(LONDON)
    metrics = [m for m in perf.metrics if m.horizon_hours <= 6]
    r = ins.output_readiness(perf.model_copy(update={"metrics": metrics}), Output.TEMPERATURE)
    assert (r.horizons_won, r.horizons_evaluated) == (6, 6)
    assert r.verdict == "marginal" and any("only 6 of 24" in n for n in r.notes)


def test_approaching_a_threshold_is_labelled_as_a_display_rule():
    items = ins.significant_changes(_bundle({Output.WIND_SPEED: [50.0, 51.0]}), "UTC")
    near = next(i for i in items if i.key.startswith("approach:"))
    assert near.basis == "heuristic"


def test_city_slug_is_not_redacted_but_payment_style_keys_are():
    from dashboard.utils.formatting import esc, safe

    assert safe("fr-lahore-pk-20260314T06Z") == "fr-lahore-pk-20260314T06Z"
    assert "abcdef123456" not in safe("pk_live_abcdef123456")
    assert "\n\n" not in esc("a\n\n# b")


def test_agent_docs_do_not_claim_unimplemented_backend_behaviour():
    from dashboard.components.agent_graph import NODE_DOCS

    assert "not in the current backend" in NODE_DOCS["route"].responsibility
    assert "not implemented" in NODE_DOCS["alert"].responsibility


def test_validated_champion_without_metrics_is_no_evidence(svc):
    perf = svc.get_model_performance(LONDON)
    champ = _champion(perf, Output.TEMPERATURE)
    metrics = [
        m.model_copy(update={"model_version": "rf-old"})
        if m.output == Output.TEMPERATURE and m.model_family == champ.model_family
        else m
        for m in perf.metrics
    ]
    r = ins.output_readiness(perf.model_copy(update={"metrics": metrics}), Output.TEMPERATURE)
    assert r.verdict == "no_data" and r.mean_skill is None
    assert r.notes == ("no metrics returned for the champion version",)


def test_epa_gauge_highlights_a_band_for_fractional_values():
    from dashboard.components.weather_viz import aqi_gauge_html, epa_category_detail
    from dashboard.utils.formatting import us_epa_category

    assert us_epa_category(100.5)[0] == epa_category_detail(100.5)[0]
    assert aqi_gauge_html(100.5, AqiScale.US_EPA) == aqi_gauge_html(101, AqiScale.US_EPA)

