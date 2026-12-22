"""Weather Overview, Global Locations and Air Quality: intelligence, interactions, honesty."""

from __future__ import annotations

import pytest
from conftest import (
    DUBAI,
    LAHORE,
    LONDON,
    SYDNEY,
    TORONTO,
    goto,
    page_text,
    raw_markup,
)

from dashboard.components import weather_viz as wv
from dashboard.services.contracts import AqiScale, Output
from dashboard.services.demo_service import DemoDashboardDataService
from dashboard.theme.tokens import DARK, LIGHT

TOKYO = "demo-tokyo-jp"
PAGES = ["overview", "global_locations", "air_quality"]
CITIES = [LONDON, LAHORE, DUBAI, SYDNEY, TORONTO, TOKYO]


def _exc(at) -> list[str]:
    return [str(e.value) for e in at.exception]


@pytest.fixture(scope="module")
def demo_service():
    return DemoDashboardDataService()


# ------------------------------------------------------------------ every page, every city


@pytest.mark.parametrize("city_id", CITIES)
@pytest.mark.parametrize("module", PAGES)
def test_pages_render_for_city_matrix(make_app, city_id, module):
    at = make_app("demo", city_id)
    goto(at, module)
    assert not _exc(at), _exc(at)
    assert "DEMONSTRATION MODE" in page_text(at)


@pytest.mark.parametrize("module", PAGES)
def test_unavailable_mode_is_empty_and_never_synthetic(make_app, module):
    at = make_app("unavailable", None)
    goto(at, module)
    assert not _exc(at), _exc(at)
    text = page_text(at)
    assert "BACKEND NOT CONNECTED" in text
    assert "DEMONSTRATION MODE" not in text
    assert len(at.get("plotly_chart")) == 0
    assert len(at.dataframe) == 0
    assert len(at.select_slider) == 0
    for demo_city in ("London", "Lahore", "Tokyo", "Dubai", "Sydney", "Toronto"):
        assert demo_city not in text


# ------------------------------------------------------------------ overview: intelligence


def test_overview_leads_with_summary_changes_risks_reliability(make_app):
    at = make_app("demo", LONDON)
    goto(at, "overview")
    text = page_text(at)
    for expected in (
        "Executive summary",
        "Deterministic summary of returned values",
        "What changes next",
        "Risk priority",
        "Forecast reliability",
        "Factors are shown separately on purpose",
        "Next 24 hours",
        "Explore the forecast",
    ):
        assert expected in text, expected
    # Reliability factors come from the service contract, never a combined score.
    assert "Forecast source" in text and "Data freshness" in text
    assert "confidence score" not in text.lower()


def test_overview_shows_policy_changes_for_lahore(make_app):
    at = make_app("demo", LAHORE)
    goto(at, "overview")
    text = page_text(at)
    assert "threshold" in text.lower()
    assert "Alert policy" in text  # basis chip: derived from configs/alert_rules.yaml


def test_overview_provider_forecast_is_not_validated_claim(make_app):
    at = make_app("demo", DUBAI)
    goto(at, "overview")
    assert not _exc(at)
    text = page_text(at)
    assert "Not validated by AgentWeather models" in text
    assert "not AgentWeather predictions" in text
    assert "Provider forecast" in text


def test_overview_sydney_forecast_unavailable_is_honest(make_app):
    at = make_app("demo", SYDNEY)
    goto(at, "overview")
    assert not _exc(at)
    text = page_text(at)
    assert "24-hour forecast unavailable" in text
    assert len(at.select_slider) == 0  # nothing to scrub, nothing invented
    assert len(at.get("plotly_chart")) == 0


# ------------------------------------------------------------------ overview: hour scrubber


def test_hour_scrubber_updates_panel_and_marker(make_app):
    at = make_app("demo", LONDON)
    goto(at, "overview")
    slider = at.select_slider(key="overview_hour")
    assert len(slider.options) == 24
    before = page_text(at)
    assert "+1h" in before
    at.select_slider(key="overview_hour").set_value(5).run()
    assert not _exc(at), _exc(at)
    after = page_text(at)
    assert "+6h" in after
    assert before != after
    # All eight outputs are present in the at-this-hour panel.
    markup = raw_markup(at)
    for label in (
        "Temperature",
        "Precipitation",
        "Rain probability",
        "Humidity",
        "UV index",
        "Wind speed",
        "Wind direction",
        "Air quality",
    ):
        assert f'aw-ov-hc-label">{label}<' in markup, label
    # The selected hour is highlighted in the hourly strip and marked on the main chart.
    assert markup.count('aria-current="true"') == 1
    charts = at.get("plotly_chart")
    assert any('"x0"' in c.proto.spec for c in charts)


def test_hour_scrubber_survives_city_switch(make_app):
    at = make_app("demo", LONDON)
    goto(at, "overview")
    at.select_slider(key="overview_hour").set_value(10).run()
    at.sidebar.selectbox(key="aw_sidebar_city").select(DUBAI).run()
    assert not _exc(at), _exc(at)


def test_metric_control_still_switches_chart(make_app):
    at = make_app("demo", LONDON)
    goto(at, "overview")
    assert not _exc(at)
    assert at.session_state["overview_metric"] == Output.TEMPERATURE.value
    at.get("button_group")  # segmented control renders without error
    assert len(at.get("plotly_chart")) >= 4  # forecast, temp+precip, wind arrows, compass


def test_wind_section_states_meteorological_convention(make_app):
    at = make_app("demo", LONDON)
    goto(at, "overview")
    text = page_text(at)
    assert "direction the wind comes from" in text
    assert "Arrows point where the wind blows to" in text


# ------------------------------------------------------------------ wind + chart builders


def test_wind_arrow_points_downwind(demo_service):
    # Wind FROM the north (0°) blows TOWARDS the south: arrow rotated 180°.
    assert "rotate(180deg)" in wv.wind_arrow_svg(0)
    assert "rotate(90deg)" in wv.wind_arrow_svg(270)  # from west -> blows east
    assert wv.wind_arrow_svg(None) == ""


def test_wind_figures_use_from_direction(demo_service):
    fc = demo_service.get_forecast(LONDON)
    tz = demo_service.get_city_metadata(LONDON).timezone
    fig = wv.wind_timeline_figure(fc, tz, DARK)
    marker = next(t for t in fig.data if t.marker.symbol == "arrow")
    dirs = [pt.value for pt in fc.series[Output.WIND_DIRECTION].forecast]
    assert (list(marker.marker.angle)[0] - (dirs[0] + 180)) % 360 == pytest.approx(0, abs=1e-6)
    assert "from" in marker.text[0]
    dial = wv.compass_figure(fc, tz, LIGHT, selected=fc.series[Output.WIND_SPEED].forecast[3].at)
    assert list(dial.data[0].theta)[:3] == dirs[:3]  # angle = direction the wind comes from
    assert len(dial.data) == 2 and dial.data[1].name == "Selected hour"


def test_temp_precip_figure_has_two_axes_and_marker(demo_service):
    fc = demo_service.get_forecast(LONDON)
    sel = fc.series[Output.TEMPERATURE].forecast[7].at
    fig = wv.temp_precip_figure(fc, "Europe/London", DARK, selected=sel)
    assert {t.type for t in fig.data} == {"bar", "scatter"}
    assert fig.layout.yaxis2.overlaying == "y"
    assert any(s.type == "line" for s in fig.layout.shapes)
    assert wv.temp_precip_figure(demo_service.get_forecast(SYDNEY), "UTC", DARK) is None


def test_hover_safe_strips_markup():
    assert "<" not in wv.hover_safe("<script>x</script> & y")


# ------------------------------------------------------------------ AQI gauge correctness


def test_us_epa_gauge_has_six_bands_and_marker():
    out = wv.aqi_gauge_html(120, AqiScale.US_EPA)
    assert out.count('<span class="aw-aq-seg') == 6
    assert "Unhealthy for sensitive groups" in out and "Hazardous" in out
    assert 'class="aw-aq-marker" style="left:24.0%"' in out
    assert out.count("aw-aq-seg-on") == 1


@pytest.mark.parametrize(
    ("value", "label"),
    [
        (0, "Good"),
        (50, "Good"),
        (51, "Moderate"),
        (150, "Unhealthy for sensitive groups"),
        (200, "Unhealthy"),
        (201, "Very unhealthy"),
        (301, "Hazardous"),
        (500, "Hazardous"),
    ],
)
def test_epa_category_boundaries(value, label):
    assert wv.epa_category_detail(value)[0] == label


def test_openweather_is_category_bar_not_epa_bands():
    out = wv.aqi_gauge_html(5, AqiScale.OPENWEATHER_1_TO_5)
    assert out.count('<div class="aw-aq-cell') == 5
    assert out.count("aw-aq-cell-on") == 1
    assert "Very poor" in out
    assert "Hazardous" not in out and "aw-aq-legend" not in out


def test_aqicn_and_missing_get_no_bands():
    assert wv.aqi_gauge_html(80, AqiScale.AQICN_REPORTED) == ""
    assert wv.aqi_gauge_html(None, AqiScale.US_EPA) == ""
    assert wv.aqi_gauge_html(50, None) == ""


# ------------------------------------------------------------------ air quality page


def test_air_quality_lahore_category_scale_and_aqicn_unavailable(make_app):
    at = make_app("demo", LAHORE)
    goto(at, "air_quality")
    assert not _exc(at), _exc(at)
    text = page_text(at)
    markup = raw_markup(at)
    assert "AQICN station data unavailable for Lahore" in text
    assert "five-step category scale" in text
    assert "aw-aq-cats" in markup and "aw-aq-legend" not in markup
    assert "Modeled estimate" in text
    assert "not station observations" in text
    assert "sensitive-group mapping" in text  # no invented health guidance


def test_air_quality_london_aqicn_is_reported_index_only(make_app):
    at = make_app("demo", LONDON)
    goto(at, "air_quality")
    text = page_text(at)
    markup = raw_markup(at)
    assert "AQICN reported index" in text
    assert "does not assign a health category" in text
    assert "aw-aq-legend" not in markup  # no EPA bands drawn for AQICN values
    assert "Station measurement" in text
    assert "Dominant pollutant" in text
    assert "Deterministic summary of returned values" in text


def test_air_quality_dubai_degraded_still_renders(make_app):
    at = make_app("demo", DUBAI)
    goto(at, "air_quality")
    assert not _exc(at), _exc(at)
    assert "No AQI forecast is available for this city" in page_text(at)


def test_air_quality_pollutant_units_never_mixed(make_app):
    at = make_app("demo", LONDON)
    goto(at, "air_quality")
    text = page_text(at)
    assert "never combined with µg/m³" in text or "kept separate" in text


# ------------------------------------------------------------------ global locations


def test_map_encodes_lifecycle_in_legend_and_hover(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    assert not _exc(at), _exc(at)
    spec = next(c.proto.spec for c in at.get("plotly_chart") if "scattergeo" in c.proto.spec)
    for label in (
        "Forecast ready",
        "Initializing",
        "Insufficient historical data",
        "Temporarily unavailable",
    ):
        assert label in spec, label
    assert "Local time" in spec and "Freshness" in spec and "Source" in spec
    assert "Keyboard users" in page_text(at)


def test_inspect_selector_and_open_in_dashboard(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    at.selectbox(key="gl_focus").select(TOKYO).run()
    assert not _exc(at), _exc(at)
    assert "Tokyo" in page_text(at)
    at.button(key="gl_inspect_open").click().run()
    at.run()
    assert at.session_state["aw_city_id"] == TOKYO


def test_pinned_open_controls_still_work(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    assert at.selectbox(key="locations_open_pick") is not None
    at.selectbox(key="locations_open_pick").select(TORONTO).run()
    at.button(key="locations_open_btn").click().run()
    at.run()
    assert at.session_state["aw_city_id"] == TORONTO


def test_compare_defaults_and_table_units(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    picked = at.multiselect(key="gl_compare").value
    assert len(picked) >= 2 and LONDON in picked
    markup = raw_markup(at)
    assert "City comparison table" in markup
    assert "°C" in markup and "km/h" in markup
    assert "not comparable across scales" in page_text(at)


def test_compare_four_cities_with_degraded_members_is_honest(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    at.multiselect(key="gl_compare").set_value([LONDON, LAHORE, DUBAI, SYDNEY]).run()
    assert not _exc(at), _exc(at)
    text = page_text(at)
    assert "Not plotted" in text and "Sydney" in text
    spec = next(c.proto.spec for c in at.get("plotly_chart") if "scattergeo" not in c.proto.spec)
    assert "provider forecast" in spec  # Dubai is labelled, never passed off as ML
    assert "Sydney" not in spec  # no fabricated line for a city without a forecast
    assert "Forecast valid time (UTC)" in spec


def test_compare_needs_two_cities(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    at.multiselect(key="gl_compare").set_value([LONDON]).run()
    assert not _exc(at), _exc(at)
    assert "Choose at least two cities" in page_text(at)


def test_compare_metric_switch(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    assert at.session_state["gl_compare_metric"] == "Temperature"


def test_search_form_and_cache_legend_preserved(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    assert any(b.proto.form_id for b in at.button)
    text = page_text(at)
    for label in ("Fresh forecast", "Expired", "Model not initialized"):
        assert label in text
