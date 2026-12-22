"""Formatting, timezone and alert-classification tests (no Streamlit runtime)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dashboard.components.alerts import split_alerts
from dashboard.components.status_panel import (
    AVAILABILITY_META,
    CACHE_STATE_META,
    LIFECYCLE_META,
    ORIGIN_META,
)
from dashboard.services.contracts import AlertView, AqiScale, CacheState, Output
from dashboard.utils import formatting as f
from dashboard.utils import timezones as tzu

NOW = datetime(2026, 3, 14, 6, 0, tzinfo=UTC)


def _alert(valid_from, valid_until, aid="a", severity="high") -> AlertView:
    return AlertView(
        alert_id=aid,
        city_id="demo-london-gb",
        rule_id="r",
        category="aqi",
        severity=severity,
        audience="general_public",
        title="t",
        message="m",
        issued_at=NOW - timedelta(hours=3),
        valid_from=valid_from,
        valid_until=valid_until,
        forecast_run_id="run",
        origin="demo",
    )


# ------------------------------------------------------------------ alerts


def test_split_alerts_half_open_boundaries():
    ends_now = _alert(NOW - timedelta(hours=2), NOW, "ends_now")
    starts_now = _alert(NOW, NOW + timedelta(hours=2), "starts_now")
    future = _alert(NOW + timedelta(seconds=1), NOW + timedelta(hours=2), "future")
    past = _alert(NOW - timedelta(hours=5), NOW - timedelta(hours=1), "past")
    inside = _alert(NOW - timedelta(hours=1), NOW + timedelta(hours=1), "inside")
    active, upcoming, expired = split_alerts([ends_now, starts_now, future, past, inside], NOW)
    assert {a.alert_id for a in active} == {"starts_now", "inside"}
    assert {a.alert_id for a in upcoming} == {"future"}
    assert {a.alert_id for a in expired} == {"ends_now", "past"}
    assert not {a.alert_id for a in active} & {a.alert_id for a in expired}


def test_split_alerts_sorted_by_severity():
    adv = _alert(NOW - timedelta(hours=1), NOW + timedelta(hours=1), "adv", "advisory")
    sev = _alert(NOW - timedelta(hours=1), NOW + timedelta(hours=1), "sev", "severe")
    hi = _alert(NOW - timedelta(hours=1), NOW + timedelta(hours=1), "hi", "high")
    active, _, _ = split_alerts([adv, sev, hi], NOW)
    assert [a.alert_id for a in active] == ["sev", "hi", "adv"]


def test_split_alerts_empty():
    assert split_alerts([], NOW) == ([], [], [])


# ------------------------------------------------------------------ AQI


@pytest.mark.parametrize(
    "value,label", [(1, "Good"), (2, "Fair"), (3, "Moderate"), (4, "Poor"), (5, "Very poor")]
)
def test_fmt_aqi_openweather_is_category_not_bare_number(value, label):
    text = f.fmt_aqi(value, AqiScale.OPENWEATHER_1_TO_5)
    assert label in text
    assert text != str(value)
    assert text.startswith("Category")


def test_fmt_aqi_us_epa_and_missing():
    assert f.fmt_aqi(87.4, AqiScale.US_EPA) == "87"
    assert f.fmt_aqi(None, AqiScale.US_EPA) == f.MISSING
    assert f.fmt_aqi(50, None) == f.MISSING
    assert f.fmt_aqi(float("nan"), AqiScale.US_EPA) == f.MISSING


@pytest.mark.parametrize(
    "aqi,label",
    [
        (0, "Good"),
        (50, "Good"),
        (51, "Moderate"),
        (100, "Moderate"),
        (101, "Unhealthy for sensitive groups"),
        (150, "Unhealthy for sensitive groups"),
        (151, "Unhealthy"),
        (200, "Unhealthy"),
        (201, "Very unhealthy"),
        (300, "Very unhealthy"),
        (301, "Hazardous"),
        (500, "Hazardous"),
    ],
)
def test_us_epa_category_boundaries(aqi, label):
    assert f.us_epa_category(aqi)[0] == label


def test_us_epa_category_missing():
    assert f.us_epa_category(None) is None


# ------------------------------------------------------------------ units


def test_fmt_output_units_consistent():
    assert f.fmt_output(Output.TEMPERATURE, 21.46) == "21.5°C"
    assert f.fmt_output(Output.HUMIDITY, 55.4) == "55%"
    assert f.fmt_output(Output.RAIN_PROBABILITY, 30) == "30%"
    assert f.fmt_output(Output.WIND_SPEED, 12.4) == "12 km/h"
    assert f.fmt_output(Output.PRECIPITATION, 0.26) == "0.3 mm"
    assert f.fmt_output(Output.WIND_DIRECTION, 270) == "270°"
    assert f.fmt_output(Output.UV, 5.55) in ("5.5", "5.6")
    assert f.fmt_output(Output.TEMPERATURE, None) == f.MISSING
    assert f.fmt_output(Output.TEMPERATURE, 1.0, with_unit=False) == "1.0"


def test_every_output_has_meta_with_expected_units():
    expected = {
        Output.TEMPERATURE: "°C",
        Output.HUMIDITY: "%",
        Output.RAIN_PROBABILITY: "%",
        Output.WIND_SPEED: "km/h",
        Output.PRECIPITATION: "mm",
        Output.WIND_DIRECTION: "°",
    }
    assert set(f.OUTPUT_META) == set(Output)
    for out, unit in expected.items():
        assert f.OUTPUT_META[out]["unit"] == unit


@pytest.mark.parametrize(
    "deg,expected",
    [(0, "N"), (359.9, "N"), (11.25, "NNE"), (11.24, "N"), (90, "E"), (180, "S"), (270, "W"),
     (360, "N"), (-90, "W"), (None, f.MISSING), (float("nan"), f.MISSING)],
)  # fmt: skip
def test_compass(deg, expected):
    assert f.compass(deg) == expected


def test_fmt_wind():
    assert f.fmt_wind(12.4, 90) == "12 km/h E"
    assert f.fmt_wind(12.4, None) == "12 km/h"
    assert f.fmt_wind(None, 90) == f.MISSING


def test_fmt_ago_and_duration():
    assert f.fmt_ago(None, NOW) == f.MISSING
    assert f.fmt_ago(NOW - timedelta(minutes=5), NOW) == "5m ago"
    assert f.fmt_ago(NOW + timedelta(hours=2), NOW) == "in 2h"
    assert f.fmt_duration(timedelta(days=2, hours=3)) == "2d 3h"
    assert f.fmt_ms(None) == f.MISSING
    assert f.fmt_ms(1500) == "1.5 s"


# ------------------------------------------------------------------ sanitisation


@pytest.mark.parametrize(
    "raw,secret",
    [
        ("GET /x?appid=abc123SECRET&q=1", "abc123SECRET"),
        ("token: s3cr3tvalue", "s3cr3tvalue"),
        ("Authorization: Bearer xyz789", "xyz789"),
        ("key: sk-live-1234", "sk-live-1234"),
        ("x-api-key=gsk_abcdef12", "gsk_abcdef12"),
        ('{"api_key": "abc123"}', "abc123"),
        ("OPENWEATHER_API_KEY=abcd1234efgh5678", "abcd1234efgh5678"),
        ("HOPSWORKS_API_KEY = abcd.efgh", "abcd.efgh"),
        ("access_token%3Dzzz999", "zzz999"),
        ("Bearer xyz789", "xyz789"),
        ("authorization=topsecret", "topsecret"),
        ("api_key=KEYVALUE123", "KEYVALUE123"),
        ("password: hunter2", "hunter2"),
        ("see https://api.example.com/data?x=1 now", "api.example.com"),
        ("blob " + "A1b2C3d4" * 6 + " end", "A1b2C3d4A1b2C3d4"),
    ],
)
def test_sanitize_text_redacts(raw, secret):
    out = f.sanitize_text(raw)
    assert secret not in out
    assert "redacted" in out


def test_sanitize_text_misc():
    assert f.sanitize_text(None) == ""
    assert f.sanitize_text("") == ""
    assert f.sanitize_text("plain text") == "plain text"
    assert f.sanitize_text("word " * 200, 50).endswith("…")
    assert len(f.sanitize_text("word " * 200, 50)) == 51
    assert "\x00" not in f.sanitize_text("a\x00b")


def test_esc_and_safe():
    assert (
        f.esc("<script>alert('x')</script>") == "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;"
    )
    assert f.esc(None) == ""
    assert f.esc(5) == "5"
    assert f.esc('a"b') == "a&quot;b"
    out = f.safe("<b>appid=SECRET123</b> https://x.io/y")
    assert "<b>" not in out and "SECRET123" not in out and "x.io" not in out


# ------------------------------------------------------------------ timezones


def test_london_dst_transition():
    before = datetime(2026, 3, 29, 0, 59, tzinfo=UTC)
    after = datetime(2026, 3, 29, 1, 0, tzinfo=UTC)
    assert tzu.utc_offset_label(before, "Europe/London") == "UTC+00:00"
    assert tzu.utc_offset_label(after, "Europe/London") == "UTC+01:00"
    assert "BST" in tzu.fmt_local(after, "Europe/London")
    assert "GMT" in tzu.fmt_local(before, "Europe/London")


def test_new_york_fall_back_fold_distinct_offsets():
    first = datetime(2026, 11, 1, 5, 30, tzinfo=UTC)  # 01:30 EDT
    second = datetime(2026, 11, 1, 6, 30, tzinfo=UTC)  # 01:30 EST (fold)
    assert tzu.utc_offset_label(first, "America/New_York") == "UTC-04:00"
    assert tzu.utc_offset_label(second, "America/New_York") == "UTC-05:00"
    a = tzu.fmt_local(first, "America/New_York", "%H:%M")
    b = tzu.fmt_local(second, "America/New_York", "%H:%M")
    assert a != b and a.startswith("01:30") and b.startswith("01:30")
    assert "EDT" in a and "EST" in b
    ha, hb = tzu.local_hover([first, second], "America/New_York")
    assert "UTC-04:00" in ha and "UTC-05:00" in hb and ha != hb


def test_half_hour_and_negative_offsets():
    assert tzu.utc_offset_label(NOW, "Asia/Kolkata") == "UTC+05:30"
    assert tzu.utc_offset_label(NOW, "Asia/Karachi") == "UTC+05:00"
    assert tzu.utc_offset_label(NOW, "America/St_Johns").startswith("UTC-0")


def test_naive_datetime_rejected():
    with pytest.raises(ValueError):
        tzu.to_local(datetime(2026, 1, 1), "UTC")
    with pytest.raises(ValueError):
        tzu.fmt_local(datetime(2026, 1, 1), "UTC")


def test_invalid_timezone_falls_back_to_utc():
    assert tzu.utc_offset_label(NOW, "Not/AZone") == "UTC+00:00"
    assert tzu.fmt_local(NOW, "Not/AZone", "%H:%M").startswith("06:00")
    assert tzu.fmt_local(None, "UTC") == f.MISSING
    assert tzu.fmt_utc(NOW) == "2026-03-14 06:00 UTC"


def test_local_series_naive_wallclock_and_hover_offset():
    pts = [NOW + timedelta(hours=h) for h in range(3)]
    series = tzu.local_series(pts, "Asia/Karachi")
    assert all(p.tzinfo is None for p in series)
    assert series[0].hour == 11
    assert all("UTC+05:00" in h for h in tzu.local_hover(pts, "Asia/Karachi"))


# ------------------------------------------------------------------ cache-state metadata


def test_every_cache_state_has_label_and_text():
    from typing import get_args

    states = get_args(CacheState)
    assert set(states) == set(CACHE_STATE_META)
    for state, (label, tone, icon_name) in CACHE_STATE_META.items():
        assert label.strip() and tone and icon_name, state
    assert len({v[0] for v in CACHE_STATE_META.values()}) == len(states)


def test_status_metas_have_text_labels():
    for meta in (LIFECYCLE_META, ORIGIN_META, AVAILABILITY_META):
        for key, (label, _tone, _icon) in meta.items():
            assert label.strip(), key
    assert ORIGIN_META["demo"][0] == "Demonstration data"
    assert ORIGIN_META["provider_forecast"][0] != ORIGIN_META["agentweather_ml"][0]


@pytest.mark.parametrize(
    "prose",
    [
        "Forecast published key metrics",
        "token rotated for city",
        "password reset completed",
        "monkey: banana",
        "turkey=1",
    ],
)
def test_sanitize_text_does_not_redact_ordinary_prose(prose):
    from dashboard.utils.formatting import sanitize_text

    assert sanitize_text(prose) == prose
