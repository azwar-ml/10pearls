"""Private snapshot cache and its localhost-only binding. No network is used."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from agentweather.core.settings import Settings
from agentweather.dashboard_sources import (
    SNAPSHOT_RETRY_SECONDS,
    SNAPSHOT_TTL_SECONDS,
    private_snapshots,
)

NOW = datetime(2026, 12, 22, tzinfo=UTC)


def _response(valid_for=3600):
    return SimpleNamespace(
        observations=[SimpleNamespace(usable_until=NOW + timedelta(seconds=valid_for))]
    )


def _port(result):
    calls, clock = [], [0.0]

    def review(settings, city, **grants):
        assert "aqicn_grant" not in grants
        calls.append((city, grants["openweather_grant"].provider))
        if isinstance(result, Exception):
            raise result
        return result

    settings = Settings(_env_file=None, private_openweather_snapshot_approved=True)
    read = private_snapshots(
        settings,
        {"a": "city-a", "b": "city-b"},
        review=review,
        clock=lambda: clock[0],
        utc_now=lambda: NOW + timedelta(seconds=clock[0]),
    )
    return read, calls, clock


def test_each_city_is_fetched_once_per_period():
    response = _response()
    read, calls, clock = _port(response)
    assert read("a") is read("a") is response
    assert calls == [("city-a", "openweather")]
    read("b")
    assert [call[0] for call in calls] == ["city-a", "city-b"]
    clock[0] = SNAPSHOT_TTL_SECONDS
    read("a")
    assert len(calls) == 3


def test_unknown_city_never_reaches_a_provider():
    read, calls, _ = _port(_response())
    assert read("unknown") is None
    assert not calls


@pytest.mark.parametrize(("valid_for", "refresh_after"), [(600, 600), (60, 300)])
def test_expiring_observations_refresh_with_a_retry_floor(valid_for, refresh_after):
    read, calls, clock = _port(_response(valid_for))
    read("a")
    clock[0] = refresh_after - 1
    read("a")
    assert len(calls) == 1
    clock[0] = refresh_after
    read("a")
    assert len(calls) == 2


@pytest.mark.parametrize("result", [RuntimeError("down"), SimpleNamespace(observations=[])])
def test_failed_or_empty_result_waits_before_retry(result):
    read, calls, clock = _port(result)
    read("a")
    read("a")
    assert len(calls) == 1
    clock[0] = SNAPSHOT_RETRY_SECONDS
    read("a")
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("address", "app_env", "connected"),
    [
        ("127.0.0.1", "development", True),
        ("localhost", "development", True),
        (None, "development", False),
        ("0.0.0.0", "development", False),
        ("127.0.0.1", "production", False),
    ],
)
def test_live_sources_need_localhost_and_a_private_environment(
    monkeypatch, address, app_env, connected
):
    config = pytest.importorskip("streamlit.config")
    from dashboard.services.data_service import create_service

    monkeypatch.setenv("APP_ENV", app_env)
    monkeypatch.setenv("PRIVATE_OPENWEATHER_SNAPSHOT_APPROVED", "true")
    monkeypatch.setenv("OPENWEATHER_API_KEY", "fixture-key")
    monkeypatch.setattr(config, "get_option", lambda name: address)
    assert (create_service("live")._snapshot is not None) is connected


def test_localhost_and_a_key_do_not_imply_snapshot_approval(monkeypatch):
    from dashboard.services.data_service import create_service

    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("OPENWEATHER_API_KEY", "fixture-key")
    monkeypatch.setenv("PRIVATE_OPENWEATHER_SNAPSHOT_APPROVED", "false")
    monkeypatch.setattr("dashboard.services.data_service._local_only", lambda: True)
    assert create_service("live")._snapshot is None
