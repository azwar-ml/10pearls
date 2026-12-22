"""Opt-in checks for a single public non-commercial ERA5 day without persistence."""

import os
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentweather.core.http import JsonTransport
from agentweather.data.backfill import read_historical_policy
from agentweather.data.sources.open_meteo import OpenMeteo
from agentweather.schemas.weather import SourceKind


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("AGENTWEATHER_LIVE_TESTS") != "1"
    or os.getenv("AGENTWEATHER_LIVE_PROVIDER") != "era5",
    reason="opt in to the bounded ERA5 archive check",
)
@pytest.mark.parametrize("alias", ["lahore", "london"])
def test_live_era5_native_utc_hours(alias):
    (city,) = read_historical_policy(Path("configs")).select_cities((alias,))
    start = datetime(2025, 1, 1, tzinfo=UTC)
    stop = datetime(2025, 1, 2, tzinfo=UTC)
    with httpx.Client() as client:
        archive = OpenMeteo(JsonTransport(client, timeout=35, attempts=2))
        rows = archive.era5_history(city.as_city(), start=start, end=stop)
    assert {row.city_id for row in rows} == {city.city_id}
    assert len(rows) == len({row.valid_at for row in rows}) == 24
    assert all(
        row.source_kind == SourceKind.REANALYSIS
        and row.source_ref == "era5"
        and row.precipitation_interval_hours == 1
        and row.aqi is None
        and row.uv_index is None
        for row in rows
    )
