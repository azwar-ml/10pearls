"""Opt-in read-only checks for the originally approved Hopsworks resources."""

import os

import pytest

from agentweather.data.connectivity import local_settings
from agentweather.data.operations import default_location
from agentweather.schemas.cities import CityMode
from agentweather.storage.feature_store import connect_store
from agentweather.storage.phase02_schema import CITIES, CITIES_V2

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("AGENTWEATHER_LIVE_TESTS") != "1"
        or os.getenv("AGENTWEATHER_LIVE_PROVIDER") != "hopsworks",
        reason="opt in to Hopsworks metadata checks",
    ),
]


def test_approved_hopsworks_schema():
    with connect_store(local_settings(), metadata_only=True) as store:
        state = store.inspect()
    assert state["backend"] == "5.2.5"
    assert len(state["groups"]) == 6 and set(state["groups"].values()) == {"compatible"}
    assert len(state["views"]) == 3 and set(state["views"].values()) == {"compatible"}


def test_demand_cache_schema_and_registry_migration():
    settings = local_settings()
    with connect_store(settings) as store:
        state = store.inspect(demand=True)
        old_rows = store.registry_rows(CITIES)
        new_rows = store.registry_rows(CITIES_V2)
        assert store.read(CITIES_V2, "phase02c-synthetic-lahore") == []
    assert state["groups"] == {"city_registry": "compatible", "forecast_cache": "compatible"}
    migrated = {row["city_id"]: row for row in new_rows}
    assert len(migrated) == len(new_rows)
    initial_managed_id = default_location(settings).city_id
    assert initial_managed_id in {row["city_id"] for row in old_rows}
    for old in old_rows:
        current = migrated[old["city_id"]]
        assert {key: current[key] for key in old} == old
        assert current["mode"] == (
            CityMode.MANAGED if old["city_id"] == initial_managed_id else CityMode.ON_DEMAND
        )
