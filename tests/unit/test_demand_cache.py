from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event
from unittest.mock import Mock

import pytest

from agentweather.core.http import ErrorCategory, ProviderError
from agentweather.data.cache import (
    CacheCoordinator,
    CacheKey,
    CachePolicy,
    HopsworksCache,
    RefreshValue,
    SourceCachePolicy,
    forecast_route,
    incremental_window,
)
from agentweather.data.datasets import SYNTHETIC_CITY_PREFIX, latest_inputs
from agentweather.data.hourly_pipeline import HourlyPipeline
from agentweather.data.quality import PipelinePolicy
from agentweather.locations.geocoding import Geocoder
from agentweather.locations.persistent_registry import PersistentCityRegistry, migrate_registry
from agentweather.schemas.cities import CACHE_FIXTURE_PREFIX, CityMode, Location
from agentweather.storage.feature_store import MemoryStore, StorageError, provision_plan

STAMP = datetime(2025, 1, 1, tzinfo=UTC)
RULE = SourceCachePolicy(
    retain_local=True,
    retain_cloud=True,
    fresh_seconds=10,
    ttl_seconds=60,
    source_max_age_seconds=70,
    requests_per_minute=2,
)
POLICY = CachePolicy(providers={"agentweather": RULE})


def value(now=STAMP):
    return RefreshValue(
        payload={"fixture": True}, source_at=now, valid_until=now + timedelta(seconds=45)
    )


def test_model_change_city_isolation_and_hard_expiration():
    now = [STAMP]
    key = CacheKey(
        city_id="lahore", product="ml_forecast", provider="agentweather", model_version="v1"
    )
    cache = CacheCoordinator(POLICY, now=lambda: now[0])
    assert cache.get_or_refresh(key, value).status == "refreshed"
    assert cache.get_or_refresh(key, value).status == "hit"
    assert key.identifier != key.model_copy(update={"city_id": "london"}).identifier
    assert cache.get_or_refresh(key.model_copy(update={"model_version": "v2"}), value).status == (
        "refreshed"
    )
    now[0] = STAMP + timedelta(seconds=45)
    result = cache.get_or_refresh(key, value)
    assert result.status == "rate_limited" and result.entry is None
    assert cache.stats()["hit"] == 1


class Queue:
    def __init__(self):
        self.tasks = []

    def submit(self, fn, *args):
        self.tasks.append((fn, args))


def test_stale_while_revalidate_and_never_stale_hazards():
    now = [STAMP]
    queue = Queue()
    policy = CachePolicy(
        providers={
            "agentweather": RULE.model_copy(update={"requests_per_minute": 10}),
        }
    )
    cache = CacheCoordinator(policy, executor=queue, now=lambda: now[0])
    forecast = CacheKey(
        city_id="london", product="ml_forecast", provider="agentweather", model_version="v1"
    )
    hazard = CacheKey(city_id="london", product="hazard", provider="agentweather")
    cache.get_or_refresh(forecast, value)
    cache.get_or_refresh(hazard, value)
    now[0] += timedelta(seconds=11)
    for _ in range(2):
        assert cache.get_or_refresh(forecast, lambda: value(now[0])).status == "stale"
    assert len(queue.tasks) == 1
    assert cache.get_or_refresh(hazard, lambda: value(now[0])).status == "refreshed"
    for fn, args in queue.tasks:
        fn(*args)
    assert cache.get_or_refresh(forecast, value).status == "hit"
    now[0] += timedelta(seconds=45)
    assert cache.get_or_refresh(hazard, value).entry is None


def test_concurrent_miss_only_calls_loader_once():
    start, release = Event(), Event()
    cache = CacheCoordinator(POLICY, now=lambda: STAMP)
    key = CacheKey(city_id="lahore", product="observation", provider="agentweather")
    count = []

    def load():
        count.append(1)
        start.set()
        assert release.wait(5)
        return value()

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(cache.get_or_refresh, key, load)
        assert start.wait(5)
        second = pool.submit(cache.get_or_refresh, key, load)
        release.set()
        assert first.result(timeout=5).entry and second.result(timeout=5).entry
    assert count == [1]


def test_persistence_permissions_and_incremental_checkpoint():
    with pytest.raises(ValueError, match="retention"):
        CachePolicy(providers={"aqicn": RULE})
    persistent = HopsworksCache(MemoryStore())
    cache = CacheCoordinator(POLICY, persistent=persistent, now=lambda: STAMP)
    key = CacheKey(city_id="london", product="observation", provider="agentweather")
    cache.get_or_refresh(key, value)
    restarted = CacheCoordinator(POLICY, persistent=persistent, now=lambda: STAMP)
    assert restarted.get_or_refresh(key, value).status == "hit"
    assert persistent.get(key.model_copy(update={"city_id": "lahore"}), STAMP) is None
    persistent.advance_history("london", "agentweather", committed_through=STAMP, policy=POLICY)
    persistent.advance_history(
        "london", "agentweather", committed_through=STAMP - timedelta(hours=1), policy=POLICY
    )
    cursor = persistent.history_cursor("london", "agentweather")
    assert cursor == STAMP
    assert incremental_window(
        cursor=cursor,
        start=STAMP - timedelta(days=5),
        through=STAMP + timedelta(days=4),
        policy=POLICY,
    ) == (
        STAMP,
        STAMP + timedelta(days=1),
    )


def test_entry_expiring_during_storage_read_is_not_served():
    now = [STAMP]
    key = CacheKey(city_id="london", product="observation", provider="agentweather")
    entry = CacheCoordinator(POLICY, now=lambda: STAMP).get_or_refresh(key, value).entry

    class DelayedRead:
        def get(self, key, timestamp):
            now[0] = STAMP + timedelta(seconds=45)
            return entry

    cache = CacheCoordinator(POLICY, persistent=DelayedRead(), now=lambda: now[0])
    result = cache.get_or_refresh(key, value)
    assert result.status == "unavailable" and result.entry is None


def test_cache_persistence_failure_does_not_hide_valid_results():
    key = CacheKey(city_id="lahore", product="observation", provider="agentweather")
    durable = Mock()
    durable.get.side_effect = StorageError("offline storage unavailable")
    durable.put.side_effect = StorageError("offline storage unavailable")
    cache = CacheCoordinator(POLICY, persistent=durable, now=lambda: STAMP)
    result = cache.get_or_refresh(key, value)
    assert result.status == "refreshed" and result.entry.key == key
    assert cache.get_or_refresh(key, Mock(side_effect=AssertionError)).status == "hit"
    assert cache.stats()["persistent_read_failure"] == 1
    assert cache.stats()["persistent_write_failure"] == 1


def test_cache_does_not_trust_mismatched_persistent_identity():
    key = CacheKey(city_id="lahore", product="observation", provider="agentweather")
    other = key.model_copy(update={"city_id": "london"})
    entry = CacheCoordinator(POLICY, now=lambda: STAMP).get_or_refresh(other, value).entry
    durable = Mock()
    durable.get.return_value = entry
    cache = CacheCoordinator(POLICY, persistent=durable, now=lambda: STAMP)
    result = cache.get_or_refresh(key, value)
    assert result.status == "refreshed" and result.entry.key == key
    assert cache.stats()["persistent_identity_mismatch"] == 1


def test_searched_city_is_on_demand_and_old_schema_unchanged():
    art = provision_plan(demand=True)
    assert [(row["name"], row["version"]) for row in art["groups"]] == [
        ("city_registry", 2),
        ("forecast_cache", 1),
    ]
    assert "mode" not in provision_plan()["groups"][0]["columns"]
    store = MemoryStore()
    old = PersistentCityRegistry(store, 1)
    new = PersistentCityRegistry(store, 1, registry_version=2)
    london = Location(
        city_id="london",
        city_name="London",
        country_code="GB",
        latitude=51.5,
        longitude=-0.1,
        timezone="Europe/London",
    )
    assert old.register(london).mode == CityMode.MANAGED
    row = new.register(london)
    assert row.mode == CityMode.ON_DEMAND and not row.active
    new.set_active(row.city_id, True)
    lahore = london.model_copy(update={"city_id": "lahore"})
    new.register(lahore)
    new.set_active("lahore", True)
    assert new.set_mode("lahore", CityMode.MANAGED).mode == CityMode.MANAGED
    with pytest.raises(ValueError, match="limit"):
        new.set_mode(row.city_id, CityMode.MANAGED)
    assert forecast_route("london", model_version=None, provider="openweather")[0] == (
        "initializing_provider_forecast"
    )
    assert latest_inputs([], SYNTHETIC_CITY_PREFIX + "london", PipelinePolicy()) is None


def test_default_hourly_run_excludes_on_demand_city():
    store = MemoryStore()
    registry = PersistentCityRegistry(store, 1, registry_version=2)
    for city_id in ("lahore", "london"):
        registry.register(
            Location(
                city_id=city_id,
                city_name=city_id,
                country_code="GB",
                latitude=51.5,
                longitude=-0.1,
                timezone="Europe/London",
            )
        )
        registry.set_active(city_id, True)
    registry.set_mode("lahore", CityMode.MANAGED)
    engine = HourlyPipeline(store, registry, PipelinePolicy(recovery_hours=1))
    assert [row.city_id for row in engine.run(as_of=STAMP, fetch=False)] == ["lahore"]
    assert [
        row.city_id
        for row in engine.run(
            as_of=STAMP,
            fetch=False,
            on_demand=True,
            city_id="london",
        )
    ] == ["london"]
    with pytest.raises(ValueError, match="explicit city"):
        engine.run(as_of=STAMP, fetch=False, on_demand=True)


def test_migration_preserves_metadata_and_respects_existing_v2_modes():
    store = MemoryStore()
    v1 = PersistentCityRegistry(store, 2)
    v2 = PersistentCityRegistry(store, 2, registry_version=2)
    original = {}
    for city_id in ("lahore", "london"):
        original[city_id] = v1.register(
            Location(
                city_id=city_id,
                city_name=city_id,
                country_code="GB",
                latitude=51.5,
                longitude=-0.1,
                timezone="Europe/London",
            )
        )
    assert migrate_registry(store, "lahore")["missing"] == 2
    assert migrate_registry(store, "lahore", apply=True)["inserted"] == 2
    assert v2.get("lahore") == original["lahore"]
    assert v2.get("london") == original["london"].model_copy(update={"mode": CityMode.ON_DEMAND})
    changed = v2.set_mode("london", CityMode.MANAGED)
    assert migrate_registry(store, "lahore", apply=True)["inserted"] == 0
    assert v2.get("london") == changed
    assert v1.get("london") == original["london"]


def test_search_is_read_only_and_bounds_provider_calls():
    http = Mock()
    http.request.return_value = [{"name": "London", "country": "GB", "lat": 51.5, "lon": -0.1}]
    geocoder = Geocoder(http, "unused", lambda **_: "Europe/London", searches_per_minute=1)
    registry = PersistentCityRegistry(MemoryStore(), 2, registry_version=2)
    with pytest.raises(ValueError, match="invalid"):
        geocoder.search("London\n")
    (city,) = geocoder.search("  \uff2c\uff4f\uff4e\uff44\uff4f\uff4e ", "gb")
    with pytest.raises(KeyError):
        registry.get(city.city_id)
    assert not registry.list_active()
    with pytest.raises(ProviderError) as exc:
        geocoder.search("London", "GB")
    assert exc.value.category == ErrorCategory.BUDGET
    assert http.request.call_count == 1


def test_synthetic_namespaces_are_blocked_from_production_reads():
    from agentweather.data.datasets import training_rows
    from agentweather.schemas.weather import Output
    from agentweather.storage.feature_store import HopsworksStore
    from agentweather.storage.phase02_schema import VIEWS

    vendor = Mock()
    store = HopsworksStore(vendor, "test", "5.2.5")
    cutoff = STAMP + timedelta(days=3)
    for prefix in (SYNTHETIC_CITY_PREFIX, CACHE_FIXTURE_PREFIX):
        city_id = prefix + "lahore"
        origin = int(STAMP.timestamp()) * 1000
        output = Output.TEMPERATURE
        features = [{"city_id": city_id, "origin": origin, "feature": "utc_hour", "value": 1}]
        labels = [
            {
                "city_id": city_id,
                "origin": origin,
                "output": output.value,
                "horizon_hours": 24,
                "valid_at": origin + 86_400_000,
                "available_at": origin + 86_400_000,
                "value": 2,
            }
        ]
        assert latest_inputs(features, city_id, PipelinePolicy()) is None
        assert (
            training_rows(
                features,
                labels,
                city_id=city_id,
                output=output,
                horizon=24,
                split_end=cutoff,
                policy=PipelinePolicy(),
            )
            == []
        )
        assert forecast_route(city_id, model_version="v1", provider=None) == ("unavailable", None)
        for spec in VIEWS:
            assert store.read_view(spec, city_id, start=0, end=1).empty
    assert not vendor.mock_calls
