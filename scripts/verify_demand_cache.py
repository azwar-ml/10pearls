"""Seed or read back two explicitly synthetic cache records in separate processes."""

import argparse
import json
from concurrent.futures import Executor, Future
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path

from agentweather.core.exceptions import AgentWeatherError
from agentweather.data.cache import (
    CacheCoordinator,
    CacheEntry,
    CacheKey,
    HopsworksCache,
    read_cache_policy,
)
from agentweather.data.connectivity import local_settings
from agentweather.data.operations import writer_lock
from agentweather.data.quality import epoch
from agentweather.schemas.cities import CACHE_FIXTURE_PREFIX, SYNTHETIC_CITY_PREFIX
from agentweather.storage.feature_store import connect_store
from agentweather.storage.phase02_schema import CACHE_STATE, VIEWS

ORIGIN = datetime(2026, 12, 22, 7, tzinfo=UTC)
MODEL = "phase02c-fixture-v1"


def fixtures(policy):
    rule = policy.providers["agentweather"]
    for place, lifetime in (("lahore", rule.ttl_seconds + 60), ("london", rule.fresh_seconds + 1)):
        key = CacheKey(
            city_id=CACHE_FIXTURE_PREFIX + place,
            product="ml_forecast",
            provider="agentweather",
            model_version=MODEL,
        )
        hard = timedelta(seconds=lifetime)
        ttl = timedelta(seconds=rule.ttl_seconds)
        yield CacheEntry(
            key=key,
            payload={"fixture": "phase02c", "synthetic": True, "city": place},
            source_at=ORIGIN,
            cached_at=ORIGIN,
            fresh_until=ORIGIN + timedelta(seconds=rule.fresh_seconds),
            expires_at=ORIGIN + min(hard, ttl),
            valid_until=ORIGIN + hard,
        )


class DeferredRefresh(Executor):
    def __init__(self):
        self.submissions = 0

    def submit(self, fn, /, *args, **kwargs):
        self.submissions += 1
        return Future()


def verify(store, policy):
    adapter = HopsworksCache(store, validation=True)
    entries = list(fixtures(policy))
    now = ORIGIN
    deferred = DeferredRefresh()
    cache = CacheCoordinator(policy, persistent=adapter, executor=deferred, now=lambda: now)

    def unavailable():
        raise LookupError("synthetic refresh unavailable")

    for entry in entries:
        result = cache.get_or_refresh(entry.key, unavailable)
        assert result.status == "hit" and result.entry == entry
        assert len(store.read(CACHE_STATE, entry.key.city_id)) == 1
    lahore, london = entries
    for update in (
        {"model_version": MODEL + "-different"},
        {"city_id": CACHE_FIXTURE_PREFIX + "missing"},
    ):
        assert cache.get_or_refresh(lahore.key.model_copy(update=update), unavailable).entry is None
    now = lahore.fresh_until
    for _ in range(2):
        result = cache.get_or_refresh(lahore.key, unavailable)
        assert result.status == "stale" and result.entry == lahore
    assert deferred.submissions == 1
    now = london.valid_until
    assert cache.get_or_refresh(london.key, unavailable).entry is None
    assert adapter.get(london.key, now) is None
    now = lahore.expires_at
    expired = CacheCoordinator(policy, persistent=adapter, now=lambda: now)
    assert expired.get_or_refresh(lahore.key, unavailable).entry is None
    assert adapter.get(lahore.key, now) is None
    for spec in VIEWS:
        for prefix in (SYNTHETIC_CITY_PREFIX, CACHE_FIXTURE_PREFIX):
            assert store.read_view(spec, prefix + "lahore", start=0, end=epoch(ORIGIN)).empty
    return {
        "fixture_clock": ORIGIN.isoformat(),
        "readback": {entry.key.city_id: 1 for entry in entries},
        "different_model_miss": True,
        "other_city_miss": True,
        "ttl_expired": True,
        "hard_expired": True,
        "stale_label_verified": True,
        "stale_refresh_submissions": deferred.submissions,
        "guarded_feature_views": [spec.name for spec in VIEWS],
        "cache_counters": cache.stats(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="store_true", help="Write missing synthetic fixtures")
    args = parser.parse_args()
    try:
        policy = read_cache_policy(Path("configs"))
        lock = writer_lock() if args.seed else nullcontext()
        with lock, connect_store(local_settings()) as store:
            if args.seed:
                adapter = HopsworksCache(store, validation=True)
                missing = []
                for entry in fixtures(policy):
                    rows = store.read(CACHE_STATE, entry.key.city_id)
                    if not rows:
                        missing.append(entry)
                    elif len(rows) != 1 or adapter.get(entry.key, ORIGIN) != entry:
                        raise ValueError("conflicting existing validation fixture")
                report = {"synthetic_cache_rows_inserted": adapter.put_many(missing)}
            else:
                report = verify(store, policy)
    except (AgentWeatherError, ValueError, AssertionError) as exc:
        parser.exit(1, f"Cache validation failed ({type(exc).__name__}).\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
