"""Phase 02 cache policy and per-process refresh coordination."""

from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

from pydantic import BaseModel, Field, JsonValue, model_validator

from agentweather.core.config import load_policies
from agentweather.core.exceptions import AgentWeatherError
from agentweather.data.quality import epoch, instant
from agentweather.data.sources.records import aware_utc
from agentweather.schemas.cities import CityId, is_synthetic_city
from agentweather.schemas.time import UtcTimestamp
from agentweather.storage.feature_store import Store
from agentweather.storage.phase02_schema import CACHE_STATE

Product = Literal["observation", "provider_forecast", "ml_forecast", "hazard", "history_cursor"]


class SourceCachePolicy(BaseModel):
    retain_local: bool = False
    retain_cloud: bool = False
    approval: str = ""
    fresh_seconds: int = Field(gt=0, le=86400)
    ttl_seconds: int = Field(gt=0, le=86400)
    source_max_age_seconds: int = Field(gt=0, le=604800)
    requests_per_minute: int = Field(gt=0, le=100)

    @model_validator(mode="after")
    def validate_lifetimes(self):
        if self.fresh_seconds > self.ttl_seconds:
            raise ValueError("fresh TTL cannot exceed hard TTL")
        return self


class CachePolicy(BaseModel):
    schema_version: Literal[1] = 1
    local_capacity: int = Field(default=256, ge=1, le=10000)
    history_max_hours: int = Field(default=24, ge=1, le=24)
    providers: dict[str, SourceCachePolicy]

    @model_validator(mode="after")
    def require_retention_reference(self):
        if any(
            provider != "agentweather"
            and (policy.retain_local or policy.retain_cloud)
            and not policy.approval.strip()
            for provider, policy in self.providers.items()
        ):
            raise ValueError("external caching requires an approved provider retention reference")
        return self


def read_cache_policy(config: Path) -> CachePolicy:
    return CachePolicy.model_validate(load_policies(config)["cache"])


class CacheKey(BaseModel, frozen=True):
    city_id: CityId
    product: Product
    provider: str = Field(min_length=1, max_length=40, pattern=r"^[a-z][a-z0-9_]*$")
    model_version: str = Field(default="", max_length=128)

    @model_validator(mode="after")
    def validate_identity(self):
        if self.product == "ml_forecast" and (
            self.provider != "agentweather" or not self.model_version.strip()
        ):
            raise ValueError("ML cache keys require an AgentWeather model version")
        if self.product == "provider_forecast" and self.provider == "agentweather":
            raise ValueError("provider forecasts must retain an external provider identity")
        return self

    @property
    def identifier(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()


class RefreshValue(BaseModel):
    payload: dict[str, JsonValue]
    source_at: UtcTimestamp
    valid_until: UtcTimestamp


class CacheEntry(RefreshValue):
    key: CacheKey
    cached_at: UtcTimestamp
    fresh_until: UtcTimestamp
    expires_at: UtcTimestamp

    @model_validator(mode="after")
    def validate_lifetimes(self):
        if not (
            self.source_at
            <= self.cached_at
            < self.fresh_until
            <= self.expires_at
            <= self.valid_until
        ):
            raise ValueError("invalid cache entry validity")
        return self


@dataclass(frozen=True)
class CacheResult:
    status: Literal["hit", "stale", "refreshed", "rate_limited", "unavailable"]
    entry: CacheEntry | None = None


class CacheStore(Protocol):
    def get(self, key: CacheKey, now: datetime) -> CacheEntry | None: ...
    def put(self, entry: CacheEntry) -> None: ...


class HopsworksCache:
    """Offline persistent cache adapter. Its group requires independent approval."""

    def __init__(self, store: Store, *, validation: bool = False):
        self.store = store
        self.validation = validation

    def _check_namespace(self, city_id: str) -> None:
        if is_synthetic_city(city_id) != self.validation:
            raise ValueError("cache identity outside the configured namespace")

    def get(self, key: CacheKey, now: datetime) -> CacheEntry | None:
        self._check_namespace(key.city_id)
        rows = self.store.read(
            CACHE_STATE,
            key.city_id,
            start=epoch(now - timedelta(hours=24)),
            end=epoch(now),
        )
        for row in rows:
            if row["cache_key"] == key.identifier and row["expires_at"] > epoch(now):
                entry = CacheEntry.model_validate_json(row["entry"])
                if entry.key == key:
                    return entry
        return None

    def put(self, entry: CacheEntry) -> None:
        self.put_many([entry])

    def put_many(self, entries: list[CacheEntry]) -> int:
        for entry in entries:
            self._check_namespace(entry.key.city_id)
        return self.store.upsert(
            CACHE_STATE,
            [
                {
                    "city_id": entry.key.city_id,
                    "cache_key": entry.key.identifier,
                    "cached_at": epoch(entry.cached_at),
                    "expires_at": epoch(entry.expires_at),
                    "product": entry.key.product,
                    "provider": entry.key.provider,
                    "entry": entry.model_dump_json(),
                }
                for entry in entries
            ],
        )

    def history_cursor(self, city_id: str, provider: str) -> datetime | None:
        self._check_namespace(city_id)
        key = CacheKey(city_id=city_id, product="history_cursor", provider=provider)
        rows = self.store.read(CACHE_STATE, city_id)
        return next(
            (
                instant(row["cached_at"])
                for row in rows
                if row["cache_key"] == key.identifier and row["product"] == "history_cursor"
            ),
            None,
        )

    def advance_history(
        self, city_id: str, provider: str, *, committed_through: datetime, policy: CachePolicy
    ) -> None:
        """Durable checkpoint for an already committed, approved source window."""
        rule = policy.providers.get(provider)
        if not rule or not rule.retain_cloud:
            raise ValueError("history retention is not approved")
        through = aware_utc(committed_through)
        previous = self.history_cursor(city_id, provider)
        if previous is not None and through <= previous:
            return
        key = CacheKey(city_id=city_id, product="history_cursor", provider=provider)
        self.store.upsert(
            CACHE_STATE,
            [
                {
                    "city_id": city_id,
                    "cache_key": key.identifier,
                    "cached_at": epoch(through),
                    "expires_at": 0,
                    "product": key.product,
                    "provider": provider,
                    "entry": "{}",
                }
            ],
        )


class CacheCoordinator:
    """Two cache tiers, bounded LRU, and one refresh per key within this process."""

    def __init__(
        self,
        policy: CachePolicy,
        *,
        persistent: CacheStore | None = None,
        executor: Executor | None = None,
        now: Callable[[], datetime] | None = None,
    ):
        self.policy = policy
        self.persistent = persistent
        self.executor = executor
        self.now = now if now is not None else lambda: datetime.now(UTC)
        self._lock = Lock()
        self._local: OrderedDict[CacheKey, CacheEntry] = OrderedDict()
        self._inflight: dict[CacheKey, Future] = {}
        self._requests: dict[str, deque] = defaultdict(deque)
        self._stats = Counter()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def get_or_refresh(self, key: CacheKey, load: Callable[[], RefreshValue]) -> CacheResult:
        if key.product == "history_cursor":
            raise ValueError("history cursors use the checkpoint interface")
        rule = self.policy.providers.get(key.provider)
        if rule is None:
            return CacheResult("unavailable")
        now = aware_utc(self.now())
        existing = self._get(key, now, rule)
        now = aware_utc(self.now())
        if existing is not None and not self._valid(existing, now, rule):
            existing = None
        if existing and now < min(
            existing.fresh_until,
            existing.cached_at + timedelta(seconds=rule.fresh_seconds),
        ):
            self._increment("hit")
            return CacheResult("hit", existing)
        stale = existing if key.product in {"provider_forecast", "ml_forecast"} else None
        self._increment("stale" if stale else "miss")
        with self._lock:
            pending = self._inflight.get(key)
            owner = pending is None
            if owner:
                limit = sum(item.requests_per_minute for item in self.policy.providers.values())
                if len(self._inflight) >= limit or not self._reserve(key.provider, now, rule):
                    self._stats["rate_limited"] += 1
                    return CacheResult("stale", stale) if stale else CacheResult("rate_limited")
                pending = self._inflight[key] = Future()
        if owner:
            if stale and self.executor is not None:
                try:
                    self.executor.submit(self._complete, key, rule, load, pending)
                except RuntimeError:
                    self._complete(key, rule, load, pending)
            else:
                self._complete(key, rule, load, pending)
        if stale and self.executor is not None and self._valid(stale, self.now(), rule):
            return CacheResult("stale", stale)
        result = pending.result()
        if result.entry is not None and not self._valid(result.entry, self.now(), rule):
            return CacheResult("unavailable")
        return (
            CacheResult(result.status, result.entry.model_copy(deep=True))
            if result.entry
            else result
        )

    def _get(self, key, now, rule):
        with self._lock:
            entry = self._local.get(key) if rule.retain_local else None
            if entry is not None:
                if self._valid(entry, now, rule):
                    self._local.move_to_end(key)
                    return entry.model_copy(deep=True)
                del self._local[key]
        if self.persistent is not None and rule.retain_cloud:
            try:
                entry = self.persistent.get(key, now)
            except (AgentWeatherError, OSError, RuntimeError, ValueError):
                self._increment("persistent_read_failure")
            else:
                if entry is not None:
                    if not isinstance(entry, CacheEntry) or entry.key != key:
                        self._increment("persistent_identity_mismatch")
                    elif self._valid(entry, now, rule):
                        self._remember(entry, rule)
                        return entry.model_copy(deep=True)
        return None

    @staticmethod
    def _valid(entry, now, rule):
        return (
            entry.cached_at
            <= now
            < min(
                entry.expires_at,
                entry.valid_until,
                entry.cached_at + timedelta(seconds=rule.ttl_seconds),
                entry.source_at + timedelta(seconds=rule.source_max_age_seconds),
            )
        )

    def _reserve(self, provider, now, rule):
        requests = self._requests[provider]
        boundary = now - timedelta(minutes=1)
        while requests and requests[0] <= boundary:
            requests.popleft()
        if len(requests) >= rule.requests_per_minute:
            return False
        requests.append(now)
        return True

    def _complete(self, key, rule, load, pending):
        try:
            value = load()
            now = aware_utc(self.now())
            expires = min(
                now + timedelta(seconds=rule.ttl_seconds),
                value.valid_until,
                value.source_at + timedelta(seconds=rule.source_max_age_seconds),
            )
            entry = CacheEntry(
                **value.model_dump(),
                key=key,
                cached_at=now,
                expires_at=expires,
                fresh_until=min(expires, now + timedelta(seconds=rule.fresh_seconds)),
            )
            if self.persistent is not None and rule.retain_cloud:
                try:
                    self.persistent.put(entry)
                except (AgentWeatherError, OSError, RuntimeError, ValueError):
                    self._increment("persistent_write_failure")
            self._remember(entry, rule)
            pending.set_result(CacheResult("refreshed", entry))
        except Exception:
            pending.set_result(CacheResult("unavailable"))
        finally:
            with self._lock:
                self._inflight.pop(key, None)

    def _remember(self, entry, rule):
        if rule.retain_local:
            with self._lock:
                self._local[entry.key] = entry.model_copy(deep=True)
                self._local.move_to_end(entry.key)
                if len(self._local) > self.policy.local_capacity:
                    self._local.popitem(last=False)

    def _increment(self, key):
        with self._lock:
            self._stats[key] += 1


def incremental_window(
    *,
    cursor: datetime | None,
    start: datetime,
    through: datetime,
    policy: CachePolicy,
) -> tuple[datetime, datetime] | None:
    """Choose a bounded missing period; advance the durable cursor only after commit."""
    first, end = aware_utc(start), aware_utc(through)
    if cursor is not None:
        first = max(first, aware_utc(cursor))
    return (
        (first, min(end, first + timedelta(hours=policy.history_max_hours)))
        if first < end
        else None
    )


def forecast_route(
    city_id: str,
    *,
    model_version: str | None,
    provider: str | None,
) -> tuple[str, CacheKey | None]:
    """Select a forecast identity without initiating model training."""
    if is_synthetic_city(city_id):
        return "unavailable", None
    if model_version:
        return "model_ready", CacheKey(
            city_id=city_id,
            product="ml_forecast",
            provider="agentweather",
            model_version=model_version,
        )
    if provider:
        return "initializing_provider_forecast", CacheKey(
            city_id=city_id,
            product="provider_forecast",
            provider=provider,
        )
    return "initializing", None
