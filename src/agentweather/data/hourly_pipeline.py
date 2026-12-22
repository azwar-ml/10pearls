"""Bounded ingestion, replay and per-city quality reporting."""

import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from uuid import uuid4

from agentweather.core.exceptions import AgentWeatherError
from agentweather.core.http import ProviderError
from agentweather.core.logging import log_context
from agentweather.data.feature_pipeline import SeasonalProfile, feature_rows, target_rows
from agentweather.data.quality import (
    HOUR,
    UNITS,
    Measure,
    PipelinePolicy,
    epoch,
    floor_hour,
    instant,
    normalize,
    require_hour,
)
from agentweather.data.sources.records import SourceRecord, aware_utc
from agentweather.locations.registry import CityRegistry
from agentweather.schemas.cities import City, CityMode, RegisteredCity
from agentweather.schemas.weather import SourceKind
from agentweather.storage.feature_store import Store
from agentweather.storage.phase02_schema import FAILURES, FEATURES, OBSERVATIONS, RUNS, TARGETS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Source:
    name: str
    provider: str
    fetch: Callable[[City], list[SourceRecord]]
    historical: bool = False


@dataclass
class CityRun:
    city_id: str
    run_id: str
    origin: datetime
    started_at: datetime
    completed_at: datetime | None = None
    duration_ms: int = 0
    status: str = "failed"
    received: int = 0
    accepted: int = 0
    rejected: int = 0
    persisted: int = 0
    missing: int = 0
    imputed: int = 0
    feature_rows: int = 0
    target_rows: int = 0
    latest_feature_origin: datetime | None = None
    quality: list | None = None
    failures: list | None = None

    def serialized(self):
        return asdict(self)


class HourlyPipeline:
    def __init__(
        self,
        store: Store,
        registry: CityRegistry,
        policy: PipelinePolicy,
        sources: Iterable[Source] = (),
        seasonal: dict[str, SeasonalProfile] | None = None,
    ):
        self.store, self.registry, self.policy = store, registry, policy
        self.sources = tuple(sources)
        self.seasonal = seasonal or {}

    def run(
        self,
        *,
        as_of: datetime,
        origin: datetime | None = None,
        city_id: str | None = None,
        fetch: bool = True,
        on_demand: bool = False,
    ) -> list[CityRun]:
        as_of = aware_utc(as_of)
        origin = require_hour(origin) if origin is not None else floor_hour(as_of)
        if not as_of - HOUR * self.policy.recovery_hours <= origin <= as_of:
            raise ValueError("origin must be within the bounded recovery window")
        if fetch and origin != floor_hour(as_of):
            raise ValueError("historical replay cannot call current endpoints")
        if on_demand and not city_id:
            raise ValueError("an on-demand run requires an explicit city")
        mode = CityMode.ON_DEMAND if on_demand else CityMode.MANAGED
        cities = [city for city in self.registry.list_active() if city.mode == mode]
        if city_id is not None:
            cities = [city for city in cities if city.city_id == city_id]
            if not cities:
                raise ValueError("requested city is not active in this operating mode")
        return [self._run_city(city, origin, as_of, fetch) for city in cities]

    def _run_city(self, city: RegisteredCity, origin, cutoff, fetch) -> CityRun:
        run = CityRun(city.city_id, uuid4().hex, origin, datetime.now(UTC))
        started = time.monotonic()
        quality = Counter()
        failures = []
        logger.info("pipeline_started", extra={"run_id": run.run_id, "city_id": run.city_id})
        try:
            with log_context(run.run_id):
                self._process(city, origin, cutoff, fetch, run, quality, failures)
        except (AgentWeatherError, ValueError, TypeError, KeyError) as exc:
            failures.append(("pipeline", "storage_or_contract", type(exc).__name__))
            run.status = "failed"
        run.completed_at = datetime.now(UTC)
        run.duration_ms = round((time.monotonic() - started) * 1000)
        run.quality = [
            {"source": source, "metric": metric, "reason": reason, "count": count}
            for (source, metric, reason), count in sorted(quality.items())
        ]
        run.failures = [
            {"stage": stage, "source": source, "error_category": error}
            for stage, source, error in failures
        ]
        try:
            self._audit(run)
        except AgentWeatherError:
            run.status = "failed"
            run.failures.append(
                {"stage": "audit", "source": "storage", "error_category": "audit_failed"}
            )
        fields = {
            "event": "hourly_pipeline",
            "run_id": run.run_id,
            "city_id": run.city_id,
            "status": run.status,
            "duration_ms": run.duration_ms,
            "received": run.received,
            "accepted": run.accepted,
            "rejected": run.rejected,
            "feature_rows": run.feature_rows,
            "target_rows": run.target_rows,
            "failure_code": "storage_or_contract" if run.status == "failed" else None,
        }
        logger.log(
            logging.ERROR if run.status == "failed" else logging.INFO,
            "pipeline_failed" if run.status == "failed" else "pipeline_completed",
            extra=fields,
        )
        if run.feature_rows:
            logger.info("features_completed", extra=fields)
        return run

    def _process(self, city, origin, cutoff, fetch, run, quality, failures):
        start = origin - HOUR * (
            self.policy.context_hours
            + self.policy.recovery_hours
            + 24
            + self.policy.label_delay_hours
        )
        history = self.store.read(
            OBSERVATIONS,
            city.city_id,
            start=epoch(start),
            end=epoch(floor_hour(cutoff) + HOUR),
        )
        old = {_identity(row): row for row in history}
        records, archives = self._collect(city, fetch, failures, quality)
        run.received = len(records) + len(archives)
        fetched_at = max(cutoff, datetime.now(UTC)) if fetch else cutoff
        batch, checks = normalize(
            records,
            city_id=city.city_id,
            as_of=fetched_at,
            policy=self.policy,
            live=fetch,
        )
        reanalysis, archive_checks = normalize(
            archives,
            city_id=city.city_id,
            as_of=fetched_at,
            policy=self.policy,
            live=False,
        )
        batch.extend(reanalysis)
        checks.update(archive_checks)
        quality.update(checks)
        run.rejected = sum(
            count
            for (_, metric, reason), count in checks.items()
            if metric == "record" and reason != "accepted"
        )
        run.accepted = sum(
            count
            for (_, metric, reason), count in checks.items()
            if metric == "record" and reason == "accepted"
        )
        observations = []
        for item in batch:
            row = _measurement_row(item)
            prior = old.get(_identity(row))
            if prior is None:
                observations.append(row)
            else:
                reason = "duplicate" if prior["value"] == row["value"] else "source_conflict"
                quality[(item.provider, item.metric, reason)] += 1
        run.persisted += self.store.upsert(OBSERVATIONS, observations)
        data = [_measure(row) for row in [*history, *observations]]
        self._transform(city, data, origin, cutoff, run, quality)
        if run.feature_rows or run.accepted:
            degraded = any(reason == "source_degradation" for _, _, reason in quality)
            run.status = "partial" if failures or not run.feature_rows or degraded else "success"
        elif failures and all(
            category
            not in {
                "unavailable",
                "retention_unapproved",
                "city_source_disabled",
            }
            for _, _, category in failures
        ):
            run.status = "failed"
        else:
            run.status = "unavailable"

    def _transform(self, city, data, origin, cutoff, run, quality):
        lower = origin - HOUR * self.policy.recovery_hours
        previous = self.store.read(RUNS, city.city_id, start=epoch(lower))
        _check_degradation(quality, previous, self.policy.source_degradation_fraction)
        watermark = max(
            (
                row["latest_feature_origin"]
                for row in previous
                if row["status"] in ("success", "partial") and row["latest_feature_origin"]
            ),
            default=None,
        )
        if watermark is not None:
            lower = max(lower, min(origin, instant(watermark) + HOUR))
        inputs = feature_rows(
            city.as_city(),
            data,
            start=lower,
            end=origin,
            policy=self.policy,
            seasonal=self.seasonal.get(city.city_id),
        )
        origins = {row["origin"] for row in inputs}
        if origins:
            run.latest_feature_origin = max(origins)
        run.feature_rows = len(inputs)
        run.imputed = sum(
            row["method"] in {"forward_fill", "train_seasonal"} and "_lag_" not in row["feature"]
            for row in inputs
        )
        run.missing = sum(
            int(row["value"]) for row in inputs if row["feature"].endswith("_missing")
        )
        for metric in UNITS:
            sample_hours = {
                row.hour
                for row in data
                if row.metric == metric
                and lower <= row.hour <= origin
                and row.available_at <= origin
                and self.policy.permits(row.provider)
            }
            quality[("aligned", metric, "missing_hour")] = (
                int((origin - lower) / HOUR) + 1 - len(sample_hours)
            )
        run.persisted += self.store.upsert(FEATURES, [_timed(row, "origin") for row in inputs])
        maturity = floor_hour(cutoff) - HOUR * (24 + self.policy.label_delay_hours)
        label_start = maturity - HOUR * self.policy.recovery_hours
        past = self.store.read(
            FEATURES, city.city_id, start=epoch(label_start), end=epoch(maturity)
        )
        matured = target_rows(
            city.as_city(),
            data,
            origins={instant(row["origin"]) for row in past},
            as_of=cutoff,
            policy=self.policy,
        )
        run.target_rows = len(matured)
        run.persisted += self.store.upsert(
            TARGETS,
            [_timed(row, "origin", "valid_at", "available_at") for row in matured],
        )

    def _collect(self, city, fetch, failures, quality):
        if not fetch:
            return [], []
        records = []
        archives = []
        for source in self.sources:
            if not self.policy.permits(source.provider):
                failures.append((source.name, source.provider, "retention_unapproved"))
                continue
            if city.source_capabilities.get(source.provider) == "disabled":
                failures.append((source.name, source.provider, "city_source_disabled"))
                continue
            quality[(source.provider, "record", "received")] += 0
            try:
                result = source.fetch(city.as_city())
            except ProviderError as exc:
                failures.append((source.name, source.provider, exc.category.value))
            except (AgentWeatherError, ValueError, TypeError, KeyError) as exc:
                failures.append((source.name, source.provider, type(exc).__name__))
            else:
                quality[(source.provider, "record", "received")] += len(result)
                if not result:
                    failures.append((source.name, source.provider, "unavailable"))
                if any(item.provider != source.provider for item in result):
                    failures.append((source.name, source.provider, "provider_mismatch"))
                    continue
                (archives if source.historical else records).extend(result)
        return records, archives

    def _audit(self, run):
        self.store.upsert(
            FAILURES,
            [
                {
                    "city_id": run.city_id,
                    "run_id": run.run_id,
                    "failure_id": str(index),
                    "failed_at": epoch(run.completed_at),
                    "stage": failure["stage"],
                    "provider": failure["source"],
                    "error_category": failure["error_category"],
                }
                for index, failure in enumerate(run.failures)
            ],
        )
        self.store.upsert(
            RUNS,
            [
                {
                    "city_id": run.city_id,
                    "run_id": run.run_id,
                    "origin": epoch(run.origin),
                    "started_at": epoch(run.started_at),
                    "completed_at": epoch(run.completed_at),
                    "status": run.status,
                    "duration_ms": run.duration_ms,
                    "received": run.received,
                    "accepted": run.accepted,
                    "rejected": run.rejected,
                    "persisted": run.persisted,
                    "missing": run.missing,
                    "imputed": run.imputed,
                    "quality": json.dumps(run.quality),
                    "latest_feature_origin": epoch(run.latest_feature_origin)
                    if run.latest_feature_origin
                    else 0,
                }
            ],
        )


def _timed(row, *keys):
    return row | {key: epoch(row[key]) for key in keys}


def _check_degradation(quality, previous, threshold):
    latest = {}
    for row in sorted(previous, key=lambda row: row["started_at"], reverse=True):
        for item in json.loads(row["quality"]):
            if item["metric"] == "record" and item["reason"] == "accepted":
                latest.setdefault(item["source"], item["count"])
    for provider, count in latest.items():
        if (
            count > 0
            and (provider, "record", "received") in quality
            and (count - quality[provider, "record", "accepted"]) / count >= threshold
        ):
            quality[provider, "record", "source_degradation"] += 1


def _identity(row):
    return tuple(row[key] for key in OBSERVATIONS.keys)


def _measurement_row(item):
    return {
        "city_id": item.city_id,
        "observed_at": epoch(item.hour),
        "source_at": epoch(item.source_at),
        "provider_at": epoch(item.provider_at or item.source_at),
        "available_at": epoch(item.available_at),
        "issued_at": epoch(item.issued_at) if item.issued_at else None,
        "provider": item.provider,
        "source_ref": item.source_ref,
        "source_kind": item.source_kind.value,
        "station_id": item.station_id,
        "metric": item.metric,
        "value": item.value,
        "unit": UNITS[item.metric],
        "attribution": json.dumps(item.attribution),
        "interval_hours": item.interval_hours,
    }


def _measure(row):
    metric = row["metric"]
    if UNITS.get(metric) != row["unit"]:
        raise ValueError("observation unit mismatch")
    return Measure(
        row["city_id"],
        instant(row["source_at"]),
        instant(row["available_at"]),
        row["provider"],
        row["source_ref"],
        SourceKind(row["source_kind"]),
        metric,
        row["value"],
        tuple(json.loads(row["attribution"])),
        row["station_id"],
        instant(row["issued_at"]) if row["issued_at"] is not None else None,
        row["interval_hours"],
        instant(row["provider_at"]),
    )
