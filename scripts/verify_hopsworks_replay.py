"""Verify two synthetic city scopes without using any weather provider data."""

import argparse
import json
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from time import sleep

from agentweather.core.exceptions import AgentWeatherError
from agentweather.core.http import ErrorCategory, ProviderError
from agentweather.core.logging import run_logged
from agentweather.data.connectivity import local_settings
from agentweather.data.datasets import SYNTHETIC_CITY_PREFIX
from agentweather.data.hourly_pipeline import HourlyPipeline, Source
from agentweather.data.operations import writer_lock
from agentweather.data.quality import HOUR, PipelinePolicy, epoch, floor_hour, require_hour
from agentweather.data.sources.records import SourceRecord
from agentweather.locations.registry import LocalCityRegistry
from agentweather.schemas.cities import Location
from agentweather.schemas.weather import SourceKind
from agentweather.storage.feature_store import MemoryStore, StorageError, connect_store
from agentweather.storage.phase02_schema import FAILURES, FEATURES, OBSERVATIONS, RUNS, TARGETS


def verify(store, origin: datetime) -> dict:
    places = (
        ("lahore", "PK", "Asia/Karachi", 31.5204, 74.3587, 11.0),
        ("london", "GB", "Europe/London", 51.5074, -0.1278, 22.0),
    )
    origin = require_hour(origin)
    registry = LocalCityRegistry(2)
    provider = "phase02b_synthetic"
    expected = {}
    for name, country, zone, lat, lon, value in places:
        key = SYNTHETIC_CITY_PREFIX + name
        registry.register(
            Location(
                city_id=key,
                city_name=f"Synthetic validation for {name.title()}",
                country_code=country,
                timezone=zone,
                latitude=lat,
                longitude=lon,
            )
        )
        registry.set_active(key, True)
        expected[key] = value
    policy = PipelinePolicy(
        retention={provider: "Phase 02B synthetic fixture only"},
        priority=(provider,),
        max_age_hours={provider: 48},
        recovery_hours=1,
    )

    def fixture(city):
        return [
            SourceRecord(
                city_id=city.city_id,
                provider=provider,
                source_ref="synthetic_replay_fixture",
                source_kind=SourceKind.MODEL_ESTIMATE,
                source_at=origin,
                valid_at=origin,
                retrieved_at=origin,
                temperature_c=expected[city.city_id],
                humidity_pct=55,
            )
        ]

    def simulated_unavailable(_city):
        raise ProviderError(ErrorCategory.UNAVAILABLE)

    staged = MemoryStore()
    tables = (OBSERVATIONS, FEATURES)
    bounds = {"start": epoch(origin), "end": epoch(origin)}
    for table in tables:
        for city in expected:
            staged.upsert(table, store.read(table, city, **bounds))
    pipeline = HourlyPipeline(
        staged,
        registry,
        policy,
        (
            Source("synthetic_fixture", provider, fixture),
            Source("synthetic_expected_failure", provider, simulated_unavailable),
        ),
    )
    attempts = []
    snapshots = []
    data_batches = []
    for step in range(2):
        results = pipeline.run(as_of=origin, origin=origin)
        attempts.append(
            [
                {
                    "city_id": row.city_id,
                    "run_id": row.run_id,
                    "status": row.status,
                    "received": row.received,
                    "accepted": row.accepted,
                    "feature_rows": row.feature_rows,
                    "target_rows": row.target_rows,
                    "failures": row.failures,
                }
                for row in results
            ]
        )
        if {row.status for row in results} != {"partial"}:
            return {"origin": origin.isoformat(), "attempts": attempts, "verified": False}
        for table in tables:
            pending = []
            for city in expected:
                cloud_rows = {
                    tuple(row[key] for key in table.keys): row
                    for row in store.read(table, city, **bounds)
                }
                for row in staged.read(table, city, **bounds):
                    prior = cloud_rows.get(tuple(row[key] for key in table.keys))
                    if prior is None:
                        pending.append(row)
                    elif row != prior:
                        raise AgentWeatherError("synthetic_readback_conflict")
            if pending:
                print(f"Synthetic batch {table.name}: {len(pending)}", file=sys.stderr, flush=True)
                store.upsert(table, pending)
            data_batches.append({"pass": step + 1, "table": table.name, "submitted": len(pending)})
            if step == 0:
                for city in expected:
                    # The second run starts from confirmed remote observations and features.
                    staged_rows = staged.read(table, city, **bounds)
                    confirmed = _await_rows(store, table, city, staged_rows, **bounds)
                    staged.upsert(table, confirmed)
        snapshots.append(
            {
                city: store.read(OBSERVATIONS, city, start=epoch(origin), end=epoch(origin))
                for city in expected
            }
        )
    for table in (RUNS, FAILURES):
        rows = [row for city in expected for row in staged.read(table, city)]
        print(f"Synthetic batch {table.name}: {len(rows)}", file=sys.stderr, flush=True)
        store.upsert(table, rows)
        for city in expected:
            _await_rows(store, table, city, [row for row in rows if row["city_id"] == city])
    counts = {}
    for city, value in expected.items():
        first, repeat = [snapshot[city] for snapshot in snapshots]
        if sorted(first, key=lambda row: row["metric"]) != sorted(
            repeat, key=lambda row: row["metric"]
        ):
            return {"origin": origin.isoformat(), "attempts": attempts, "verified": False}
        if (
            len(repeat) != 2
            or {row["metric"]: row["value"] for row in repeat}
            != {"temperature_c": value, "humidity_pct": 55.0}
            or any(
                row["provider"] != provider
                or row["city_id"] != city
                or any(
                    row[key] != epoch(origin)
                    for key in ("observed_at", "source_at", "available_at")
                )
                for row in repeat
            )
        ):
            return {"origin": origin.isoformat(), "attempts": attempts, "verified": False}
        run_ids = {row["run_id"] for result in attempts for row in result if row["city_id"] == city}
        counts[city] = {
            "observations": len(repeat),
            "features": len(store.read(FEATURES, city, start=epoch(origin), end=epoch(origin))),
            "targets": len(
                store.read(TARGETS, city, start=epoch(origin), end=epoch(origin + 24 * HOUR))
            ),
            "runs": sum(row["run_id"] in run_ids for row in store.read(RUNS, city)),
            "failure_logs": sum(
                row["run_id"] in run_ids
                and row["stage"] == "synthetic_expected_failure"
                and row["error_category"] == "unavailable"
                for row in store.read(FAILURES, city)
            ),
        }
    verified = all(
        row["runs"] == row["failure_logs"] == 2 and row["features"] > 0 and row["targets"] == 0
        for row in counts.values()
    )
    return {
        "origin": origin.isoformat(),
        "attempts": attempts,
        "data_batches": data_batches,
        "counts": counts,
        "verified": verified,
    }


def _await_rows(store, table, city, desired, **bounds):
    expected = {tuple(row[key] for key in table.keys) for row in desired}
    for attempt in range(5):
        try:
            rows = store.read(table, city, **bounds)
        except StorageError as exc:
            if str(exc) not in {
                "read_http_404",
                "read_http_502",
                "read_http_503",
                "read_http_504",
                "offline_timeline_http_404",
            }:
                raise
        else:
            if expected <= {tuple(row[key] for key in table.keys) for row in rows}:
                return rows
        if attempt < 4:
            sleep(5)
    raise StorageError(f"materialization_visibility_{table.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Write bounded synthetic validation rows"
    )
    parser.add_argument("--at", type=datetime.fromisoformat)
    args = parser.parse_args()
    origin = require_hour(args.at) if args.at else floor_hour(datetime.now(UTC))
    if not floor_hour(datetime.now(UTC)) - 24 * HOUR <= origin <= datetime.now(UTC):
        parser.error("choose a current or recent UTC origin")
    settings = local_settings()
    lock = writer_lock() if args.live else nullcontext()
    context = connect_store(settings) if args.live else nullcontext(MemoryStore())
    try:
        with lock, context as store:
            result = verify(store, origin)
    except AgentWeatherError as exc:
        detail = str(exc) if isinstance(exc, StorageError) else type(exc).__name__
        print(json.dumps({"verified": False, "stage": detail}))
        return 1
    print(json.dumps({"synthetic": True, "live": args.live, **result}, indent=2))
    return int(not result["verified"])


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
