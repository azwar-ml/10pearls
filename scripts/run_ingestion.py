"""Run a local pipeline preview or explicitly use an approved Hopsworks store."""

import argparse
import json
import logging
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path

from agentweather.core.exceptions import AgentWeatherError
from agentweather.core.logging import run_logged
from agentweather.data.connectivity import local_settings
from agentweather.data.hourly_pipeline import HourlyPipeline
from agentweather.data.operations import default_location, sources, writer_lock
from agentweather.data.quality import read_pipeline_policy
from agentweather.locations.persistent_registry import PersistentCityRegistry
from agentweather.monitoring.ledger import LocalLedger
from agentweather.monitoring.telemetry import RunMetric, safe_code
from agentweather.schemas.cities import CityMode
from agentweather.storage.feature_store import MemoryStore, connect_store


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Use existing approved storage")
    modes.add_argument("--dry-run", action="store_true", help="Keep results in memory (default)")
    parser.add_argument(
        "--fetch", action="store_true", help="Explicitly fetch current provider data"
    )
    parser.add_argument("--supplementary", action="store_true", help="Probe one eligible ERA5 day")
    parser.add_argument("--city-id", help="Restrict execution to one active city")
    parser.add_argument("--registry-version", choices=(1, 2), type=int, default=2)
    parser.add_argument("--on-demand", action="store_true", help="Explicit single-city refresh")
    parser.add_argument(
        "--monitor-local", action="store_true", help="Save metadata-only Phase 06 telemetry"
    )
    parser.add_argument(
        "--at", type=datetime.fromisoformat, help="Exact ISO 8601 UTC replay origin"
    )
    parser.add_argument("--config", type=Path, default=Path("configs"))
    args = parser.parse_args()
    if args.on_demand and (not args.city_id or args.registry_version != 2):
        parser.error("--on-demand requires --city-id and --registry-version 2")
    if args.at and args.fetch:
        parser.error("a historical replay must use previously collected observations")
    if args.supplementary and not args.fetch:
        parser.error("--supplementary requires --fetch")
    try:
        settings = local_settings()
        policy = read_pipeline_policy(args.config)
        lock = writer_lock() if args.live else nullcontext()
        connection = connect_store(settings) if args.live else nullcontext(MemoryStore())
        with (
            lock,
            connection as store,
            sources(settings, supplementary=args.supplementary) as adapters,
        ):
            registry = PersistentCityRegistry(
                store,
                settings.max_active_cities,
                registry_version=args.registry_version,
            )
            if not args.live:
                city = registry.register(default_location(settings))
                if args.registry_version == 2 and not args.on_demand:
                    city = registry.set_mode(city.city_id, CityMode.MANAGED)
                registry.set_active(city.city_id, True)
            results = HourlyPipeline(store, registry, policy, adapters).run(
                as_of=datetime.now(UTC),
                origin=args.at,
                city_id=args.city_id,
                fetch=args.fetch,
                on_demand=args.on_demand,
            )
        if args.monitor_local:
            ledger = LocalLedger(Path("artifacts/phase06/executions.sqlite3"))
            for run in results:
                try:
                    ledger.append(
                        RunMetric(
                            kind="ingestion",
                            domain="private_review" if args.live else "dry_run",
                            city_id=run.city_id,
                            execution_id=run.run_id,
                            at=run.completed_at,
                            status=run.status,
                            duration_ms=run.duration_ms,
                            received=run.received,
                            accepted=run.accepted,
                            rejected=run.rejected,
                            missing=run.missing,
                            missing_hour_slots=sum(
                                item["count"]
                                for item in (run.quality or ())
                                if item["reason"] == "missing_hour"
                            )
                            if run.quality is not None
                            else None,
                            imputed=run.imputed,
                            persisted=run.persisted,
                            issue_codes=tuple(
                                safe_code(item["error_category"]) for item in (run.failures or ())
                            )[:64],
                        )
                    )
                except (OSError, RuntimeError, ValueError):
                    logging.getLogger("agentweather.ingestion").warning("ingestion_telemetry_unavailable")
        print(
            json.dumps(
                {"dry_run": not args.live, "results": [result.serialized() for result in results]},
                default=str,
                indent=2,
            )
        )
    except (AgentWeatherError, ValueError, KeyError) as exc:
        parser.exit(1, f"Ingestion could not run ({type(exc).__name__}).\n")
    return int(not results or any(result.status in {"failed", "unavailable"} for result in results))


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
