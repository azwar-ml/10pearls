"""Plan, probe or stage bounded historical ERA5 data for explicitly selected cities."""

import argparse
import json
import re
from datetime import date
from pathlib import Path
from threading import Lock

import httpx

from agentweather.core.exceptions import AgentWeatherError
from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError
from agentweather.core.logging import run_logged
from agentweather.data.backfill import SOURCE, backfill, chunk_days, read_historical_policy
from agentweather.data.operations import writer_lock
from agentweather.data.quality import read_pipeline_policy
from agentweather.data.sources.open_meteo import OpenMeteo


class RequestBudget:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.attempts = 0
        self._lock = Lock()

    def charge(self, _request: httpx.Request) -> None:
        with self._lock:
            if self.attempts >= self.limit:
                raise ProviderError(ErrorCategory.BUDGET)
            self.attempts += 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Plan only, the default")
    modes.add_argument("--coverage", action="store_true", help="Probe up to two days per city")
    modes.add_argument("--stage", action="store_true", help="Collect into ignored local files")
    modes.add_argument(
        "--persist-cloud", action="store_true", help="Requires a reviewed cloud plan"
    )
    parser.add_argument("--city", action="append", required=True, help="City alias or registry ID")
    parser.add_argument("--source", action="append", choices=(SOURCE,))
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Exclusive UTC date")
    parser.add_argument("--dataset-version")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--config", type=Path, default=Path("configs"))
    args = parser.parse_args()
    if args.persist_cloud:
        parser.error("cloud persistence awaits approved isolated tables and verified quota")
    if args.resume and not args.stage:
        parser.error("--resume requires --stage")
    if args.stage and not args.dataset_version:
        parser.error("--stage requires --dataset-version")
    if args.dataset_version and not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.dataset_version):
        parser.error("invalid dataset version")
    if args.coverage and (args.end - args.start).days > 2:
        parser.error("coverage probes are limited to two days per city")
    try:
        historical = read_historical_policy(args.config)
        pipeline = read_pipeline_policy(args.config)
        cities = historical.select_cities(args.city)
        datasets = tuple(dict.fromkeys(args.source or [SOURCE]))
        intervals = list(chunk_days(args.start, args.end, historical.chunk_days))
        limit = historical.max_requests if args.max_requests is None else args.max_requests
        if not 1 <= limit <= historical.max_requests:
            raise ValueError("request budget outside installed policy")
        if (args.end - args.start).days > historical.max_days:
            raise ValueError("historical date range exceeds configured maximum")
        staging = Path("data") / "phase03" / args.dataset_version if args.stage else None
        report = {
            "mode": "stage" if args.stage else "coverage" if args.coverage else "dry_run",
            "city_ids": [city.city_id for city in cities],
            "datasets": datasets,
            "start": args.start.isoformat(),
            "end_exclusive": args.end.isoformat(),
            "dataset_version": args.dataset_version,
            "staging_path": staging.as_posix() if staging else None,
            "scheduled_chunks": len(intervals) * len(cities),
            "expected_hours_per_city": 24 * (args.end - args.start).days,
            "maximum_http_attempts": limit,
        }
        if args.coverage or staging is not None:
            from contextlib import nullcontext

            budget = RequestBudget(limit)
            lock = writer_lock(staging / ".writer.lock") if staging is not None else nullcontext()
            with lock, httpx.Client(event_hooks={"request": [budget.charge]}) as client:
                meteo = OpenMeteo(JsonTransport(client, timeout=35, attempts=2))
                chunks = backfill(
                    historical,
                    pipeline,
                    cities=cities,
                    datasets=datasets,
                    start=args.start,
                    end=args.end,
                    fetch=lambda city, a, b: meteo.era5_history(city, start=a, end=b),
                    staging=staging,
                    resume=args.resume,
                )
            report |= {
                "evaluated_chunks": len(chunks),
                "http_attempts": budget.attempts,
                "downloaded_records": sum(chunk["downloaded_this_run"] for chunk in chunks),
                "cloud_rows_written": 0,
                "chunks": chunks,
            }
            print(json.dumps(report, indent=2))
            return int(any(chunk["status"] in {"failed", "partial"} for chunk in chunks))
    except (AgentWeatherError, OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Historical collection failed ({type(error).__name__}).\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
