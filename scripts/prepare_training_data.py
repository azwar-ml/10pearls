"""Prepare an offline, versioned set of city features and historical reference labels."""

import argparse
import json
from datetime import UTC, date, datetime, time
from pathlib import Path

from agentweather.core.logging import run_logged
from agentweather.data.backfill import load_staged, read_historical_policy, read_stage_city
from agentweather.data.quality import read_pipeline_policy
from agentweather.data.training_dataset import build_dataset, write_dataset
from agentweather.storage.phase03_schema import review_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--city", help="Immutable city ID from the historical staging manifest")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat, help="Exclusive UTC date")
    parser.add_argument(
        "--as-of", type=date.fromisoformat, help="Historical label maturity cutoff in UTC"
    )
    parser.add_argument("--version")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument(
        "--view-plan", action="store_true", help="Print the cloud proposal; no connection"
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase03/datasets"))
    args = parser.parse_args()
    if args.view_plan:
        print(json.dumps(review_plan(), indent=2))
        return 0
    if not all((args.stage, args.city, args.start, args.end, args.as_of, args.version)):
        parser.error("dataset export requires stage, city, dates, cutoff, and version")
    start = datetime.combine(args.start, time.min, UTC)
    end = datetime.combine(args.end, time.min, UTC)
    as_of = datetime.combine(args.as_of, time.min, UTC)
    if not start < end <= as_of <= datetime.now(UTC):
        parser.error("expected start < end <= as-of <= current UTC date")
    try:
        policy = read_historical_policy(args.config).pipeline(read_pipeline_policy(args.config))
        city = read_stage_city(args.stage, args.city).as_city()
        records = [
            value for value in load_staged(args.stage, args.city) if start <= value.source_at < end
        ]
        dataset = build_dataset(city, records, start=start, end=end, as_of=as_of, policy=policy)
        path, manifest = write_dataset(dataset, records, args.output, args.version, as_of=as_of)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Dataset preparation failed ({type(exc).__name__}).\n")
    print(
        json.dumps(
            {
                "manifest": str(path / "manifest.json"),
                "dataset_version": manifest["dataset_version"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
