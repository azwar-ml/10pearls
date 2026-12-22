"""Show, inspect or apply the reviewed Phase 02 provisioning plan."""

import argparse
import json
from pathlib import Path

from agentweather.core.exceptions import AgentWeatherError
from agentweather.data.connectivity import local_settings
from agentweather.data.operations import writer_lock
from agentweather.data.quality import read_pipeline_policy
from agentweather.storage.feature_store import connect_store, provision_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Render the offline plan (default)")
    modes.add_argument("--inspect", action="store_true", help="Read cloud metadata and plan ID")
    modes.add_argument(
        "--apply", action="store_true", help="Apply only after explicit user approval"
    )
    parser.add_argument("--approval", help="Plan ID explicitly approved by the project owner")
    parser.add_argument("--demand-cache", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    args = parser.parse_args()
    if args.apply != bool(args.approval):
        parser.error("--apply and --approval must be supplied together")
    try:
        read_pipeline_policy(args.config)
        result = provision_plan(demand=args.demand_cache)
        if args.inspect or args.apply:
            with connect_store(local_settings(), metadata_only=not args.apply) as store:
                if args.apply:
                    with writer_lock():
                        result["cloud"] = store.provision(args.approval, demand=args.demand_cache)
                else:
                    result["cloud"] = store.inspect(demand=args.demand_cache)
    except (AgentWeatherError, ValueError) as exc:
        parser.exit(1, f"Provisioning check failed ({type(exc).__name__}).\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
