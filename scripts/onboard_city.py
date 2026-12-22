"""Preview or persist a resolved city and control activation."""

import argparse
import json
from pathlib import Path

import httpx

from agentweather.core.exceptions import AgentWeatherError
from agentweather.core.http import JsonTransport
from agentweather.data.connectivity import local_settings
from agentweather.data.operations import default_location, writer_lock
from agentweather.data.quality import read_pipeline_policy
from agentweather.locations.geocoding import Geocoder
from agentweather.locations.persistent_registry import PersistentCityRegistry
from agentweather.schemas.cities import CityMode, OnboardingStatus
from agentweather.storage.feature_store import StorageError, connect_store


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Write to an existing approved registry")
    modes.add_argument("--dry-run", action="store_true", help="Show the candidate (default)")
    parser.add_argument("--resolve", action="store_true", help="Permit live geocoding in a preview")
    parser.add_argument("--name", help="City to resolve; defaults to configured Lahore seed")
    parser.add_argument("--country")
    parser.add_argument("--city-id", help="Pick an exact candidate or update an existing city")
    parser.add_argument("--registry-version", choices=(1, 2), type=int, default=2)
    parser.add_argument("--mode", choices=tuple(CityMode))
    activation = parser.add_mutually_exclusive_group()
    activation.add_argument("--activate", action="store_true")
    activation.add_argument("--deactivate", action="store_true")
    parser.add_argument(
        "--status",
        choices=tuple(OnboardingStatus)[:-3]
        + (
            OnboardingStatus.INSUFFICIENT_DATA,
            OnboardingStatus.FAILED,
        ),
    )
    parser.add_argument("--source-status", action="append", default=[], metavar="PROVIDER=STATUS")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    args = parser.parse_args()
    if args.mode and args.registry_version != 2:
        parser.error("--mode requires --registry-version 2")
    try:
        policy = read_pipeline_policy(args.config)
        settings = local_settings()
        capabilities = dict(item.split("=", 1) for item in args.source_status)
        if capabilities.keys() - policy.max_age_hours.keys() or any(
            status not in {"available", "unavailable", "disabled"}
            for status in capabilities.values()
        ):
            raise ValueError("invalid source capability")
        location = default_location(settings) if not args.city_id else None
        if args.name:
            if not (args.live or args.resolve):
                parser.error("use --resolve for an explicit read-only geocoding request")
            settings.require_credentials("openweather")
            with httpx.Client() as client:
                geocoder = Geocoder(
                    JsonTransport(client, timeout=settings.provider_timeout_seconds),
                    settings.openweather_api_key.get_secret_value(),
                )
                candidates = geocoder.search(args.name, args.country)
            if args.city_id:
                candidates = [item for item in candidates if item.city_id == args.city_id]
            if len(candidates) != 1:
                print(
                    json.dumps({"candidates": [row.model_dump() for row in candidates]}, indent=2)
                )
                return 1
            location = candidates[0]
        if args.live:
            with writer_lock(), connect_store(settings) as store:
                registry = PersistentCityRegistry(
                    store,
                    settings.max_active_cities,
                    registry_version=args.registry_version,
                )
                row = registry.register(location) if location else registry.get(args.city_id)
                if args.mode:
                    row = registry.set_mode(row.city_id, CityMode(args.mode))
                if args.activate or args.deactivate:
                    row = registry.set_active(row.city_id, args.activate)
                if args.status:
                    row = registry.set_status(row.city_id, OnboardingStatus(args.status))
                if capabilities:
                    row = registry.set_source_capabilities(
                        row.city_id, row.source_capabilities | capabilities
                    )
            print(row.model_dump_json(indent=2))
        else:
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "city": location.model_dump() if location else args.city_id,
                        "active": True if args.activate else False if args.deactivate else None,
                        "status": args.status,
                        "mode": args.mode
                        or (CityMode.ON_DEMAND if args.registry_version == 2 else CityMode.MANAGED),
                        "source_capabilities": capabilities,
                    },
                    indent=2,
                )
            )
    except StorageError as exc:
        parser.exit(1, f"City storage operation failed ({exc}).\n")
    except (AgentWeatherError, ValueError, KeyError) as exc:
        parser.exit(1, f"City operation failed ({type(exc).__name__}).\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
