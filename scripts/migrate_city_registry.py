"""Check or copy existing city metadata into the approved v2 registry."""

import argparse
import json

from agentweather.core.exceptions import AgentWeatherError
from agentweather.data.connectivity import local_settings
from agentweather.data.operations import default_location, writer_lock
from agentweather.locations.persistent_registry import migrate_registry
from agentweather.storage.feature_store import connect_store
from agentweather.storage.phase02_schema import CITIES_V2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    try:
        settings = local_settings()
        with writer_lock(), connect_store(settings) as store:
            result = migrate_registry(store, default_location(settings).city_id, apply=args.apply)
            result["registry_v2"] = sorted(
                store.registry_rows(CITIES_V2), key=lambda row: row["city_id"]
            )
    except (AgentWeatherError, ValueError, KeyError) as exc:
        parser.exit(1, f"Registry migration failed ({type(exc).__name__}).\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
