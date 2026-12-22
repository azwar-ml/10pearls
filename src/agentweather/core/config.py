"""Load and validate repository YAML policies without external connections."""

from pathlib import Path
from typing import Any

import yaml

from agentweather.core.constants import FORECAST_HORIZON_HOURS
from agentweather.core.exceptions import ConfigurationError

POLICIES = (
    "cities",
    "data_sources",
    "features",
    "models",
    "alert_rules",
    "drift",
    "pipeline",
    "cache",
)


def load_policies(directory: Path) -> dict[str, dict[str, Any]]:
    """Read the versioned policy mappings from the supplied config directory."""
    policies = {}
    for name in POLICIES:
        path = directory / f"{name}.yaml"
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ConfigurationError(f"Cannot read policy {path.name}") from exc
        if not isinstance(document, dict) or type(document.get("schema_version")) is not int:
            raise ConfigurationError(f"Expected a versioned mapping in {path.name}")
        if document["schema_version"] != 1:
            raise ConfigurationError(f"Unsupported schema version in {path.name}")
        policies[name] = document
    if policies["features"].get("horizon_hours") != FORECAST_HORIZON_HOURS:
        raise ConfigurationError("Feature policy must define a 24-hour forecast")
    return policies
