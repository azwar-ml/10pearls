"""Run offline import, settings and file-based configuration smoke checks."""

from importlib import import_module
from json import loads as load_json
from pathlib import Path
from pkgutil import walk_packages
from tomllib import loads

import yaml

import agentweather
from agentweather.agents.contracts import Request, Response
from agentweather.core.config import load_policies
from agentweather.core.settings import Settings
from agentweather.data.backfill import read_historical_policy
from agentweather.data.cache import read_cache_policy
from agentweather.data.quality import read_pipeline_policy
from agentweather.monitoring.contracts import MonitoringReport

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    for module in walk_packages(agentweather.__path__, f"{agentweather.__name__}."):
        import_module(module.name)
    Settings(_env_file=ROOT / ".env.example")
    settings = Settings(_env_file=ROOT / ".env")
    policies = load_policies(ROOT / "configs")
    read_cache_policy(ROOT / "configs")
    read_historical_policy(ROOT / "configs").pipeline(read_pipeline_policy(ROOT / "configs"))
    loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    workflows = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
    for path in workflows:
        # BaseLoader preserves the YAML 1.2 GitHub Actions key "on" as text.
        document = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        triggers = document["on"]
        if "schedule" in triggers or "pull_request_target" in triggers:
            raise ValueError(f"Production or privileged event found in {path.name}")
    contracts = ROOT / "docs/contracts"
    for name, model in (
        ("weather-request-v1", Request),
        ("weather-response-v1", Response),
        ("monitoring-response-v1", MonitoringReport),
    ):
        published = load_json((contracts / f"{name}.schema.json").read_text(encoding="utf-8"))
        draft = published.pop("$schema", None)
        if draft != "https://json-schema.org/draft/2020-12/schema" or (
            published != model.model_json_schema()
        ):
            raise ValueError(f"Published schema differs from the runtime contract: {name}")
    examples = load_json(
        (contracts / "weather-response-v1.examples.json").read_text(encoding="utf-8")
    )
    if examples["example_only"] is not True:
        raise ValueError("Weather response examples must be labeled as synthetic.")
    for item in examples["examples"].values():
        Response.model_validate(item)
    print(
        f"Imports, {len(policies) + 1} YAML policies, {len(workflows)} workflows, "
        f"three contract schemas and {len(examples['examples'])} synthetic examples verified "
        f"for {settings.default_city_name}."
    )


if __name__ == "__main__":
    main()
