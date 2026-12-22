"""Run explicitly requested Phase 01 probes and save sanitized evidence."""

import argparse
from pathlib import Path

from agentweather.core.logging import run_logged
from agentweather.data.connectivity import PROVIDERS, local_settings, run_probes, save_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", action="append", choices=PROVIDERS)
    args = parser.parse_args()
    settings = local_settings()
    results = run_probes(settings, args.provider or PROVIDERS)
    path = save_report(results, Path("artifacts/phase01"))
    for result in results:
        reason = f" ({result.error_category})" if result.error_category else ""
        print(f"{result.provider} / {result.capability}: {result.status}{reason}")
    print(f"Sanitized report: {path}")
    return int(any(result.status != "verified" for result in results))


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
