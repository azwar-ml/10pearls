"""Fit and score local ERA5 reference candidates without publishing champions."""

import argparse
import hashlib
import json
import warnings
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from agentweather.core.config import load_policies
from agentweather.data.backfill import read_historical_policy
from agentweather.models import candidates, reference
from agentweather.models.candidates import fit_candidate
from agentweather.models.reference import MIN_FIT_HOURS, SUPPORTED, baseline, metrics, references
from agentweather.schemas.weather import Output

CANDIDATES = ("seasonal_naive", "sarimax", "random_forest", "lstm")


def _fit_slice(series, cutoff):
    known = series.loc[series["available_at"].le(cutoff) & (series.index < cutoff), "value"]
    return known.asfreq("h") if not known.empty else known


def _evaluate(output, rows, predictions):
    result = {}
    truth = rows["value"].to_numpy()
    baseline_values = predictions["seasonal_naive"]
    comparison = np.logical_and.reduce([np.isfinite(vals) for vals in predictions.values()])
    for model, vals in predictions.items():
        finite = np.isfinite(vals)
        scopes = {"all": np.ones(len(rows), dtype=bool)}
        scopes.update(
            {str(hour): rows["horizon_hours"].eq(hour).to_numpy() for hour in range(1, 25)}
        )
        result[model] = {}
        for horizon, scope in scopes.items():
            shared = comparison & scope
            baseline_pair = finite & np.isfinite(baseline_values) & scope
            available = finite & scope
            record = {"available": int(available.sum()), "compared": int(shared.sum())}
            if available.any():
                record["available_scores"] = metrics(output, truth[available], vals[available])
            if shared.any():
                record["common_scores"] = metrics(output, truth[shared], vals[shared])
            if baseline_pair.any():
                own = metrics(output, truth[baseline_pair], vals[baseline_pair])
                naive = metrics(output, truth[baseline_pair], baseline_values[baseline_pair])
                primary = next(iter(own))
                record["baseline_pair_count"] = int(baseline_pair.sum())
                record["baseline_relative_improvement"] = (
                    1 - own[primary] / naive[primary] if naive[primary] else None
                )
            result[model][horizon] = record
    return result


def run(bundle, output, config, *, epochs, walk_forward):
    manifest, labels = reference.read_reference(bundle)
    city_id = manifest["city_id"]
    (city,) = read_historical_policy(config).select_cities([city_id])
    settings = load_policies(config)["models"]
    selected = tuple(settings["candidates"])
    if set(selected) != set(CANDIDATES) or len(selected) != len(CANDIDATES):
        raise ValueError("phase 04 requires the four configured candidates")
    packages = {
        name: version(name) for name in ("numpy", "pandas", "scikit-learn", "statsmodels", "torch")
    }
    identity = {
        "dataset": manifest["dataset_version"],
        "city": city_id,
        "seed": int(settings["seed"]),
        "label_sha256": manifest["checksums_sha256"]["labels.csv.gz"],
        "epochs": epochs,
        "walk_forward": walk_forward,
        "packages": packages,
        "implementation_sha256": [
            hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, reference.__file__, candidates.__file__)
        ],
    }
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    destination = output / city_id / run_id
    report_file = destination / "evaluation.json"
    if report_file.exists():
        return report_file
    evaluation = {
        **identity,
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "domain": "retrospective_era5_reference",
        "promotion": "blocked",
        "promotion_reason": "no validation labels available by validation end; reference only",
        "unsupported": [Output.AQI.value, Output.UV.value],
        "outputs": {},
        "baseline_lag_hours": reference.BASELINE_LAG / pd.Timedelta(hours=1),
    }
    destination.mkdir(parents=True, exist_ok=True)
    for item in SUPPORTED:
        series = references(labels, item)
        stored = {}
        evaluation["outputs"][item.value] = outcomes = {}
        for window in reference.windows(manifest, walk_forward=walk_forward):
            observed = window.score_rows(labels.loc[labels["output"].eq(item)])
            train = _fit_slice(series, window.fit_cutoff)
            predictions = {"seasonal_naive": baseline(series, observed)}
            errors = {}
            target_times = pd.DatetimeIndex(observed["valid_at"].drop_duplicates().sort_values())
            for name in selected:
                if name == "seasonal_naive":
                    continue
                if train.count() < MIN_FIT_HOURS:
                    errors[name] = "insufficient_released_reference_hours"
                    continue
                key = (name, window.fit_cutoff)
                try:
                    if key not in stored:
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore",
                                message="Maximum Likelihood optimization failed.*",
                            )
                            fitted = fit_candidate(
                                name,
                                item,
                                train,
                                zone=city.timezone,
                                seed=identity["seed"],
                                epochs=epochs,
                            )
                        if window.name == "validation":
                            fitted.save(destination / item.value / name)
                        stored[key] = fitted
                    estimate = stored[key].predict(target_times)
                    predictions[name] = estimate[target_times.get_indexer(observed["valid_at"])]
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                    errors[name] = (
                        "optimizer_nonconvergence"
                        if "optimizer" in str(error)
                        else type(error).__name__
                    )
            outcomes[window.name] = {
                "fit_cutoff": window.fit_cutoff.isoformat(),
                "scored_rows": len(observed),
                "training_reference_hours": int(train.count()),
                "unavailable": errors,
                "models": _evaluate(item, observed, predictions),
            }
            print(
                json.dumps(
                    {
                        "output": item.value,
                        "window": window.name,
                        "rows": len(observed),
                        "candidates": list(predictions),
                        "unavailable": errors,
                    }
                ),
                flush=True,
            )
    evaluation["model_checksums_sha256"] = {
        path.relative_to(destination).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(destination.glob("*/*/*"))
        if path.is_file()
    }
    pending = report_file.with_suffix(".partial")
    pending.write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(report_file)
    return report_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase04"))
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--walk-forward", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 50:
        parser.error("epochs must be between 1 and 50")
    path = run(
        args.bundle, args.output, args.config, epochs=args.epochs, walk_forward=args.walk_forward
    )
    print(json.dumps({"evaluation": str(path)}))


if __name__ == "__main__":
    main()
