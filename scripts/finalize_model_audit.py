"""Audit frozen Phase 04 models and export retrospective score tables."""

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from agentweather.data.backfill import read_historical_policy
from agentweather.models.candidates import fit_candidate
from agentweather.models.evaluation import persistence, score_rows
from agentweather.models.inference import (
    FAMILIES,
    LocalReferenceModels,
    ReferenceInference,
    constrain,
)
from agentweather.models.reference import (
    MIN_FIT_HOURS,
    SUPPORTED,
    baseline,
    read_reference,
    references,
    windows,
)
from agentweather.schemas.weather import Output

BASELINES = ("seasonal_naive", "persistence")


def benchmark(inventory, manifest, path, digest, zone):
    results = {}
    earliest = pd.Timestamp(manifest["splits"]["validation"]["start"]).to_pydatetime()
    latest = (
        pd.Timestamp(manifest["splits"]["test"]["end_exclusive"]) - pd.Timedelta(hours=25)
    ).to_pydatetime()
    for family in FAMILIES:
        start = perf_counter()
        engine = ReferenceInference(
            inventory,
            family=family,
            timezone=zone,
            dataset_manifest=path,
            dataset_manifest_sha256=digest,
        )
        result = {"load_ms": (perf_counter() - start) * 1000}
        for name, origin in (("earliest", earliest), ("latest", latest)):
            durations = []
            for _ in range(6):
                start = perf_counter()
                envelope = engine.predict(origin, city_id=inventory.city_id)
                durations.append((perf_counter() - start) * 1000)
                assert len(envelope.points) == 24 and envelope.points[-1].horizon_hours == 24
            result[name] = {
                "origin": origin.isoformat(),
                "first_call_ms": durations[0],
                "warm_median_ms": float(np.median(durations[1:])),
                "warm_max_ms": max(durations[1:]),
            }
        result["size_bytes"] = sum(
            (inventory.root / relative).stat().st_size
            for relative in inventory.report["model_checksums_sha256"]
            if relative.split("/")[1] == family
        )
        results[family] = result
    return results


def run(args):
    path = args.bundle / "manifest.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != args.dataset_sha256.lower():
        raise ValueError("dataset manifest checksum mismatch")
    manifest, rows = read_reference(args.bundle)
    inventory = LocalReferenceModels(
        args.original,
        report_sha256=args.report_sha256,
        city_id=manifest["city_id"],
    )
    report = inventory.report
    if (
        manifest["dataset_version"] != report["dataset"]
        or manifest["checksums_sha256"]["labels.csv.gz"] != report["label_sha256"]
        or not (rows["available_at"] - rows["valid_at"]).eq(pd.Timedelta(days=100)).all()
    ):
        raise ValueError("inconsistent reference provenance or nominal release delay")
    (city,) = read_historical_policy(args.config).select_cities([inventory.city_id])
    zone = city.timezone
    speed = references(rows, Output.WIND_SPEED)
    direction = references(rows, Output.WIND_DIRECTION)
    paired = speed.reindex(direction.index)
    if not (paired["value"].ge(0.5) & paired["available_at"].le(direction["available_at"])).all():
        raise ValueError("invalid calm-wind reference")
    args.output.mkdir(parents=True, exist_ok=False)
    latency = benchmark(inventory, manifest, path, args.dataset_sha256, zone)
    table = []
    for output in SUPPORTED:
        series = references(rows, output)
        observed = rows.loc[rows["output"].eq(output)]
        frozen = {family: inventory.load(output, family, timezone=zone) for family in FAMILIES}
        for window in windows(manifest, walk_forward=True):
            scored = window.score_rows(observed)
            known = series.loc[
                series["available_at"].le(window.fit_cutoff) & (series.index < window.start),
                "value",
            ].asfreq("h")
            if (
                int(known.count())
                != report["outputs"][output.value][window.name]["training_reference_hours"]
            ):
                raise ValueError("reference fit count differs from the preserved run")
            predictions = {
                "seasonal_naive": baseline(series, scored),
                "persistence": persistence(
                    series,
                    scored["origin"],
                    clock=speed if output == Output.WIND_DIRECTION else None,
                ),
            }
            target = pd.DatetimeIndex(scored["valid_at"].drop_duplicates().sort_values())
            failures = {}
            for family in FAMILIES:
                if known.count() < MIN_FIT_HOURS:
                    failures[family] = "insufficient_released_reference_hours"
                    continue
                try:
                    if window.name in ("validation", "test"):
                        model = frozen[family]
                    else:
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore", message="Maximum Likelihood optimization failed.*"
                            )
                            model = fit_candidate(
                                family,
                                output,
                                known,
                                zone=zone,
                                seed=report["seed"],
                                epochs=report["epochs"],
                            )
                    raw = model.predict(target)
                    adjusted = raw.copy()
                    finite = np.isfinite(raw)
                    adjusted[finite] = constrain(output, raw[finite])
                    adjusted[~finite] = np.nan
                    predictions[family] = adjusted[target.get_indexer(scored["valid_at"])]
                except RuntimeError as exc:
                    if str(exc) != "SARIMAX optimizer did not converge":
                        raise
                    failures[family] = "optimizer_nonconvergence"
            keys = {
                "target": output.value,
                "window": window.name,
                "fit_cutoff": window.fit_cutoff.isoformat(),
                "fit_hours": int(known.count()),
            }
            table.extend(
                keys | {"status": "scored"} | item
                for item in score_rows(output, scored, predictions)
            )
            for family, reason in failures.items():
                table.extend(
                    keys | {"model": family, "horizon": horizon, "status": reason}
                    for horizon in ("all", *range(1, 25))
                )
            print(
                json.dumps(keys | {"candidates": list(predictions), "unavailable": failures}),
                flush=True,
            )
    table_path = args.output / "evaluation.csv"
    pd.DataFrame(table).drop(columns=["calibration", "pr_curve"], errors="ignore").to_csv(
        table_path,
        index=False,
    )
    rain = [row for row in table if row["target"] == Output.RAIN_PROBABILITY]
    (args.output / "rain_diagnostics.json").write_text(
        json.dumps(rain, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    summary = {
        "schema_version": 1,
        "run_id": report["run_id"],
        "dataset_version": report["dataset"],
        "source_manifest_sha256": args.dataset_sha256,
        "original_report_sha256": args.report_sha256,
        "candidate_config": {"seed": report["seed"], "epochs": report["epochs"]},
        "packages": report["packages"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "timezone": zone,
        "promotion": "blocked",
        "report_rows": len(table),
        "calm_reference_hours": int(speed["value"].lt(0.5).sum()),
        "latency": latency,
        "baselines": BASELINES,
        "selection": "none; preserved fixed pre-existing configuration and frozen primary models",
        "outputs": {
            filename: hashlib.sha256((args.output / filename).read_bytes()).hexdigest()
            for filename in ("evaluation.csv", "rain_diagnostics.json")
        },
    }
    (args.output / "audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--report-sha256", required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
