"""Verify preserved retrospective models without training or external calls."""

import argparse
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd

from agentweather.agents.contracts import Request, Response
from agentweather.agents.policy import load_risk_policy
from agentweather.agents.workflow import WeatherWorkflow
from agentweather.data.backfill import read_historical_policy
from agentweather.models.evaluation import persistence, probability_metrics
from agentweather.models.inference import (
    FAMILIES,
    LocalReferenceModels,
    ReferenceInference,
    constrain,
)
from agentweather.models.reference import (
    SUPPORTED,
    baseline,
    metrics,
    read_reference,
    references,
    windows,
)
from agentweather.monitoring.explain import explain_random_forest
from agentweather.schemas.weather import Output

AUDIT = Path("artifacts/phase04/final-audit-v1")
INVENTORY = Path("artifacts/phase04/ow-2232adbc036f53fd6a87dda3/427a9001954221c3")
BUNDLE = Path("artifacts/phase03/datasets/lahore-era5-2025-v1-54fa711c9cc18ec7")
REPORT_PIN = "82ba51c6c1030f386a89dd69ce84d1a1cbdea7c8e1c6d5fbf502277c5eab90d5"
BUNDLE_PIN = "d66d51a671659e880ed4c7468aaef4acde455bcacb85dff379c1f246484b57fc"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demand(condition, reason):
    if not condition:
        raise ValueError(reason)


def windows_peak_working_set():
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            *[
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize",
                    "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage",
                    "PagefileUsage",
                    "PeakPagefileUsage",
                )
            ],
        ]

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_process = ctypes.WinDLL("kernel32").GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    measure = psapi.GetProcessMemoryInfo
    measure.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    measure.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if measure(get_process(), ctypes.byref(counters), counters.cb):
        return counters.PeakWorkingSetSize
    return None


def rejected(engine, dates, city_id):
    for origin, scope in dates:
        try:
            engine.predict(origin, city_id=scope or city_id)
        except ValueError:
            continue
        raise ValueError("invalid model replay input was accepted")


def verify(bundle, inventory_path, audit_path):
    manifest_path = bundle / "manifest.json"
    demand(digest(manifest_path) == BUNDLE_PIN, "data manifest differs from preserved pin")
    manifest, rows = read_reference(bundle)
    city_id = manifest["city_id"]
    config = Path("configs")
    (location,) = read_historical_policy(config).select_cities([city_id])
    city = location.as_city()
    inventory = LocalReferenceModels(inventory_path, report_sha256=REPORT_PIN, city_id=city_id)
    original = inventory.report
    for relative, checksum in original["model_checksums_sha256"].items():
        demand(digest(inventory_path / relative) == checksum, "model checksum differs")
    implementation = [
        "scripts/run_model_experiments.py",
        "src/agentweather/models/reference.py",
        "src/agentweather/models/candidates.py",
    ]
    demand(
        [digest(Path(file)) for file in implementation] == original["implementation_sha256"],
        "frozen model implementation differs",
    )
    prior = json.loads((audit_path / "audit.json").read_bytes())
    for relative, checksum in prior["outputs"].items():
        demand(digest(audit_path / relative) == checksum, "final audit checksum differs")
    previous = pd.read_csv(audit_path / "evaluation.csv")
    demand(
        (rows["available_at"] - rows["valid_at"]).eq(pd.Timedelta(days=100)).all(),
        "reference labels have an unexpected release lag",
    )
    report = {
        "city_id": city_id,
        "dataset": manifest["dataset_version"],
        "run": original["run_id"],
        "labels": len(rows),
        "artifact_files": len(original["model_checksums_sha256"]),
        "preserved_run": original["implementation_sha256"],
        "families": {},
        "metrics": {},
        "degradation": {},
        "shap": {},
        "horizons_per_artifact": 24,
    }
    heldout = next(window for window in windows(manifest) if window.name == "test")
    origin = heldout.end - pd.Timedelta(hours=25)
    times = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="h")
    models = {}
    for family in FAMILIES:
        started = perf_counter()
        engine = ReferenceInference(
            inventory,
            family=family,
            timezone=city.timezone,
            dataset_manifest=manifest_path,
            dataset_manifest_sha256=BUNDLE_PIN,
        )
        load_ms = (perf_counter() - started) * 1000
        models[family] = engine.models
        rejected(
            engine,
            [
                (origin, "london"),
                (origin, "phase02b-synthetic-lahore"),
                (origin + pd.Timedelta(hours=1), None),
                (origin.tz_localize(None), None),
                (origin + pd.Timedelta(minutes=5), None),
                (engine.cutoff - pd.Timedelta(hours=1), None),
            ],
            city_id,
        )
        elapsed = []
        cpu = []
        calls = []
        for _ in range(3):
            started = perf_counter()
            cpu_start = process_time()
            calls.append(engine.predict(origin, city_id=city_id))
            elapsed.append((perf_counter() - started) * 1000)
            cpu.append((process_time() - cpu_start) * 1000)
        demand(all(call.points == calls[0].points for call in calls), "replay is not deterministic")
        graph = WeatherWorkflow(
            resolve_city=lambda key: city if key == city_id else None,
            policy=load_risk_policy(config),
            replay=lambda replay_origin, key, bound=engine: bound.predict(
                replay_origin, city_id=key
            ),
        )
        weather = Response.model_validate_json(
            graph.invoke(
                Request(
                    request_id=f"audit-{family}",
                    city_id=city_id,
                    requested_at=origin,
                    mode="replay",
                    replay_origin=origin,
                )
            ).model_dump_json()
        )
        demand(
            weather.status == "experimental"
            and weather.reference_forecast.points == calls[0].points
            and not weather.risks
            and weather.promotion == "blocked",
            "agent replay does not preserve model output and risk boundaries",
        )
        demand(
            all(
                point.aqi is None
                and point.uv_index is None
                and point.valid_at == origin + timedelta(hours=point.horizon_hours)
                for point in calls[0].points
            ),
            "unexpected replay point or disabled output",
        )
        report["families"][family] = {
            "load_ms": load_ms,
            "median_replay_wall_ms": float(np.median(elapsed)),
            "median_replay_cpu_ms": float(np.median(cpu)),
            "serialized_bytes": sum(
                (inventory_path / relative).stat().st_size
                for relative in original["model_checksums_sha256"]
                if relative.split("/")[1] == family
            ),
            "verified_outputs": list(engine.models),
            "graph_status": weather.status,
        }
    speed = references(rows, Output.WIND_SPEED)
    for output in SUPPORTED:
        series = references(rows, output)
        scored = heldout.score_rows(rows.loc[rows["output"].eq(output)])
        known = series.loc[series["available_at"].le(heldout.fit_cutoff), "value"]
        demand(
            len(known) == original["outputs"][output.value]["test"]["training_reference_hours"],
            "training sample count differs",
        )
        actual = scored["value"].to_numpy()
        target = pd.DatetimeIndex(scored["valid_at"].drop_duplicates().sort_values())
        predictions = {
            "seasonal_naive": baseline(series, scored),
            "persistence": persistence(
                series,
                scored["origin"],
                clock=speed if output == Output.WIND_DIRECTION else None,
            ),
        }
        for family, candidates in models.items():
            model = candidates[output]
            known_values = known.to_numpy().reshape(-1, 1)
            if output == Output.WIND_DIRECTION:
                angles = np.radians(known_values[:, 0])
                known_values = np.column_stack((np.sin(angles), np.cos(angles)))
            demand(
                model.trained_through == known.index.max()
                and np.allclose(model.mean, known_values.mean(axis=0), atol=1e-12, rtol=0)
                and np.allclose(model.scale, known_values.std(axis=0), atol=1e-12, rtol=0),
                "saved scaling does not match release-gated training sample",
            )
            raw = model.predict(target)
            finite = np.isfinite(raw)
            demand(
                raw.shape == (len(target),)
                and not np.isinf(raw).any()
                and (output == Output.WIND_DIRECTION or finite.all()),
                "model produced invalid numerics",
            )
            bounded = np.full(len(raw), np.nan)
            bounded[finite] = constrain(output, raw[finite])
            predictions[family] = bounded[target.get_indexer(scored["valid_at"])]
        common = np.logical_and.reduce([np.isfinite(pred) for pred in predictions.values()])
        preserved = previous.loc[
            previous["target"].eq(output.value) & previous["window"].eq("test")
        ].set_index(["model", "horizon"])
        scores = {}
        for family, prediction in predictions.items():
            for horizon in range(1, 25):
                mask = common & scored["horizon_hours"].eq(horizon).to_numpy()
                entry = preserved.loc[(family, str(horizon))]
                demand(mask.sum() == entry["common"], "heldout comparison coverage changed")
                for name, value in metrics(output, actual[mask], prediction[mask]).items():
                    demand(
                        (value is None and pd.isna(entry[name]))
                        or (
                            value is not None
                            and np.isclose(value, entry[name], atol=1e-6, rtol=1e-6)
                        ),
                        "heldout preserved metric differs",
                    )
                if horizon == 24:
                    scores[family] = {
                        "count": int(mask.sum()),
                        **metrics(output, actual[mask], prediction[mask]),
                    }
                    if output == Output.RAIN_PROBABILITY:
                        diagnostics = probability_metrics(actual[mask], prediction[mask])
                        scores[family].update(
                            {
                                key: diagnostics[key]
                                for key in (
                                    "positive_events",
                                    "always_dry_brier",
                                    "average_precision",
                                    "recall_at_0_5",
                                )
                            }
                        )
        report["metrics"][output.value] = scores
        if output in (Output.HUMIDITY, Output.PRECIPITATION, Output.RAIN_PROBABILITY):
            recent_start = heldout.end - pd.Timedelta(days=7)
            reference_start = recent_start - pd.Timedelta(days=30)
            for name, left, right in (
                ("reference", reference_start, recent_start),
                ("recent", recent_start, heldout.end),
            ):
                mask = (
                    scored["horizon_hours"].eq(24)
                    & scored["valid_at"].ge(left)
                    & scored["valid_at"].lt(right)
                ).to_numpy()
                target_values = actual[mask]
                values = predictions["random_forest"][mask]
                report["degradation"].setdefault(output.value, {})[name] = {
                    "pairs": len(target_values),
                    "actual_mean": float(target_values.mean()),
                    "prediction_mean": float(values.mean()),
                    "mean_bias": float((values - target_values).mean()),
                    "actual_std": float(target_values.std()),
                    **metrics(output, target_values, values),
                }
        explanation = explain_random_forest(models["random_forest"][output], times)
        report["shap"][output.value] = {
            key: explanation[key]
            for key in ("status", "count", "maximum_additivity_error")
            if key in explanation
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--inventory", type=Path, default=INVENTORY)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    args = parser.parse_args()
    report = verify(args.bundle, args.inventory, args.audit)
    report["peak_process_working_set_bytes"] = windows_peak_working_set()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
